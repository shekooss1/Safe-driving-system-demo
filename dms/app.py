"""Detection runner: camera -> face/eyes/safety checks -> one database row per second.

Started by the Shiny app:  python -m dms --session 20261117_221500 --user-id 3
Writes  data/dms.sqlite3  (sessions + events + location; no CSV files)
        data/live/frame_*.jpg  (latest camera frames for the app screen)
Stops when data/live/stop appears (Shiny's Stop button) or the video ends.
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime

import cv2

from . import settings
from .eyes import EyeMonitor
from .face import FaceTracker
from .safety import LookAwayMonitor, ObjectDetector, draw_overlay, face_box
from . import storage


def _num(v):
    return "" if isinstance(v, float) and math.isnan(v) else round(v, 4)


def _cleanup_old_frames(live_dir, max_age_s=30):
    cutoff = time.time() - max_age_s
    for path in live_dir.glob("frame_*.jpg"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except (FileNotFoundError, PermissionError):
            continue


def open_capture(source):
    """Open a webcam index or a video file; return None if no frames arrive.
    Webcams: try the default backend first (what worked before), then DirectShow/MSMF on Windows."""
    if isinstance(source, str):
        cap = cv2.VideoCapture(source)
        return cap if cap.isOpened() else None
    backends = [cv2.CAP_ANY]
    if sys.platform == "win32":
        backends += [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    for backend in backends:
        cap = cv2.VideoCapture(source, backend)
        if cap.isOpened():
            for _ in range(30):  # cameras need a moment to deliver the first frame
                ok, _frame = cap.read()
                if ok:
                    print(f"[dms] camera {source} opened (backend {backend})", flush=True)
                    return cap
                time.sleep(0.1)
        cap.release()
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--source", help="webcam index (0, 1...) or path to a recorded video")
    p.add_argument("--user-id", type=int, help="authenticated local account id")
    a = p.parse_args()
    sid = a.session

    cfg = settings.load()
    log_dir = settings.repo_path(cfg.log.dir)
    live_dir = log_dir.parent / "live"
    log_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_old_frames(live_dir)
    stop_file = live_dir / "stop"
    stop_file.unlink(missing_ok=True)

    source = cfg.input.source if a.source is None else (int(a.source) if a.source.isdigit() else a.source)
    cap = open_capture(source)
    if cap is None:
        raise SystemExit(f"Cannot open input {source}. Close other apps using the camera, "
                         "check camera permissions, or try another camera index.")
    print(f"[dms] session {sid} started, source={source}", flush=True)
    is_file = isinstance(source, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    eyes = EyeMonitor(cfg.eyes)
    look = LookAwayMonitor(cfg.head, cfg.alerts.look_away_s)
    objects = ObjectDetector(cfg.objects)
    look_frames, phone_frames, food_frames = [], [], []
    phone_alert_frames, food_alert_frames = [], []
    phone_conf, food_conf = [], []
    object_since = {"phone": None, "food": None}
    latest_direction = "No face"
    second, i, rows = 0, 0, 0

    with FaceTracker(cfg.face) as faces:

        def flush(sec: int) -> None:
            nonlocal rows, look_frames, phone_frames, food_frames
            nonlocal phone_alert_frames, food_alert_frames, phone_conf, food_conf
            s = eyes.second_summary()
            share = s["_conf"]["Drowsy"]
            drowsy = share >= cfg.flags.min_share
            ear_mean = s["EAR_Mean"]
            rate = s["Blink_Rate"]
            have_face = not math.isnan(ear_mean)
            ready = have_face and not eyes.calibrating
            look_alert = any(look_frames)
            phone_alert = any(phone_alert_frames)
            food_alert = any(food_alert_frames)
            eyes_alert = ready and drowsy and s["Eyes_Closed_Max_S"] >= cfg.alerts.eyes_closed_s
            blink_alert = ready and not math.isnan(rate) and rate > cfg.eyes.blink_rate_limit
            drowsy_alert = eyes_alert or blink_alert
            alert = int(drowsy_alert or look_alert or phone_alert or food_alert)
            # The saved state always matches the reason for the alarm (no "Normal" rows with an alarm).
            if not have_face:
                behavior, confidence = "No face detected", 0.0
            elif eyes.calibrating:
                behavior, confidence = "Calibrating", 0.0
            elif drowsy_alert:
                behavior, confidence = "Drowsy", max(share, 0.5)
            elif look_alert:
                behavior = latest_direction.upper() + " - LOOK AWAY"
                confidence = sum(look_frames) / len(look_frames)
            elif phone_alert:
                behavior, confidence = "Phone near face", max(phone_conf, default=0.0)
            elif food_alert:
                behavior, confidence = "Possible eating", max(food_conf, default=0.0)
            elif drowsy:
                behavior, confidence = "Drowsy", share
            else:
                behavior, confidence = "Normal", 1.0 - share
            lat, lon = storage.latest_location(a.user_id)
            row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "second": sec, "behavior": behavior, "confidence": round(confidence, 3),
                   "alert": alert, "ear_mean": _num(ear_mean), "blink_rate": _num(rate),
                   "look_direction": latest_direction,
                   "phone_detected": int(any(phone_frames)), "eating_detected": int(any(food_frames)),
                   "latitude": lat, "longitude": lon}
            try:
                storage.save_event(sid, a.user_id, row)
                rows += 1
            except Exception as exc:   # e.g. database briefly locked: keep monitoring
                print(f"[dms] could not save event: {exc}", flush=True)
            look_frames, phone_frames, food_frames = [], [], []
            phone_alert_frames, food_alert_frames = [], []
            phone_conf, food_conf = [], []

        # The session clock starts HERE, after the models are loaded, so the saved
        # duration is the real monitoring time (not model start-up time).
        started = datetime.now()
        storage.start_session(sid, a.user_id, source, started.strftime("%Y-%m-%d %H:%M:%S"))
        t0 = time.monotonic()
        last_frame_at = time.monotonic()
        while not stop_file.exists():
            ok, image = cap.read()
            if not ok:
                if is_file:
                    break
                if time.monotonic() - last_frame_at >= 5:
                    raise RuntimeError(
                        "Laptop camera produced no frames. Check camera permissions "
                        "and close other apps or monitoring sessions using the camera."
                    )
                time.sleep(0.1)
                continue
            last_frame_at = time.monotonic()
            t = i / fps if is_file else time.monotonic() - t0
            if int(t) > second:
                flush(second)
                second = int(t)
            face = faces.process(image, t)
            eye = eyes.update(face, t)
            now = time.monotonic()
            latest_direction, _look_duration, look_alert = look.update(face, now)
            box = face_box(face, image.shape[1], image.shape[0])
            phone_now, food_now, hand_near = objects.update(image, box, now)
            # A phone or food object near the face is only a contextual warning.
            # It does not prove that the driver is using the phone or eating.
            eating_now = food_now and hand_near
            for key, present in (("phone", phone_now), ("food", eating_now)):
                if present and object_since[key] is None:
                    object_since[key] = now
                elif not present:
                    object_since[key] = None
            phone_alert = phone_now and now - object_since["phone"] >= cfg.alerts.phone_s
            food_alert = eating_now and now - object_since["food"] >= cfg.alerts.eating_s
            state = "CALIBRATING" if eye.calibrating else "NORMAL"
            if look_alert:
                state = latest_direction.upper() + " - LOOK AWAY ALERT"
            elif phone_alert:
                state = "PHONE NEAR FACE - CHECK"
            elif food_alert:
                state = "POSSIBLE EATING - CHECK"
            elif eye.drowsy_sign:
                state = "DROWSINESS WARNING"
            details = (f"Yaw {face.yaw:.0f}  Pitch {face.pitch:.0f}" if face is not None
                       and math.isfinite(face.yaw) and math.isfinite(face.pitch) else "Face not detected")
            feature_status = ("Phone and eating models active" if objects.model is not None and objects.pose_model is not None
                              else "Phone/food model unavailable" if objects.model is None
                              else "Phone detection active; eating pose model unavailable")
            draw_overlay(image, face, state, details, objects, feature_status)
            look_frames.append(look_alert)
            phone_frames.append(phone_now)
            food_frames.append(food_alert)
            phone_alert_frames.append(phone_alert)
            food_alert_frames.append(food_alert)
            phone_conf.append(max((c for _, n, c, near in objects.last_boxes
                                   if n == "cell phone" and near), default=0.0))
            food_conf.append(max((c for _, n, c, near in objects.last_boxes
                                  if n in objects.FOOD and near), default=0.0))
            if is_file:  # play recorded video at real speed so the app can follow it
                time.sleep(max(0.0, t0 + t - time.monotonic()))
            if i % 5 == 0:
                frame_path = live_dir / f"frame_{sid}_{i:08d}.jpg"
                tmp_path = live_dir / f"tmp_{sid}.jpg"
                if not cv2.imwrite(str(tmp_path), cv2.resize(image, (640, 360))):
                    raise OSError(f"Could not write live preview frame: {tmp_path}")
                try:
                    os.replace(tmp_path, frame_path)  # atomic: browser never sees a half-written file
                except PermissionError:
                    pass
                if i % 300 == 0:
                    _cleanup_old_frames(live_dir)
            i += 1
        flush(second)
    cap.release()
    ended = datetime.now()
    storage.end_session(sid, ended.strftime("%Y-%m-%d %H:%M:%S"),
                        max(0, int((ended - started).total_seconds())))


if __name__ == "__main__":
    main()
