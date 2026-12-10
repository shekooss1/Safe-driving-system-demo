"""Detection runner: camera -> face/eyes/safety checks -> one database row per second.

Started by the Shiny app:  python -m dms --session 20261117_221500 --user-id 3
Writes  data/dms.sqlite3  (sessions + events + location; no CSV files)
        data/live/frame_*.jpg  (latest camera frames for the app screen)
Stops when data/live/stop appears (Shiny's Stop button) or the video ends.
"""
import argparse
import json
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
    old = list(live_dir.glob("frame_*.jpg")) + list(live_dir.glob("overlay_*.json"))  # LOCAL FIX: + bar text
    for path in old:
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
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame: less lag after a slow step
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
    # LOCAL FIX: exists while a beeping alert is on, so the app can beep at once instead of
    # waiting for the per-second database row (that made beeps 1-3 s late).
    alert_file = live_dir / "alert"
    alert_file.unlink(missing_ok=True)
    alert_on = False

    source = cfg.input.source if a.source is None else (int(a.source) if a.source.isdigit() else a.source)
    cap = open_capture(source)
    if cap is None:
        raise SystemExit(f"Cannot open input {source}. Close other apps using the camera, "
                         "check camera permissions, or try another camera index.")
    print(f"[dms] session {sid} started, source={source}", flush=True)
    is_file = isinstance(source, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    eyes = EyeMonitor(cfg.eyes)
    look = LookAwayMonitor(cfg.head, cfg.alerts.look_away_s, cfg.eyes.warmup_s)  # LOCAL FIX: + eye gaze
    objects = ObjectDetector(cfg.objects)
    look_frames, phone_frames, food_frames = [], [], []
    seen_frames = []   # LOCAL FIX: face found per frame (EAR can now be blank with a face present)
    drink_frames, drink_alert_frames, drink_conf = [], [], []   # LOCAL FIX: drinking
    phone_alert_frames, food_alert_frames = [], []
    phone_conf, food_conf = [], []
    object_since = {"phone": None, "food": None, "drink": None}
    object_last = {"phone": None, "food": None, "drink": None}   # LOCAL FIX: last time seen
    # LOCAL FIX: the detector runs once per infer_every_s, so allow ONE missed detection before
    # the phone/food/drink count restarts (before, a single miss meant the 2 s alert never came).
    miss_ok = 1.5 * cfg.objects.infer_every_s
    latest_direction = "No face"
    alert_direction = "Forward"   # LOCAL FIX: direction of the look-away alert in this second
    second, i, rows = 0, 0, 0

    with FaceTracker(cfg.face) as faces:

        def flush(sec: int) -> None:
            nonlocal rows, look_frames, phone_frames, food_frames, seen_frames
            nonlocal phone_alert_frames, food_alert_frames, phone_conf, food_conf
            nonlocal drink_frames, drink_alert_frames, drink_conf
            s = eyes.second_summary()
            share = s["_conf"]["Drowsy"]
            drowsy = share >= cfg.flags.min_share
            ear_mean = s["EAR_Mean"]
            rate = s["Blink_Rate"]
            have_face = any(seen_frames)   # was: EAR not blank (wrong once EAR is blanked for big turns)
            ready = have_face and not eyes.calibrating
            look_alert = any(look_frames)
            phone_alert = any(phone_alert_frames)
            food_alert = any(food_alert_frames)
            drink_alert = any(drink_alert_frames)
            eyes_alert = ready and drowsy and s["Eyes_Closed_Max_S"] >= cfg.alerts.eyes_closed_s
            blink_alert = ready and not math.isnan(rate) and rate > cfg.eyes.blink_rate_limit
            # LOCAL FIX: fast blinking is a screen warning, not a beep. The rate counts the last
            # blink_window_s, so as an alarm it kept beeping for up to a minute after the blinking.
            drowsy_alert = eyes_alert
            alert = int(drowsy_alert or look_alert or phone_alert or food_alert or drink_alert)
            # The saved state always matches the reason for the alarm (no "Normal" rows with an alarm).
            # LOCAL FIX: order follows the agreed danger rank (project-memory.md):
            # Drowsy > Using Phone > Distracted > Drinking > Eating > Normal (was: look away before phone).
            if not have_face:
                # LOCAL FIX: a lost face that raised the look-away alarm is saved as look-away,
                # so the dashboard counts it as Distracted, not "No data".
                behavior = "NO FACE - LOOK AWAY" if look_alert else "No face detected"
                confidence = sum(look_frames) / len(look_frames) if look_alert else 0.0
            elif eyes.calibrating:
                behavior, confidence = "Calibrating", 0.0
            elif drowsy_alert:
                behavior, confidence = "Drowsy", max(share, 0.5)
            elif phone_alert:
                behavior, confidence = "Phone near face", max(phone_conf, default=0.0)
            elif look_alert:
                # LOCAL FIX: the direction that raised the alert, not the last frame's
                # (gave "FORWARD - LOOK AWAY" when the driver looked back inside the second)
                behavior = alert_direction.upper() + " - LOOK AWAY"
                confidence = sum(look_frames) / len(look_frames)
            elif drink_alert:
                behavior, confidence = "Possible drinking", max(drink_conf, default=0.0)
            elif food_alert:
                behavior, confidence = "Possible eating", max(food_conf, default=0.0)
            elif blink_alert:
                behavior, confidence = "Drowsy - fast blinking", max(share, 0.5)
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
                   "drinking_detected": int(any(drink_frames)),
                   "latitude": lat, "longitude": lon}
            try:
                storage.save_event(sid, a.user_id, row)
                rows += 1
            except Exception as exc:   # e.g. database briefly locked: keep monitoring
                print(f"[dms] could not save event: {exc}", flush=True)
            look_frames, phone_frames, food_frames, seen_frames = [], [], [], []
            phone_alert_frames, food_alert_frames = [], []
            phone_conf, food_conf = [], []
            drink_frames, drink_alert_frames, drink_conf = [], [], []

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
            # LOCAL FIX: timers use the frame time t (video time for files, camera time live).
            # time.monotonic() made video-file alerts fire early when frames processed slowly.
            now = t
            latest_direction, _look_duration, look_alert = look.update(face, now)
            if look_alert:
                alert_direction = latest_direction
            box = face_box(face, image.shape[1], image.shape[0])
            phone_now, food_now, drink_now, hand_near = objects.update(image, box, now)
            # A phone, food or drink object near the face is only a contextual warning.
            # It does not prove that the driver is using the phone, eating or drinking.
            eating_now = food_now and hand_near
            drinking_now = drink_now and hand_near   # LOCAL FIX: drinking (cup/bottle near mouth)
            held = {}
            for key, present in (("phone", phone_now), ("food", eating_now), ("drink", drinking_now)):
                if present:
                    if object_since[key] is None:
                        object_since[key] = now
                    object_last[key] = now
                elif object_since[key] is not None and now - object_last[key] > miss_ok:
                    object_since[key] = None
                held[key] = object_since[key] is not None
            # LOCAL FIX: the missed-detection allowance keeps only the COUNT; the alarm needs the
            # object in the latest detection, so it stops at the first run without it (was up to 1.5 s later).
            phone_alert = phone_now and held["phone"] and now - object_since["phone"] >= cfg.alerts.phone_s
            food_alert = eating_now and held["food"] and now - object_since["food"] >= cfg.alerts.eating_s
            drink_alert = drinking_now and held["drink"] and now - object_since["drink"] >= cfg.alerts.drinking_s
            eyes_alert_now = not eye.calibrating and eye.closed_for_s >= cfg.alerts.eyes_closed_s
            alert_now = eyes_alert_now or look_alert or phone_alert or food_alert or drink_alert
            if alert_now != alert_on:
                alert_on = alert_now
                if alert_on:
                    alert_file.write_text("alert")
                else:
                    alert_file.unlink(missing_ok=True)
            state = "CALIBRATING" if eye.calibrating else "NORMAL"
            if eyes_alert_now:          # LOCAL FIX: agreed danger rank (phone before look away)
                state = "EYES CLOSED - WAKE UP"
            elif phone_alert:
                state = "PHONE NEAR FACE - CHECK"
            elif look_alert:
                state = latest_direction.upper() + " - LOOK AWAY ALERT"
            elif drink_alert:
                state = "POSSIBLE DRINKING - CHECK"
            elif food_alert:
                state = "POSSIBLE EATING - CHECK"
            elif eye.drowsy_sign:
                state = "DROWSINESS WARNING"
            details = (f"Yaw {face.yaw:.0f}  Pitch {face.pitch:.0f}" if face is not None
                       and math.isfinite(face.yaw) and math.isfinite(face.pitch) else "Face not detected")
            if math.isfinite(look.gaze[0]):   # LOCAL FIX: eye angles, to tune the gaze limits live
                details += f"  Eyes {look.gaze[0]:+.0f} / {look.gaze[1]:+.0f}"
            feature_status = ("Phone and eating models active" if objects.model is not None and objects.pose_model is not None
                              else "Phone/food model unavailable" if objects.model is None
                              else "Phone detection active; eating pose model unavailable")
            # LOCAL FIX: the text bar is no longer burnt into the picture (it was blurry when the
            # small preview was stretched to full screen); it goes to overlay.json for the page.
            draw_overlay(image, face, state, details, objects, feature_status, bar=False)
            look_frames.append(look_alert)
            seen_frames.append(face is not None)
            phone_frames.append(phone_now)
            food_frames.append(food_alert)
            drink_frames.append(drink_alert)
            phone_alert_frames.append(phone_alert)
            food_alert_frames.append(food_alert)
            drink_alert_frames.append(drink_alert)
            drink_conf.append(max((c for _, n, c, near in objects.last_boxes
                                   if n in objects.DRINK and near), default=0.0))
            phone_conf.append(max((c for _, n, c, near in objects.last_boxes
                                   if n == "cell phone" and near), default=0.0))
            food_conf.append(max((c for _, n, c, near in objects.last_boxes
                                  if n in objects.FOOD and near), default=0.0))
            if is_file:  # play recorded video at real speed so the app can follow it
                time.sleep(max(0.0, t0 + t - time.monotonic()))
            if i % 2 == 0:  # was every 5th frame: the live view showed only ~2 pictures/s
                frame_path = live_dir / f"frame_{sid}_{i:08d}.jpg"
                tmp_path = live_dir / f"tmp_{sid}.jpg"
                # LOCAL FIX: keep the camera's proportions (was forced to 640x360, which
                # squashed 4:3 webcams). Only shrink, never enlarge.
                ph, pw = image.shape[:2]
                small = image if pw <= 640 else cv2.resize(image, (640, round(ph * 640 / pw)))
                if not cv2.imwrite(str(tmp_path), small):
                    raise OSError(f"Could not write live preview frame: {tmp_path}")
                try:
                    os.replace(tmp_path, frame_path)  # atomic: browser never sees a half-written file
                except PermissionError:
                    pass
                # LOCAL FIX: the status bar text for this picture, shown by the page as real text
                bar_tmp = live_dir / f"tmp_overlay_{sid}.json"
                bar_tmp.write_text(json.dumps({
                    "frame": frame_path.name, "state": state, "details": details,
                    "features": feature_status, "warn": state not in ("NORMAL", "CALIBRATING")}))
                try:
                    os.replace(bar_tmp, live_dir / f"overlay_{sid}.json")
                except PermissionError:
                    pass
                if i % 300 == 0:
                    _cleanup_old_frames(live_dir)
            i += 1
        flush(second)
    alert_file.unlink(missing_ok=True)   # no beeping after the session ends
    cap.release()
    ended = datetime.now()
    storage.end_session(sid, ended.strftime("%Y-%m-%d %H:%M:%S"),
                        max(0, int((ended - started).total_seconds())))


if __name__ == "__main__":
    main()
