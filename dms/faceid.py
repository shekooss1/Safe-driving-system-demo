"""Opt-in local face enrollment and matching, using only OpenCV.

Uses OpenCV's built-in YuNet face detector and SFace recognizer (ONNX models). No insightface,
no onnxruntime, no C++ compiler: it works with the opencv-python you already have, on any
Python version. The two small model files (~40 MB total) are downloaded once into data/models/.
"""
import argparse
import json
import sys
import time
import urllib.request

import numpy as np

from . import settings, storage
from .settings import ROOT

MODEL_DIR = ROOT / "data" / "models"
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
# SFace cosine similarity: OpenCV recommends 0.363 for "same person"; slightly stricter here.
# LOCAL FIX: the value now comes from [identity] similarity_threshold in config/settings.toml
# (it used to be fixed here and the setting was ignored). 0.40 is only the fallback.
THRESHOLD = 0.40


def _threshold():
    try:
        return settings.load().identity.similarity_threshold
    except Exception:
        return THRESHOLD


class FaceAlreadyEnrolled(RuntimeError):
    """The face on camera already belongs to a different account (one face = one driver ID)."""


class _BlinkCheck:
    """LOCAL FIX: simple liveness check for Face ID login. A printed photo or a still picture on
    a screen cannot blink, so login needs one blink: EAR drops well below this person's open-eye
    EAR and comes back up."""

    def __init__(self):
        self.ears = []
        self.was_closed = False
        self.done = False

    def update(self, face):
        if self.done or face is None:
            return
        from .eyes import mean_ear
        ear = mean_ear(face.points)
        if not np.isfinite(ear):
            return
        self.ears.append(ear)
        if len(self.ears) < 5:
            return
        open_ear = float(np.percentile(self.ears, 90))      # eyes are open most of the time
        if ear < 0.7 * open_ear:
            self.was_closed = True
        elif self.was_closed and ear > 0.85 * open_ear:
            self.done = True


def _similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _model_file(name):
    path = MODEL_DIR / name
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(MODELS[name], path)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the Face ID model {name} ({exc}). Check your internet connection, "
            f"or download it manually from {MODELS[name]} and save it in {MODEL_DIR}") from exc
    if path.stat().st_size < 100_000:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"The downloaded file for {name} is incomplete. Try again.")
    return str(path)


def _open_camera(cv2, index):
    backends = [cv2.CAP_ANY] + ([cv2.CAP_DSHOW] if sys.platform == "win32" else [])
    for backend in backends:
        cam = cv2.VideoCapture(index, backend)
        if cam.isOpened():
            for _ in range(20):                      # cameras need a moment to deliver frames
                ok, _frame = cam.read()
                if ok:
                    return cam
                time.sleep(0.1)
        cam.release()
    raise RuntimeError(f"Cannot open camera {index}. Close other apps using it and try again.")


def capture_embedding(camera_index=0, seconds=12, require_blink=False):
    import cv2
    if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
        raise RuntimeError("This OpenCV build has no face recognition. Run: python -m pip install -U opencv-python")
    detector = cv2.FaceDetectorYN.create(_model_file("face_detection_yunet_2023mar.onnx"), "",
                                         (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(_model_file("face_recognition_sface_2021dec.onnx"), "")
    tracker, blink = None, _BlinkCheck()
    if require_blink:                       # LOCAL FIX: liveness check needs eye landmarks
        from .face import FaceTracker
        tracker = FaceTracker(settings.load().face)
    camera = _open_camera(cv2, camera_index)
    samples = []
    started = time.monotonic()
    try:
        while time.monotonic() - started < seconds and not (
                len(samples) >= 15 and (blink.done or not require_blink)):
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.1)
                continue
            if tracker is not None:
                blink.update(tracker.process(frame, time.monotonic() - started))
            if len(samples) < 15:
                detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, faces = detector.detect(frame)
                if faces is not None and len(faces):
                    face = max(faces, key=lambda f: f[2] * f[3])      # biggest face
                    if face[-1] >= 0.9:                                # detection score
                        feat = recognizer.feature(recognizer.alignCrop(frame, face))
                        emb = np.asarray(feat, dtype=np.float32).reshape(-1)
                        if emb.size:
                            samples.append(emb / max(float(np.linalg.norm(emb)), 1e-12))
            if not require_blink:
                time.sleep(0.1)             # a blink is short: no pauses while checking for one
    finally:
        camera.release()
        if tracker is not None:
            tracker.close()
    if len(samples) < 3:
        raise RuntimeError("Could not collect enough clear face samples. Face the camera in good light and try again.")
    if require_blink and not blink.done:
        raise RuntimeError("No blink seen. Look at the camera and blink once during Face ID login "
                           "(this stops a photo from signing in).")
    average = np.mean(samples, axis=0)
    average /= max(float(np.linalg.norm(average)), 1e-12)
    return average


def enroll(user_id, camera_index=0):
    storage.initialize()
    emb = capture_embedding(camera_index)
    with storage.connect() as db:
        others = db.execute("SELECT id,face_embedding FROM users WHERE face_embedding IS NOT NULL AND id<>?",
                            (user_id,)).fetchall()
        for row in others:
            try:
                known = np.asarray(json.loads(row["face_embedding"]), dtype=np.float32)
                if known.shape == emb.shape and _similarity(emb, known) >= _threshold():
                    raise FaceAlreadyEnrolled("This face is already registered to another driver account.")
            except (ValueError, TypeError, ZeroDivisionError):
                continue
        cur = db.execute("UPDATE users SET face_embedding=? WHERE id=?",
                         (json.dumps(emb.tolist()), user_id))
        if cur.rowcount != 1:
            raise RuntimeError("Account was not found")
    return "ENROLLED"


def match(camera_index=0, threshold=None):
    storage.initialize()
    threshold = _threshold() if threshold is None else threshold
    with storage.connect() as db:
        rows = db.execute("SELECT id,face_embedding FROM users WHERE face_embedding IS NOT NULL").fetchall()
    if not rows:
        return "NO_MATCH"
    probe = capture_embedding(camera_index, seconds=15,
                              require_blink=settings.load().identity.require_blink)
    best_id, best_score = None, -1.0
    for row in rows:
        try:
            known = np.asarray(json.loads(row["face_embedding"]), dtype=np.float32)
            if known.shape != probe.shape:       # embedding from an older Face ID engine
                continue
            score = _similarity(probe, known)
        except (ValueError, TypeError, ZeroDivisionError):
            continue
        if score > best_score:
            best_id, best_score = row["id"], score
    if best_id is None or best_score < threshold:
        return "NO_MATCH"
    return f"USER:{best_id}"


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--enroll-user", type=int)
    group.add_argument("--match", action="store_true")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    try:
        result = enroll(args.enroll_user, args.camera) if args.enroll_user else match(args.camera, args.threshold)
        print(result)
    except Exception as exc:
        print(f"FACE_ID_ERROR:{exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
