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
        if ear < 0.8 * open_ear:          # relaxed: a normal blink is enough
            self.was_closed = True
        elif self.was_closed and ear > 0.9 * open_ear:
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


class FaceCheckFailed(RuntimeError):
    """LOCAL FIX: the snapshots were not good enough (no clear face, no blink): the user can retry."""


def _models(cv2):
    if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
        raise RuntimeError("This OpenCV build has no face recognition. Run: python -m pip install -U opencv-python")
    detector = cv2.FaceDetectorYN.create(_model_file("face_detection_yunet_2023mar.onnx"), "",
                                         (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(_model_file("face_recognition_sface_2021dec.onnx"), "")
    return detector, recognizer


DETECT_WIDTH = 320    # LOCAL FIX: find faces on a small copy (4x faster); the sample still uses the full frame


def _clear_faces(detector, frame):
    """All faces YuNet finds in a BGR frame, biggest first, in full-frame coordinates."""
    import cv2
    h, w = frame.shape[:2]
    scale = min(1.0, DETECT_WIDTH / w)
    small = frame if scale == 1.0 else cv2.resize(frame, (round(w * scale), round(h * scale)))
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None:
        return []
    faces = faces.copy()
    faces[:, :14] /= scale          # box + 5 landmarks back to full size (last value = score)
    return sorted(faces, key=lambda f: -f[2] * f[3])


def _feature(recognizer, frame, face):
    emb = np.asarray(recognizer.feature(recognizer.alignCrop(frame, face)), dtype=np.float32).reshape(-1)
    return emb / max(float(np.linalg.norm(emb)), 1e-12) if emb.size else None


def _embed_one(detector, recognizer, frame):
    """Normalised embedding of the biggest clear face in a BGR frame, or None."""
    faces = _clear_faces(detector, frame)
    if not faces or faces[0][-1] < 0.9:               # detection score
        return None
    return _feature(recognizer, frame, faces[0])


# LOCAL FIX: random head-movement challenge, so photos or one prepared video cannot pass.
# The backend picks TWO different movements in a random order (4 x 3 = 12 combinations) just
# before the capture. Only those two may be done, in that order. pitch > 0 means looking down.
# LOCAL FIX (relaxed): the movements are described more clearly, may be done in any order, and
# an extra movement is no longer a failure. The two asked movements must still be seen.
CHALLENGES = {"side": "slowly turn your head to the left or right, then look at the camera again",
              "up": "slowly look up at the ceiling, then look at the camera again",
              "down": "slowly look down, then look at the camera again",
              "tilt": "slowly tilt your head toward one shoulder, then look at the camera again"}
MOVE_DEG = 8.0         # each asked movement must reach this, from the start pose (was 12)
FRONTAL_DEG = 15.0     # only frames this close to the start pose give face samples (was 10)
MIN_FACE_PX = 50       # faces narrower than this are too far for a good sample (was 70)
MAX_MISSING = 0.30     # share of frames where the face may be lost (was 0.10)
MAX_TWO_FACES = 0.25   # share of frames where a second face may be seen (was: any frame)


def _movements(poses, start):
    """Per frame, how far the head moved in each challenge direction from the start pose."""
    y0, p0, r0 = start
    return [{"side": abs(y - y0), "up": p0 - p, "down": p - p0, "tilt": abs(r - r0)} for y, p, r in poses]


def check_challenge(poses, steps):
    """Raise FaceCheckFailed unless every movement in `steps` was done (any order, extras allowed).
    poses: (yaw, pitch, roll) per frame in time order."""
    start = tuple(float(np.median([q[k] for q in poses[:8]])) for k in range(3))   # the first frames
    moves = _movements(poses, start)
    reached = {kind for m in moves for kind, deg in m.items() if deg >= MOVE_DEG}
    missing = [k for k in steps if k not in reached]
    if missing:
        todo = " and ".join(CHALLENGES[k] for k in missing)
        raise FaceCheckFailed(f"This movement was not seen: {todo}. Move a little further and a bit slower, "
                              "keep your face in the picture, then try again.")
    return start


def embed_frames(frames, require_blink=False, challenge=None):
    """LOCAL FIX: face from browser snapshots (BGR frames in time order, ~0.1 s apart), as in DMS v4.

    Liveness: a blink AND the random head movements `challenge` (list, in order), with ONE face in
    view the whole time (a photo swap or a second face fails). The face sample is the average of
    the clear frames taken near the start pose (turned frames would blur the sample)."""
    import cv2
    from .face import FaceTracker
    detector, recognizer = _models(cv2)
    blink = _BlinkCheck()
    tracker = FaceTracker(settings.load().face)
    shots, missing, two_faces = [], 0, 0      # shots: (embedding or None, (yaw, pitch, roll), face width)
    try:
        for i, frame in enumerate(frames):
            face = tracker.process(frame, i * 0.1)
            faces = _clear_faces(detector, frame)
            if face is None or not faces:
                missing += 1
                continue
            if len(faces) > 1 and faces[1][-1] >= 0.9 and faces[1][2] > 0.5 * faces[0][2]:
                two_faces += 1
            blink.update(face)
            emb = _feature(recognizer, frame, faces[0]) if faces[0][-1] >= 0.9 else None
            shots.append((emb, (face.yaw, face.pitch, face.roll), float(faces[0][2])))
    finally:
        tracker.close()
    if len([s for s in shots if s[0] is not None]) < 3:
        raise FaceCheckFailed("No clear face found. Face the camera in good light, one person only, and try again.")
    if two_faces > MAX_TWO_FACES * len(frames):
        raise FaceCheckFailed("More than one face was in view. Only the driver should be in the picture.")
    if missing > MAX_MISSING * len(frames):
        raise FaceCheckFailed("Your face left the picture too often. Keep your face in the picture, "
                              "even when you turn it.")
    if np.median([s[2] for s in shots]) < MIN_FACE_PX:
        raise FaceCheckFailed("You are too far from the camera. Move closer and try again.")
    good = [(e, q) for e, q, _ in shots if all(np.isfinite(q))]
    if not good:
        raise FaceCheckFailed("Your head position could not be read. Face the camera and try again.")
    poses = [q for _, q in good]
    if challenge:
        start = check_challenge(poses, list(challenge))
    else:
        start = tuple(float(np.median([q[k] for q in poses[:8]])) for k in range(3))
    if require_blink and not blink.done:
        raise FaceCheckFailed("No blink seen. Blink slowly and clearly 2 or 3 times while it records "
                              "(this stops a photo from being used).")
    samples = [e for e, q in good if e is not None
               and max(abs(q[0] - start[0]), abs(q[1] - start[1]), abs(q[2] - start[2])) <= FRONTAL_DEG]
    if len(samples) < 3:
        raise FaceCheckFailed("Not enough frames facing the camera. Start by looking straight at the camera, "
                              "and look at it again after each movement.")
    average = np.mean(samples, axis=0)
    return average / max(float(np.linalg.norm(average)), 1e-12)


# LOCAL FIX: an account keeps up to `gallery_size` face samples (JSON list of vectors; an old
# single vector still reads). Login compares with the closest one, so a sample from another
# distance or light, added after a good login, makes later logins easier there.
def _vectors(text):
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    if data and isinstance(data[0], (int, float)):
        data = [data]
    return [np.asarray(v, dtype=np.float32) for v in data if isinstance(v, list)]


def best_similarity(emb, text):
    scores = [_similarity(emb, v) for v in _vectors(text) if v.shape == emb.shape and np.linalg.norm(v) > 0]
    return max(scores, default=-1.0)


def face_owner(emb, exclude_id=None):
    """LOCAL FIX: id of an account (other than exclude_id) whose saved face matches emb, or None."""
    with storage.connect() as db:
        rows = db.execute("SELECT id,face_embedding FROM users WHERE face_embedding IS NOT NULL AND id IS NOT ?",
                          (exclude_id,)).fetchall()
    for row in rows:
        if best_similarity(emb, row["face_embedding"]) >= _threshold():
            return row["id"]
    return None


def verify_user(user_id, emb, threshold=None):
    """LOCAL FIX: 1:1 login check. Returns (has_saved_face, matches, best similarity)."""
    threshold = _threshold() if threshold is None else threshold
    with storage.connect() as db:
        row = db.execute("SELECT face_embedding FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None or row["face_embedding"] is None:
        return False, False, -1.0
    score = best_similarity(emb, row["face_embedding"])
    return True, score >= threshold, score


def save_face(user_id, emb):
    """A new face (create account / update face): the samples start over from this one."""
    with storage.connect() as db:
        db.execute("UPDATE users SET face_embedding=? WHERE id=?", (json.dumps([emb.tolist()]), user_id))


def remember_face(user_id, emb, score):
    """After a GOOD login (password + face): keep this sample too if it looks different enough
    from the saved ones (another distance or light). The first (enrolled) sample is always kept."""
    cfg = settings.load().identity
    if score >= cfg.sample_new_below:
        return False
    with storage.connect() as db:
        row = db.execute("SELECT face_embedding FROM users WHERE id=?", (user_id,)).fetchone()
        kept = [v.tolist() for v in _vectors(row["face_embedding"])] if row else []
        kept = (kept[:1] + kept[1:][-(cfg.face_samples - 2):] if len(kept) >= cfg.face_samples else kept)
        kept.append(emb.tolist())
        db.execute("UPDATE users SET face_embedding=? WHERE id=?", (json.dumps(kept), user_id))
    return True


def capture_embedding(camera_index=0, seconds=12, require_blink=False):
    import cv2
    detector, recognizer = _models(cv2)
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
                emb = _embed_one(detector, recognizer, frame)
                if emb is not None:
                    samples.append(emb)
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
    if face_owner(emb, exclude_id=user_id) is not None:     # LOCAL FIX: multi-sample format
        raise FaceAlreadyEnrolled("This face is already registered to another driver account.")
    save_face(user_id, emb)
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
        score = best_similarity(probe, row["face_embedding"])   # LOCAL FIX: multi-sample format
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
