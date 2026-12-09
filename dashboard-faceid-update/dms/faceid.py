"""Opt-in local face enrollment and matching with InsightFace ArcFace embeddings."""
import argparse
import json
import sys
import time

import numpy as np

from . import storage, settings


def capture_embedding(camera_index=0, seconds=12):
    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise RuntimeError(
            "Face ID packages are not installed in the Python environment used by this app. "
            "From the project folder, run: .\\.venv\\Scripts\\python.exe -m pip install -r requirements-faceid.txt "
            "Then restart Shiny. On Windows, use Python 3.11 or 3.12 if installation fails."
        ) from exc

    model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    model.prepare(ctx_id=-1, det_size=(640, 640))
    import cv2
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")
    samples = []
    started = time.monotonic()
    try:
        while time.monotonic() - started < seconds and len(samples) < 20:
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.1)
                continue
            found = model.get(frame)
            if found:
                face = max(found, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                emb = np.asarray(face.normed_embedding, dtype=np.float32)
                if emb.size:
                    samples.append(emb)
            time.sleep(0.08)
    finally:
        camera.release()
    if len(samples) < 3:
        raise RuntimeError("Could not collect enough clear face samples. Face the camera in good light and try again.")
    average = np.mean(samples, axis=0)
    average /= max(float(np.linalg.norm(average)), 1e-12)
    return average


def enroll(user_id, camera_index=0):
    storage.initialize()
    emb = capture_embedding(camera_index)
    with storage.connect() as db:
        cur = db.execute("UPDATE users SET face_embedding=? WHERE id=?",
                         (json.dumps(emb.tolist()), user_id))
        if cur.rowcount != 1:
            raise RuntimeError("Account was not found")
    return "ENROLLED"


def match(camera_index=0, threshold=None):
    storage.initialize()
    threshold = settings.load().identity.similarity_threshold if threshold is None else threshold
    with storage.connect() as db:
        rows = db.execute("SELECT id,face_embedding FROM users WHERE face_embedding IS NOT NULL").fetchall()
    if not rows:
        return "NO_MATCH"
    probe = capture_embedding(camera_index)
    best_id, best_score = None, -1.0
    for row in rows:
        try:
            known = np.asarray(json.loads(row["face_embedding"]), dtype=np.float32)
            score = float(np.dot(probe, known) / (np.linalg.norm(probe) * np.linalg.norm(known)))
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
        result = enroll(args.enroll_user, args.camera) if args.enroll_user else match(args.camera,args.threshold)
        print(result)
    except Exception as exc:
        print(f"FACE_ID_ERROR:{exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
