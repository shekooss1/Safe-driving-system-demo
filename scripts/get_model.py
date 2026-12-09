"""Download the MediaPipe face model into data/models/ (skips if it is already there).

Run from the repo root:  python -m scripts.get_model
"""
import urllib.request

from dms.settings import load, repo_path

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/latest/face_landmarker.task")


def main() -> None:
    dest = repo_path(load().face.model_path)
    if dest.exists():
        print(f"Already there: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
