"""Try face.py + eyes.py alone on a video: prints one line per second.
Writes a CSV only when you pass --csv (and never overwrites an existing file).

Run from the repo root:
    python -m scripts.eyes_only data/raw/test2.mp4
    python -m scripts.eyes_only data/raw/test2.mp4 --csv data/eyes_test2.csv
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2

from dms import settings
from dms.eyes import EyeMonitor
from dms.face import FaceTracker

COLUMNS = ["Second", "EAR_Mean", "EAR_Min", "Eyes_Closed_Frac", "Eyes_Closed_Max_S",
           "Blinks", "Blink_Rate", "Blink_Score", "Drowsy_Share"]


def row(second: int, s: dict) -> dict:
    values = {**s, "Drowsy_Share": s["_conf"]["Drowsy"], "Second": second}
    return {c: "" if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v)
            for c, v in ((c, values[c]) for c in COLUMNS)}


def show(r: dict) -> None:
    f = lambda k, w, n: f"{r[k]:{w}.{n}f}" if r[k] != "" else f"{'-':>{w}}"
    print(f"{r['Second']:>3} {f('EAR_Mean', 8, 3)} {f('EAR_Min', 7, 3)} {f('Eyes_Closed_Frac', 7, 2)}"
          f" {f('Eyes_Closed_Max_S', 11, 2)} {r['Blinks']:>6} {f('Blink_Rate', 8, 0)}"
          f" {r['Drowsy_Share']:>7.0%}")


def main(path: str, csv_path: str | None) -> None:
    cfg = settings.load()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    out = Path(csv_path) if csv_path else None
    if out and out.exists():
        sys.exit(f"{out} exists; pick a new name")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eyes = EyeMonitor(cfg.eyes)
    rows = []
    print("sec  EAR_mean EAR_min closed% maxClosed_s blinks rate/min drowsy%")

    def flush(second: int) -> None:
        rows.append(row(second, eyes.second_summary()))
        show(rows[-1])

    second, i = 0, 0
    with FaceTracker(cfg.face) as faces:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            t = i / fps
            if int(t) > second:  # same second boundaries as the app
                flush(second)
                second = int(t)
            eyes.update(faces.process(image, t), t)
            i += 1
    flush(second)
    cap.release()
    print(f"baseline = {eyes.baseline}")

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--csv", help="save the per-second table to this CSV file")
    a = p.parse_args()
    main(a.video, a.csv)
