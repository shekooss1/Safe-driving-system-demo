import math
from dataclasses import dataclass

import numpy as np

from .settings import FaceSettings, repo_path


@dataclass(frozen=True)
class Face:
    points: np.ndarray
    blendshapes: dict[str, float]
    yaw: float
    pitch: float
    roll: float


def euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    r = np.asarray(m, dtype=float)[:3, :3]
    yaw = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    pitch = math.atan2(r[2, 1], r[2, 2])
    roll = math.atan2(r[1, 0], r[0, 0])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class FaceTracker:
    def __init__(self, cfg: FaceSettings):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model = repo_path(cfg.model_path)
        if not model.exists():
            raise FileNotFoundError(f"Face model missing: {model} (see README, 'Setup')")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        self._cv2 = cv2
        self._last_ms = -1

    def process(self, bgr: np.ndarray, t: float) -> Face | None:
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ms = max(int(t * 1000), self._last_ms + 1)
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None

        h, w = bgr.shape[:2]
        points = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]])
        blend = {}
        if result.face_blendshapes:
            blend = {c.category_name: c.score for c in result.face_blendshapes[0]}
        yaw = pitch = roll = math.nan
        if result.facial_transformation_matrixes:
            yaw, pitch, roll = euler_from_matrix(result.facial_transformation_matrixes[0])
        return Face(points, blend, yaw, pitch, roll)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
