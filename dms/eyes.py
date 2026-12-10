import math
import statistics
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .face import Face
from .settings import EyeSettings

LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


def eye_aspect_ratio(points: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (points[i] for i in idx)
    width = np.linalg.norm(p1 - p4)
    if width == 0:
        return math.nan
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * width))


def mean_ear(points: np.ndarray) -> float:
    return (eye_aspect_ratio(points, LEFT_EYE) + eye_aspect_ratio(points, RIGHT_EYE)) / 2.0


@dataclass(frozen=True)
class EyeFrame:
    ear: float
    closed: bool
    closed_for_s: float
    blink_rate: float
    drowsy_sign: bool
    calibrating: bool


@dataclass
class _SecondAcc:
    frames: int = 0
    face_frames: int = 0
    closed_frames: int = 0
    drowsy_frames: int = 0
    blinks: int = 0
    max_closed_s: float = 0.0
    last_rate: float = math.nan
    ears: list = field(default_factory=list)
    blink_scores: list = field(default_factory=list)


class EyeMonitor:
    def __init__(self, cfg: EyeSettings):
        self.cfg = cfg
        self.baseline: float | None = None
        self.neutral_yaw = 0.0     # driver's forward pose, learned in the warm-up
        self.neutral_pitch = 0.0
        self._t0: float | None = None
        self._warm: list[float] = []
        self._warm_pose: list[tuple[float, float]] = []
        self._closed = False
        self._run_start = 0.0
        self._blink_times: deque[float] = deque()
        self._acc = _SecondAcc()

    @property
    def calibrating(self) -> bool:
        return self.baseline is None

    @property
    def threshold(self) -> float:
        base = self.cfg.fallback_baseline if self.baseline is None else self.baseline
        return self.cfg.closed_ratio * base

    def update(self, face: Face | None, t: float) -> EyeFrame:
        cfg = self.cfg
        if self._t0 is None:
            self._t0 = t
        # LOCAL FIX: head turned or tilted far -> EAR stops meaning "eyes open". Side-on the eye
        # width shrinks and EAR blows up; far up or down, open eyes look narrow and read as closed.
        turned = face is not None and (
            abs(face.yaw - self.neutral_yaw) > cfg.ear_max_yaw_deg
            or abs(face.pitch - self.neutral_pitch) > cfg.ear_max_pitch_deg)  # nan -> False
        ear = mean_ear(face.points) if face is not None and not turned else math.nan

        if self.calibrating:
            if not math.isnan(ear):
                self._warm.append(ear)
            if face is not None and math.isfinite(face.yaw) and math.isfinite(face.pitch):
                self._warm_pose.append((face.yaw, face.pitch))
            if t - self._t0 >= cfg.warmup_s:
                self._finish_warmup()

        closed = not math.isnan(ear) and ear < self.threshold
        if closed and not self._closed:
            self._run_start = t
        elif not closed and self._closed:
            run = t - self._run_start
            seen_open = not math.isnan(ear)
            if seen_open and cfg.blink_min_s <= run <= cfg.blink_max_s:
                self._blink_times.append(t)
                self._acc.blinks += 1
        self._closed = closed
        closed_for = t - self._run_start if closed else 0.0

        while self._blink_times and self._blink_times[0] < t - cfg.blink_window_s:
            self._blink_times.popleft()
        rate = self._blink_rate(t)

        drowsy = closed_for > cfg.blink_max_s or rate > cfg.blink_rate_limit
        frame = EyeFrame(ear, closed, closed_for, rate, drowsy, self.calibrating)
        self._add(frame, face)
        return frame

    def second_summary(self) -> dict:
        a, self._acc = self._acc, _SecondAcc()
        nanmean = lambda xs: sum(xs) / len(xs) if xs else math.nan
        return {
            "EAR_Mean": nanmean(a.ears),
            "EAR_Min": min(a.ears, default=math.nan),
            "Eyes_Closed_Frac": a.closed_frames / a.face_frames if a.face_frames else math.nan,
            "Eyes_Closed_Max_S": a.max_closed_s,
            "Blinks": a.blinks,
            "Blink_Rate": a.last_rate,
            "Blink_Score": nanmean(a.blink_scores),
            "_conf": {"Drowsy": a.drowsy_frames / a.frames if a.frames else 0.0},
        }

    def _finish_warmup(self) -> None:
        if len(self._warm) >= self.cfg.min_warmup_samples:
            self.baseline = statistics.median(self._warm)
        else:
            self.baseline = self.cfg.fallback_baseline
        if self._warm_pose:
            yaws, pitches = zip(*self._warm_pose)
            self.neutral_yaw = statistics.median(yaws)
            self.neutral_pitch = statistics.median(pitches)
        self._warm = []
        self._warm_pose = []

    def _blink_rate(self, t: float) -> float:
        span = min(self.cfg.blink_window_s, t - self._t0)
        if span < self.cfg.warmup_s:
            return math.nan
        return len(self._blink_times) * 60.0 / span

    def _add(self, f: EyeFrame, face: Face | None) -> None:
        a = self._acc
        a.frames += 1
        a.drowsy_frames += f.drowsy_sign
        a.last_rate = f.blink_rate
        a.max_closed_s = max(a.max_closed_s, f.closed_for_s)
        if face is not None and not math.isnan(f.ear):  # eyes seen (not lost, not turned away)
            a.face_frames += 1
            a.closed_frames += f.closed
            a.ears.append(f.ear)
            bl, br = face.blendshapes.get("eyeBlinkLeft"), face.blendshapes.get("eyeBlinkRight")
            if bl is not None and br is not None:
                a.blink_scores.append((bl + br) / 2.0)
