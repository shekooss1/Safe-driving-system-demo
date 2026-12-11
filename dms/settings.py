"""Load config/settings.toml into typed, read-only settings.

Keys that have a default in the dataclass may be left out of the TOML file.
Keys without a default are required, and unknown keys (typos) fail loudly at start-up.
"""
import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config" / "settings.toml"


@dataclass(frozen=True)
class InputSettings:
    source: int | str


@dataclass(frozen=True)
class FaceSettings:
    model_path: str
    min_detection_confidence: float
    min_tracking_confidence: float


@dataclass(frozen=True)
class EyeSettings:
    warmup_s: float
    min_warmup_samples: int
    fallback_baseline: float
    closed_ratio: float
    blink_min_s: float
    blink_max_s: float
    blink_window_s: float
    blink_rate_limit: float
    ear_max_yaw_deg: float
    ear_max_pitch_deg: float


@dataclass(frozen=True)
class HeadSettings:
    yaw_limit_deg: float
    pitch_up_deg: float
    pitch_down_deg: float
    look_away_grace_s: float
    gaze_side_deg: float = 25.0   # LOCAL FIX: eyes-only look away
    gaze_down_deg: float = 20.0
    gaze_up_deg: float = 20.0
    gaze_max_head_deg: float = 45.0   # LOCAL FIX: head beyond this -> eyes cannot cancel the turn
    gaze_vertical_gain: float = 3.0   # LOCAL FIX: up/down iris reading is too small; multiply it


@dataclass(frozen=True)
class ObjectSettings:
    model_path: str
    pose_model_path: str
    min_score: float
    near_face_scale: float
    infer_every_s: float
    imgsz: int


@dataclass(frozen=True)
class IdentitySettings:
    similarity_threshold: float
    require_blink: bool
    head_moves: int = 0      # LOCAL FIX: random head movements asked at face check (0 = just look at the camera)
    capture_s: float = 3.0   # LOCAL FIX: browser face capture length at login / create account
    read_s: float = 5.0      # LOCAL FIX: seconds the steps are shown before recording starts
    reset_threshold: float = 0.45   # LOCAL FIX: stricter face match for "Forgot password" (face is the only proof)
    face_samples: int = 5           # LOCAL FIX: face samples kept per account
    sample_new_below: float = 0.65  # LOCAL FIX: a good login below this similarity adds a new sample


@dataclass(frozen=True)
class AlertSettings:
    eyes_closed_s: float
    look_away_s: float
    phone_s: float
    eating_s: float
    drinking_s: float
    beep: bool


@dataclass(frozen=True)
class FlagSettings:
    min_share: float


@dataclass(frozen=True)
class EvalSettings:
    hit_window_s: float
    edge_drop_s: float


@dataclass(frozen=True)
class LogSettings:
    dir: str
    sessions_file: str


@dataclass(frozen=True)
class Settings:
    input: InputSettings
    face: FaceSettings
    eyes: EyeSettings
    head: HeadSettings
    objects: ObjectSettings
    identity: IdentitySettings
    alerts: AlertSettings
    flags: FlagSettings
    eval: EvalSettings
    log: LogSettings


_SECTIONS = {
    "input": InputSettings, "face": FaceSettings, "eyes": EyeSettings,
    "head": HeadSettings, "objects": ObjectSettings, "identity": IdentitySettings, "alerts": AlertSettings,
    "flags": FlagSettings, "eval": EvalSettings, "log": LogSettings,
}


def load(path: str | Path = DEFAULT_PATH) -> Settings:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = raw.keys() - _SECTIONS.keys()
    if unknown:
        raise ValueError(f"Unknown settings section(s): {sorted(unknown)}")
    parts = {}
    for name, cls in _SECTIONS.items():
        allowed = {f.name for f in fields(cls)}
        required = {f.name for f in fields(cls) if f.default is MISSING}
        got = raw.get(name, {})
        if not required <= got.keys() or not got.keys() <= allowed:
            raise ValueError(
                f"[{name}] missing {sorted(required - got.keys())}, unknown {sorted(got.keys() - allowed)}")
        parts[name] = cls(**got)
    return Settings(**parts)


def repo_path(p: str) -> Path:
    """Resolve a settings path relative to the repo root."""
    return ROOT / p
