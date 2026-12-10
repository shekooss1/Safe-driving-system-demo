"""FastAPI backend: accounts (email + password + Face ID), locations and per-driver analytics.

Run by the Shiny app automatically, or by hand:  python -m dms.backend
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import settings, storage

app = FastAPI(title="Safe Driving System API", version="3.0.0")
API_VERSION = 3
bearer = HTTPBearer(auto_error=False)
TOKEN_HOURS = 12
PBKDF2_ROUNDS = 600_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Register(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    name: str = Field(default="", max_length=100)
    password: str = Field(min_length=8, max_length=256)


class Login(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)   # email (or an old username)
    password: str = Field(min_length=1, max_length=256)


class LocationIn(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy: float | None = Field(default=None, ge=0)
    source: str = Field(default="browser", max_length=20)


# ------------------------------------------------------------- passwords ----
def _hash_password(password):
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return "pbkdf2_sha256${}${}${}".format(
        PBKDF2_ROUNDS,
        base64.urlsafe_b64encode(salt).decode().rstrip("="),
        base64.urlsafe_b64encode(derived).decode().rstrip("="),
    )


def _verify_password(password, stored):
    try:
        kind, rounds, salt64, digest64 = stored.split("$", 3)
        if kind == "pbkdf2_sha256":
            salt = base64.urlsafe_b64decode(salt64 + "=" * (-len(salt64) % 4))
            expected = base64.urlsafe_b64decode(digest64 + "=" * (-len(digest64) % 4))
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(rounds))
            return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        pass
    if stored.startswith("$argon2"):      # accounts made by very old builds
        try:
            from argon2 import PasswordHasher
            return PasswordHasher().verify(stored, password)
        except Exception:
            return False
    return False


# ---------------------------------------------------------------- tokens ----
def _issue_token(user_id):
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    expires = (datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)).isoformat()
    with storage.connect() as db:
        db.execute("DELETE FROM api_tokens WHERE expires_at<=?", (datetime.now(timezone.utc).isoformat(),))
        db.execute("INSERT INTO api_tokens(token_hash,user_id,expires_at) VALUES(?,?,?)",
                   (digest, user_id, expires))
    return token


def _user_payload(row):
    """What the GUI shows about a driver. driver_code is the permanent unique driver ID."""
    email = row["email"] or row["username"]
    return {"id": row["id"], "driver_code": f"DRV-{row['id']:06d}", "email": email,
            "name": row["full_name"] or email.split("@")[0],
            "face_enrolled": bool(row["has_face"])}


USER_SELECT = ("SELECT id,username,email,full_name,(face_embedding IS NOT NULL) AS has_face "
               "FROM users")


def _login_result(user_id):
    with storage.connect() as db:
        row = db.execute(USER_SELECT + " WHERE id=?", (user_id,)).fetchone()
    return {"access_token": _issue_token(user_id), "token_type": "bearer", "user": _user_payload(row)}


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Please sign in.")
    digest = hashlib.sha256(credentials.credentials.encode("ascii", errors="ignore")).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    with storage.connect() as db:
        row = db.execute("""SELECT u.id,u.username,u.email,u.full_name,
            (u.face_embedding IS NOT NULL) AS has_face,t.token_hash FROM api_tokens t
            JOIN users u ON u.id=t.user_id WHERE t.token_hash=? AND t.expires_at>?""",
                         (digest, now)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Your sign-in expired. Please sign in again.")
    user = _user_payload(row)
    user["token_hash"] = row["token_hash"]
    return user


@app.on_event("startup")
def startup():
    storage.initialize()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "safe-driving-system", "api_version": API_VERSION}


# ------------------------------------------------------------------ auth ----
@app.post("/api/auth/register", status_code=201)
def register(body: Register):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    storage.initialize()
    try:
        with storage.connect() as db:
            exists = db.execute("SELECT 1 FROM users WHERE lower(email)=? OR username=?",
                                (email, email)).fetchone()
            if exists:
                raise HTTPException(status_code=409,
                                    detail="That email is already registered. Use Log in.")
            cursor = db.execute(
                "INSERT INTO users(username,email,full_name,password_hash) VALUES(?,?,?,?)",
                (email, email, body.name.strip() or None, _hash_password(body.password)))
            user_id = cursor.lastrowid
    except HTTPException:
        raise
    except Exception as exc:
        if "unique constraint" in str(exc).lower():
            raise HTTPException(status_code=409, detail="That email is already registered. Use Log in.") from exc
        raise HTTPException(status_code=500, detail=f"Account database could not save the account: {exc}") from exc
    return _login_result(user_id)


@app.post("/api/auth/login")
def login(body: Login):
    ident = body.identifier.strip().lower()
    with storage.connect() as db:
        row = db.execute("SELECT id,password_hash FROM users WHERE lower(email)=? OR username=?",
                         (ident, ident)).fetchone()
    if row is None or not _verify_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    return _login_result(row["id"])


@app.post("/api/auth/logout")
def logout(stop_monitoring: bool = False, user=Depends(require_user)):
    if stop_monitoring:
        with _lock:
            st = _status_raw()
            if st["running"] and st["owner"] == user["id"]:
                _request_stop()
    with storage.connect() as db:
        db.execute("DELETE FROM api_tokens WHERE token_hash=?", (user["token_hash"],))
    return {"status": "signed_out"}


@app.get("/api/auth/me")
def me(user=Depends(require_user)):
    return {k: v for k, v in user.items() if k != "token_hash"}


@app.post("/api/auth/face-login")
def face_login():
    if _status_raw()["running"]:
        raise HTTPException(status_code=409, detail="The camera is busy with a monitoring session. Stop it first.")
    try:
        from .faceid import match
        result = match()
    except Exception as exc:
        if "No blink seen" in str(exc):       # LOCAL FIX: liveness check failed, not an outage
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        raise HTTPException(status_code=503, detail=f"Face ID is unavailable: {exc}") from exc
    if not result.startswith("USER:"):
        raise HTTPException(status_code=401, detail="No enrolled face matched an account.")
    user_id = int(result.split(":", 1)[1])
    with storage.connect() as db:
        row = db.execute("SELECT id FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="The matched account no longer exists.")
    return _login_result(user_id)


@app.post("/api/auth/face-enroll")
def face_enroll(user=Depends(require_user)):
    if _status_raw()["running"]:
        raise HTTPException(status_code=409, detail="Stop monitoring before enrolling Face ID (the camera is in use).")
    try:
        from .faceid import enroll, FaceAlreadyEnrolled
        enroll(user["id"], camera_index=0)
    except FaceAlreadyEnrolled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "enrolled"}


# ------------------------------------------------- detection worker ----
# The camera/AI pipeline (python -m dms) is a separate OS process. The API only
# starts it, stops it and reports on it; the GUI never touches the camera.
_lock = threading.RLock()
_worker = {"proc": None, "user": None, "sid": None, "source": "", "stop_at": None, "log": None}
FRESH_S = 15


def _dirs():
    cfg = settings.load()
    log_dir = settings.repo_path(cfg.log.dir)
    return log_dir, log_dir.parent / "live"


def _parse(ts):
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def _tail(path, n=12):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def _status_raw():
    """Who is running right now. Works even after the API itself was restarted."""
    proc = _worker["proc"]
    if proc is not None and proc.poll() is None:
        if _worker["stop_at"] and time.time() - _worker["stop_at"] > 10:
            proc.kill()          # did not stop politely
        return {"running": True, "owner": _worker["user"], "sid": _worker["sid"],
                "source": _worker["source"], "error": None}
    error = None
    if proc is not None and proc.returncode not in (0, None) and not _worker["stop_at"]:
        error = _tail(_worker["log"]) or f"The detection process exited with code {proc.returncode}."
    if proc is None:        # API was restarted: look for a worker that is still writing events
        with storage.connect() as db:
            row = db.execute("""SELECT s.session_id,s.user_id,s.source,MAX(e.timestamp) AS last
                FROM sessions s JOIN events e ON e.session_id=s.session_id
                WHERE s.ended_at IS NULL GROUP BY s.session_id
                ORDER BY s.started_at DESC LIMIT 1""").fetchone()
        if row and row["last"] and (datetime.now() - _parse(row["last"])).total_seconds() < FRESH_S:
            return {"running": True, "owner": row["user_id"], "sid": row["session_id"],
                    "source": row["source"], "error": None}
    return {"running": False, "owner": _worker["user"], "sid": _worker["sid"],
            "source": _worker["source"], "error": error}


def _request_stop():
    _, live = _dirs()
    live.mkdir(parents=True, exist_ok=True)
    (live / "stop").write_text("stop")
    _worker["stop_at"] = time.time()


class StartIn(BaseModel):
    source: str | None = None       # webcam index ("0") or a video file path


@app.post("/api/monitor/start")
def monitor_start(body: StartIn, user=Depends(require_user)):
    with _lock:
        st = _status_raw()
        if st["running"]:
            raise HTTPException(status_code=409, detail=(
                "Monitoring is already running." if st["owner"] == user["id"]
                else "The camera is being used by another driver's session."))
        source = (body.source or "").strip()
        if source and not source.isdigit() and not Path(source).is_file():
            raise HTTPException(status_code=422, detail="That video file was not found.")
        log_dir, live = _dirs()
        log_dir.mkdir(parents=True, exist_ok=True)
        live.mkdir(parents=True, exist_ok=True)
        (live / "stop").unlink(missing_ok=True)
        sid = datetime.now().strftime("%Y%m%d_%H%M%S%f")[:-3] + f"_u{user['id']}"
        cmd = [sys.executable, "-m", "dms", "--session", sid, "--user-id", str(user["id"])]
        if source:
            cmd += ["--source", source]
        log_path = log_dir / f"{sid}.out"
        opts = dict(cwd=str(settings.ROOT), stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUNBUFFERED": "1",
                         "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS": "0"})
        if sys.platform == "win32":
            opts["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            opts["start_new_session"] = True
        with open(log_path, "wb") as out:
            try:
                proc = subprocess.Popen(cmd, stdout=out, **opts)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"Could not start the detection process: {exc}") from exc
        _worker.update(proc=proc, user=user["id"], sid=sid, source=source or "camera",
                       stop_at=None, log=log_path)
    return {"session_id": sid, "source": _worker["source"]}


@app.post("/api/monitor/stop")
def monitor_stop(user=Depends(require_user)):
    with _lock:
        st = _status_raw()
        if not st["running"]:
            return {"status": "not_running"}
        if st["owner"] != user["id"]:
            raise HTTPException(status_code=403, detail="This session belongs to another driver.")
        _request_stop()
    return {"status": "stopping"}


@app.get("/api/monitor/status")
def monitor_status(user=Depends(require_user)):
    with _lock:
        st = _status_raw()
    mine = st["owner"] == user["id"]
    out = {"running": st["running"], "mine": st["running"] and mine,
           "busy_other": st["running"] and not mine, "session_id": None, "source": None,
           "started_at": None, "elapsed_s": None, "frame": None, "frame_age_s": None, "error": None,
           "alert_now": False}
    if not mine or not st["sid"]:
        return out
    out.update(session_id=st["sid"], source=st["source"], error=st["error"])
    with storage.connect() as db:
        row = db.execute("SELECT started_at,ended_at FROM sessions WHERE session_id=?", (st["sid"],)).fetchone()
    if row:
        out["started_at"] = row["started_at"]
        end = _parse(row["ended_at"]) if row["ended_at"] else datetime.now()
        out["elapsed_s"] = max(0, int((end - _parse(row["started_at"])).total_seconds()))
    _, live = _dirs()
    out["alert_now"] = st["running"] and (live / "alert").exists()   # LOCAL FIX: instant beep
    try:   # LOCAL FIX: status bar text, shown by the page as sharp text over the video
        out["overlay"] = json.loads((live / f"overlay_{st['sid']}.json").read_text())
    except (OSError, ValueError):
        out["overlay"] = None
    frames = sorted(live.glob(f"frame_{st['sid']}_*.jpg"))
    if frames:
        try:
            out["frame"] = frames[-1].name
            out["frame_age_s"] = round(time.time() - frames[-1].stat().st_mtime, 1)
        except OSError:
            out["frame"] = None
    return out


@app.on_event("shutdown")
def stop_worker_on_exit():
    """Closing the API (Ctrl+C) also ends a running camera session cleanly."""
    with _lock:
        proc = _worker["proc"]
        if proc is not None and proc.poll() is None:
            _request_stop()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()


# -------------------------------------------------------------- location ----
@app.post("/api/location")
def set_location(body: LocationIn, user=Depends(require_user)):
    storage.save_location(user["id"], body.latitude, body.longitude, body.accuracy, body.source)
    return {"status": "saved"}


# ------------------------------------------------------------- dashboard ----
@app.get("/api/dashboard/summary")
def dashboard_summary(user=Depends(require_user)):
    with storage.connect() as db:
        result = db.execute("""SELECT
            (SELECT COUNT(*) FROM sessions WHERE user_id=:u) AS sessions,
            COUNT(*) AS monitoring_seconds,
            COALESCE(SUM(alert),0) AS warning_seconds,
            COALESCE(SUM(phone_detected),0) AS phone_seconds,
            COALESCE(SUM(eating_detected),0) AS possible_eating_seconds,
            COALESCE(SUM(drinking_detected),0) AS possible_drinking_seconds,
            COALESCE(SUM(CASE WHEN behavior LIKE '%Drowsy%' THEN 1 ELSE 0 END),0) AS drowsy_seconds,
            COALESCE(SUM(CASE WHEN behavior LIKE '%LOOK AWAY%' THEN 1 ELSE 0 END),0) AS lookaway_seconds,
            COALESCE(MAX(id),0) AS latest_event_id
            FROM events WHERE user_id=:u""", {"u": user["id"]}).fetchone()
    return dict(result)


@app.get("/api/dashboard/events")
def dashboard_events(limit: int = 500, session_id: str | None = None, order: str = "desc",
                     user=Depends(require_user)):
    limit = max(1, min(limit, 50000))
    direction = "ASC" if order.lower() == "asc" else "DESC"
    with storage.connect() as db:
        if direction == "ASC":
            # oldest-first, but still the NEWEST `limit` rows
            rows = db.execute("""SELECT * FROM (SELECT id,session_id,timestamp,second,behavior,confidence,
                alert,ear_mean,blink_rate,look_direction,phone_detected,eating_detected,drinking_detected,
                latitude,longitude
                FROM events WHERE user_id=? AND (? IS NULL OR session_id=?)
                ORDER BY id DESC LIMIT ?) ORDER BY id ASC""",
                              (user["id"], session_id, session_id, limit)).fetchall()
        else:
            rows = db.execute("""SELECT id,session_id,timestamp,second,behavior,confidence,
                alert,ear_mean,blink_rate,look_direction,phone_detected,eating_detected,drinking_detected,
                latitude,longitude
                FROM events WHERE user_id=? AND (? IS NULL OR session_id=?)
                ORDER BY id DESC LIMIT ?""",
                              (user["id"], session_id, session_id, limit)).fetchall()
    return {"events": [dict(row) for row in rows]}


def _duration(started, ended, last_event):
    """Real elapsed time of a session (wall clock), not the number of saved rows."""
    start = _parse(started)
    if ended:
        end = _parse(ended)
    elif last_event:
        end = _parse(last_event)
        if (datetime.now() - end).total_seconds() < FRESH_S:
            end = datetime.now()          # still running
    else:
        end = start
    return max(0, int((end - start).total_seconds()))


@app.get("/api/dashboard/sessions")
def dashboard_sessions(user=Depends(require_user)):
    """One row per session (newest first). seq is the driver's own session number 1, 2, 3...
    seconds = real duration; samples = number of one-second records saved."""
    with storage.connect() as db:
        rows = db.execute("""SELECT s.session_id,s.started_at,s.ended_at,s.source,
            ROW_NUMBER() OVER (ORDER BY s.started_at, s.session_id) AS seq,
            COUNT(e.id) AS samples, MAX(e.timestamp) AS last_event_at,
            COALESCE(SUM(e.alert),0) AS warning_seconds,
            COALESCE(SUM(CASE WHEN e.behavior LIKE '%LOOK AWAY%' THEN 1 ELSE 0 END),0) AS lookaway_seconds,
            COALESCE(SUM(e.phone_detected),0) AS phone_seconds,
            COALESCE(SUM(e.eating_detected),0) AS eating_seconds,
            COALESCE(SUM(e.drinking_detected),0) AS drinking_seconds,
            COALESCE(SUM(CASE WHEN e.behavior LIKE '%Drowsy%' THEN 1 ELSE 0 END),0) AS drowsy_seconds,
            AVG(e.ear_mean) AS avg_ear,
            s.start_latitude, s.start_longitude
            FROM sessions s LEFT JOIN events e ON e.session_id=s.session_id
            WHERE s.user_id=? GROUP BY s.session_id
            ORDER BY s.started_at DESC, s.session_id DESC""", (user["id"],)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["seconds"] = _duration(item["started_at"], item["ended_at"], item.pop("last_event_at"))
        result.append(item)
    return {"sessions": result}


def main():
    import uvicorn
    uvicorn.run(app, host=os.getenv("DMS_API_HOST", "127.0.0.1"),
                port=int(os.getenv("DMS_API_PORT", "8765")), log_level="info", access_log=False)


if __name__ == "__main__":
    main()
