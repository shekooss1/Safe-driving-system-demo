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
import smtplib
import ssl
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import settings, storage

app = FastAPI(title="Safe Driving System API", version="3.0.0")
API_VERSION = 4   # LOCAL FIX: 4 = password reset needs email verification
bearer = HTTPBearer(auto_error=False)
TOKEN_HOURS = 12
PBKDF2_ROUNDS = 600_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# LOCAL FIX: face required for accounts, as in DMS v4. The browser sends JPEG snapshots (base64).
MAX_FRAMES, MAX_FRAME_BYTES = 250, 600_000   # LOCAL FIX: up to 25 s at 10 per second (was 100 = 10 s)


class Register(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    name: str = Field(default="", max_length=100)
    password: str = Field(min_length=8, max_length=256)
    frames: list[str] = Field(min_length=3, max_length=MAX_FRAMES)
    challenge_id: str = Field(min_length=8, max_length=64)   # LOCAL FIX: from /api/auth/challenge


class Login(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)   # email (or an old username)
    password: str = Field(min_length=1, max_length=256)
    frames: list[str] = Field(min_length=3, max_length=MAX_FRAMES)
    challenge_id: str = Field(min_length=8, max_length=64)   # LOCAL FIX: from /api/auth/challenge


class FaceIn(BaseModel):
    frames: list[str] = Field(min_length=3, max_length=MAX_FRAMES)
    challenge_id: str = Field(min_length=8, max_length=64)   # LOCAL FIX: from /api/auth/challenge


class ResetCodeIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class ResetVerifyIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(min_length=4, max_length=12)


class ResetIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    ticket: str = Field(min_length=8, max_length=64)         # LOCAL FIX: from /api/auth/reset-verify
    new_password: str = Field(min_length=8, max_length=256)
    frames: list[str] = Field(min_length=3, max_length=MAX_FRAMES)
    challenge_id: str = Field(min_length=8, max_length=64)   # LOCAL FIX: from /api/auth/challenge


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


_DUMMY_HASH = _hash_password(secrets.token_urlsafe(12))   # same timing for unknown emails
# LOCAL FIX: tries per email. Every face check (challenge) costs one try when it is handed out,
# whether it is used or not, so asking again until a prepared movement comes up is not free.
# MAX_TRIES tries -> lock; each new lock is LOCK_GROWTH times longer (5 min, 15 min, 45 min, ...,
# at most 24 h). A successful login / reset clears it. Kept in memory: restarting the app clears it.
MAX_TRIES, FIRST_LOCK_S, LOCK_GROWTH, MAX_LOCK_S = 5, 300, 3, 24 * 3600
_fails = {}               # email -> {"count": tries since the last lock, "until": lock end, "level": locks so far}


def _check_lock(email):
    left = _fails.get(email, {}).get("until", 0.0) - time.time()
    if left > 0:
        raise HTTPException(status_code=429, detail=f"Too many attempts for this account. Try again in "
                                                    f"{max(1, round(left / 60))} minute(s).")


def _fail(email):
    f = _fails.setdefault(email, {"count": 0, "until": 0.0, "level": 0})
    f["count"] += 1
    if f["count"] >= MAX_TRIES:
        f["until"] = time.time() + min(MAX_LOCK_S, FIRST_LOCK_S * LOCK_GROWTH ** f["level"])
        f["level"] += 1
        f["count"] = 0


_challenges = {}          # LOCAL FIX: challenge id -> (steps, email, expires)
CHALLENGE_S = 120


def _use_challenge(challenge_id, email):
    """One use only, only for this email, and only for a short time."""
    now = time.time()
    for k in [k for k, (_, _, exp) in _challenges.items() if exp < now]:
        _challenges.pop(k, None)
    steps, owner, _ = _challenges.pop(challenge_id, (None, None, 0))
    if steps is None or owner != email:
        raise HTTPException(status_code=422, detail="The face check expired. Press the button again.")
    return steps


def _face(frames, challenge_id, email):
    """LOCAL FIX: decode the browser snapshots and return the face embedding (after the liveness checks)."""
    return _face_checked(frames, _use_challenge(challenge_id, email))


def _face_checked(frames, challenge):
    import cv2
    import numpy as np
    from . import faceid
    images = []
    for f in frames:
        if "," in f[:64]:
            f = f.split(",", 1)[1]                 # strip "data:image/jpeg;base64,"
        try:
            blob = base64.b64decode(f, validate=True)
        except (ValueError, TypeError):
            raise HTTPException(status_code=422, detail="A face image could not be read.")
        if len(blob) > MAX_FRAME_BYTES:
            raise HTTPException(status_code=413, detail="Face images are too large (max 600 kB each).")
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)
    try:
        return faceid, faceid.embed_frames(images, require_blink=settings.load().identity.require_blink,
                                           challenge=challenge)
    except faceid.FaceCheckFailed as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Face ID is unavailable: {exc}") from exc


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


def _warm_face_check():
    """LOCAL FIX: load the face libraries in the background at start-up, so the first login does
    not wait ~4 s for them."""
    try:
        import cv2
        import numpy as np
        from . import faceid
        faceid.embed_frames([np.zeros((48, 64, 3), np.uint8)] * 3)
    except Exception:
        pass          # e.g. "no clear face": the libraries are loaded, which is all we wanted


@app.on_event("startup")
def startup():
    storage.initialize()
    threading.Thread(target=_warm_face_check, daemon=True).start()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "safe-driving-system", "api_version": API_VERSION}


# ------------------------------------------------------------------ auth ----
class ChallengeIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)


@app.post("/api/auth/challenge")
def face_challenge(body: ChallengeIn):
    """LOCAL FIX: two different random head movements, in order, for the next face capture of
    this email (with a blink). Handing one out costs one try for this email."""
    from .faceid import CHALLENGES
    email = body.email.strip().lower()
    _check_lock(email)
    _fail(email)                                  # a try is spent now; success clears it
    n = max(0, min(len(CHALLENGES), settings.load().identity.head_moves))   # 0 = just look at the camera
    steps = secrets.SystemRandom().sample(sorted(CHALLENGES), n)
    challenge_id = secrets.token_urlsafe(16)
    _challenges[challenge_id] = (steps, email, time.time() + CHALLENGE_S)
    return {"challenge_id": challenge_id, "steps": steps, "texts": [CHALLENGES[k] for k in steps]}


@app.post("/api/auth/register", status_code=201)
def register(body: Register):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    storage.initialize()
    with storage.connect() as db:
        if db.execute("SELECT 1 FROM users WHERE lower(email)=? OR username=?", (email, email)).fetchone():
            raise HTTPException(status_code=409, detail="That email is already registered. Use Log in.")
    faceid, emb = _face(body.frames, body.challenge_id, email)   # LOCAL FIX: a face is required for every account
    if faceid.face_owner(emb) is not None:
        raise HTTPException(status_code=409, detail="This face is already registered to another account.")
    try:
        with storage.connect() as db:
            cursor = db.execute(
                "INSERT INTO users(username,email,full_name,password_hash,face_embedding) VALUES(?,?,?,?,?)",
                (email, email, body.name.strip() or None, _hash_password(body.password),
                 json.dumps([emb.tolist()])))
            user_id = cursor.lastrowid
    except HTTPException:
        raise
    except Exception as exc:
        if "unique constraint" in str(exc).lower():
            raise HTTPException(status_code=409, detail="That email is already registered. Use Log in.") from exc
        raise HTTPException(status_code=500, detail=f"Account database could not save the account: {exc}") from exc
    _fails.pop(email, None)
    return _login_result(user_id)


@app.post("/api/auth/login")
def login(body: Login):
    ident = body.identifier.strip().lower()
    # LOCAL FIX: this attempt's try was counted when its face check (challenge) was handed out.
    challenge = _use_challenge(body.challenge_id, ident)
    with storage.connect() as db:
        row = db.execute("SELECT id,password_hash FROM users WHERE lower(email)=? OR username=?",
                         (ident, ident)).fetchone()
    if not _verify_password(body.password, row["password_hash"] if row else _DUMMY_HASH) or row is None:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    # LOCAL FIX: login = email + password + face (1:1 check against this account's saved face).
    faceid, emb = _face_checked(body.frames, challenge)
    has_face, ok, score = faceid.verify_user(row["id"], emb)
    if not has_face:
        # an account made before faces were required: this login saves the face
        if faceid.face_owner(emb, exclude_id=row["id"]) is not None:
            raise HTTPException(status_code=409, detail="This face is already registered to another account.")
        faceid.save_face(row["id"], emb)
        _fails.pop(ident, None)
        return {**_login_result(row["id"]), "face_added": True}
    if not ok:
        raise HTTPException(status_code=401, detail="Your face did not match this account. "
                                                    "Use better light and look straight at the camera.")
    _fails.pop(ident, None)
    faceid.remember_face(row["id"], emb, score)   # LOCAL FIX: learn other distances / light over time
    return _login_result(row["id"])


# ------------------------------------------------- email verification (reset) ----
# LOCAL FIX: "Forgot password" first proves the email: a 6-digit code is mailed, the driver types
# it in, and only then may the new password + face check be sent. Everything is kept in memory
# (restarting the app clears pending codes). SMTP is set in config/email.toml (see that file);
# debug = true there prints the code in data/logs/backend.out instead of mailing it.
RESET_CODE_S, RESET_CODE_TRIES, RESET_RESEND_S, RESET_TICKET_S = 600, 5, 60, 900
_reset_codes = {}     # email -> {"hash": sha256 or None (unknown email), "expires", "tries", "sent"}
_reset_tickets = {}   # ticket -> (email, expires)


EMAIL_CONFIG = settings.ROOT / "config" / "email.toml"


def _email_file():
    """config/email.toml is read on every request, so edits work without restarting the app."""
    try:
        return tomllib.loads(EMAIL_CONFIG.read_text(encoding="utf-8"))
    except OSError:
        return {}
    except ValueError as exc:                     # typo in the file: say so instead of "not set up"
        print(f"[DMS] config/email.toml is not valid TOML: {exc}", flush=True)
        return {}


def _smtp_config():
    """Settings from config/email.toml; environment variables DMS_SMTP_* are the fallback."""
    f = _email_file()
    get = lambda key, env, default="": str(f.get(key) or os.getenv(env, "") or default).strip()
    host = get("host", "DMS_SMTP_HOST")
    if not host:
        return None
    user = get("user", "DMS_SMTP_USER")
    return {"host": host, "port": int(get("port", "DMS_SMTP_PORT", "587")), "user": user,
            # Gmail shows app passwords as "abcd efgh ijkl mnop": the spaces are not part of it
            "password": str(f.get("password") or os.getenv("DMS_SMTP_PASSWORD", "")).replace(" ", ""),
            "sender": get("sender", "DMS_SMTP_FROM") or user}


def _email_debug():
    return bool(_email_file().get("debug")) or os.getenv("DMS_EMAIL_DEBUG", "").strip() == "1"


def _email_problem():
    """None if the reset email can be sent (or debug is on), else a message for the GUI."""
    if _email_debug():
        return None
    cfg = _smtp_config()
    if cfg is None:
        return ("Email sending is not set up. Fill in config/email.toml (host, port, user, password), "
                "or set debug = true there to print the code in data/logs/backend.out for testing.")
    placeholder = (cfg["user"].lower().startswith("yourname@") or "your-16-char" in cfg["password"]
                   or cfg["password"] == "")
    if cfg["user"] and placeholder:
        return ("config/email.toml still has the example user/password. Put the real SMTP account and "
                "app password there (or set debug = true for testing).")
    return None


def _code_hash(email, code):
    return hashlib.sha256(f"{email}:{code}".encode("utf-8")).hexdigest()


def _deliver_code(email, code):
    """Print the code (debug) or mail it. Raises RuntimeError with the real reason if mailing fails."""
    cfg = _smtp_config()
    if _email_debug() or cfg is None:             # debug = true must win even when host is filled in
        print(f"[DMS] DEBUG password reset code for {email}: {code}", flush=True)
        return
    msg = EmailMessage()
    msg["Subject"] = "Safe Driving System: your password reset code"
    msg["From"] = cfg["sender"]
    msg["To"] = email
    msg.set_content(f"Your verification code is {code}\n\n"
                    f"It is valid for {RESET_CODE_S // 60} minutes. If you did not ask to reset "
                    "your password, ignore this email: your password was not changed.")
    try:
        if cfg["port"] == 465:
            server = smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=20, context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(cfg["host"], cfg["port"], timeout=20)
            server.ehlo()
            server.starttls(context=ssl.create_default_context())
            server.ehlo()
        with server:
            if cfg["user"]:
                server.login(cfg["user"], cfg["password"])
            server.send_message(msg)
    except Exception as exc:
        print(f"[DMS] Could not send the reset email: {exc!r}", flush=True)
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
    print(f"[DMS] Reset code emailed to {email}", flush=True)


@app.post("/api/auth/reset-code")
def reset_code(body: ResetCodeIn):
    """Mail a 6-digit code. The reply is the same whether or not the email has an account."""
    problem = _email_problem()
    if problem:
        raise HTTPException(status_code=503, detail=problem)
    email = body.email.strip().lower()
    now = time.time()
    for k in [k for k, v in _reset_codes.items() if v["expires"] < now]:
        _reset_codes.pop(k, None)
    old = _reset_codes.get(email)
    if old and now - old["sent"] < RESET_RESEND_S:
        wait = max(1, round(RESET_RESEND_S - (now - old["sent"])))
        raise HTTPException(status_code=429, detail=f"Wait {wait} seconds before asking for another code.")
    with storage.connect() as db:
        row = db.execute("SELECT id FROM users WHERE lower(email)=? OR username=?", (email, email)).fetchone()
    code = f"{secrets.randbelow(10 ** 6):06d}"
    _reset_codes[email] = {"hash": _code_hash(email, code) if row else None,
                           "expires": now + RESET_CODE_S, "tries": 0, "sent": now}
    if row is None:
        print(f"[DMS] Reset code asked for {email}: NO ACCOUNT with this email, nothing sent. "
              "(Use the exact email you registered with.)", flush=True)
    if row:
        try:
            _deliver_code(email, code)
        except RuntimeError as exc:
            _reset_codes.pop(email, None)         # no mail went out: let the user retry at once
            raise HTTPException(status_code=502, detail=(
                f"The email could not be sent ({exc}). Check host/port/user/password in config/email.toml; "
                "Gmail needs an App password, not the normal password.")) from exc
    return {"status": "ok", "message": "If this email has an account, a 6-digit code was sent.",
            "debug": _email_debug()}


@app.post("/api/auth/reset-verify")
def reset_verify(body: ResetVerifyIn):
    """Check the mailed code (5 tries). Returns a one-use ticket for /api/auth/reset-password."""
    email = body.email.strip().lower()
    now = time.time()
    wrong = HTTPException(status_code=401, detail="That code is wrong or expired. Ask for a new code.")
    entry = _reset_codes.get(email)
    if entry is None or entry["expires"] < now:
        raise wrong
    entry["tries"] += 1
    if entry["tries"] > RESET_CODE_TRIES:
        _reset_codes.pop(email, None)
        raise HTTPException(status_code=429, detail="Too many wrong codes. Ask for a new code.")
    if entry["hash"] is None or not hmac.compare_digest(entry["hash"], _code_hash(email, body.code.strip())):
        raise wrong
    _reset_codes.pop(email, None)                 # a code works once
    ticket = secrets.token_urlsafe(24)
    _reset_tickets[ticket] = (email, now + RESET_TICKET_S)
    return {"ticket": ticket, "expires_in": RESET_TICKET_S}


def _check_ticket(ticket, email):
    now = time.time()
    for k in [k for k, (_, exp) in _reset_tickets.items() if exp < now]:
        _reset_tickets.pop(k, None)
    owner, _ = _reset_tickets.get(ticket, (None, 0))
    if owner is None or owner != email:
        raise HTTPException(status_code=401, detail="Email verification expired. Verify your email again.")


@app.post("/api/auth/reset-password")
def reset_password(body: ResetIn):
    """LOCAL FIX: forgotten password. Proof 1 = the email (mailed code, see /api/auth/reset-verify).
    Proof 2 = the face saved on THIS account (with the blink check), matched more strictly than
    at login because there is no password. Same lock as login."""
    email = body.email.strip().lower()
    _check_ticket(body.ticket, email)             # the ticket stays valid for face retries until it expires
    with storage.connect() as db:
        row = db.execute("SELECT id FROM users WHERE lower(email)=? OR username=?", (email, email)).fetchone()
    faceid, emb = _face(body.frames, body.challenge_id, email)   # read the face even for an unknown email (same timing)
    ok = row is not None and faceid.verify_user(
        row["id"], emb, threshold=settings.load().identity.reset_threshold)[1]
    if not ok:
        raise HTTPException(status_code=401, detail="The email and face did not match an account with a saved face. "
                                                    "Use better light and look straight at the camera.")
    with storage.connect() as db:
        db.execute("UPDATE users SET password_hash=? WHERE id=?", (_hash_password(body.new_password), row["id"]))
        db.execute("DELETE FROM api_tokens WHERE user_id=?", (row["id"],))   # sign out old sessions
    _fails.pop(email, None)
    _reset_tickets.pop(body.ticket, None)         # one successful reset per verification
    return {"status": "password_changed"}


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


# LOCAL FIX: face-only login (/api/auth/face-login) removed, as in DMS v4: login now needs
# email + password + face. Updating the saved face takes browser snapshots like login does.
@app.post("/api/auth/face-enroll")
def face_enroll(body: FaceIn, user=Depends(require_user)):
    faceid, emb = _face(body.frames, body.challenge_id, user["email"].lower())
    if faceid.face_owner(emb, exclude_id=user["id"]) is not None:
        raise HTTPException(status_code=409, detail="This face is already registered to another account.")
    faceid.save_face(user["id"], emb)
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
