"""FastAPI backend for local accounts and per-account DMS analytics."""
import base64
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import storage

app = FastAPI(title="Safe Driving System API", version="1.0.0")
bearer = HTTPBearer(auto_error=False)
TOKEN_HOURS = 12
PBKDF2_ROUNDS = 600_000


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=256)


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
    # Older builds stored libsodium/Argon2 password strings in this same database.
    if stored.startswith("$argon2"):
        try:
            from argon2 import PasswordHasher
            return PasswordHasher().verify(stored, password)
        except Exception:
            return False
    return False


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
    return {"id": row["id"], "username": row["username"]}


def _login_result(row):
    token = _issue_token(row["id"])
    return {"access_token": token, "token_type": "bearer", "user": _user_payload(row)}


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Please sign in.")
    digest = hashlib.sha256(credentials.credentials.encode("ascii", errors="ignore")).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    with storage.connect() as db:
        row = db.execute("""SELECT u.id,u.username,t.token_hash FROM api_tokens t
            JOIN users u ON u.id=t.user_id WHERE t.token_hash=? AND t.expires_at>?""",
                         (digest, now)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Your sign-in expired. Please sign in again.")
    return {"id": row["id"], "username": row["username"], "token_hash": row["token_hash"]}


@app.on_event("startup")
def startup():
    storage.initialize()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "safe-driving-system"}


@app.post("/api/auth/register", status_code=201)
def register(body: Credentials):
    username = body.username.strip()
    if len(username) < 3 or len(username) > 64:
        raise HTTPException(status_code=422, detail="Username must contain 3 to 64 characters.")
    storage.initialize()
    try:
        with storage.connect() as db:
            cursor = db.execute("INSERT INTO users(username,password_hash) VALUES(?,?)",
                                (username, _hash_password(body.password)))
            user_id = cursor.lastrowid
            row = db.execute("SELECT id,username FROM users WHERE id=?", (user_id,)).fetchone()
    except Exception as exc:
        if "unique constraint" in str(exc).lower():
            raise HTTPException(status_code=409, detail="That username already exists. Use Log in.") from exc
        raise HTTPException(status_code=500, detail=f"Account database could not save the account: {exc}") from exc
    return _login_result(row)


@app.post("/api/auth/login")
def login(body: Credentials):
    username = body.username.strip()
    with storage.connect() as db:
        row = db.execute("SELECT id,username,password_hash FROM users WHERE username=?", (username,)).fetchone()
    if row is None or not _verify_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Username or password is incorrect.")
    return _login_result(row)


@app.post("/api/auth/logout")
def logout(user=Depends(require_user)):
    with storage.connect() as db:
        db.execute("DELETE FROM api_tokens WHERE token_hash=?", (user["token_hash"],))
    return {"status": "signed_out"}


@app.get("/api/auth/me")
def me(user=Depends(require_user)):
    return {"id": user["id"], "username": user["username"]}


@app.post("/api/auth/face-login")
def face_login():
    try:
        from .faceid import match
        result = match()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Face ID is unavailable: {exc}") from exc
    if not result.startswith("USER:"):
        raise HTTPException(status_code=401, detail="No enrolled face matched an account.")
    user_id = int(result.split(":", 1)[1])
    with storage.connect() as db:
        row = db.execute("SELECT id,username FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="The matched account no longer exists.")
    return _login_result(row)


@app.post("/api/auth/face-enroll")
def face_enroll(user=Depends(require_user)):
    try:
        from .faceid import enroll
        enroll(user["id"], camera_index=0)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "enrolled"}


@app.get("/api/dashboard/summary")
def dashboard_summary(user=Depends(require_user)):
    with storage.connect() as db:
        result = db.execute("""SELECT
            COALESCE((SELECT SUM(seconds) FROM sessions WHERE user_id=?),0) AS monitoring_seconds,
            COALESCE(SUM(alert),0) AS warning_seconds,
            COALESCE(SUM(phone_detected),0) AS phone_seconds,
            COALESCE(SUM(eating_detected),0) AS possible_eating_seconds,
            COALESCE(MAX(id),0) AS latest_event_id
            FROM events WHERE user_id=?""", (user["id"], user["id"])).fetchone()
    return dict(result)


@app.get("/api/dashboard/events")
def dashboard_events(limit: int = 500, session_id: str | None = None, user=Depends(require_user)):
    limit = max(1, min(limit, 2000))
    with storage.connect() as db:
        rows = db.execute("""SELECT session_id,timestamp,second,behavior,confidence,alert,ear_mean,
            blink_rate,look_direction,phone_detected,eating_detected FROM events
            WHERE user_id=? AND (? IS NULL OR session_id=?)
            ORDER BY id DESC LIMIT ?""", (user["id"], session_id, session_id, limit)).fetchall()
    return {"events": [dict(row) for row in rows]}


@app.get("/api/dashboard/sessions")
def dashboard_sessions(user=Depends(require_user)):
    with storage.connect() as db:
        rows = db.execute("""SELECT s.session_id,s.started_at,s.ended_at,s.source,s.seconds,
            COALESCE(SUM(e.alert),0) AS warning_seconds,
            COALESCE(SUM(CASE WHEN e.behavior LIKE '%LOOK AWAY%' THEN 1 ELSE 0 END),0) AS lookaway_seconds,
            COALESCE(SUM(e.phone_detected),0) AS phone_seconds,
            COALESCE(SUM(e.eating_detected),0) AS eating_seconds,
            COALESCE(SUM(CASE WHEN e.behavior LIKE '%Drowsy%' THEN 1 ELSE 0 END),0) AS drowsy_seconds
            FROM sessions s LEFT JOIN events e ON e.session_id=s.session_id
            WHERE s.user_id=? GROUP BY s.session_id
            ORDER BY s.started_at DESC""", (user["id"],)).fetchall()
    return {"sessions": [dict(row) for row in rows]}


def main():
    import uvicorn
    uvicorn.run(app, host=os.getenv("DMS_API_HOST", "127.0.0.1"),
                port=int(os.getenv("DMS_API_PORT", "8765")), log_level="info", access_log=False)


if __name__ == "__main__":
    main()
