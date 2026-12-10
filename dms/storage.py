"""Local SQLite storage: accounts, face data, sessions, behavior events and locations.

Everything the app records lives in data/dms.sqlite3 (no CSV files).
Older databases are upgraded in place by initialize() (new columns are added).
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from .settings import ROOT

DB_PATH = ROOT / "data" / "dms.sqlite3"


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")   # API and camera process write at the same time
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _columns(db, table):
    return {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}


def _add_column(db, table, name, decl):
    if name not in _columns(db, table):
        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def initialize():
    with connect() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                face_embedding TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id INTEGER REFERENCES users(id),
                started_at TEXT NOT NULL,
                ended_at TEXT,
                source TEXT NOT NULL,
                seconds INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                user_id INTEGER REFERENCES users(id),
                timestamp TEXT NOT NULL,
                second INTEGER NOT NULL,
                behavior TEXT NOT NULL,
                confidence REAL,
                alert INTEGER NOT NULL DEFAULT 0,
                ear_mean REAL,
                blink_rate REAL,
                look_direction TEXT,
                phone_detected INTEGER NOT NULL DEFAULT 0,
                eating_detected INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS api_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS user_location (
                user_id INTEGER PRIMARY KEY REFERENCES users(id),
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                accuracy REAL,
                source TEXT,
                updated_at TEXT NOT NULL
            );
        """)
        # Upgrades for databases created by earlier versions.
        _add_column(db, "users", "email", "TEXT")
        _add_column(db, "users", "full_name", "TEXT")
        _add_column(db, "sessions", "start_latitude", "REAL")
        _add_column(db, "sessions", "start_longitude", "REAL")
        _add_column(db, "events", "latitude", "REAL")
        _add_column(db, "events", "longitude", "REAL")
        _add_column(db, "events", "drinking_detected", "INTEGER NOT NULL DEFAULT 0")   # LOCAL FIX
        db.executescript("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email COLLATE NOCASE);
            CREATE INDEX IF NOT EXISTS idx_events_user_time ON events(user_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_sessions_user_start ON sessions(user_id, started_at);
        """)


# ---------------------------------------------------------------- location ----
def save_location(user_id, latitude, longitude, accuracy=None, source="browser"):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as db:
        db.execute("""INSERT INTO user_location(user_id,latitude,longitude,accuracy,source,updated_at)
            VALUES(?,?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET latitude=excluded.latitude,
            longitude=excluded.longitude, accuracy=excluded.accuracy, source=excluded.source,
            updated_at=excluded.updated_at""",
                   (user_id, latitude, longitude, accuracy, source, now))


def latest_location(user_id, max_age_s=600):
    """Return (lat, lon) if the account reported a position recently, else (None, None)."""
    if user_id is None:
        return None, None
    with connect() as db:
        row = db.execute("SELECT latitude,longitude,updated_at FROM user_location WHERE user_id=?",
                         (user_id,)).fetchone()
    if row is None:
        return None, None
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(row["updated_at"])).total_seconds()
    except ValueError:
        return None, None
    return (row["latitude"], row["longitude"]) if age <= max_age_s else (None, None)


# ---------------------------------------------------------------- sessions ----
def start_session(session_id, user_id, source, started_at):
    initialize()
    with connect() as db:
        db.execute("""INSERT INTO sessions
            (session_id,user_id,started_at,ended_at,source,seconds) VALUES (?,?,?,?,?,0)""",
                   (session_id, user_id, started_at, None, str(source)))


def save_event(session_id, user_id, row):
    """Store one behavior row. The first row with a position also sets the session start location."""
    def blank(v):
        return None if v == "" else v
    lat, lon = row.get("latitude"), row.get("longitude")
    with connect() as db:
        db.execute("""INSERT INTO events
            (session_id,user_id,timestamp,second,behavior,confidence,alert,ear_mean,
             blink_rate,look_direction,phone_detected,eating_detected,drinking_detected,latitude,longitude)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (session_id, user_id, row["timestamp"], row["second"], row["behavior"],
                    row["confidence"], row["alert"], blank(row["ear_mean"]), blank(row["blink_rate"]),
                    row["look_direction"], row["phone_detected"], row["eating_detected"],
                    row.get("drinking_detected", 0), lat, lon))
        if lat is not None and lon is not None:
            db.execute("""UPDATE sessions SET start_latitude=?, start_longitude=?
                WHERE session_id=? AND start_latitude IS NULL""", (lat, lon, session_id))


def end_session(session_id, ended_at, seconds):
    with connect() as db:
        db.execute("UPDATE sessions SET ended_at=?, seconds=? WHERE session_id=?",
                   (ended_at, seconds, session_id))