# ---------------------------------------
# Saved history (SQLite)
# ---------------------------------------
# Everything Raqib sees is kept here, so it survives restarts and can be searched
# later (History page now, "Ask Raqib" next):
#   sessions  one row per recording or live camera that was analysed
#   events    one row per person or vehicle (updated as the name, plate, list or
#             acknowledgement changes), with a snapshot photo on disk
#   money     cash totals when "Count money" is on
#   users     console logins (see auth.py)
#
# Files live in data/ next to the app. data/ is private: it is in .gitignore and
# must never be uploaded (faces, plates and movements of real people).
# ---------------------------------------
import base64
import hashlib
import json
import os
import sqlite3
import threading
import time

from core.models import path

DATA_DIR = os.environ.get("RAQIB_DATA") or path("data")
_lock = threading.RLock()
_ready = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT, is_file INTEGER, started TEXT, ended TEXT, state TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session TEXT, track INTEGER, kind TEXT,          -- kind: person | vehicle
    at TEXT,                                         -- wall-clock time it was logged (ISO)
    video_time TEXT,                                 -- position in a recording, or the camera clock
    name TEXT, list TEXT, age TEXT, mood TEXT,
    vehicle_type TEXT, colour TEXT, plate TEXT, plate_key TEXT, plate_latin TEXT, owner TEXT,
    alert INTEGER DEFAULT 0, ack TEXT, photo TEXT, updated TEXT,
    spoof INTEGER DEFAULT 0,                         -- 1: a photo / screen was held up as this person
    last_seen TEXT,                                  -- last minute this person was still in view (live cameras)
    UNIQUE (session, kind, track)
);
CREATE INDEX IF NOT EXISTS events_at ON events (at);
CREATE INDEX IF NOT EXISTS events_name ON events (name);
CREATE INDEX IF NOT EXISTS events_plate ON events (plate_key);
CREATE TABLE IF NOT EXISTS money (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, at TEXT, video_time TEXT, total REAL, notes TEXT,
    UNIQUE (session, video_time, total)
);
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, role TEXT NOT NULL, created TEXT
);
"""


def data_dir():
    return DATA_DIR


def snapshot_dir():
    return os.path.join(DATA_DIR, "snapshots")


def db_path():
    return os.path.join(DATA_DIR, "raqib.db")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def connect():
    """A new connection per call (Flask serves requests on many threads)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    con = sqlite3.connect(db_path(), timeout=10)
    con.row_factory = sqlite3.Row
    if db_path() not in _ready:
        with _lock:
            con.executescript(SCHEMA)
            con.execute("PRAGMA journal_mode=WAL")
            cols = {r[1] for r in con.execute("PRAGMA table_info(events)")}
            for col, kind in (("last_seen", "TEXT"), ("spoof", "INTEGER DEFAULT 0")):   # older databases
                if col not in cols:
                    con.execute(f"ALTER TABLE events ADD COLUMN {col} {kind}")
            _ready.add(db_path())
    return con


def set_data_dir(folder):
    """Tests use a temporary folder."""
    global DATA_DIR
    DATA_DIR = folder


# ---------------------------------------
# Writing (called by cctv.py)
# ---------------------------------------
def start_session(session_id, title, is_file):
    with _lock, connect() as con:
        con.execute("INSERT OR REPLACE INTO sessions (id, title, is_file, started, state) VALUES (?,?,?,?,?)",
                    (session_id, title, int(is_file), now(), "running"))


def end_session(session_id, state):
    with _lock, connect() as con:
        con.execute("UPDATE sessions SET ended = ?, state = ? WHERE id = ?", (now(), state, session_id))


def _save_photo(data_url, name):
    """Snapshots arrive as data:image/jpeg;base64,... and are stored as files."""
    if not data_url or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
    except ValueError:
        return None
    os.makedirs(snapshot_dir(), exist_ok=True)
    file = f"{name}.jpg"
    with open(os.path.join(snapshot_dir(), file), "wb") as f:
        f.write(raw)
    return file


def fingerprint(event):
    return hashlib.sha1(json.dumps(event, sort_keys=True, default=str).encode()).hexdigest()


def save_event(session_id, kind, event):
    """Insert or update one person / vehicle event (keyed by session + kind + track)."""
    track = int(event.get("track", 0))
    photo = _save_photo(event.get("photo"), f"{session_id}_{kind}_{track}")
    plate_photo = _save_photo(event.get("plate_photo"), f"{session_id}_{kind}_{track}_plate")
    row = {
        "session": session_id, "track": track, "kind": kind, "at": event.get("at") or now(),
        "video_time": event.get("time"),
        "name": event.get("name"), "list": event.get("list"),
        "age": event.get("age"), "mood": event.get("mood"),
        "vehicle_type": event.get("type"), "colour": event.get("colour"),
        "plate": event.get("plate"), "plate_key": event.get("key"), "plate_latin": event.get("latin"),
        "owner": event.get("owner"), "alert": int(bool(event.get("alert"))), "ack": event.get("ack"),
        "photo": photo or plate_photo, "updated": now(), "last_seen": event.get("last"),
        "spoof": 1 if event.get("spoof") else None,
    }
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    keep_first = {"session", "track", "kind", "at"}            # "at" is when it was first seen
    updates = ", ".join(f"{k} = COALESCE(excluded.{k}, {k})" for k in row if k not in keep_first)
    with _lock, connect() as con:
        con.execute(f"INSERT INTO events ({cols}) VALUES ({marks}) "
                    f"ON CONFLICT (session, kind, track) DO UPDATE SET {updates}", list(row.values()))


def save_money(session_id, entry):
    with _lock, connect() as con:
        con.execute("INSERT OR IGNORE INTO money (session, at, video_time, total, notes) VALUES (?,?,?,?,?)",
                    (session_id, now(), entry.get("time"), entry.get("total"), entry.get("notes")))


# ---------------------------------------
# Reading (History page, and later "Ask Raqib")
# ---------------------------------------
def search(date_from=None, date_to=None, text=None, kind=None, list_name=None, alerts_only=False, limit=500):
    """Newest first. Dates are YYYY-MM-DD (inclusive). Text matches a name, owner or plate (Arabic,
    Latin, with or without spaces)."""
    where, args = [], []
    if date_from:
        where.append("e.at >= ?"); args.append(date_from + " 00:00:00")
    if date_to:
        where.append("e.at <= ?"); args.append(date_to + " 23:59:59")
    if kind in ("person", "vehicle"):
        where.append("e.kind = ?"); args.append(kind)
    if list_name in ("green", "red", "black", "unknown"):
        where.append("e.list = ?"); args.append(list_name)
    if alerts_only:
        where.append("e.alert = 1")
    if text:
        t = text.strip()
        compact = "".join(t.split()).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        where.append("(e.name LIKE ? OR e.owner LIKE ? OR e.plate_latin LIKE ? OR e.plate_key LIKE ? "
                     "OR e.colour LIKE ? OR e.vehicle_type LIKE ?)")
        args += [f"%{t}%", f"%{t}%", f"%{t}%", f"%{compact}%", f"%{t}%", f"%{t}%"]
    sql = ("SELECT e.*, s.title AS source FROM events e LEFT JOIN sessions s ON s.id = e.session"
           + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY e.at DESC, e.id DESC LIMIT ?")
    args.append(int(limit))
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args)]


def summary(date_from=None, date_to=None):
    """Counts for the History header."""
    rows = search(date_from, date_to, limit=100000)
    people = [r for r in rows if r["kind"] == "person"]
    return {"events": len(rows), "people": len(people), "vehicles": len(rows) - len(people),
            "known": len({r["name"] for r in people if r["list"] != "unknown"}),
            "unknown": sum(1 for r in people if r["list"] == "unknown"),
            "alerts": sum(1 for r in rows if r["alert"]),
            "unacknowledged": sum(1 for r in rows if r["alert"] and not r["ack"])}


def photo_file(name):
    """Full path of a snapshot, refusing anything that is not a plain file name."""
    if not name or os.path.basename(name) != name or not name.endswith(".jpg"):
        return None
    full = os.path.join(snapshot_dir(), name)
    return full if os.path.exists(full) else None
