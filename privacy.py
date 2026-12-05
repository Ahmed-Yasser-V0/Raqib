# ---------------------------------------
# Privacy: how long Raqib keeps things, who did what, and erasing a person
# ---------------------------------------
# Egypt's Personal Data Protection Law (151/2020) expects personal data to be kept
# no longer than needed, access to be controlled and recorded, and people to be
# able to ask for their data to be erased. This module gives the admin:
#   - Keep history for N days, and snapshot photos for M days (old ones are deleted
#     automatically every few hours).
#   - An activity log: sign-ins, changes, exports, searches (never passwords).
#   - "Erase a person": their history rows, snapshots, face fingerprints, enrolled
#     face photos and list entries.
# This is a tool to help follow the law, not legal advice.
# ---------------------------------------
import json
import os
import shutil
import threading
import time

import db

DEFAULTS = {"keep_days": 90, "photo_days": 30, "log_days": 365}
LIMITS = {"keep_days": (7, 3650), "photo_days": (1, 3650), "log_days": (30, 3650)}
SAFE_FIELDS = ("name", "list", "plate", "owner", "username", "role", "remove", "q", "preset", "model",
               "from", "to", "kind", "alerts")
_timer = None


# ---------------------------------------
# Settings
# ---------------------------------------
def _file():
    return os.path.join(db.data_dir(), "privacy.json")


def load_settings():
    try:
        with open(_file(), encoding="utf-8") as f:
            saved = json.load(f)
        return {**DEFAULTS, **{k: int(v) for k, v in saved.items() if k in DEFAULTS}}
    except (OSError, ValueError, TypeError):
        return dict(DEFAULTS)


def save_settings(form):
    s = load_settings()
    for k, (lo, hi) in LIMITS.items():
        if k in form and str(form[k]).strip():
            try:
                v = int(form[k])
            except ValueError:
                raise ValueError("Write the number of days.")
            if not lo <= v <= hi:
                raise ValueError(f"Days must be between {lo} and {hi}.")
            s[k] = v
    if s["photo_days"] > s["keep_days"]:
        raise ValueError("Photos can't be kept longer than the history they belong to.")
    os.makedirs(db.data_dir(), exist_ok=True)
    with open(_file(), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    return s


# ---------------------------------------
# Activity log
# ---------------------------------------
def _schema(con):
    con.execute("CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, user TEXT, "
                "ip TEXT, action TEXT, detail TEXT, ok INTEGER)")
    con.execute("CREATE INDEX IF NOT EXISTS audit_at ON audit (at)")


def log(user, ip, action, detail=None, ok=True):
    try:
        with db.connect() as con:
            _schema(con)
            con.execute("INSERT INTO audit (at, user, ip, action, detail, ok) VALUES (?,?,?,?,?,?)",
                        (db.now(), user or "", ip or "", action, json.dumps(detail or {}, ensure_ascii=False)[:500],
                         1 if ok else 0))
    except Exception as exc:                # the log must never break the page
        print("Activity log:", exc)


def safe_detail(form):
    """Only harmless fields from a form (never passwords, tokens or camera addresses)."""
    return {k: str(form.get(k))[:80] for k in SAFE_FIELDS if form.get(k)}


def read_log(limit=300, text=None):
    with db.connect() as con:
        _schema(con)
        if text:
            t = f"%{text}%"
            rows = con.execute("SELECT * FROM audit WHERE user LIKE ? OR action LIKE ? OR detail LIKE ? "
                               "ORDER BY id DESC LIMIT ?", (t, t, t, limit)).fetchall()
        else:
            rows = con.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------
# Deleting old data
# ---------------------------------------
def _cutoff(days):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - days * 86400))


def _delete_photos(names):
    for name in names:
        full = db.photo_file(name) if name else None
        if full:
            try:
                os.remove(full)
            except OSError:
                pass


def purge(now_settings=None):
    """Delete history, photos and log entries older than the settings say. Returns counts."""
    s = now_settings or load_settings()
    with db.connect() as con:
        _schema(con)
        con.execute("CREATE TABLE IF NOT EXISTS face_vectors (event_id INTEGER PRIMARY KEY, vector BLOB)")
        old = con.execute("SELECT id, photo FROM events WHERE at < ?", (_cutoff(s["keep_days"]),)).fetchall()
        _delete_photos(r["photo"] for r in old)
        ids = [r["id"] for r in old]
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            con.execute(f"DELETE FROM face_vectors WHERE event_id IN ({marks})", chunk)
            con.execute(f"DELETE FROM events WHERE id IN ({marks})", chunk)
        stale = con.execute("SELECT id, photo FROM events WHERE photo IS NOT NULL AND at < ?",
                            (_cutoff(s["photo_days"]),)).fetchall()
        _delete_photos(r["photo"] for r in stale)
        con.execute("UPDATE events SET photo = NULL WHERE photo IS NOT NULL AND at < ?", (_cutoff(s["photo_days"]),))
        con.execute(f"DELETE FROM face_vectors WHERE event_id IN (SELECT id FROM events WHERE photo IS NULL)")
        con.execute("DELETE FROM money WHERE at < ?", (_cutoff(s["keep_days"]),))
        con.execute("DELETE FROM sessions WHERE id NOT IN (SELECT DISTINCT session FROM events) AND started < ?",
                    (_cutoff(s["keep_days"]),))
        logs = con.execute("DELETE FROM audit WHERE at < ?", (_cutoff(s["log_days"]),)).rowcount
    return {"events": len(ids), "photos": len(stale) + len(ids), "log": logs}


def start_cleaner(every_hours=6):
    """Run purge now and then every few hours, in the background."""
    global _timer

    def run():
        global _timer
        try:
            counts = purge()
            if any(counts.values()):
                log("raqib", "", "auto-delete old data", counts)
        except Exception as exc:
            print("Cleaner:", exc)
        _timer = threading.Timer(every_hours * 3600, run)
        _timer.daemon = True
        _timer.start()
    run()


# ---------------------------------------
# Erase one person
# ---------------------------------------
def erase_person(name):
    """Everything Raqib holds about a person: history, snapshots, face fingerprints, enrolled
    photos and list entry. Returns what was removed."""
    import cctv
    import face_function as faces
    clean = faces.clean_name(name)
    if not clean:
        raise ValueError("Type the person's name exactly as Raqib shows it.")
    with db.connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS face_vectors (event_id INTEGER PRIMARY KEY, vector BLOB)")
        rows = con.execute("SELECT id, photo FROM events WHERE kind = 'person' AND name = ?", (clean,)).fetchall()
        _delete_photos(r["photo"] for r in rows)
        ids = [r["id"] for r in rows]
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            con.execute(f"DELETE FROM face_vectors WHERE event_id IN ({marks})", chunk)
            con.execute(f"DELETE FROM events WHERE id IN ({marks})", chunk)
    folder = faces.person_folder(clean)
    enrolled = os.path.isdir(folder)
    if enrolled:
        shutil.rmtree(folder, ignore_errors=True)
        faces.build_face_db()
    lists = cctv.load_lists()
    listed = lists.pop(clean, None) is not None
    if listed:
        with open(cctv.lists_path(), "w", encoding="utf-8") as f:
            json.dump(lists, f, ensure_ascii=False, indent=1)
    return {"history": len(ids), "enrolled_photos": enrolled, "list_entry": listed}
