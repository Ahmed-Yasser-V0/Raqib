# ---------------------------------------
# Ask Raqib: questions in Arabic or English over the saved history
# ---------------------------------------
# How it works:
#   1. A local language model (Ollama on this computer) turns the question into ONE
#      SQLite SELECT over a simple view called `sightings`.
#   2. Raqib checks that query and runs it on a READ-ONLY connection where only the
#      history tables can be read (never the users or their password hashes).
#   3. The rows are shown as a table, with the query, so the answer can be checked.
# Nothing leaves this computer. Ready-made questions (late today, alarms not
# acknowledged ...) don't need the model at all.
# Only the Python standard library is used.
# ---------------------------------------
import datetime as dt
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request

import db

OLLAMA = os.environ.get("RAQIB_OLLAMA", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = "qwen3:4b"           # best of 3 on this project's test (training/eval_ask.py), fits a 6 GB card
MAX_ROWS = 200
READABLE_TABLES = {"events", "sessions", "sightings"}

VIEW = """
CREATE TEMP VIEW sightings AS
SELECT e.kind AS kind,                                   -- 'person' or 'vehicle'
       CASE WHEN e.kind = 'person' THEN e.name END AS name,
       e.list AS list,                                   -- 'green' allowed, 'red' watch, 'black' banned, 'unknown'
       e.at AS seen_at,                                  -- 'YYYY-MM-DD HH:MM:SS' first seen
       substr(e.at, 1, 10) AS date,
       substr(e.at, 12, 5) AS time,
       COALESCE(e.last_seen, substr(e.at, 1, 16)) AS last_seen,
       CAST(strftime('%w', e.at) AS INTEGER) AS weekday, -- 0 Sunday ... 6 Saturday
       e.age AS age_group, e.mood AS mood,
       e.vehicle_type AS vehicle_type, e.colour AS colour,
       e.plate AS plate, e.plate_latin AS plate_latin, e.plate_key AS plate_key, e.owner AS owner,
       e.alert AS alarm, e.ack AS acknowledged, COALESCE(e.spoof, 0) AS spoof,
       s.title AS camera, CASE WHEN s.is_file THEN 0 ELSE 1 END AS live
FROM events e LEFT JOIN sessions s ON s.id = e.session
"""

SCHEMA_TEXT = """Table sightings (one row per person or vehicle Raqib saw):
  kind TEXT          'person' or 'vehicle'
  name TEXT          person's name (people only); 'Unknown person' when not recognised
  list TEXT          'green' (allowed), 'red' (watch list), 'black' (banned), 'unknown'
  seen_at TEXT       'YYYY-MM-DD HH:MM:SS' when first seen
  date TEXT          'YYYY-MM-DD'
  time TEXT          'HH:MM'
  last_seen TEXT     'YYYY-MM-DD HH:MM' last minute still in view
  weekday INTEGER    0 Sunday, 1 Monday ... 5 Friday, 6 Saturday
  age_group TEXT     e.g. '25-32'
  mood TEXT          e.g. 'happy', 'neutral', 'angry'
  vehicle_type TEXT  'car', 'truck', 'bus', 'motorcycle', 'bicycle'
  colour TEXT        English colour name, e.g. 'white', 'black', 'red', 'silver'
  plate TEXT         Egyptian plate in Arabic letters and digits, e.g. 'س ى د ٩٩٩'
  plate_latin TEXT   the same in Latin, e.g. 'S Y D 999'
  plate_key TEXT     plate without spaces, Arabic letters + Western digits, e.g. 'سيد999'
  owner TEXT         car owner from the car list
  alarm INTEGER      1 if it raised an alarm (red or black list)
  acknowledged TEXT  who acknowledged the alarm and when; NULL if nobody yet
  spoof INTEGER      1 if it was a photo or screen held up to the camera, not a real face
  camera TEXT        camera or recording name
  live INTEGER       1 live camera, 0 a recording"""

RULES = """Write ONE SQLite SELECT over the table sightings that answers the question.
Rules:
- Only SELECT (or WITH ... SELECT). Only the table sightings.
- Today is {today} ({weekday}). "Today", "yesterday", "this week", "last month" mean dates relative to today.
- Names: the question may write a name in Arabic or English (منى = Mona, أحمد = Ahmed). Use the spelling from
  the list of known names below, with LIKE and %, e.g. name LIKE '%Mona%'.
- Egyptian Arabic words: النهارده today, امبارح yesterday, الأسبوع ده this week, جه / وصل / دخل arrived,
  مشي / مشيت / خرج left, اتأخر late, عربية car or vehicle, شاحنة / نقل truck, موتوسيكل motorcycle,
  القائمة السودا / ممنوع black list, القائمة الحمرا / المراقبة red list, الخضرا / مسموح green list,
  مش معروف / غريب unknown person (list = 'unknown'), إنذار alarm, محدش رد / متشافش not acknowledged,
  لوحة / نمرة plate, كام how many, بتاعة / بتاع belongs to (owner).
- Car colours in Egyptian Arabic: بيضا / أبيض white, سودا / أسود black, حمرا / أحمر red, زرقا / أزرق blue,
  فضي silver, رمادي gray, خضرا / أخضر green. "العربية السودا" is a black CAR (colour = 'black');
  "القائمة السودا" is the black LIST (list = 'black').
- "Who came / who was seen" = every recognised person: kind = 'person' AND list <> 'unknown' (black and red
  list people too; security needs to see them). "Employees" = list IN ('green', 'red').
- Arrived = MIN(time). Left (مشي / مشيت / خرج) = MAX(last_seen). Late (اتأخر) = arrived after the time.
- Never put MIN/MAX/COUNT inside WHERE; filter groups with HAVING.
- "First" / "last" / "earliest" / "latest" one = ORDER BY ... LIMIT 1.
- Alarms can be people or vehicles: show COALESCE(name, plate) AS who and do not filter on kind unless asked.
- For "last time we saw a car / plate" do not filter by date unless the question gives one.
- Plates: compare plate_key with LIKE, removing spaces and turning Arabic digits into 0-9, e.g. 'أ ب ج ١٢٣' -> plate_key LIKE '%ابج123%'.
- Ignore spoof = 1 rows (a photo held up to the camera) when asking who came.
- People only: kind = 'person'. Exclude 'Unknown person' when the question is about employees.
- Prefer readable columns (name, date, time, plate, colour, camera). Order newest first unless asked otherwise.
- Known names: {names}
- Answer with JSON only: {{"sql": "...", "title": "short description of the result, in the language of the question"}}"""

EXAMPLES = [
    ("مين آخر واحد مشي امبارح؟",
     {"sql": "SELECT name, MAX(last_seen) AS left_at FROM sightings WHERE kind='person' AND list <> 'unknown' "
             "AND date = '{yesterday}' GROUP BY name ORDER BY left_at DESC LIMIT 1",
      "title": "آخر واحد مشي امبارح"}),
    ("حد من الممنوعين جه امبارح؟",
     {"sql": "SELECT date, time, kind, COALESCE(name, plate) AS who, camera FROM sightings WHERE list = 'black' "
             "AND date = '{yesterday}' ORDER BY time",
      "title": "القائمة السودا امبارح"}),
    ("Show this week's alarms that nobody answered",
     {"sql": "SELECT date, time, kind, COALESCE(name, plate) AS who, list, camera FROM sightings WHERE alarm = 1 "
             "AND acknowledged IS NULL AND date >= '{week}' ORDER BY seen_at DESC",
      "title": "Unacknowledged alarms this week"}),
    ("Who arrived after 10:00 yesterday?",
     {"sql": "SELECT name, MIN(time) AS arrived FROM sightings WHERE kind='person' AND list <> 'unknown' "
             "AND spoof = 0 AND date = '{yesterday}' GROUP BY name HAVING MIN(time) > '10:00' ORDER BY arrived",
      "title": "People who arrived after 10:00 yesterday"}),
    ("العربيات الحمرا جت امتى النهارده؟",
     {"sql": "SELECT time, plate, owner, camera FROM sightings WHERE kind='vehicle' AND colour='red' "
             "AND date = '{today}' ORDER BY time",
      "title": "مواعيد العربيات الحمرا النهارده"}),
]


# ---------------------------------------
# Settings
# ---------------------------------------
def _file():
    return os.path.join(db.data_dir(), "ask.json")


def model_name():
    try:
        with open(_file(), encoding="utf-8") as f:
            return json.load(f).get("model") or DEFAULT_MODEL
    except (OSError, ValueError):
        return DEFAULT_MODEL


def set_model(name):
    name = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._:/-]{2,80}", name):
        raise ValueError("Write the model name the way Ollama shows it, e.g. qwen3:8b.")
    os.makedirs(db.data_dir(), exist_ok=True)
    with open(_file(), "w", encoding="utf-8") as f:
        json.dump({"model": name}, f)
    return name


# ---------------------------------------
# Talking to Ollama (on this computer)
# ---------------------------------------
def _request(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def status():
    """Is Ollama running, and is the model downloaded?"""
    model = model_name()
    try:
        tags = _request("/api/tags", timeout=3)
    except (urllib.error.URLError, OSError, ValueError):
        return {"ready": False, "model": model, "reason": "ollama",
                "message": "Ollama isn't running on this computer. Install it from ollama.com and open it."}
    names = {m.get("name", "") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        return {"ready": False, "model": model, "reason": "model",
                "message": f"Ollama is running, but the model isn't downloaded yet. Run:  ollama pull {model}"}
    return {"ready": True, "model": model}


def _chat(messages):
    """One answer from the local model (JSON text)."""
    body = _request("/api/chat", {"model": model_name(), "messages": messages, "stream": False,
                                  "format": "json", "think": False, "options": {"temperature": 0}})
    return body.get("message", {}).get("content", "")


def known_names(limit=150):
    """People and car owners Raqib has seen, so the model can turn منى into Mona."""
    try:
        cols, rows = run_sql("SELECT name AS n FROM sightings WHERE kind='person' AND name <> 'Unknown person' "
                             "UNION SELECT owner FROM sightings WHERE owner IS NOT NULL AND owner <> '' "
                             f"ORDER BY 1 LIMIT {limit}")
        return [r[0] for r in rows if r[0]]
    except ValueError:
        return []


def _prompt(question, today):
    fill = {"today": today.isoformat(), "yesterday": (today - dt.timedelta(days=1)).isoformat(),
            "week": (today - dt.timedelta(days=6)).isoformat()}
    names = ", ".join(known_names()) or "(none yet)"
    system = SCHEMA_TEXT + "\n\n" + RULES.format(today=today.isoformat(), weekday=today.strftime("%A"), names=names)
    messages = [{"role": "system", "content": system}]
    for q, a in EXAMPLES:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": json.dumps(
            {"sql": a["sql"].format(**fill), "title": a["title"]}, ensure_ascii=False)})
    messages.append({"role": "user", "content": question})
    return messages


def _parse(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("The model didn't return a query.")
    data = json.loads(match.group(0))
    if not isinstance(data.get("sql"), str):
        raise ValueError("The model didn't return a query.")
    return data["sql"].strip().rstrip(";").strip(), str(data.get("title") or "")


# ---------------------------------------
# Running a query safely
# ---------------------------------------
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|replace|attach|detach|pragma|vacuum|reindex|"
                       r"analyze|begin|commit|rollback|savepoint|release|load_extension)\b", re.I)


def check_sql(sql):
    """Refuse anything that is not one plain SELECT."""
    s = (sql or "").strip().rstrip(";").strip()
    if not s:
        raise ValueError("Empty query.")
    if ";" in s:
        raise ValueError("Only one query is allowed.")
    if not re.match(r"(select|with)\b", s, re.I):
        raise ValueError("Only questions (SELECT) are allowed.")
    if FORBIDDEN.search(re.sub(r"'[^']*'", "''", s)):          # ignore words inside quoted text
        raise ValueError("That query tries to change something, which isn't allowed.")
    return s


def _authorizer(action, arg1, arg2, dbname, source):
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in READABLE_TABLES else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run_sql(sql):
    """Run a checked SELECT on a read-only connection. Returns (columns, rows)."""
    sql = check_sql(sql)
    db.connect().close()                                       # make sure the database and its tables exist
    con = sqlite3.connect(f"file:{db.db_path()}?mode=ro", uri=True, timeout=10)
    try:
        con.execute(VIEW)                                      # temp view: lives only in this connection
        con.set_authorizer(_authorizer)
        con.set_progress_handler(_too_slow(), 50_000)
        cur = con.execute(f"SELECT * FROM ({sql}) LIMIT {MAX_ROWS + 1}")
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchall()]
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"The query didn't work: {exc}")
    finally:
        con.close()
    return cols, rows


def _too_slow(limit=200):
    calls = {"n": 0}

    def handler():
        calls["n"] += 1
        return 1 if calls["n"] > limit else 0                  # stop runaway queries (~10M steps)
    return handler


# ---------------------------------------
# Asking
# ---------------------------------------
def ask(question, today=None):
    question = (question or "").strip()
    if not question:
        raise ValueError("Type a question.")
    if len(question) > 300:
        raise ValueError("Keep the question under 300 characters.")
    today = today or dt.date.today()
    messages = _prompt(question, today)
    last_error = None
    for attempt in range(2):                                   # one retry, telling the model what went wrong
        try:
            reply = _chat(messages)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError("Can't reach the local model. Is Ollama running?") from exc
        try:
            sql, title = _parse(reply)
            cols, rows = run_sql(sql)
            return _result(title or question, sql, cols, rows)
        except ValueError as exc:
            last_error = str(exc)
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That failed: {last_error}. Return a corrected JSON."}]
    raise ValueError(f"I couldn't answer that one. {last_error} Try asking it more simply.")


def _result(title, sql, cols, rows):
    more = len(rows) > MAX_ROWS
    return {"title": title, "sql": sql, "columns": cols, "rows": rows[:MAX_ROWS], "more": more}


# ---------------------------------------
# Ready-made questions (no model needed)
# ---------------------------------------
def presets(today=None):
    t = (today or dt.date.today()).isoformat()
    week = ((today or dt.date.today()) - dt.timedelta(days=6)).isoformat()
    return {
        "unacked": ("Alarms nobody acknowledged", "إنذارات محدش رد عليها",
                    "SELECT date, time, COALESCE(name, plate) AS who, list, camera FROM sightings "
                    "WHERE alarm = 1 AND acknowledged IS NULL ORDER BY seen_at DESC"),
        "black_week": ("Black list, last 7 days", "القائمة السودا آخر 7 أيام",
                       f"SELECT date, time, kind, COALESCE(name, plate) AS who, camera FROM sightings "
                       f"WHERE list = 'black' AND date >= '{week}' ORDER BY seen_at DESC"),
        "unknown_today": ("Unknown people today", "ناس مش معروفة النهارده",
                          f"SELECT time, age_group, mood, camera FROM sightings WHERE kind = 'person' "
                          f"AND list = 'unknown' AND date = '{t}' ORDER BY time"),
        "arrivals_today": ("Who came in today", "مين جه النهارده",
                           f"SELECT name, MIN(time) AS arrived, MAX(last_seen) AS last_seen FROM sightings "
                           f"WHERE kind = 'person' AND list IN ('green','red') AND spoof = 0 AND date = '{t}' "
                           f"GROUP BY name ORDER BY arrived"),
        "cars_today": ("Cars today", "العربيات النهارده",
                       f"SELECT time, colour, vehicle_type, plate, owner, list FROM sightings "
                       f"WHERE kind = 'vehicle' AND date = '{t}' ORDER BY time DESC"),
    }


def run_preset(key, today=None):
    p = presets(today).get(key)
    if not p:
        raise ValueError("Unknown question.")
    cols, rows = run_sql(p[2])
    return _result(p[0], p[2], cols, rows)
