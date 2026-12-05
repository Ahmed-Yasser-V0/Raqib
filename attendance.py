# ---------------------------------------
# Attendance: when each employee arrived and left, from the live cameras
# ---------------------------------------
# - Arrival  = first time the person was recognised that day.
# - Leaving  = last minute they were still in view that day.
# - Late     = arrived after start time + grace minutes (late minutes are counted
#              from the start time, the way HR usually counts them).
# - Left early = last seen before end time - grace minutes (only for days that are over).
# - Absent   = an employee (everyone enrolled, except the black list) not seen on a
#              working day.
# Photos / screens held up to the camera (liveness) never count as arrivals.
# Recordings are skipped: their clock is the time they were analysed, not the time
# the people were really there.
# ---------------------------------------
import datetime as dt
import json
import os

import db

DAY_KEYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")       # Python weekday() order
DEFAULTS = {"start": "09:00", "end": "17:00", "grace": 15, "days": ["sun", "mon", "tue", "wed", "thu"]}


# ---------------------------------------
# Settings (data/attendance.json)
# ---------------------------------------
def _settings_file():
    return os.path.join(db.data_dir(), "attendance.json")


def load_settings():
    try:
        with open(_settings_file(), encoding="utf-8") as f:
            saved = json.load(f)
        return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def _parse_time(text):
    try:
        return dt.datetime.strptime((text or "").strip(), "%H:%M").time()
    except ValueError:
        raise ValueError("Write times like 09:00 or 17:30.")


def save_settings(start, end, grace, days):
    s, e = _parse_time(start), _parse_time(end)
    if e <= s:
        raise ValueError("The end time must be after the start time.")
    try:
        grace = int(grace)
    except (TypeError, ValueError):
        raise ValueError("Grace must be a number of minutes.")
    if not 0 <= grace <= 120:
        raise ValueError("Grace must be between 0 and 120 minutes.")
    days = [d for d in DAY_KEYS if d in (days or [])]
    if not days:
        raise ValueError("Choose at least one working day.")
    data = {"start": s.strftime("%H:%M"), "end": e.strftime("%H:%M"), "grace": grace, "days": days}
    os.makedirs(db.data_dir(), exist_ok=True)
    with open(_settings_file(), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    return data


# ---------------------------------------
# Report
# ---------------------------------------
def employees():
    """Everyone enrolled in face recognition, except black-listed people."""
    import cctv
    import face_function as faces
    names, _ = faces.load_face_db()
    lists = cctv.load_lists()
    return sorted({n for n in names if lists.get(n) != "black"})


def _sightings(date_from, date_to):
    """{(name, 'YYYY-MM-DD'): (first datetime, last datetime)} from live cameras only."""
    sql = ("SELECT e.name, e.at, e.last_seen FROM events e JOIN sessions s ON s.id = e.session "
           "WHERE e.kind = 'person' AND s.is_file = 0 AND e.list IN ('green', 'red') AND COALESCE(e.spoof, 0) = 0 "
           "AND e.at >= ? AND e.at <= ?")
    out = {}
    with db.connect() as con:
        rows = con.execute(sql, (date_from + " 00:00:00", date_to + " 23:59:59")).fetchall()
    for name, at, last in rows:
        first = dt.datetime.strptime(at, "%Y-%m-%d %H:%M:%S")
        end = dt.datetime.strptime(last + ":00", "%Y-%m-%d %H:%M:%S") if last else first
        if end.date() != first.date():                       # never let a night shift spill into the next day
            end = dt.datetime.combine(first.date(), dt.time(23, 59))
        key = (name, first.date().isoformat())
        if key in out:
            a, b = out[key]
            out[key] = (min(a, first), max(b, end))
        else:
            out[key] = (first, max(first, end))
    return out


def _minutes(delta):
    return int(delta.total_seconds() // 60)


def report(date_from, date_to, now=None):
    """Daily rows and a per-person summary for the dates (YYYY-MM-DD, inclusive)."""
    now = now or dt.datetime.now()
    d0 = dt.date.fromisoformat(date_from)
    d1 = min(dt.date.fromisoformat(date_to), now.date())
    if d1 < d0:
        return {"days": [], "people": [], "settings": load_settings()}
    if (d1 - d0).days > 366:
        raise ValueError("Choose a period of one year or less.")
    settings = load_settings()
    start, end = _parse_time(settings["start"]), _parse_time(settings["end"])
    grace = dt.timedelta(minutes=settings["grace"])
    seen = _sightings(d0.isoformat(), d1.isoformat())
    names = sorted(set(employees()) | {n for n, _ in seen})

    days, totals = [], {n: {"name": n, "present": 0, "late": 0, "late_minutes": 0, "early": 0,
                            "absent": 0, "minutes": 0} for n in names}
    day = d0
    while day <= d1:
        working = DAY_KEYS[day.weekday()] in settings["days"]
        day_start, day_end = dt.datetime.combine(day, start), dt.datetime.combine(day, end)
        for name in names:
            t = totals[name]
            hit = seen.get((name, day.isoformat()))
            row = {"date": day.isoformat(), "weekday": DAY_KEYS[day.weekday()], "name": name, "working": working,
                   "arrived": None, "left": None, "minutes": 0, "late_minutes": 0, "early_minutes": 0}
            if hit:
                first, last = hit
                row.update(arrived=first.strftime("%H:%M"), left=last.strftime("%H:%M"), minutes=_minutes(last - first))
                t["present"] += 1
                t["minutes"] += row["minutes"]
                if not working:
                    row["status"] = "day off, came in"
                else:
                    row["status"] = "present"
                    if first > day_start + grace:
                        row["late_minutes"] = _minutes(first - day_start)
                        row["status"] = "late"
                        t["late"] += 1
                        t["late_minutes"] += row["late_minutes"]
                    day_over = now >= day_end + dt.timedelta(hours=1)
                    if day_over and last < day_end - grace:
                        row["early_minutes"] = _minutes(day_end - last)
                        row["status"] += ", left early"
                        t["early"] += 1
            elif working:
                if day == now.date() and now < day_start + grace:
                    row["status"] = "not in yet"
                else:
                    row["status"] = "absent"
                    t["absent"] += 1
            else:
                continue                                     # nobody expected on a day off
            days.append(row)
        day += dt.timedelta(days=1)

    people = []
    for t in totals.values():
        t["average_minutes"] = round(t["minutes"] / t["present"]) if t["present"] else 0
        people.append(t)
    days.sort(key=lambda r: (r["date"], r["name"]), reverse=False)
    return {"days": days, "people": people, "settings": settings}


def hours(minutes):
    return f"{minutes // 60}:{minutes % 60:02d}" if minutes else ""
