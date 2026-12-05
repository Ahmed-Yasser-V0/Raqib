# Attendance report from live cameras
import datetime as dt
import sqlite3

import pytest

import attendance as A
import auth

NOW = dt.datetime(2026, 11, 30, 12, 0)          # Monday noon


@pytest.fixture
def staff(data, monkeypatch):
    monkeypatch.setattr(A, "employees", lambda: ["Ahmed", "Mona", "Omar"])
    data.start_session("live", "gate camera", False)
    data.start_session("file", "old.mp4", True)

    def seen(track, name, at, last=None, session="live", group="green"):
        data.save_event(session, "person", {"track": track, "name": name, "list": group, "at": at, "last": last})
    seen(1, "Ahmed", "2026-11-29 08:55:10", "2026-11-29 17:10")           # Sunday on time
    seen(2, "Mona", "2026-11-29 09:40:00", "2026-11-29 12:00")
    seen(3, "Mona", "2026-11-29 13:00:00", "2026-11-29 16:00")            # back after lunch, leaves early
    seen(4, "Ahmed", "2026-11-30 09:05:00", "2026-11-30 11:50")           # Monday, day not over
    seen(5, "Omar", "2026-11-29 08:00:00", session="file")                # recording: ignored
    seen(6, "Unknown person", "2026-11-29 08:30:00", group="unknown")     # stranger: ignored
    return data


def rows(report, name):
    return {r["date"]: r for r in report["days"] if r["name"] == name}


def test_daily_statuses(staff):
    rep = A.report("2026-11-27", "2026-11-30", now=NOW)
    assert {r["date"] for r in rep["days"]} == {"2026-11-29", "2026-11-30"}     # Fri/Sat are days off
    ahmed, mona, omar = rows(rep, "Ahmed"), rows(rep, "Mona"), rows(rep, "Omar")
    assert ahmed["2026-11-29"]["status"] == "present" and ahmed["2026-11-29"]["minutes"] == 8 * 60 + 14
    assert ahmed["2026-11-30"]["status"] == "present"                           # not "left early": day not over
    assert mona["2026-11-29"]["arrived"] == "09:40" and mona["2026-11-29"]["left"] == "16:00"
    assert mona["2026-11-29"]["status"] == "late, left early"
    assert mona["2026-11-29"]["late_minutes"] == 40 and mona["2026-11-29"]["early_minutes"] == 60
    assert omar["2026-11-29"]["status"] == "absent"                             # the recording doesn't count
    assert not any(r["name"] == "Unknown person" for r in rep["days"])


def test_summary(staff):
    people = {p["name"]: p for p in A.report("2026-11-27", "2026-11-30", now=NOW)["people"]}
    assert people["Ahmed"]["present"] == 2 and people["Ahmed"]["late"] == 0
    assert (people["Mona"]["late"], people["Mona"]["late_minutes"], people["Mona"]["early"], people["Mona"]["absent"]) == (1, 40, 1, 1)
    assert people["Omar"]["absent"] == 2 and people["Omar"]["average_minutes"] == 0


def test_not_in_yet_before_grace(staff):
    rep = A.report("2026-11-30", "2026-11-30", now=dt.datetime(2026, 11, 30, 9, 10))
    assert rows(rep, "Omar")["2026-11-30"]["status"] == "not in yet"
    assert {p["name"]: p["absent"] for p in rep["people"]}["Omar"] == 0


def test_future_days_are_cut(staff):
    rep = A.report("2026-11-29", "2026-12-31", now=NOW)
    assert max(r["date"] for r in rep["days"]) == "2026-11-30"


def test_settings_change_the_report(staff):
    A.save_settings("10:00", "18:00", 0, ["sun", "mon"])
    mona = rows(A.report("2026-11-29", "2026-11-29", now=NOW), "Mona")["2026-11-29"]
    assert mona["late_minutes"] == 0 and mona["status"] == "present, left early"


def test_settings_validation(data):
    for args in (("9", "17:00", 15, ["sun"]), ("17:00", "09:00", 15, ["sun"]),
                 ("09:00", "17:00", 500, ["sun"]), ("09:00", "17:00", 15, [])):
        with pytest.raises(ValueError):
            A.save_settings(*args)
    assert A.load_settings() == A.DEFAULTS


def test_old_database_gets_last_seen(tmp_path):
    import db
    folder = tmp_path / "old"
    folder.mkdir()
    con = sqlite3.connect(folder / "raqib.db")
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, session TEXT, track INTEGER, kind TEXT, at TEXT, "
                "video_time TEXT, name TEXT, list TEXT, age TEXT, mood TEXT, vehicle_type TEXT, colour TEXT, plate TEXT, "
                "plate_key TEXT, plate_latin TEXT, owner TEXT, alert INTEGER, ack TEXT, photo TEXT, updated TEXT, "
                "UNIQUE (session, kind, track))")
    con.commit(); con.close()
    old = db.data_dir()
    db.set_data_dir(str(folder))
    try:
        db.save_event("s", "person", {"track": 1, "name": "A", "list": "green", "last": "2026-11-29 10:00"})
        with db.connect() as c:
            assert c.execute("SELECT last_seen FROM events").fetchone()[0] == "2026-11-29 10:00"
    finally:
        db.set_data_dir(old)


def test_pages(client, staff):
    assert b"Day by day" in client.get("/attendance").data
    d = client.get("/attendance/data?from=2026-11-29&to=2026-11-29").get_json()
    assert {p["name"] for p in d["people"]} == {"Ahmed", "Mona", "Omar"}
    csv = client.get("/attendance.csv?from=2026-11-29&to=2026-11-29").data.decode("utf-8-sig")
    assert "Days present" in csv and "Mona" in csv and "late, left early" in csv
    assert client.get("/attendance/data?from=2020-01-01&to=2026-11-29").status_code == 400


def test_only_admin_changes_hours(client):
    form = {"start": "08:00", "end": "16:00", "grace": "10", "days": ["sun", "mon"]}
    assert client.post("/attendance/settings", data=form).get_json()["settings"]["start"] == "08:00"
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.post("/attendance/settings", data=form).status_code == 403
    assert b'id="settings"' not in client.get("/attendance").data
