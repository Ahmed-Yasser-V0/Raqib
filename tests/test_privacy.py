# Keep-for settings, auto-delete, activity log, erasing a person
import base64
import os
import time

import pytest

import auth
import privacy

JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/yQALCAABAAEBAREA/8wABgAQEAX/2gAIAQEAAD8A0s8g/9k="


def ago(days):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - days * 86400))


@pytest.fixture
def old_and_new(data):
    data.start_session("s", "Gate", False)
    data.save_event("s", "person", {"track": 1, "name": "Old", "list": "green", "at": ago(200), "photo": JPEG})
    data.save_event("s", "person", {"track": 2, "name": "Middle", "list": "green", "at": ago(45), "photo": JPEG})
    data.save_event("s", "person", {"track": 3, "name": "New", "list": "green", "at": ago(1), "photo": JPEG})
    return data


def photos(data):
    with data.connect() as con:
        return {r["name"]: r["photo"] for r in con.execute("SELECT name, photo FROM events")}


def test_purge_by_age(old_and_new):
    files = photos(old_and_new)
    counts = privacy.purge()                                    # defaults: 90 days, photos 30 days
    left = photos(old_and_new)
    assert set(left) == {"Middle", "New"} and left["Middle"] is None and left["New"]
    assert counts["events"] == 1
    assert not old_and_new.photo_file(files["Old"]) and not old_and_new.photo_file(files["Middle"])
    assert old_and_new.photo_file(files["New"])


def test_settings_limits(data):
    with pytest.raises(ValueError):
        privacy.save_settings({"keep_days": "2"})
    with pytest.raises(ValueError):
        privacy.save_settings({"keep_days": "30", "photo_days": "60"})
    assert privacy.save_settings({"keep_days": "30", "photo_days": "7"})["keep_days"] == 30


def test_erase_person(old_and_new, empty_faces):
    import cctv
    cctv.set_list("New", "red")
    erased = privacy.erase_person("New")
    assert erased["history"] == 1 and erased["list_entry"]
    assert "New" not in photos(old_and_new) and "New" not in cctv.load_lists()


def test_activity_log_never_keeps_passwords(client):
    client.post("/users", data={"username": "op", "password": "Very-Secret-1", "role": "operator"})
    client.post("/cameras/add", data={"name": "Gate", "url": "rtsp://admin:CamPass9@10.0.0.9/s"})
    log = privacy.read_log()
    text = str(log)
    assert any(r["action"] == "users page" for r in log)
    assert "Very-Secret-1" not in text and "CamPass9" not in text and "10.0.0.9" not in text


def test_sign_ins_are_logged(anon):
    auth.add_user("boss", "abc12345", "admin")
    anon.post("/login", data={"username": "boss", "password": "nope"})
    anon.post("/login", data={"username": "boss", "password": "abc12345"})
    actions = [(r["action"], r["ok"]) for r in privacy.read_log()]
    assert ("wrong password", 0) in actions and ("signed in", 1) in actions


def test_exports_are_logged(client):
    client.get("/history.csv")
    assert privacy.read_log()[0]["action"] == "history csv"


def test_privacy_pages_admin_only(client):
    assert b"Erase a person" in client.get("/privacy").data
    assert client.post("/privacy/settings", data={"keep_days": "60", "photo_days": "10", "log_days": "365"}).get_json()["ok"]
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.get("/privacy").status_code == 302
    assert client.post("/privacy/erase", data={"name": "x"}).status_code == 403
    assert client.get("/privacy/log").status_code == 403
