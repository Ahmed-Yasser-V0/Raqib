# Phone alerts (Telegram / email), with the network mocked
import io
import json
import threading
import time

import pytest

import notify

JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="


class FakeTelegram:
    def __init__(self):
        self.calls = []

    def __call__(self, req, timeout=0):
        url = req if isinstance(req, str) else req.full_url
        self.calls.append((url, None if isinstance(req, str) else req.data))
        if url.endswith("getUpdates"):
            body = {"ok": True, "result": [{"message": {"chat": {"id": -100123, "title": "Security team", "type": "group"}}},
                                           {"message": {"chat": {"id": 55, "first_name": "Ahmed", "type": "private"}}}]}
        else:
            body = {"ok": True}
        return io.BytesIO(json.dumps(body).encode())


@pytest.fixture
def tg(data, monkeypatch):
    fake = FakeTelegram()
    monkeypatch.setattr(notify.urllib.request, "urlopen", fake)
    notify._sent.clear()
    notify.save_settings({"telegram_on": "on", "telegram_token": "123:ABC", "telegram_chat": "-100123", "on_black": "on"})
    return fake


def test_secrets_are_masked_and_kept(tg):
    s = notify.public_settings()
    assert s["telegram_token"] == "set" and "123:ABC" not in json.dumps(s)
    notify.save_settings({"telegram_on": "on", "telegram_token": "", "telegram_chat": "-100123", "on_black": "on"})
    assert notify.load_settings()["telegram_token"] == "123:ABC"          # empty field keeps the old token


def test_settings_validation(data):
    with pytest.raises(ValueError):
        notify.save_settings({"telegram_on": "on"})
    with pytest.raises(ValueError):
        notify.save_settings({"telegram_token": "nocolon"})
    with pytest.raises(ValueError):
        notify.save_settings({"email_on": "on", "smtp_host": "x"})


def test_who_gets_an_alert(tg):
    s = notify.load_settings()
    assert notify.should_alert({"list": "black"}, False, s)
    assert not notify.should_alert({"list": "red"}, False, s)                # red is off by default
    assert not notify.should_alert({"list": "black"}, True, s)               # recordings off by default
    assert not notify.should_alert({"list": "green"}, False, s)


def test_messages():
    p = notify.message("person", {"name": "Saeed", "list": "black", "time": "21:45:10"}, "Gate")
    assert "Black-listed person: Saeed" in p and "قائمة سوداء" in p and "Gate · 21:45:10" in p
    c = notify.message("vehicle", {"plate": "س ى د ٩٩٩", "owner": "Mona", "list": "red", "type": "car", "colour": "white"}, "Gate")
    assert "Watch list car: س ى د ٩٩٩ (Mona)" in c and "white car" in c


def test_photo_is_sent_with_telegram(tg):
    notify.deliver("hello", notify.photo_bytes({"photo": JPEG}), notify.load_settings())
    url, body = tg.calls[-1]
    assert url == "https://api.telegram.org/bot123:ABC/sendPhoto"
    assert b'name="photo"' in body and b"-100123" in body and b"hello" in body


def test_queue_sends_in_background(tg):
    assert notify.alert("person", {"name": "Saeed", "list": "black", "photo": JPEG}, "Gate", False)
    for _ in range(50):
        if any("sendPhoto" in u for u, _ in tg.calls):
            break
        time.sleep(0.05)
    assert any("sendPhoto" in u for u, _ in tg.calls)
    assert not notify.alert("person", {"name": "Ali", "list": "green"}, "Gate", False)


def test_rate_limit(tg):
    assert all(notify._allowed() for _ in range(notify.MAX_PER_MINUTE))
    assert not notify._allowed()


def test_telegram_error_is_readable(data, monkeypatch):
    import urllib.error

    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad", {}, io.BytesIO(b'{"description": "chat not found"}'))
    monkeypatch.setattr(notify.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError, match="chat not found"):
        notify.send_telegram("1:A", "5", "hi")


def test_find_chats(tg):
    chats = notify.find_chats()
    assert {c["name"] for c in chats} == {"Security team", "Ahmed"}


def test_camera_job_alerts_once(tg, monkeypatch):
    import cctv
    sent = []
    monkeypatch.setattr(notify, "alert", lambda kind, e, src, is_file: sent.append((kind, e["track"])) or True)
    job = cctv.CCTVJob.__new__(cctv.CCTVJob)
    job._lock, job._saved, job._notified = threading.Lock(), {}, set()
    job.id, job.title, job.is_file = "j1", "Gate", False
    job.events = [{"track": 3, "name": "Saeed", "list": "black", "alert": True, "time": "10:00:00"},
                  {"track": 4, "name": "Ali", "list": "green", "alert": False, "time": "10:00:01"}]
    job.vehicle_log = [{"track": 9, "type": "car", "plate": "أ ب ج ١", "list": "black", "alert": True, "time": "10:00:02"}]
    job.money = {"events": []}
    job._persist()
    job.events.append({"track": 3, "name": "Saeed", "list": "black", "alert": True, "time": "10:00:05"})  # same person again
    job._persist()
    assert sent == [("person", 3), ("vehicle", 9)]


def test_pages_admin_only(client, tg):
    import auth
    assert b"Find my chat" in client.get("/alerts").data
    assert client.post("/alerts/test").get_json()["ok"]
    assert len(client.post("/alerts/chats").get_json()["chats"]) == 2
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.get("/alerts").status_code == 302
    assert client.post("/alerts/settings", data={}).status_code == 403
