# Several live cameras side by side
import pytest

import cameras
import cctv


class FakeJob:
    n = 0

    def __init__(self, source, title, is_file, count_money=False):
        FakeJob.n += 1
        self.id, self.source, self.title, self.is_file = f"j{FakeJob.n}", source, title, is_file
        self.state, self.error = "running", None

    def stop(self):
        self.state = "stopped"

    def snapshot(self):
        return {"state": self.state, "error": None, "now": 1, "people": 2, "vehicles": 0,
                "events": [{"alert": True, "ack": None}], "vehicle_log": []}


@pytest.fixture
def fake_jobs(monkeypatch):
    monkeypatch.setattr(cctv, "CCTVJob", FakeJob)
    monkeypatch.setattr(cctv, "JOBS", {})
    monkeypatch.setattr(cctv, "MAX_LIVE", 2)


def test_password_never_shown(data):
    cam = cameras.add("Main gate", "rtsp://admin:S3cret!@192.168.1.64:554/Streaming/Channels/101")
    assert cam["host"] == "192.168.1.64:554/Streaming/Channels/101" and "S3cret" not in str(cam)


def test_validation(data):
    with pytest.raises(ValueError):
        cameras.add("", "rtsp://x")
    with pytest.raises(ValueError):
        cameras.add("Gate", "ftp://x")
    cameras.add("Gate", "0")
    with pytest.raises(ValueError):
        cameras.add("gate", "1")                      # same name


def test_live_cameras_run_side_by_side(fake_jobs):
    a = cctv.start("rtsp://a", "A", is_file=False)
    b = cctv.start("rtsp://b", "B", is_file=False)
    assert a.state == b.state == "running"
    with pytest.raises(ValueError, match="2 cameras"):
        cctv.start("rtsp://c", "C", is_file=False)
    again = cctv.start("rtsp://a", "A", is_file=False)            # restarting the same camera is fine
    assert a.state == "stopped" and again.state == "running" and b.state == "running"


def test_recording_does_not_stop_cameras(fake_jobs):
    cam = cctv.start("rtsp://a", "A", is_file=False)
    f1 = cctv.start("one.mp4", "one", is_file=True)
    f2 = cctv.start("two.mp4", "two", is_file=True)
    assert cam.state == "running" and f1.state == "stopped" and f2.state == "running"


def test_page_and_actions(client, fake_jobs):
    import auth
    assert client.post("/cameras/add", data={"name": "Gate", "url": "rtsp://u:p@10.0.0.5/s"}).get_json()["ok"]
    cam = client.get("/cameras/list").get_json()["cameras"][0]
    assert cam["host"] == "10.0.0.5/s" and "job" not in cam
    assert client.post(f"/cameras/{cam['id']}/start").get_json()["ok"]
    cam = client.get("/cameras/list").get_json()["cameras"][0]
    assert cam["state"] == "running" and cam["alarms"] == 1
    assert client.post(f"/cameras/{cam['id']}/stop").get_json()["ok"]
    assert client.get("/cameras/list").get_json()["cameras"][0]["state"] == "stopped"
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.post(f"/cameras/{cam['id']}/start").status_code == 200    # operators can start / stop
    assert client.post(f"/cameras/{cam['id']}/remove").status_code == 403
    assert client.post("/cameras/add", data={"name": "X", "url": "0"}).status_code == 403


def test_autostart(data, fake_jobs):
    import app
    cameras.add("Gate", "rtsp://gate", autostart=True)
    cameras.add("Office", "rtsp://office")
    app.start_saved_cameras()
    assert [j.title for j in cctv.JOBS.values()] == ["Gate"]
