# Liveness (photo / screen held up to the camera)
import threading

import numpy as np

import cctv
import liveness
import notify


def test_models_load_and_score():
    assert liveness.available()
    img = np.full((480, 640, 3), 128, np.uint8)
    score = liveness.real_score(img, (250, 150, 140, 180))
    assert 0.0 <= score <= 1.0
    assert liveness.real_score(img, (10, 10, 4, 4)) is None          # too small to judge


def _job():
    job = cctv.CCTVJob.__new__(cctv.CCTVJob)
    job._scale, job._full = 1.0, np.zeros((720, 1280, 3), np.uint8)
    return job


def test_decides_after_enough_low_scores(monkeypatch):
    job, tr = _job(), cctv.Track(1, "person", [0, 0, 100, 300], 0)
    scores = iter([0.1, 0.2, 0.05, 0.3, 0.1])
    monkeypatch.setattr(liveness, "real_score", lambda img, box: next(scores))
    for _ in range(4):
        job._check_live(tr, (100, 100, 200, 220))
        assert not tr.spoof                                          # 4 looks are not enough
    job._check_live(tr, (100, 100, 200, 220))
    assert tr.spoof


def test_real_face_is_not_flagged(monkeypatch):
    job, tr = _job(), cctv.Track(1, "person", [0, 0, 100, 300], 0)
    scores = iter([0.9, 0.2, 0.95, 0.8, 0.99] * 3)                   # one bad look doesn't matter
    monkeypatch.setattr(liveness, "real_score", lambda img, box: next(scores))
    for _ in range(15):
        job._check_live(tr, (100, 100, 200, 220))
    assert not tr.spoof and len(tr.live) == 15


def test_small_faces_are_skipped(monkeypatch):
    job, tr = _job(), cctv.Track(1, "person", [0, 0, 100, 300], 0)
    monkeypatch.setattr(liveness, "real_score", lambda img, box: 0.0)
    job._check_live(tr, (100, 100, 140, 140))                        # 40 px face
    assert tr.live == []


def test_spoof_alert_message_and_setting(data):
    s = notify.load_settings()
    s.update(telegram_on=True)
    assert notify.should_alert({"list": "green", "spoof": True}, False, s)
    s.update(on_spoof=False)
    assert not notify.should_alert({"list": "green", "spoof": True}, False, s)
    assert "photo or screen shown as Ahmed" in notify.message("person", {"name": "Ahmed", "spoof": True, "list": "green"}, "Gate")


def test_photo_never_counts_as_arrival(data, monkeypatch):
    import attendance
    import datetime as dt
    monkeypatch.setattr(attendance, "employees", lambda: ["Ahmed"])
    data.start_session("live", "Gate", False)
    data.save_event("live", "person", {"track": 1, "name": "Ahmed", "list": "green", "at": "2026-11-29 08:00:00"})
    data.save_event("live", "person", {"track": 1, "name": "Ahmed", "list": "green", "at": "2026-11-29 08:00:05", "spoof": True})
    rep = attendance.report("2026-11-29", "2026-11-29", now=dt.datetime(2026, 11, 29, 18))
    assert rep["days"][0]["status"] == "absent"
