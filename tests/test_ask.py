# Ask Raqib: safety of the queries, and the flow with the local model faked
import datetime as dt
import json
import urllib.error

import pytest

import ask
import auth

TODAY = dt.date(2026, 11, 29)


@pytest.fixture
def hist(data):
    data.start_session("live", "Gate", False)
    data.save_event("live", "person", {"track": 1, "name": "Ahmed", "list": "green", "at": "2026-11-29 08:55:00"})
    data.save_event("live", "person", {"track": 2, "name": "Mona", "list": "green", "at": "2026-11-29 09:40:00"})
    data.save_event("live", "person", {"track": 3, "name": "Saeed", "list": "black", "alert": True, "at": "2026-11-29 10:00:00"})
    data.save_event("live", "vehicle", {"track": 9, "type": "car", "colour": "white", "plate": "س ى د ٩٩٩",
                                        "key": "سيد999", "list": "green", "at": "2026-11-28 18:00:00"})
    auth.add_user("boss", "secret-99", "admin")
    return data


# ---------- safety ----------
@pytest.mark.parametrize("bad", [
    "DELETE FROM events", "SELECT 1; DROP TABLE events", "PRAGMA table_info(users)", "UPDATE events SET name='x'",
    "ATTACH DATABASE 'x.db' AS x", "", "INSERT INTO users VALUES ('a','b','admin','')",
])
def test_only_one_select(bad):
    with pytest.raises(ValueError):
        ask.check_sql(bad)


def test_words_inside_text_are_fine():
    assert ask.check_sql("SELECT name FROM sightings WHERE name LIKE '%update%'")


def test_users_and_passwords_cannot_be_read(hist):
    for sql in ("SELECT * FROM users", "SELECT password_hash FROM users",
                "SELECT name FROM sightings UNION SELECT password_hash FROM users",
                "SELECT sql FROM sqlite_master"):
        with pytest.raises(ValueError):
            ask.run_sql(sql)


def test_rows_are_limited(hist):
    cols, rows = ask.run_sql("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 1000) SELECT i FROM n")
    assert len(rows) == ask.MAX_ROWS + 1 and cols == ["i"]


def test_runaway_query_is_stopped(hist):
    with pytest.raises(ValueError):
        ask.run_sql("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n")


def test_view_columns(hist):
    cols, rows = ask.run_sql("SELECT name, time, list, live FROM sightings WHERE kind='person' ORDER BY time")
    assert rows == [["Ahmed", "08:55", "green", 1], ["Mona", "09:40", "green", 1], ["Saeed", "10:00", "black", 1]]


# ---------- the model (faked) ----------
def test_question_answered(hist, monkeypatch):
    seen = []

    def fake(messages):
        seen.append(messages)
        return json.dumps({"sql": "SELECT name, MIN(time) AS arrived FROM sightings WHERE kind='person' "
                                  "AND date='2026-11-29' GROUP BY name HAVING MIN(time) > '09:15'",
                           "title": "اللي اتأخروا النهارده"})
    monkeypatch.setattr(ask, "_chat", fake)
    r = ask.ask("مين اتأخر النهارده؟", today=TODAY)
    assert r["title"] == "اللي اتأخروا النهارده" and [row[0] for row in r["rows"]] == ["Mona", "Saeed"]
    system = seen[0][0]["content"]
    assert "Today is 2026-11-29 (Sunday)" in system and "password" not in system


def test_model_gets_one_retry(hist, monkeypatch):
    replies = iter(['{"sql": "SELECT nam FROM sightings"}',
                    '{"sql": "SELECT plate, owner FROM sightings WHERE plate_key LIKE \'%999%\'", "title": "Plate 999"}'])
    monkeypatch.setattr(ask, "_chat", lambda m: next(replies))
    r = ask.ask("last time we saw 999", today=TODAY)
    assert r["rows"] == [["س ى د ٩٩٩", None]]


def test_model_trying_to_delete_is_refused(hist, monkeypatch):
    monkeypatch.setattr(ask, "_chat", lambda m: '{"sql": "DELETE FROM events"}')
    with pytest.raises(ValueError, match="couldn't answer"):
        ask.ask("delete everything", today=TODAY)
    assert len(ask.run_sql("SELECT * FROM sightings")[1]) == 4


def test_thinking_text_is_ignored():
    assert ask._parse('<think>hmm</think>{"sql": "SELECT 1;", "title": "t"}') == ("SELECT 1", "t")


def test_status_when_ollama_is_missing(data, monkeypatch):
    def down(*a, **k):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(ask, "_request", down)
    assert ask.status()["reason"] == "ollama"
    monkeypatch.setattr(ask, "_request", lambda *a, **k: {"models": [{"name": "llama3:8b"}]})
    assert ask.status()["reason"] == "model"
    monkeypatch.setattr(ask, "_request", lambda *a, **k: {"models": [{"name": "qwen3:4b"}]})
    assert ask.status()["ready"]


def test_presets_need_no_model(hist):
    r = ask.run_preset("unacked", today=TODAY)
    assert [row[2] for row in r["rows"]] == ["Saeed"]
    r = ask.run_preset("arrivals_today", today=TODAY)
    assert [row[0] for row in r["rows"]] == ["Ahmed", "Mona"]          # black list is not an arrival


def test_model_setting(data):
    assert ask.model_name() == "qwen3:4b"
    assert ask.set_model("qwen2.5-coder:7b") == "qwen2.5-coder:7b"
    with pytest.raises(ValueError):
        ask.set_model("rm -rf /")


def test_pages(client, hist, monkeypatch):
    monkeypatch.setattr(ask, "_chat", lambda m: '{"sql": "SELECT name FROM sightings WHERE list=\'black\'", "title": "Black"}')
    assert b"Ask" in client.get("/ask").data
    assert client.post("/ask/query", data={"q": "who is banned"}).get_json()["rows"] == [["Saeed"]]
    assert client.post("/ask/query", data={"preset": "unacked"}).status_code == 200
    assert client.post("/ask/query", data={"q": ""}).status_code == 400
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.post("/ask/model", data={"model": "x:1"}).status_code == 403
