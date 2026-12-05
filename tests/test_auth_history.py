# Login, users and the saved history
import auth
from conftest import ADMIN


# ---------- first run and sign in ----------
def test_first_visit_asks_for_an_admin(anon):
    r = anon.get("/")
    assert r.status_code == 302 and r.headers["Location"].endswith("/setup")
    assert b"Create the admin account" in anon.get("/setup").data


def test_setup_only_from_this_computer(anon):
    r = anon.get("/setup", environ_base={"REMOTE_ADDR": "192.168.1.50"})
    assert r.status_code == 403
    r = anon.post("/setup", data={"username": "x", "password": "abc12345", "confirm": "abc12345"},
                  environ_base={"REMOTE_ADDR": "192.168.1.50"})
    assert r.status_code == 403 and not auth.has_users()


def test_setup_creates_admin_and_signs_in(anon):
    r = anon.post("/setup", data={"username": "boss", "password": "abc12345", "confirm": "abc12345"})
    assert r.status_code == 302 and auth.role_of("boss") == "admin"
    assert anon.get("/").status_code == 200
    assert anon.get("/setup").status_code == 302        # can't run setup twice


def test_setup_rejects_weak_or_mismatched(anon):
    assert b"match" in anon.post("/setup", data={"username": "a", "password": "abc12345", "confirm": "x"}).data
    assert b"8 characters" in anon.post("/setup", data={"username": "a", "password": "ab1", "confirm": "ab1"}).data
    assert b"Mix letters" in anon.post("/setup", data={"username": "a", "password": "abcdefgh", "confirm": "abcdefgh"}).data
    assert not auth.has_users()


def test_password_is_hashed(data):
    auth.add_user("op", "secret-99")
    with data.connect() as con:
        stored = con.execute("SELECT password_hash FROM users").fetchone()[0]
    assert "secret-99" not in stored and auth.verify("op", "secret-99") and not auth.verify("op", "wrong")


def test_pages_and_apis_need_login(anon):
    auth.add_user(*ADMIN, role="admin")
    r = anon.get("/history")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    for url in ("/cctv/lists", "/history/data", "/cctv/status/x", "/history/photo/a.jpg"):
        assert anon.get(url).status_code == 401, url
    assert anon.post("/cctv/start", data={}).status_code == 401
    assert anon.get("/health").status_code == 200


def test_login_and_logout(anon):
    auth.add_user(*ADMIN, role="admin")
    assert anon.post("/login", data={"username": "admin", "password": "nope"}).status_code == 401
    r = anon.post("/login?next=/history", data={"username": "admin", "password": ADMIN[1]})
    assert r.status_code == 302 and r.headers["Location"].endswith("/history")
    assert anon.get("/history").status_code == 200
    anon.post("/logout")
    assert anon.get("/history").status_code == 302


def test_login_ignores_outside_next(anon):
    auth.add_user(*ADMIN, role="admin")
    r = anon.post("/login?next=//evil.example", data={"username": "admin", "password": ADMIN[1]})
    assert "evil" not in r.headers["Location"]


def test_lockout_after_five_wrong_passwords(anon):
    auth.add_user(*ADMIN, role="admin")
    for _ in range(5):
        anon.post("/login", data={"username": "admin", "password": "bad"})
    r = anon.post("/login", data={"username": "admin", "password": ADMIN[1]})
    assert r.status_code == 401 and b"Too many" in r.data


def test_posts_from_other_sites_refused(client):
    r = client.post("/cctv/lists", data={"name": "x", "list": "black"}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


# ---------- roles ----------
def test_operator_cannot_change_lists_or_users(client):
    auth.add_user("op", "operator-1")
    with client.session_transaction() as s:
        s["user"] = "op"
    assert client.post("/cctv/lists", data={"name": "x", "list": "black"}).status_code == 403
    assert client.post("/cctv/plates", data={"plate": "أ ب ج 123", "list": "black"}).status_code == 403
    assert client.post("/people/forget", data={"name": "x"}).status_code == 403
    assert client.post("/users", data={"username": "z", "password": "abc12345"}).status_code == 403
    assert client.get("/cctv/lists").status_code == 200        # can still look
    assert b"Change your password" in client.get("/users").data


def test_admin_adds_and_removes_users(client):
    assert b"Added op" in client.post("/users", data={"username": "op", "password": "abc12345", "role": "operator"}).data
    assert auth.role_of("op") == "operator"
    assert b"taken" in client.post("/users", data={"username": "OP", "password": "abc12345"}).data
    assert b"Removed op" in client.post("/users", data={"remove": "op"}).data
    assert b"signed in with" in client.post("/users", data={"remove": "admin"}).data


def test_removed_user_is_signed_out(client):
    auth.add_user("op", "abc12345")
    with client.session_transaction() as s:
        s["user"] = "op"
    auth.remove_user("op", "admin")
    assert client.get("/cctv/lists").status_code == 401


def test_change_password(client):
    assert client.post("/account/password", data={"old": "wrong", "new": "newpass-1"}).status_code == 400
    assert client.post("/account/password", data={"old": ADMIN[1], "new": "newpass-1"}).status_code == 200
    assert auth.verify("admin", "newpass-1")


# ---------- history ----------
PNG_1PX = ("data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/yQALCAABAAEBAREA/8wABgAQEAX/2gAIAQEAAD8A0s8g/9k=")


def _sample(data):
    data.start_session("s1", "gate.mp4", True)
    data.save_event("s1", "person", {"track": 1, "name": "Ahmed", "list": "green", "age": "25-32", "mood": "happy",
                                     "time": "00:05", "photo": PNG_1PX})
    data.save_event("s1", "person", {"track": 2, "name": "Unknown", "list": "unknown", "time": "00:09"})
    data.save_event("s1", "person", {"track": 3, "name": "Saeed", "list": "black", "alert": True, "time": "00:12"})
    data.save_event("s1", "vehicle", {"track": 7, "type": "car", "colour": "white", "plate": "أ ب ج ١٢٣٤",
                                      "key": "ابج1234", "owner": "Mona", "list": "green", "time": "00:20"})


def test_history_search_and_summary(client, data):
    _sample(data)
    d = client.get("/history/data").get_json()
    assert d["summary"] == {"events": 4, "people": 3, "vehicles": 1, "known": 2, "unknown": 1,
                            "alerts": 1, "unacknowledged": 1}
    assert [r["name"] for r in client.get("/history/data?q=ahmed").get_json()["rows"]] == ["Ahmed"]
    assert client.get("/history/data?q=1234").get_json()["rows"][0]["owner"] == "Mona"
    assert len(client.get("/history/data?kind=vehicle").get_json()["rows"]) == 1
    assert [r["name"] for r in client.get("/history/data?alerts=1").get_json()["rows"]] == ["Saeed"]
    assert client.get("/history/data?from=2000-01-01&to=2000-01-02").get_json()["rows"] == []


def test_history_photo_and_csv(client, data):
    _sample(data)
    photo = next(r["photo"] for r in client.get("/history/data?q=ahmed").get_json()["rows"])
    r = client.get(f"/history/photo/{photo}")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert client.get("/history/photo/..%2Fraqib.db").status_code == 404
    csv = client.get("/history.csv?kind=person").data.decode("utf-8-sig")
    assert csv.splitlines()[0].startswith("When,Source") and "Saeed" in csv and "Mona" not in csv


def test_history_page_renders(client):
    r = client.get("/history")
    assert r.status_code == 200 and b"Download for Excel" in r.data and b"Signed in as" in r.data
