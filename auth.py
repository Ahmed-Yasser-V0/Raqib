# ---------------------------------------
# Login for the Raqib console
# ---------------------------------------
# - No default password: the first visit asks for an admin account, and only from
#   this computer (so nobody on the network can claim it first).
# - Passwords are stored as salted hashes (Werkzeug, comes with Flask).
# - Every page and API needs a login, except the login page itself and /health.
# - Roles: "admin" manages users and lists; "operator" watches, acknowledges alarms
#   and adds people from the video.
# - Brute force: 5 wrong passwords from one address lock it for 10 minutes.
# - Form posts from other websites are refused (Origin check + SameSite cookie).
# ---------------------------------------
import os
import secrets
import time
from functools import wraps

from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import db

ROLES = ("admin", "operator")
MAX_FAILURES, LOCK_SECONDS = 5, 600
SESSION_HOURS = 12
OPEN_PATHS = ("/login", "/setup", "/health", "/static/")
_failures = {}                 # ip -> [timestamps]


def secret_key():
    """A random key kept in data/ (so logins survive restarts but differ per computer)."""
    file = os.path.join(db.data_dir(), "secret_key")
    os.makedirs(db.data_dir(), exist_ok=True)
    if not os.path.exists(file):
        with open(file, "w") as f:
            f.write(secrets.token_hex(32))
    with open(file) as f:
        return f.read().strip()


def init_app(app):
    app.secret_key = secret_key()
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                      PERMANENT_SESSION_LIFETIME=SESSION_HOURS * 3600)
    app.before_request(_guard)


# ---------------------------------------
# Users
# ---------------------------------------
def has_users():
    with db.connect() as con:
        return con.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0


def list_users():
    with db.connect() as con:
        return [dict(r) for r in con.execute("SELECT username, role, created FROM users ORDER BY username")]


def check_password_rules(password):
    if len(password) < 8:
        raise ValueError("Use at least 8 characters for the password.")
    if password.isdigit() or password.isalpha():
        raise ValueError("Mix letters with numbers or symbols, so the password is harder to guess.")


def add_user(username, password, role="operator"):
    username = (username or "").strip()
    if not username or len(username) > 40 or not all(c.isalnum() or c in "._-" for c in username):
        raise ValueError("Use letters, numbers, dot, dash or underscore for the username.")
    if role not in ROLES:
        raise ValueError("Role must be admin or operator.")
    check_password_rules(password or "")
    with db.connect() as con:
        if con.execute("SELECT 1 FROM users WHERE lower(username) = lower(?)", (username,)).fetchone():
            raise ValueError("That username is taken.")
        con.execute("INSERT INTO users (username, password_hash, role, created) VALUES (?,?,?,?)",
                    (username, generate_password_hash(password), role, db.now()))


def remove_user(username, acting_user):
    if username == acting_user:
        raise ValueError("You can't remove the account you are signed in with.")
    with db.connect() as con:
        row = con.execute("SELECT role FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            raise ValueError("No such user.")
        if row["role"] == "admin" and con.execute("SELECT COUNT(*) FROM users WHERE role='admin'").fetchone()[0] <= 1:
            raise ValueError("Keep at least one admin.")
        con.execute("DELETE FROM users WHERE username = ?", (username,))


def change_password(username, old, new):
    if not verify(username, old):
        raise ValueError("The current password is wrong.")
    check_password_rules(new or "")
    with db.connect() as con:
        con.execute("UPDATE users SET password_hash = ? WHERE username = ?", (generate_password_hash(new), username))


def verify(username, password):
    with db.connect() as con:
        row = con.execute("SELECT password_hash FROM users WHERE username = ?", ((username or "").strip(),)).fetchone()
    if not row:
        check_password_hash(generate_password_hash("x"), password or "")    # same time as a real check
        return False
    return check_password_hash(row["password_hash"], password or "")


def role_of(username):
    with db.connect() as con:
        row = con.execute("SELECT role FROM users WHERE username = ?", (username,)).fetchone()
    return row["role"] if row else None


# ---------------------------------------
# Brute-force lock
# ---------------------------------------
def locked(ip):
    recent = [t for t in _failures.get(ip, []) if time.time() - t < LOCK_SECONDS]
    _failures[ip] = recent
    return len(recent) >= MAX_FAILURES


def failed(ip):
    _failures.setdefault(ip, []).append(time.time())


def succeeded(ip):
    _failures.pop(ip, None)


# ---------------------------------------
# Request guard
# ---------------------------------------
def is_local():
    return request.remote_addr in ("127.0.0.1", "::1", "localhost")


def current_user():
    return session.get("user")


def wants_json():
    return request.path.startswith(("/cctv/", "/people/", "/history/", "/users/", "/account/", "/attendance/", "/alerts/", "/ask/", "/cameras/", "/privacy/")) \
        and not request.path.startswith("/cctv/video/")


def _guard():
    # refuse form posts sent from another website (CSRF)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
            return jsonify({"error": "Request from another website refused."}), 403
    if request.path.startswith(OPEN_PATHS):
        return None
    if not has_users():
        return redirect(url_for("setup"))
    user = current_user()
    if not user or not role_of(user):          # removed users are signed out
        session.clear()
        if wants_json():
            return jsonify({"error": "Please sign in again."}), 401
        return redirect(url_for("login", next=request.path))
    return None


def admin_only(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if role_of(current_user()) != "admin":
            return jsonify({"error": "Only an admin can do that."}), 403
        return view(*args, **kwargs)
    return wrapper
