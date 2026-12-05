# ---------------------------------------
# Saved cameras (several live cameras side by side)
# ---------------------------------------
# data/cameras.json keeps each camera's name and address. Addresses often carry the
# camera's user and password (rtsp://user:pass@ip/...), so the browser only ever
# sees the part after "@".
# ---------------------------------------
import json
import os
import uuid

import db

MAX_SAVED = 32


def _file():
    return os.path.join(db.data_dir(), "cameras.json")


def load():
    try:
        with open(_file(), encoding="utf-8") as f:
            data = json.load(f)
        return [c for c in data if isinstance(c, dict) and c.get("id") and c.get("url")]
    except (OSError, ValueError):
        return []


def _save(cams):
    os.makedirs(db.data_dir(), exist_ok=True)
    with open(_file(), "w", encoding="utf-8") as f:
        json.dump(cams, f, ensure_ascii=False, indent=1)


def host(url):
    """What may be shown: never the user name or password."""
    rest = url.split("://", 1)[-1]
    return rest.split("@")[-1]


def check_url(url):
    url = (url or "").strip()
    if not (url.isdigit() or url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))):
        raise ValueError("Camera address must start with rtsp:// or http://, or be a camera number like 0.")
    return url


def add(name, url, autostart=False):
    name = (name or "").strip()[:60]
    if not name:
        raise ValueError("Give the camera a name, like Main gate.")
    url = check_url(url)
    cams = load()
    if len(cams) >= MAX_SAVED:
        raise ValueError(f"You can save up to {MAX_SAVED} cameras.")
    if any(c["name"].lower() == name.lower() for c in cams):
        raise ValueError("A camera with that name already exists.")
    cam = {"id": uuid.uuid4().hex[:8], "name": name, "url": url, "autostart": bool(autostart)}
    cams.append(cam)
    _save(cams)
    return public(cam)


def remove(cam_id):
    cams = load()
    left = [c for c in cams if c["id"] != cam_id]
    if len(left) == len(cams):
        raise ValueError("No such camera.")
    _save(left)


def set_autostart(cam_id, on):
    cams = load()
    for c in cams:
        if c["id"] == cam_id:
            c["autostart"] = bool(on)
            _save(cams)
            return
    raise ValueError("No such camera.")


def get(cam_id):
    for c in load():
        if c["id"] == cam_id:
            return c
    raise ValueError("No such camera.")


def public(cam):
    return {"id": cam["id"], "name": cam["name"], "host": host(cam["url"]), "autostart": cam.get("autostart", False)}
