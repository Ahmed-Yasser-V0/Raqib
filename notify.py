# ---------------------------------------
# Alerts to phones: Telegram and email (WhatsApp can be added as another channel)
# ---------------------------------------
# - Fires once per person / vehicle when they are on the black (or red) list.
# - Live cameras only by default: analysing an old recording should not wake anyone up.
# - Sent from a background thread, so a slow network never stops the camera.
# - At most MAX_PER_MINUTE messages a minute, so a crowd can't flood the phone.
# - Settings, including the bot token and email password, stay in data/alerts.json
#   on this computer; the browser only ever sees them masked.
# Only the Python standard library is used (no new packages).
# ---------------------------------------
import json
import os
import queue
import smtplib
import threading
import time
import urllib.parse
import urllib.request
import uuid
from email.message import EmailMessage

import db

MAX_PER_MINUTE = 20
SECRET_FIELDS = ("telegram_token", "smtp_password")
DEFAULTS = {
    "telegram_on": False, "telegram_token": "", "telegram_chat": "",
    "email_on": False, "smtp_host": "", "smtp_port": 587, "smtp_user": "", "smtp_password": "", "email_to": "",
    "on_black": True, "on_red": False, "on_spoof": True, "recordings": False,
}
LIST_TEXT = {"black": ("Black-listed", "قائمة سوداء"), "red": ("Watch list", "قائمة حمراء")}

_queue = queue.Queue(maxsize=200)
_sent = []                       # timestamps of recent messages
_worker = None
_lock = threading.Lock()
last_error = None


# ---------------------------------------
# Settings
# ---------------------------------------
def _file():
    return os.path.join(db.data_dir(), "alerts.json")


def load_settings():
    try:
        with open(_file(), encoding="utf-8") as f:
            saved = json.load(f)
        return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def public_settings():
    """What the settings page may show: secrets are only marked as set or not."""
    s = load_settings()
    for k in SECRET_FIELDS:
        s[k] = "set" if s[k] else ""
    return s


def save_settings(form):
    """form: dict of strings / booleans from the settings page. Empty secret = keep the old one."""
    s = load_settings()
    for k in ("telegram_on", "email_on", "on_black", "on_red", "on_spoof", "recordings"):
        s[k] = bool(form.get(k))
    for k in ("telegram_chat", "smtp_host", "smtp_user", "email_to"):
        s[k] = (form.get(k) or "").strip()
    for k in SECRET_FIELDS:
        if (form.get(k) or "").strip():
            s[k] = form[k].strip()
    try:
        s["smtp_port"] = int(form.get("smtp_port") or 587)
    except ValueError:
        raise ValueError("The email port must be a number, usually 587.")
    if s["telegram_on"] and not (s["telegram_token"] and s["telegram_chat"]):
        raise ValueError("Telegram needs the bot token and the chat ID.")
    if s["telegram_token"] and ":" not in s["telegram_token"]:
        raise ValueError("That doesn't look like a bot token. It comes from @BotFather and contains a colon.")
    if s["email_on"] and not (s["smtp_host"] and s["email_to"] and "@" in s["email_to"]):
        raise ValueError("Email needs the mail server and at least one address to send to.")
    os.makedirs(db.data_dir(), exist_ok=True)
    with open(_file(), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    return public_settings()


# ---------------------------------------
# Deciding and queueing
# ---------------------------------------
def should_alert(event, is_file, settings=None):
    s = settings or load_settings()
    if not (s["telegram_on"] or s["email_on"]):
        return False
    if is_file and not s["recordings"]:
        return False
    if event.get("spoof"):
        return s["on_spoof"]
    group = event.get("list")
    return (group == "black" and s["on_black"]) or (group == "red" and s["on_red"])


def message(kind, event, source):
    en, ar = LIST_TEXT.get(event.get("list"), ("Alert", "تنبيه"))
    when = event.get("time") or time.strftime("%H:%M:%S")
    if event.get("spoof"):
        who = event.get("name") or "someone"
        lines = [f"📷 Possible photo or screen shown as {who}", f"📷 غالباً صورة أو شاشة متوجهة للكاميرا باسم {who}"]
    elif kind == "person":
        who = event.get("name") or "Unknown person"
        lines = [f"🚨 {en} person: {who}", f"🚨 {ar}: {who}"]
    else:
        what = " ".join(x for x in (event.get("colour"), event.get("type")) if x) or "vehicle"
        plate = event.get("plate") or ""
        owner = f" ({event['owner']})" if event.get("owner") else ""
        lines = [f"🚨 {en} car: {plate}{owner}", f"🚨 سيارة {ar}: {plate}{owner}", what]
    lines.append(f"{source} · {when}")
    return "\n".join(lines)


def photo_bytes(event):
    """The JPEG from an event's data-URL photo (the person's face or the car)."""
    import base64
    url = event.get("photo") or event.get("plate_photo")
    if not url or "," not in url:
        return None
    try:
        return base64.b64decode(url.split(",", 1)[1])
    except ValueError:
        return None


def alert(kind, event, source, is_file):
    """Called by the camera job. Returns True if a message was queued."""
    s = load_settings()
    if not should_alert(event, is_file, s):
        return False
    try:
        _queue.put_nowait((message(kind, event, source), photo_bytes(event), s))
    except queue.Full:
        return False
    _start_worker()
    return True


def _start_worker():
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()


def _allowed():
    now = time.time()
    _sent[:] = [t for t in _sent if now - t < 60]
    if len(_sent) >= MAX_PER_MINUTE:
        return False
    _sent.append(now)
    return True


def _work():
    global last_error
    while True:
        text, photo, s = _queue.get()
        if not _allowed():
            continue
        try:
            deliver(text, photo, s)
            last_error = None
        except Exception as exc:          # keep going: the next alert may get through
            last_error = str(exc)
            print("Alert not sent:", exc)


# ---------------------------------------
# Channels
# ---------------------------------------
def deliver(text, photo, s):
    """Send now on every enabled channel. Raises on the first failure, with a readable reason."""
    if s["telegram_on"]:
        send_telegram(s["telegram_token"], s["telegram_chat"], text, photo)
    if s["email_on"]:
        send_email(s, text, photo)


def _post(url, data, content_type):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            body = json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            reason = json.loads(exc.read().decode()).get("description", str(exc))
        except ValueError:
            reason = str(exc)
        raise RuntimeError(f"Telegram refused it: {reason}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Can't reach Telegram ({exc.reason}). Check the internet connection.")
    if not body.get("ok", False):
        raise RuntimeError(f"Telegram refused it: {body.get('description', 'unknown reason')}")
    return body


def send_telegram(token, chat, text, photo=None):
    base = f"https://api.telegram.org/bot{token}/"
    if not photo:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        return _post(base + "sendMessage", data, "application/x-www-form-urlencoded")
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in (("chat_id", str(chat)), ("caption", text[:1000])):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="alert.jpg"\r\n'
                 f"Content-Type: image/jpeg\r\n\r\n".encode() + photo + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return _post(base + "sendPhoto", b"".join(parts), f"multipart/form-data; boundary={boundary}")


def send_email(s, text, photo=None):
    msg = EmailMessage()
    msg["Subject"] = text.splitlines()[0]
    msg["From"] = s["smtp_user"] or "raqib@localhost"
    msg["To"] = s["email_to"]
    msg.set_content(text)
    if photo:
        msg.add_attachment(photo, maintype="image", subtype="jpeg", filename="alert.jpg")
    try:
        with smtplib.SMTP(s["smtp_host"], int(s["smtp_port"]), timeout=20) as smtp:
            smtp.starttls()
            if s["smtp_user"]:
                smtp.login(s["smtp_user"], s["smtp_password"])
            smtp.send_message(msg)
    except (OSError, smtplib.SMTPException) as exc:
        raise RuntimeError(f"Email not sent: {exc}")


def send_test():
    """Send a test message right away (not queued), so the admin sees any error."""
    s = load_settings()
    if not (s["telegram_on"] or s["email_on"]):
        raise ValueError("Turn on Telegram or email first, and save.")
    deliver("✅ Raqib test alert. Alerts will arrive here.\n✅ رسالة تجربة من رقيب. التنبيهات هتوصل هنا.", None, s)


def find_chats(token=None):
    """Chats that recently wrote to the bot (so the admin doesn't have to look up a chat ID)."""
    token = (token or "").strip() or load_settings()["telegram_token"]
    if not token:
        raise ValueError("Paste the bot token first.")
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15) as r:
            body = json.loads(r.read().decode())
    except urllib.error.HTTPError:
        raise ValueError("Telegram didn't accept that token. Copy it again from @BotFather.")
    except urllib.error.URLError as exc:
        raise ValueError(f"Can't reach Telegram ({exc.reason}).")
    chats = {}
    for update in body.get("result", []):
        for key in ("message", "channel_post", "my_chat_member"):
            chat = (update.get(key) or {}).get("chat")
            if chat:
                name = chat.get("title") or " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x)
                chats[chat["id"]] = {"id": chat["id"], "name": name or str(chat["id"]), "type": chat.get("type")}
    return list(chats.values())
