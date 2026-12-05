# ---------------------------------------
# Raqib (رقيب) - CCTV analytics: who came in, when, and whether they are allowed
# ---------------------------------------
# Routes:
#   GET  /                  the console (recording or live RTSP camera)
#   GET  /health            what is installed
#   POST /cctv/start        start analysing (file upload or 'url')
#   GET  /cctv/stream/<id>  live annotated picture (MJPEG)
#   GET  /cctv/status/<id>  progress, people, vehicles, money, working time
#   POST /cctv/stop/<id>    stop
#   GET  /cctv/video/<id>   download the analysed video
#   GET  /cctv/log/<id>.csv, /cctv/report/<id>.csv   Excel logs
#   POST /cctv/ack/<id>/<track>   operator acknowledged an alarm
#   POST /cctv/add/<id>/<track>   name an unknown person from the video
#   GET/POST /cctv/lists    people lists (green / red / black)
#   GET/POST /cctv/plates   car lists by plate
#   POST /people/add        add a person from photos (name + list)
#   POST /people/forget     remove a person
#
#   GET/POST /login, /setup, POST /logout, GET/POST /users, POST /account/password
#   GET  /attendance        arrival / leaving / late / absent per employee (+ /attendance/data, .csv, settings)
#   GET  /cameras           several live cameras side by side (saved names and addresses)
#   GET  /ask               "Ask Raqib": questions in Arabic or English, answered by a local model (Ollama)
#   GET  /alerts            Telegram / email alerts for black- and red-listed people and cars (admin)
#   GET  /privacy           keep-for settings, activity log, erase a person (admin)
#   GET  /history           saved sightings, searchable (+ /history/data, .csv, /history/photo/<file>,
#                           POST /history/face: search by a face photo)
#
# Started from the face recognition of the Ru'ya smart-glasses project.
# Every page needs a login (auth.py). It still listens on this computer only
# (127.0.0.1) by default; set RAQIB_HOST=0.0.0.0 to let other PCs on the network in.
# ---------------------------------------
import os

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

import ask
import attendance
import cameras
import auth
import cctv
import db
import face_function as faces
import face_search
import lpr
import notify
import privacy
from core.models import path

app = Flask(__name__, template_folder=path("templates"), static_folder=path("static"))
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024   # recordings can be large (2 GB max)
app.config["TEMPLATES_AUTO_RELOAD"] = True
MAX_IMAGE_BYTES = 16 * 1024 * 1024
UPLOAD_FOLDER = path("uploads")
HOST = os.environ.get("RAQIB_HOST", "127.0.0.1")
PORT = int(os.environ.get("RAQIB_PORT", "5002"))
auth.init_app(app)


AUDITED_GETS = {"history_csv", "attendance_csv", "cctv_log", "cctv_report", "cctv_video", "users_page", "privacy_log"}


@app.after_request
def _audit(response):
    """Activity log: every change, export and search (only harmless details, never passwords)."""
    endpoint = request.endpoint or ""
    if endpoint in ("login", "static", "cctv_stream") or request.path.startswith("/static/"):
        return response
    if request.method == "POST" or endpoint in AUDITED_GETS:
        if endpoint in ("cctv_status", "ask_status", "cameras_list", "history_data", "attendance_data"):
            return response
        privacy.log(auth.current_user(), request.remote_addr, endpoint.replace("_", " "),
                    dict(privacy.safe_detail(request.values), path=request.path), response.status_code < 400)
    return response


@app.context_processor
def _who():
    user = auth.current_user()
    return {"user": user, "role": auth.role_of(user) if user else None}


def read_image(file_storage):
    data = np.frombuffer(file_storage.read(MAX_IMAGE_BYTES + 1), dtype=np.uint8)
    if data.size == 0 or data.size > MAX_IMAGE_BYTES:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@app.route("/health")
def health():
    from core.models import device_info
    d = device_info()
    return jsonify({"ok": True, "plates": lpr.available(), "liveness": __import__("liveness").available(),
                    "chip": d["name"], "gpu": d["gpu"]})


# ---------------------------------------
# People from photos
# ---------------------------------------
@app.route("/people/add", methods=["POST"])
@auth.admin_only
def people_add():
    """Add someone from 1-5 clear photos of their face, and put them on a list."""
    images = [img for img in (read_image(f) for f in request.files.getlist("photos")) if img is not None]
    name = (request.form.get("name") or "").strip()
    group = request.form.get("list", "green")
    if not name:
        return jsonify({"error": "Type the person's name."}), 400
    if not images:
        return jsonify({"error": "Choose at least one photo of their face."}), 400
    if group not in cctv.LIST_NAMES:
        return jsonify({"error": "Choose green, red or black."}), 400
    text, info = faces.enroll(images[:5], name, "en")
    if not info.get("saved"):
        return jsonify({"error": text}), 400
    cctv.set_list(faces.clean_name(name), group)
    return jsonify({"ok": True, "message": text})


@app.route("/people/forget", methods=["POST"])
@auth.admin_only
def people_forget():
    name = (request.form.get("name") or "").strip()
    message = faces.forget(name, "en")
    lists = cctv.load_lists()
    if lists.pop(faces.clean_name(name), None) is not None:
        import json
        with open(cctv.lists_path(), "w", encoding="utf-8") as f:
            json.dump(lists, f, ensure_ascii=False, indent=1)
    return jsonify({"ok": True, "message": message})


# ---------------------------------------
# CCTV console
# ---------------------------------------
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".mpg", ".mpeg", ".ts", ".dav", ".asf")


@app.route("/")
@app.route("/cctv")
def cctv_page():
    return render_template("cctv.html")


@app.route("/cctv/start", methods=["POST"])
def cctv_start():
    upload = request.files.get("video")
    if upload and upload.filename:
        name = os.path.basename(upload.filename)
        if not name.lower().endswith(VIDEO_EXTENSIONS):
            return jsonify({"error": "That file is not a video. Use MP4, AVI, MKV, MOV or a DVR export."}), 400
        folder = os.path.join(UPLOAD_FOLDER, "cctv")
        os.makedirs(folder, exist_ok=True)
        for old in os.listdir(folder):          # keep only the newest recording
            try:
                os.remove(os.path.join(folder, old))
            except OSError:
                pass
        saved = os.path.join(folder, "input_" + "".join(c for c in name if c.isalnum() or c in "._-"))
        upload.save(saved)
        job = cctv.start(saved, name, is_file=True, count_money=request.form.get("money") == "1")
    else:
        url = (request.form.get("url") or "").strip()
        if not url:
            return jsonify({"error": "Choose a video file or type a camera address."}), 400
        if not (url.isdigit() or url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))):
            return jsonify({"error": "Camera address must start with rtsp:// or http://, or be a camera number like 0."}), 400
        title = (request.form.get("name") or "").strip()[:60] or (url.split("@")[-1] if "@" in url else url)  # never show the password
        try:
            job = cctv.start(url, title, is_file=False, count_money=request.form.get("money") == "1")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409
    return jsonify({"id": job.id})


@app.route("/cctv/stream/<job_id>")
def cctv_stream(job_id):
    from flask import Response
    job = cctv.get(job_id)
    if not job:
        return "Not found", 404
    return Response(job.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/cctv/status/<job_id>")
def cctv_status(job_id):
    job = cctv.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    since = request.args.get("since", type=int, default=0)
    data = job.snapshot()
    data["events"] = data["events"][since:]
    data["since"] = since
    return jsonify(data)


@app.route("/cctv/stop/<job_id>", methods=["POST"])
def cctv_stop(job_id):
    job = cctv.get(job_id)
    if job:
        job.stop()
    return jsonify({"ok": True})


@app.route("/cctv/video/<job_id>")
def cctv_video(job_id):
    from flask import send_file
    job = cctv.get(job_id)
    if not job or not job.output_path or not os.path.exists(job.output_path):
        return "Not found", 404
    return send_file(job.output_path, as_attachment=True, download_name=f"cctv_{job_id}.mp4")


@app.route("/cctv/add/<job_id>/<int:track_id>", methods=["POST"])
def cctv_add(job_id, track_id):
    """An unknown person from the video: give them a name and a list."""
    job = cctv.get(job_id)
    if not job:
        return jsonify({"error": "This video is no longer open. Analyse it again."}), 404
    try:
        return jsonify(job.add_person(track_id, request.form.get("name", ""), request.form.get("list", "green")))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/cctv/ack/<job_id>/<int:track_id>", methods=["POST"])
def cctv_ack(job_id, track_id):
    job = cctv.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"ack": job.acknowledge(track_id, auth.current_user())})


@app.route("/cctv/log/<job_id>.csv")
def cctv_log(job_id):
    """Visitors and vehicles log (opens in Excel)."""
    from flask import Response
    job = cctv.get(job_id)
    if not job:
        return "Not found", 404
    return Response("\ufeff" + job.log_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=cctv_log_{job_id}.csv"})


@app.route("/cctv/report/<job_id>.csv")
def cctv_report(job_id):
    """Working-time report (opens in Excel)."""
    from flask import Response
    job = cctv.get(job_id)
    if not job:
        return "Not found", 404
    return Response("\ufeff" + job.report_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=working_time_{job_id}.csv"})


@app.route("/cctv/plates", methods=["GET", "POST"])
def cctv_plates():
    """Car lists by plate: GET all, POST plate + list (+ owner) to add or change one."""
    if request.method == "POST":
        if auth.role_of(auth.current_user()) != "admin":
            return jsonify({"error": "Only an admin can change the car lists."}), 403
        try:
            if request.form.get("remove") == "1":
                lpr.remove(request.form.get("plate", ""))
            else:
                lpr.set_list(request.form.get("plate", ""), request.form.get("list", ""), request.form.get("owner", ""))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    data = lpr.load_lists()
    return jsonify({"enabled": lpr.available(),
                    "plates": [dict(v, key=k) for k, v in sorted(data.items(), key=lambda kv: kv[1]["plate"])]})


@app.route("/cctv/lists", methods=["GET", "POST"])
def cctv_lists():
    if request.method == "POST":
        if auth.role_of(auth.current_user()) != "admin":
            return jsonify({"error": "Only an admin can change the people lists."}), 403
        try:
            cctv.set_list(request.form.get("name", ""), request.form.get("list", ""))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    names, _ = faces.load_face_db()
    lists = cctv.load_lists()
    people = sorted(set(names))
    return jsonify({"people": [{"name": n, "list": cctv.list_of(n, lists)} for n in people]})


# ---------------------------------------
# Sign in, first-run setup, users
# ---------------------------------------
def _safe_next(target):
    return target if target and target.startswith("/") and not target.startswith("//") else url_for("cctv_page")


@app.route("/setup", methods=["GET", "POST"])
def setup():
    """First run: create the admin account. Only from this computer, only while there are no users."""
    if auth.has_users():
        return redirect(url_for("login"))
    if not auth.is_local():
        return render_template("login.html", mode="setup", error="Create the first account on the Raqib computer itself."), 403
    error = None
    if request.method == "POST":
        if request.form.get("password") != request.form.get("confirm"):
            error = "The two passwords don't match."
        else:
            try:
                auth.add_user(request.form.get("username"), request.form.get("password"), "admin")
                session.clear()
                session.permanent = True
                session["user"] = request.form.get("username").strip()
                return redirect(url_for("cctv_page"))
            except ValueError as exc:
                error = str(exc)
    return render_template("login.html", mode="setup", error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    if not auth.has_users():
        return redirect(url_for("setup"))
    error, ip = None, request.remote_addr
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        if auth.locked(ip):
            error = "Too many wrong passwords. Wait 10 minutes and try again."
        elif auth.verify(username, request.form.get("password")):
            auth.succeeded(ip)
            privacy.log(username, ip, "signed in")
            session.clear()
            session.permanent = True
            session["user"] = username
            return redirect(_safe_next(request.args.get("next")))
        else:
            auth.failed(ip)
            privacy.log(username[:40], ip, "wrong password", ok=False)
            error = "Wrong username or password."
        return render_template("login.html", mode="login", error=error, username=username), 401
    return render_template("login.html", mode="login", error=None)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/users", methods=["GET", "POST"])
def users_page():
    """Admins manage who can sign in; everyone can change their own password here."""
    is_admin = auth.role_of(auth.current_user()) == "admin"
    message = error = None
    if request.method == "POST":
        if not is_admin:
            return jsonify({"error": "Only an admin can do that."}), 403
        try:
            if request.form.get("remove"):
                auth.remove_user(request.form.get("remove"), auth.current_user())
                message = f"Removed {request.form.get('remove')}."
            else:
                auth.add_user(request.form.get("username"), request.form.get("password"), request.form.get("role", "operator"))
                message = f"Added {request.form.get('username').strip()}."
        except ValueError as exc:
            error = str(exc)
    return render_template("users.html", users=auth.list_users() if is_admin else [], message=message, error=error)


@app.route("/account/password", methods=["POST"])
def account_password():
    try:
        auth.change_password(auth.current_user(), request.form.get("old"), request.form.get("new"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "message": "Password changed."})


# ---------------------------------------
# History (everything Raqib has seen, kept in data/raqib.db)
# ---------------------------------------
def _filters():
    a = request.args
    return dict(date_from=a.get("from") or None, date_to=a.get("to") or None, text=a.get("q") or None,
                kind=a.get("kind") or None, list_name=a.get("list") or None, alerts_only=a.get("alerts") == "1")


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/history/data")
def history_data():
    f = _filters()
    rows = db.search(**f, limit=500)
    return jsonify({"rows": rows, "summary": db.summary(f["date_from"], f["date_to"])})


@app.route("/history.csv")
def history_csv():
    import csv
    import io
    from flask import Response
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["When", "Source", "Video time", "Kind", "Name / vehicle", "List", "Age", "Mood",
                "Colour", "Plate", "Owner", "Alarm", "Acknowledged by"])
    for r in db.search(**_filters(), limit=100000):
        w.writerow([r["at"], r["source"], r["video_time"], r["kind"],
                    r["name"] if r["kind"] == "person" else r["vehicle_type"], r["list"], r["age"], r["mood"],
                    r["colour"], r["plate"], r["owner"], "yes" if r["alert"] else "", r["ack"] or ""])
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=raqib_history.csv"})


@app.route("/history/face", methods=["POST"])
def history_face():
    """Upload a face photo: every time someone with that face was seen."""
    image = read_image(request.files["photo"]) if "photo" in request.files else None
    if image is None:
        return jsonify({"error": "Choose a photo (JPG or PNG, up to 16 MB)."}), 400
    try:
        rows = face_search.search(image, request.form.get("from") or None, request.form.get("to") or None)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"rows": rows})


@app.route("/history/photo/<name>")
def history_photo(name):
    from flask import send_file
    full = db.photo_file(name)
    if not full:
        return "Not found", 404
    return send_file(full, mimetype="image/jpeg", max_age=3600)


# ---------------------------------------
# Attendance (from live cameras)
# ---------------------------------------
def _period():
    import datetime as dt
    today = dt.date.today()
    date_to = request.args.get("to") or today.isoformat()
    date_from = request.args.get("from") or (dt.date.fromisoformat(date_to) - dt.timedelta(days=6)).isoformat()
    return date_from, date_to


@app.route("/attendance")
def attendance_page():
    return render_template("attendance.html", settings=attendance.load_settings(), days=attendance.DAY_KEYS)


@app.route("/attendance/data")
def attendance_data():
    try:
        date_from, date_to = _period()
        data = attendance.report(date_from, date_to)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(dict(data, date_from=date_from, date_to=date_to))


@app.route("/attendance.csv")
def attendance_csv():
    import csv
    import io
    from flask import Response
    try:
        date_from, date_to = _period()
        data = attendance.report(date_from, date_to)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    h = attendance.hours
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Summary", date_from, date_to])
    w.writerow(["Name", "Days present", "Days late", "Late (h:mm)", "Left early (days)", "Absent", "Average day (h:mm)"])
    for p in data["people"]:
        w.writerow([p["name"], p["present"], p["late"], h(p["late_minutes"]), p["early"], p["absent"], h(p["average_minutes"])])
    w.writerow([])
    w.writerow(["Date", "Day", "Name", "Arrived", "Left", "Time in (h:mm)", "Late (min)", "Left early (min)", "Status"])
    for r in data["days"]:
        w.writerow([r["date"], r["weekday"].title(), r["name"], r["arrived"] or "", r["left"] or "", h(r["minutes"]),
                    r["late_minutes"] or "", r["early_minutes"] or "", r["status"]])
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{date_from}_{date_to}.csv"})


@app.route("/attendance/settings", methods=["POST"])
@auth.admin_only
def attendance_settings():
    f = request.form
    try:
        saved = attendance.save_settings(f.get("start"), f.get("end"), f.get("grace"), f.getlist("days"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "settings": saved})


# ---------------------------------------
# Privacy (admin): keep-for settings, activity log, erase a person
# ---------------------------------------
@app.route("/privacy")
def privacy_page():
    if auth.role_of(auth.current_user()) != "admin":
        return redirect(url_for("cctv_page"))
    return render_template("privacy.html", s=privacy.load_settings())


@app.route("/privacy/log")
@auth.admin_only
def privacy_log():
    return jsonify({"log": privacy.read_log(text=request.args.get("q") or None)})


@app.route("/privacy/settings", methods=["POST"])
@auth.admin_only
def privacy_settings():
    try:
        saved = privacy.save_settings(request.form.to_dict())
        counts = privacy.purge(saved)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "settings": saved, "deleted": counts})


@app.route("/privacy/erase", methods=["POST"])
@auth.admin_only
def privacy_erase():
    try:
        return jsonify({"ok": True, "erased": privacy.erase_person(request.form.get("name"))})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------
# Cameras (several live cameras side by side)
# ---------------------------------------
def _camera_state(cam):
    job = next((j for j in reversed(list(cctv.JOBS.values()))
                if not j.is_file and j.source == cam["url"]), None)
    out = cameras.public(cam)
    if job:
        snap = job.snapshot()
        alarms = [e for e in snap["events"] + snap["vehicle_log"] if e.get("alert") and not e.get("ack")]
        out.update(job=job.id, state=snap["state"], error=snap["error"], now=snap["now"],
                   people=snap["people"], vehicles=snap["vehicles"], alarms=len(alarms))
    return out


@app.route("/cameras")
def cameras_page():
    return render_template("cameras.html", max_live=cctv.MAX_LIVE)


@app.route("/cameras/list")
def cameras_list():
    return jsonify({"cameras": [_camera_state(c) for c in cameras.load()], "max": cctv.MAX_LIVE})


@app.route("/cameras/add", methods=["POST"])
@auth.admin_only
def cameras_add():
    try:
        return jsonify({"ok": True, "camera": cameras.add(request.form.get("name"), request.form.get("url"),
                                                           request.form.get("autostart") == "1")})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/cameras/<cam_id>/<action>", methods=["POST"])
def cameras_action(cam_id, action):
    try:
        cam = cameras.get(cam_id)
        if action == "start":
            job = cctv.start(cam["url"], cam["name"], is_file=False)
            return jsonify({"ok": True, "job": job.id})
        if action == "stop":
            for j in cctv.live_jobs():
                if j.source == cam["url"]:
                    j.stop()
            return jsonify({"ok": True})
        if auth.role_of(auth.current_user()) != "admin":
            return jsonify({"error": "Only an admin can do that."}), 403
        if action == "remove":
            for j in cctv.live_jobs():
                if j.source == cam["url"]:
                    j.stop()
            cameras.remove(cam_id)
            return jsonify({"ok": True})
        if action == "autostart":
            cameras.set_autostart(cam_id, request.form.get("on") == "1")
            return jsonify({"ok": True})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"error": "Unknown action."}), 404


def start_saved_cameras():
    """Cameras marked "start with Raqib" begin watching as soon as Raqib opens."""
    for cam in cameras.load():
        if cam.get("autostart"):
            try:
                cctv.start(cam["url"], cam["name"], is_file=False)
                print("Camera started:", cam["name"])
            except Exception as exc:
                print("Camera not started:", cam["name"], exc)


# ---------------------------------------
# Ask Raqib (local language model over the history)
# ---------------------------------------
@app.route("/ask")
def ask_page():
    return render_template("ask.html", presets=ask.presets())


@app.route("/ask/status")
def ask_status():
    return jsonify(ask.status())


@app.route("/ask/query", methods=["POST"])
def ask_query():
    try:
        if request.form.get("preset"):
            return jsonify(ask.run_preset(request.form["preset"]))
        return jsonify(ask.ask(request.form.get("q")))
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/ask/model", methods=["POST"])
@auth.admin_only
def ask_model():
    try:
        return jsonify({"ok": True, "model": ask.set_model(request.form.get("model"))})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------
# Alerts to phones (admin)
# ---------------------------------------
@app.route("/alerts")
def alerts_page():
    if auth.role_of(auth.current_user()) != "admin":
        return redirect(url_for("cctv_page"))
    return render_template("alerts.html", s=notify.public_settings(), last_error=notify.last_error)


@app.route("/alerts/settings", methods=["POST"])
@auth.admin_only
def alerts_settings():
    try:
        return jsonify({"ok": True, "settings": notify.save_settings(request.form.to_dict())})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/alerts/test", methods=["POST"])
@auth.admin_only
def alerts_test():
    try:
        notify.send_test()
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "message": "Sent. Check the phone."})


@app.route("/alerts/chats", methods=["POST"])
@auth.admin_only
def alerts_chats():
    try:
        return jsonify({"chats": notify.find_chats(request.form.get("telegram_token"))})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------
# Run
# ---------------------------------------
if __name__ == "__main__":
    import socket
    _original_getfqdn = socket.getfqdn

    def _safe_getfqdn(name=""):      # Windows + Python 3.14 idna crash on some PC names
        try:
            return _original_getfqdn(name)
        except Exception:
            return name or "localhost"
    socket.getfqdn = _safe_getfqdn

    from core.models import device_info
    chip = device_info()
    print("Running on:", chip["name"] + (" (graphics card)" if chip["gpu"] else ""))
    if chip.get("hint"):
        print("Tip:", chip["hint"])
    print("Loading models ...")
    faces.load_face_db()
    privacy.start_cleaner()
    start_saved_cameras()
    print(f"Raqib is ready: open http://localhost:{PORT} in Chrome")
    import threading
    import webbrowser
    threading.Timer(2, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    app.run(host=HOST, port=PORT, debug=False, threaded=True, use_reloader=False)
