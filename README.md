# Raqib (رقيب)

*Raqib* means "watcher" in Arabic. It is CCTV analytics for companies: who came in, when, and whether they are allowed.
It grew out of the face recognition in [Ru'ya](https://github.com/Ahmed-Yasser-V0/Ruya), a smart-glasses graduation project for blind and visually impaired people.

## What it does
- **People**: face recognition with **green / red / black** lists, a full-screen alarm for black-listed people, a Seen log with time, age group and mood.
- **Cars**: Egyptian plate reading (trained on EALPR), car lists by plate, vehicle type and colour, and an alarm for black-listed cars.
- **Working time**: time at the computer, on the phone and on breaks per recognised person, with an Excel report.
- **Money**: counts Egyptian banknotes on a counter camera.
- **Cameras**: up to 4 live cameras side by side, saved with a name, optionally starting with Raqib.
- **Search by face photo**: upload a photo and see every time that face was seen, even people who were never enrolled.
- **Privacy**: keep-for settings with automatic deletion, an activity log, and "erase a person".
- **Photo / screen check (liveness)**: flags someone holding up a printed photo or a phone screen of an employee's face, never counts it as attendance, and can send an alert.
- **Ask Raqib**: questions in Egyptian Arabic or English ("مين اتأخر النهارده؟") answered from the history by a language model running on this computer (Ollama). Ready-made questions work without it.
- **Attendance**: arrival, leaving, late and absent per employee from the live entrance camera, with working hours you set and an Excel report.
- **Phone alerts**: Telegram (with the photo) or email when a black- or red-listed person or car is seen.
- **History**: every person and vehicle is saved on this computer (`data/raqib.db` with snapshots), searchable by date, name, plate, owner, colour, list and alarms, with an Excel export.
- **Login**: admin and operator accounts, no default password.
- **Sources**: a recording (MP4, AVI, MKV, DVR export, up to 2 GB) or a live RTSP camera (Hikvision, Dahua) or a webcam.

## Run it (Windows)
1. `setup.bat` (once), then `run.bat`.
2. Open **http://localhost:5002** in Chrome.
3. The first time, create the **admin account** (only possible on the Raqib computer itself). Add operators under **Users**.
4. Add people under **Lists → People** (name, list, 1–5 face photos) and cars under **Lists → Cars**.

Raqib listens on this computer only (`127.0.0.1`) by default. To open it from other PCs on the company network, set `RAQIB_HOST=0.0.0.0` before `run.bat`; everyone still has to sign in. It uses plain HTTP, so keep it on the internal network, not the internet.

| | Operator | Admin |
|---|---|---|
| Watch recordings and cameras, see History | ✓ | ✓ |
| Acknowledge alarms (saved with their name) | ✓ | ✓ |
| Name an unknown person from the video | ✓ | ✓ |
| Change people and car lists, add users | | ✓ |

Five wrong passwords from one address lock sign-in for 10 minutes. `data/` (history, snapshots, users, the login key) never leaves this computer and is not uploaded to GitHub.

## Models and accuracy
| Part | Model | Accuracy |
|---|---|---|
| Faces | OpenCV YuNet + SFace | 90% named on real test faces with 3 photos, 0 wrong names |
| Mood | OpenCV Zoo MobileFaceNet | 88.3% on RAF-DB (published) |
| Age group | GoogLeNet (Adience) | ~50% exact, ~85% within one group (published); research-only data |
| People / vehicles | YOLOv8m | 50.2 mAP50-95 on COCO (published) |
| Plate finder | YOLO11n trained on EALPR | 99.4% mAP50 on 260 unseen cars |
| Plate reader | YOLO11n trained on EALPR | 93.9% of unseen plates exactly right (one frame); 13 of 14 in video |
| Money | custom YOLOv8 (13 notes) | 770 EGP exactly right on the test photo; no plastic 20 note yet |

## Before selling
- **Licences**: Ultralytics YOLO is AGPL-3.0 (a commercial licence is needed for a closed product); EALPR must be credited; the Adience age data is research-only.
- **Law**: faces and employee monitoring are sensitive personal data under Egypt's Personal Data Protection Law 151/2020: tell staff, keep a written policy, limit who can see the page.
- **Gates**: for real gates, Hikvision ANPR cameras read plates inside the camera; Raqib can take their plate events instead of its own plate reader.

## Tests
`.venv\Scripts\python.exe -m pytest tests`

## Credits
- Extra plate data: **egypt-plate-merged** by abdulrahmanmousa on Roboflow Universe (universe.roboflow.com/abdulrahmanmousa/egypt-plate-merged), CC BY 4.0. Plates were cropped and relabelled for Raqib.
- Liveness models: **Silent-Face-Anti-Spoofing** by Minivision (github.com/minivision-ai/Silent-Face-Anti-Spoofing), Apache-2.0.
- Plate data: **EALPR** (Youssef et al., *Real-time Egyptian License Plate Detection and Recognition using YOLO*, IJACSA 2022), CC BY 4.0.
- Sample videos: Intel IoT DevKit sample videos (CC BY 4.0).
- Fonts: Atkinson Hyperlegible (Braille Institute) and IBM Plex Sans Arabic, SIL Open Font Licence.

## History
### First version: CCTV console
Open **http://localhost:5002**.

- **Recording**: drop a video file (MP4, AVI, MKV, MOV, DVR export, up to 2 GB). The video plays with boxes, and you can download the analysed copy when it finishes.
- **Live camera**: type an RTSP address, for example
  - Hikvision `rtsp://user:password@192.168.1.64:554/Streaming/Channels/101`
  - Dahua `rtsp://user:password@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0`
  - or `0` for the laptop webcam.
- People added under Lists → People (or from the video) are recognised. Each person is followed across frames and needs **2 sure matches** before a name is shown. After 6 clear faces with no match they are logged as **unknown**.
- **Lists**: each known person can be put on **green** (allowed), **red** (watch) or **black** (banned). Red and black raise an alert with a beep. Lists are saved in `faces/lists.json`.
- CCTV faces are small, so faces are searched inside each person box and enlarged ×2–3 first.
- Tested on a public Intel sample corridor video (768×432): 1 enrolled person was named and put on the watch list correctly, and 6 strangers were logged as unknown, with 0 wrong names.

### v2.3 — Name unknown people, working time, black-list alarm
- **Add to a list**: every unknown person in *Seen* has an **Add to a list** button. Type a name and choose green, red or black. Their best face photos from the video are saved, and they are recognised from then on (tested: an unknown person was named correctly on the next run).
- **Working time** for each recognised person: time *at computer* (next to a laptop, monitor, keyboard or mouse), *on phone* (phone in the hand or at the ear), *in view but not at a computer*, and *breaks* (out of view for more than 60 s). There is a timeline bar per person and a **Download report (Excel)** CSV.
  - Honest limits: the camera can't see the screen, so "at computer" means sitting at it, not proof of work. A hidden phone isn't seen. Only recognised people are counted.
  - Monitoring employees counts as processing personal data under Egypt's Personal Data Protection Law 151/2020. Tell staff and keep a written policy before using it for real.
- **Black-list alarm**: a full-screen red alarm with a large photo, a siren and a spoken warning repeated every 10 s until someone presses **Acknowledge**. It also sends a Windows notification when the browser is in the background, and records who acknowledged it and when. A red (watch) list person gets a banner, a chime and one spoken warning.

### v2.4 — Mood (sentiment), age group, money and counts
- **Mood**: OpenCV Zoo facial-expression model (Apache-2.0, 88.3% on RAF-DB). Seven expressions are grouped as positive, calm or negative.
  - Glasses: "Ahmed is at 12 o'clock, about 1 meter away, and looks happy". Calm faces are not announced. Groups: "Eight unknown people, most of them look happy".
  - CCTV: mood on each person's label, in the Seen list, as a mood mix per worker, and as a positive/calm/negative bar.
  - Tested: 7 of 8 smiling people in a team photo were read as happy.
- **Age group**: GoogLeNet trained on Adience (ONNX Model Zoo). 8 groups. Published accuracy is ~50% for the exact group and ~85% within one neighbouring group, so it is labelled "approximate". It is voted over frames and only given for faces ≥ 40 px (CCTV) or ≥ 60 px (glasses). Adience images were collected for research, so check the licence before selling the age feature.
- **Count money** switch on the CCTV page finds Egyptian notes, draws their values and keeps a log of totals. Tested on the 12-note photo: 770 EGP, exactly right. A note missed for a moment does not lower the logged total.
- **People counts**: in view now, the most at once, and the total. The tracker was improved for fast movers: on the street sample, 18 people (over-counted) became 4 (correct).
- Samples in `samples/`: `corridor_sample.mp4` (faces), `parking_cars.mp4`, `street_mixed.mp4` (Intel sample videos, CC-BY 4.0), and `cash_counter.mp4`.

### v2.5 — Vehicle colour and vehicle log
- Each car, truck, bus, motorcycle and bicycle is logged once, with its type, **colour** (white, silver, grey, black, red, blue, green, yellow, orange, brown), the time and its best snapshot. They appear in the **Vehicles** list and on the video label ("white car").
- Colour ignores windows, tyres and shadows (the darkest 35% of pixels). A slight tint counts as silver or metallic. The colour is voted over frames.
- The vehicle type is also voted over frames. From a high overhead angle YOLO may still call a car a "bus" (1 of the 4 cars in the parking sample).
- People and vehicles are counted only after being seen in 3 frames, which removes one-frame false detections.
- Make and model are not recognised. For gates, plan Egyptian plate reading: YOLO to find the plate, then YOLO to read each character (EALPR dataset, CC BY 4.0), or Hikvision ANPR cameras.

### v3.3 — The plate reader knows ك, Arabic names work on Windows
- Retrained `models/plate_chars.pt` with **egypt-plate-merged** (Roboflow Universe, CC BY 4.0, 7,394 images) added to EALPR. `training\import_roboflow_plates.py` crops each plate out of the car picture and maps the class names (kaaf → ك, aain → ع ...); plates with letters Raqib doesn't use (ض, ز) are skipped. 7,278 plates kept, 37 of them with ك.
- Results on held-back test plates (RTX 2060, about 30 minutes):

  | | Old model | New model |
  |---|---|---|
  | Old EALPR test plates | 99.3% | 99.3% (no drop) |
  | Letter ك | not known | 99.5% AP50 |
  | All test plates | — | 93.4% mAP50 |

  Only 37 plates have ك, so its figure rests on a handful of test plates: watch the first real ones. `train_plate_chars.py` now installs a new model only if it reads the old plates at least as well and ك reaches 80%, and keeps the previous one as `models/plate_chars_old.pt`.
- Fixed: with UTF-8 mode (set by `run.bat`), OpenCV couldn't open or save photos in folders with Arabic names on Windows, so people enrolled with an Arabic name lost their face photos. All image reads and writes now go through `face_function.imread / imwrite`.
- Tests: 112.

### v3.2 — Ask Raqib tuned on a real laptop
- Default model is now **Qwen3 4B** (`ollama pull qwen3:4b`, 2.5 GB). Compared on an RTX 2060 (6 GB) with `training\eval_ask.py`:

  | Model | 20 tuning questions | 10 new questions (never used for tuning) | Seconds / question |
  |---|---|---|---|
  | **Qwen3 4B** | 18/20 | 8/10 | 1.2 |
  | Qwen3 8B | 18/20 | 8/10 | 6.9 |
  | Qwen2.5-Coder 7B | 18/20 | 7/10 | 3.0 |

  Same accuracy as the 8B, six times faster, and it fits on the graphics card next to Raqib's own models.
- The model now gets the names Raqib knows (so منى finds Mona), an Egyptian Arabic glossary (النهارده, امبارح, جه, مشي, اتأخر, نمرة, car colours, and "العربية السودا" colour vs "القائمة السودا" list), and clearer rules ("who came" includes black- and red-list people, "employees" doesn't).
- `enable_gpu.bat` fixed: a plain upgrade kept the CPU-only PyTorch (same version number), so it now force-installs the CUDA build (tries CUDA 13.0, 12.9, 12.8, 12.6). Checked on an RTX 2060.
- Tests: 112.

### v3.1 — Several cameras, search by face, privacy tools, graphics card
- **Cameras** (`cameras.py`, `/cameras`): save cameras by name and address (the user and password in the address are never shown back), watch up to 4 at once (`RAQIB_MAX_CAMERAS`), about 4 looks a second each so they share the computer fairly. A recording no longer stops the live cameras. "Open" puts any running camera on the full console. "Start with Raqib" cameras begin when Raqib opens.
- **Search by face photo** (`face_search.py`, History → Find by face photo): each saved person snapshot gets a face fingerprint the first time it's needed (kept in the database), then the uploaded face is compared with all of them. "Same face" at 0.42 and above, "Looks similar" from 0.36. Tiny, blurry CCTV faces can give "Looks similar" for a different person, so check the photos.
- **Privacy** (`privacy.py`, `/privacy`, admin): keep history 90 days and snapshot photos 30 days by default (deleted every 6 hours); an activity log of sign-ins, wrong passwords, changes, exports and searches (never passwords, tokens or camera addresses); "Erase a person" removes their history, snapshots, face fingerprints, enrolled photos and list entry. A tool to help with Law 151/2020, not legal advice.
- **Graphics card**: all YOLO models run on an NVIDIA card in half precision when PyTorch can see it; Raqib prints "Running on: ..." at start and `/health` shows it. `enable_gpu.bat` installs the CUDA build of PyTorch once (about 3 GB).
- **Start with Windows**: `start_with_windows.bat` adds Raqib to your own Startup folder; `stop_starting_with_windows.bat` removes it.
- Tests: 112.

### v3.0 — Photo / screen check (liveness)
- `liveness.py`: two small MiniFASNet models (Minivision Silent-Face-Anti-Spoofing, Apache-2.0), converted to ONNX and run with OpenCV (`models/antispoof_*.onnx`, 1.7 MB each). They look at the face with 2.7× and 4× the face box around it; classes are printed photo, real, screen.
- Each person is checked on up to 15 clear looks (faces at least 64 px wide); 5 looks averaging under 0.35 "real" mark it as a photo or screen. The console shows a banner, History marks the row, Ask Raqib can filter it (`spoof`), attendance ignores it, and an alert goes out if "photo or screen" is on.
- Checked on the project's own sample pictures through the full camera pipeline: the phone photo was flagged, the real face was not. The original authors report 97.8% of real faces accepted at 1 in 100,000 fakes let through on their own test set; CCTV angles and lighting are harder, so test it on your own camera before relying on it.
- Tests: 94.

### v2.9 — Ask Raqib
- `ask.py`, `/ask`: a local model (default **Qwen3 4B** through Ollama) turns the question into one SQLite SELECT over a simple `sightings` view; Raqib runs it and shows the rows and the query. Nothing leaves the computer.
- Safety: one SELECT only, a read-only connection, only the history tables can be read (never users or password hashes), at most 200 rows, runaway queries are stopped. If the query fails, the model gets one chance to fix it.
- Ready-made questions without the model: alarms not acknowledged, black list in the last 7 days, unknown people today, who came in today, cars today.
- Setup: install Ollama from ollama.com, then `ollama pull qwen3:4b` (2.5 GB). The admin can switch models on the page.
- `training\eval_ask.py qwen3:8b qwen2.5-coder:7b ...` compares models on 20 Arabic and English questions on this computer (accuracy and seconds per question).
- No new Python packages. Tests: 88.

### v2.8 — Attendance and phone alerts
- **Attendance** (`attendance.py`, `/attendance`): arrival is the first time someone is recognised that day, leaving is the last minute they were still in view. Late, left early and absent use the working hours, grace minutes and working days the admin sets (default 09:00–17:00, 15 minutes, Sunday to Thursday). Employees are everyone enrolled except the black list. Only live cameras count, because a recording's clock is when it was analysed. Excel export with a summary and a day-by-day sheet.
- **Phone alerts** (`notify.py`, `/alerts`): Telegram sends the photo, the name or plate, the camera and the time; email works with any mail server. Each person or car is sent once, live cameras only unless you turn on recordings, at most 20 messages a minute, sent in the background so the camera never waits. "Find my chat" finds the Telegram chat ID for you. The bot token and email password stay in `data/` and are never shown back in the browser.
- No new dependencies (only the Python standard library). Tests: 68.

### v2.7 — Login and saved History
- **Login** (`auth.py`): the first visit creates the admin account, from the Raqib computer only. Passwords are salted hashes; sign-in cookies are HttpOnly and SameSite=Strict; posts from other websites are refused; 5 wrong passwords lock for 10 minutes. Admins manage users; everyone can change their own password.
- **History** (`db.py`, `/history`): sightings are saved to SQLite while the video runs (every few frames and when it ends), with a snapshot photo. Search by date, text (name, owner, plate in Arabic or Latin, colour), people or vehicles, list and alarms only. Download for Excel.
- Alarms are acknowledged with the signed-in name.
- This is the base for "Ask Raqib" (questions in plain Arabic or English over the history).
- No new dependencies. Tests: 48.

### v2.6 — Egyptian plate reading (LPR) and car lists
- `lpr.py` with two small YOLO11n models trained on the public **EALPR** dataset (Youssef et al., 2022). Please cite it.
  - `models/plate_detector.pt` finds the plate: **mAP50 99.4%** on 260 held-out car photos.
  - `models/plate_chars.pt` reads the 17 letters and 10 digits: **93.9% of unseen plates read exactly right** from a single frame (232/247).
  - Video test (`samples/egypt_plates.mp4`, cars held out from both models): **13 of 14 different plates exactly right**, with 1 wrong letter. The black-listed car raised the alarm.
- Letters are read right to left and digits left to right. Plates are shown in Arabic (س ى د ٩٩٩) and Latin (S Y D 999). The reading is voted over frames, and a different plate read twice in the same spot counts as a new car (a queue at a gate).
- **Car lists** (Lists → Cars): add a plate with an owner and green/red/black, or press "Add to a list" on a car the camera read. A black-listed car raises the full alarm; red raises the banner.
- **New letters such as ك**: the EALPR plates don't contain ك. Every plate the CCTV reads is saved in `training/plates_new/` with the model's labels. Fix the labels on 30–50 plates that have ك (class 27), then run `training\train_plate_chars.bat`. It merges them with EALPR, retrains, and only installs the new model if it scores at least 95%.
- **Download log (Excel)**: every person and vehicle seen, with list, age group, mood, plate, owner and acknowledgement.
