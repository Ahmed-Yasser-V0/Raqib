# ---------------------------------------
# Which local model answers "Ask Raqib" best on THIS computer?
# ---------------------------------------
# Usage (Ollama running, models pulled):
#   .venv\Scripts\python.exe training\eval_ask.py qwen3:8b qwen2.5-coder:7b gemma3:12b
# It fills a temporary history with known people and cars, asks 20 questions
# (Egyptian Arabic and English), compares each answer with the correct rows, and
# prints accuracy and seconds per question for every model. Nothing real is touched.
# ---------------------------------------
import datetime as dt
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["RAQIB_DATA"] = tempfile.mkdtemp(prefix="raqib_eval_")

if hasattr(sys.stdout, "reconfigure"):                       # Arabic in the Windows console / a log file
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import ask  # noqa: E402
import db   # noqa: E402

TODAY = dt.date(2026, 11, 29)            # a Sunday
Y = "2026-11-28"
T = "2026-11-29"

PEOPLE = [  # name, list, date, arrival, last seen
    ("Ahmed", "green", T, "08:52", "17:05"), ("Mona", "green", T, "09:41", "16:10"),
    ("Omar", "green", Y, "09:20", "17:30"), ("Ahmed", "green", Y, "08:58", "17:02"),
    ("Saeed", "black", T, "10:12", "10:15"), ("Karim", "red", T, "11:00", "11:30"),
    ("Unknown person", "unknown", T, "12:05", "12:06"), ("Unknown person", "unknown", T, "13:40", "13:41"),
    ("Unknown person", "unknown", Y, "15:00", "15:02"),
]
CARS = [  # colour, type, plate, key, owner, list, date, time
    ("white", "car", "س ى د ٩٩٩", "سيد999", "Mona", "green", Y, "18:00"),
    ("black", "car", "أ ب ج ١٢٣٤", "ابج1234", "Ahmed", "green", T, "08:45"),
    ("red", "truck", "ن ق ل ٥٥", "نقل55", "", "black", T, "14:20"),
    ("white", "car", "م ص ر ٧٧٧", "مصر777", "Omar", "green", T, "09:15"),
]

# question -> the set of values that must come back (first column of each row, as text)
QUESTIONS = [
    ("مين اتأخر النهارده بعد 9:15؟", {"Mona", "Saeed", "Karim"}),
    ("Who came in after 9:15 today?", {"Mona", "Saeed", "Karim"}),
    ("أحمد جه امتى النهارده؟", {"08:52"}),
    ("When did Omar arrive yesterday?", {"09:20"}),
    ("العربية البيضا جت امتى امبارح؟", {"18:00"}),
    ("Which cars came today?", {"أ ب ج ١٢٣٤", "ن ق ل ٥٥", "م ص ر ٧٧٧"}),
    ("آخر مرة شفنا العربية اللي فيها ٩٩٩", {Y}),
    ("Whose is the car with plate 1234?", {"Ahmed"}),
    ("كام واحد مش معروف النهارده؟", {"2"}),
    ("How many unknown people yesterday?", {"1"}),
    ("مين من القائمة السودا ظهر النهارده؟", {"Saeed"}),
    ("Any black-listed vehicles today?", {"ن ق ل ٥٥"}),
    ("مين من قائمة المراقبة جه النهارده؟", {"Karim"}),
    ("List everyone who came in today, not strangers", {"Ahmed", "Mona", "Saeed", "Karim"}),
    ("منى مشيت امتى النهارده؟", {"16:10"}),
    ("How many white cars did we see in total?", {"2"}),
    ("الشاحنات النهارده", {"ن ق ل ٥٥"}),
    ("Which employees came both yesterday and today?", {"Ahmed"}),
    ("أول واحد وصل النهارده مين؟", {"Ahmed"}),
    ("Alarms nobody acknowledged today", {"Saeed", "Karim", "ن ق ل ٥٥"}),
]

# Never used to write or tune the instructions in ask.py: the honest score.
HELD_OUT = [
    ("مين جه بعد الساعة 10 النهارده؟", {"Saeed", "Karim"}),
    ("What plate does Omar's car have?", {"م ص ر ٧٧٧"}),
    ("كام عربية شفنا امبارح؟", {"1"}),
    ("Did Saeed come today?", {"Saeed"}),
    ("أحمد مشي امتى امبارح؟", {"17:02"}),
    ("Who from the watch list was seen today?", {"Karim"}),
    ("العربية السودا بتاعة مين؟", {"Ahmed"}),
    ("How many people came yesterday, not counting strangers?", {"2"}),
    ("آخر عربية دخلت النهارده", {"ن ق ل ٥٥"}),
    ("مين أول واحد جه امبارح؟", {"Ahmed"}),
]


def seed():
    db.start_session("gate", "Gate camera", False)
    n = 0
    for name, group, day, arrived, left in PEOPLE:
        n += 1
        db.save_event("gate", "person", {"track": n, "name": name, "list": group, "at": f"{day} {arrived}:00",
                                         "last": f"{day} {left}", "alert": group in ("red", "black")})
    for colour, kind, plate, key, owner, group, day, at in CARS:
        n += 1
        db.save_event("gate", "vehicle", {"track": n, "type": kind, "colour": colour, "plate": plate, "key": key,
                                          "owner": owner, "list": group, "at": f"{day} {at}:00",
                                          "alert": group in ("red", "black")})


def correct(result, expected):
    """Every expected value appears in some cell (a date counts inside '2026-11-28 18:00'),
    and the answer isn't padded with lots of unrelated rows."""
    cells = [str(v) for row in result["rows"] for v in row if v is not None]
    found = all(any(e == c or (len(e) >= 4 and e in c) for c in cells) for e in expected)
    return found and len(result["rows"]) <= max(len(expected) * 2, 3)


def main(models):
    seed()
    print(f"{'model':<24}{'right':>8}{'sec/question':>15}     (new questions: never used for tuning)")
    for model in models:
        ask.set_model(model)
        status = ask.status()
        if not status["ready"]:
            print(f"{model:<24}  not ready: {status['message']}")
            continue
        try:                                                     # first call loads the model: don't time it
            ask.ask("How many cars today?", today=TODAY)
        except Exception:
            pass
        right, seconds, misses = 0, 0.0, []
        held = 0
        for question, expected in HELD_OUT:
            try:
                held += correct(ask.ask(question, today=TODAY), expected)
            except Exception:
                pass
        for question, expected in QUESTIONS:
            start = time.time()
            reason = ""
            try:
                result = ask.ask(question, today=TODAY)
                ok = correct(result, expected)
                if not ok:
                    got = [r[0] for r in result["rows"][:4]]
                    reason = f"got {got}  sql: {result['sql'][:140]}"
            except Exception as exc:
                ok, reason = False, str(exc)[:160]
            seconds += time.time() - start
            right += ok
            if not ok:
                misses.append((question, reason))
        print(f"{model:<24}{right:>5}/{len(QUESTIONS)}{seconds / len(QUESTIONS):>14.1f}"
              f"     new questions: {held}/{len(HELD_OUT)}", flush=True)
        for q, why in misses:
            print("     missed:", q, "|", why, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [ask.DEFAULT_MODEL])
