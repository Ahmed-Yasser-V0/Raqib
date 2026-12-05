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
    got = set()
    for row in result["rows"]:
        for v in row:
            if v is not None:
                got.add(str(v))
    return expected <= got and len(result["rows"]) <= max(len(expected) * 2, 3)


def main(models):
    seed()
    print(f"{'model':<24}{'right':>8}{'sec/question':>15}")
    for model in models:
        ask.set_model(model)
        right, seconds, misses = 0, 0.0, []
        for question, expected in QUESTIONS:
            start = time.time()
            try:
                ok = correct(ask.ask(question, today=TODAY), expected)
            except Exception as exc:
                ok, _ = False, exc
            seconds += time.time() - start
            right += ok
            if not ok:
                misses.append(question)
        print(f"{model:<24}{right:>5}/{len(QUESTIONS)}{seconds / len(QUESTIONS):>14.1f}")
        for q in misses:
            print("     missed:", q)


if __name__ == "__main__":
    main(sys.argv[1:] or [ask.DEFAULT_MODEL])
