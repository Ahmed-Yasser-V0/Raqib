# ---------------------------------------
# Search the history by a face photo: "where and when was this person seen?"
# ---------------------------------------
# - Every saved person snapshot gets a face fingerprint (SFace, the same model as
#   recognition). It is worked out the first time a search needs it and kept in the
#   database, so old history is searchable too and later searches are fast.
# - Works for unknown people as well: that is the point (a visitor who never
#   enrolled, someone who stole, a black-listed person under another name).
# - Photos with no clear face are remembered as "no face" and skipped next time.
# ---------------------------------------

import cv2
import numpy as np

import db
import face_function as faces

SURE, POSSIBLE = 0.42, 0.36           # same cut-offs as naming people
MAX_RESULTS = 100


def _schema(con):
    con.execute("CREATE TABLE IF NOT EXISTS face_vectors (event_id INTEGER PRIMARY KEY, vector BLOB)")


def fingerprint(image):
    """Unit face vector of the biggest face in a picture, or None."""
    if image is None:
        return None
    image = faces.load_image(image)
    h, w = image.shape[:2]
    if max(h, w) < 200:                               # small CCTV crops: enlarge so the detector sees a face
        f = 200 / max(h, w)
        image = cv2.resize(image, (int(w * f), int(h * f)), interpolation=cv2.INTER_CUBIC)
        h, w = image.shape[:2]
    pad = int(max(h, w) * 0.4)                        # snapshots are tight crops: give the detector room
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    found = faces.detect_faces(padded)
    if not len(found):
        return None
    face = max(found, key=lambda f: f[2] * f[3])
    if face[2] < 24:
        return None
    return faces.get_embedding(padded, face).astype(np.float32)


def _index(con, limit=5000):
    """Fingerprint person snapshots that don't have one yet. Returns how many were added."""
    rows = con.execute("SELECT e.id, e.photo FROM events e LEFT JOIN face_vectors v ON v.event_id = e.id "
                       "WHERE e.kind = 'person' AND e.photo IS NOT NULL AND v.event_id IS NULL "
                       "ORDER BY e.id DESC LIMIT ?", (limit,)).fetchall()
    added = 0
    for event_id, photo in rows:
        full = db.photo_file(photo)
        vec = fingerprint(faces.imread(full)) if full else None
        con.execute("INSERT OR REPLACE INTO face_vectors (event_id, vector) VALUES (?, ?)",
                    (event_id, vec.tobytes() if vec is not None else b""))
        added += 1
    return added


def search(image, date_from=None, date_to=None):
    """History rows whose face looks like the face in `image`, most similar first."""
    target = fingerprint(image)
    if target is None:
        raise ValueError("No clear face found in that photo. Use a photo where the face is big and facing the camera.")
    with db.connect() as con:
        _schema(con)
        _index(con)
        where, args = ["length(v.vector) > 0"], []
        if date_from:
            where.append("e.at >= ?"); args.append(date_from + " 00:00:00")
        if date_to:
            where.append("e.at <= ?"); args.append(date_to + " 23:59:59")
        rows = con.execute("SELECT e.*, s.title AS source, v.vector AS vector FROM events e "
                           "JOIN face_vectors v ON v.event_id = e.id LEFT JOIN sessions s ON s.id = e.session "
                           "WHERE " + " AND ".join(where), args).fetchall()
    found = []
    for r in rows:
        score = float(np.frombuffer(r["vector"], dtype=np.float32) @ target)
        if score >= POSSIBLE:
            row = {k: r[k] for k in r.keys() if k != "vector"}
            row["similarity"] = round(score, 3)
            row["match"] = "sure" if score >= SURE else "possible"
            found.append(row)
    found.sort(key=lambda r: -r["similarity"])
    return found[:MAX_RESULTS]
