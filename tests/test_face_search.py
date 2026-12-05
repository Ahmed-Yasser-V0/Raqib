# Search the history by a face photo
import base64

import cv2
import numpy as np
import pytest

import face_function as F
import face_search


@pytest.fixture
def crowd(data):
    """Eight different faces (from images/people.jpg) saved as history snapshots."""
    img = cv2.resize(cv2.imread("images/people.jpg"), None, fx=6, fy=6)
    found = F.detect_faces(F.load_image(img))
    image = F.load_image(img)
    data.start_session("live", "Gate", False)
    crops = []
    for i, f in enumerate(found):
        x, y, w, h = [int(v) for v in f[:4]]
        crop = image[max(0, y):y + h, max(0, x):x + w]
        crops.append(crop)
        ok, buf = cv2.imencode(".jpg", crop)
        data.save_event("live", "person", {"track": i + 1, "name": f"Person {i + 1}", "list": "unknown",
                                           "at": f"2026-11-29 09:0{i}:00",
                                           "photo": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})
    return crops


def test_finds_the_same_face_first(crowd):
    probe = cv2.convertScaleAbs(cv2.flip(crowd[2], 1), alpha=1.15, beta=10)     # mirrored and brighter
    rows = face_search.search(probe)
    assert rows and rows[0]["name"] == "Person 3" and rows[0]["match"] == "sure"
    assert all(r["similarity"] < rows[0]["similarity"] for r in rows[1:])


def test_vectors_are_kept(crowd, data):
    face_search.search(crowd[0])
    with data.connect() as con:
        n = con.execute("SELECT COUNT(*) FROM face_vectors").fetchone()[0]
    assert n == len(crowd)


def test_date_filter(crowd):
    assert face_search.search(crowd[0], "2026-12-01", "2026-12-02") == []


def test_photo_without_face(data):
    with pytest.raises(ValueError, match="No clear face"):
        face_search.search(np.full((300, 300, 3), 200, np.uint8))


def test_route(client, crowd):
    ok, buf = cv2.imencode(".jpg", crowd[4])
    import io
    r = client.post("/history/face", data={"photo": (io.BytesIO(buf.tobytes()), "x.jpg")},
                    content_type="multipart/form-data")
    assert r.get_json()["rows"][0]["name"] == "Person 5"
    assert client.post("/history/face", data={}).status_code == 400
