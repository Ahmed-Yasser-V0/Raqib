import os
import sys
import tempfile
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
# never touch the real history / users while testing
os.environ["RAQIB_DATA"] = tempfile.mkdtemp(prefix="raqib_test_")

ADMIN = ("admin", "test-pass-1")


@pytest.fixture
def data(tmp_path):
    """A fresh, empty history database and user list for one test."""
    import auth
    import db
    old = db.data_dir()
    db.set_data_dir(str(tmp_path / "data"))
    auth._failures.clear()
    yield db
    db.set_data_dir(old)


@pytest.fixture
def empty_faces(tmp_path):
    """Run face tests against a temporary, empty face database."""
    import face_function as F
    old = F.FACES_DIR, F.DB_PATH
    F.FACES_DIR = str(tmp_path / "faces"); F.DB_PATH = os.path.join(F.FACES_DIR, "face_db.npz")
    yield F
    F.FACES_DIR, F.DB_PATH = old


@pytest.fixture
def anon(data):
    """Not signed in."""
    import app as A
    return A.app.test_client()


@pytest.fixture
def client(data):
    """Signed in as an admin."""
    import app as A
    import auth
    auth.add_user(*ADMIN, role="admin")
    c = A.app.test_client()
    with c.session_transaction() as s:
        s["user"] = ADMIN[0]
    return c
