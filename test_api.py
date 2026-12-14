"""Access-control and workflow tests. Uses a throw-away database."""
import os
import tempfile

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["ADMIN_PASSWORD"] = "pw"
os.environ["SECRET_KEY"] = "k"

from fastapi.testclient import TestClient  # noqa: E402

import app as A  # noqa: E402


def client(user=None, password=None):
    c = TestClient(A.app)
    if user:
        assert c.post("/api/login", json={"username": user, "password": password}).status_code == 200
    return c


def teacher():
    return client("teacher", "pw")


def student(sid="S001"):
    return client(sid, A.access_code(sid))


def test_anonymous_is_blocked_but_stats_are_public():
    c = client()
    assert c.get("/api/me").status_code == 401 and c.get("/api/models").status_code == 401
    assert c.get("/api/stats").json()["records"] == 4424


def test_bad_logins_are_refused():
    c = TestClient(A.app)
    assert c.post("/api/login", json={"username": "teacher", "password": "nope"}).status_code == 401
    assert c.post("/api/login", json={"username": "S001", "password": "nope"}).status_code == 401


def test_student_sees_only_themselves_and_no_teacher_endpoints():
    s = student()
    rows = s.get("/api/me").json()["students"]
    assert len(rows) == 1 and rows[0]["student"] == "S001" and rows[0]["review"] is None
    for path in ("/api/models", "/api/contact", "/api/code/S002", "/api/export"):
        assert s.get(path).status_code == 403, path
    body = {"student": "S001", "decision": "Confirmed"}
    assert s.post("/api/review", json=body).status_code == 403


def test_teacher_review_and_export():
    t = teacher()
    assert t.post("/api/review", json={"student": "S001", "decision": "Dismissed", "reason": "Back on track"}).status_code == 200
    row = [r for r in t.get("/api/me").json()["students"] if r["student"] == "S001"][0]
    assert row["review"]["decision"] == "Dismissed" and "flags" in row and row["signal"]
    assert t.post("/api/review", json={"student": "ZZZ", "decision": "Confirmed"}).status_code == 404
    assert t.post("/api/review", json={"student": "S001", "decision": "Maybe"}).status_code == 422
    out = t.get("/api/export")
    assert out.headers["content-type"].startswith("text/csv") and "S001" in out.text and "Dismissed" in out.text


def test_followups_do_not_leak_into_the_next_class():
    t = teacher()
    body = {"student": "S001", "mentor": "M", "note": "talk", "due": "2026-12-20"}
    assert t.post("/api/followups", json=body).status_code == 200
    assert t.post("/api/followups", json={**body, "student": "ZZZ"}).status_code == 404
    assert len(student().get("/api/followups").json()) == 1
    csv = open(os.path.join(os.path.dirname(A.__file__), "sample_class.csv"), "rb").read()
    assert t.post("/api/upload", content=csv).json()["batch"] == 2
    assert student().get("/api/followups").json() == []


def test_second_upload_shows_changes():
    t = teacher()
    rows = t.get("/api/me").json()["students"]
    assert all("change" in r for r in rows)


def test_upload_rejects_bad_files():
    t = teacher()
    assert t.post("/api/upload", content=b"a,b\n1,2\n").status_code == 400
    assert student().post("/api/upload", content=b"x").status_code == 403


def test_class_survives_restart():
    A.load_store()
    assert A.store["batch"] == 2 and len(A.store["data"]) == 80
