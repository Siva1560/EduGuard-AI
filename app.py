"""EduGuard AI web server. Run: python app.py  then open http://127.0.0.1:8000"""
import hashlib
import hmac
import io
import os
import secrets
import time
from datetime import date
from typing import Literal

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, create_model

import assistant
import core

if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as f:
        for text in f:
            key, sep, value = text.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

USER = os.getenv("ADMIN_USER") or "teacher"
PASSWORD = os.getenv("ADMIN_PASSWORD")
if not PASSWORD:
    PASSWORD = secrets.token_urlsafe(8)
    print(f"\n  Login -> username: {USER}   password: {PASSWORD}\n")

SECRET = (os.getenv("SECRET_KEY") or secrets.token_urlsafe(32)).encode()

app = FastAPI(title="EduGuard AI")
bundle = core.train()
store = {}  # current class (shared by teacher and students), its batch number, and the previous class
sessions = {}  # token -> {"expires", "role", "student"}
failures = {}  # username -> times of recent failed logins
contact_times = []  # (client, time) of recent contact-form submissions


def comparable(now, before):
    """Only compare two uploads when they are plausibly the same class with real student IDs."""
    if before is None:
        return None
    ids = set(now.student)
    if all(i.startswith("Row ") for i in ids) or len(ids & set(before.student)) < len(ids) / 2:
        return None
    return before


def load_store():
    """The class lives in SQLite, so it survives a restart. First run starts with the sample class."""
    batch = core.latest_batch() or core.save_roster(core.sample_class())
    data = core.load_roster(batch)
    store.update(batch=batch, data=data,
                 prev=comparable(data, core.load_roster(batch - 1) if batch > 1 else None))


load_store()


def access_code(student):
    return hmac.new(SECRET, student.encode(), hashlib.sha256).hexdigest()[:10]

Student = create_model("Student", **{
    c: (float, Field(default, ge=low, le=high))
    for c, (_, low, high, default) in core.FEATURES.items()})


class Login(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Skills(BaseModel):
    maths: float = Field(ge=0, le=100)
    programming: float = Field(ge=0, le=100)
    communication: float = Field(ge=0, le=100)


class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    student: Student


class Answer(BaseModel):
    role: str
    index: int = Field(ge=0)
    answer: str = Field(max_length=2000)


class Contact(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: str = Field(max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    message: str = Field(min_length=1, max_length=1000)


class Review(BaseModel):
    student: str = Field(min_length=1, max_length=100)
    decision: Literal["Confirmed", "Dismissed"]
    reason: str = Field(default="", max_length=300)


class Followup(BaseModel):
    student: str = Field(min_length=1, max_length=100)
    mentor: str = Field(min_length=1, max_length=100)
    note: str = Field(min_length=1, max_length=500)
    due: date


def session(request: Request):
    s = sessions.get(request.cookies.get("session"))
    if not s or s["expires"] < time.time():
        raise HTTPException(401, "Please sign in.")
    return s


def teacher(s=Depends(session)):
    if s["role"] != "teacher":
        raise HTTPException(403, "Teachers only.")
    return s


@app.post("/api/login")
def login(body: Login, response: Response):
    now = time.time()
    for token in [k for k, v in sessions.items() if v["expires"] < now]:
        del sessions[token]
    for name in [k for k, v in failures.items() if all(now - t >= 60 for t in v)]:
        del failures[name]
    recent = [t for t in failures.get(body.username, []) if now - t < 60]
    if len(recent) >= 5:
        raise HTTPException(429, "Too many attempts. Wait one minute.")
    given = body.password.encode()
    role = None
    if body.username == USER:
        if hmac.compare_digest(given, PASSWORD.encode()):
            role = "teacher"
    elif body.username in set(store["data"].student):
        if hmac.compare_digest(given, access_code(body.username).encode()):
            role = "student"
    if not role:
        failures[body.username] = recent + [now]
        raise HTTPException(401, "Wrong username or password.")
    token = secrets.token_urlsafe(32)
    sessions[token] = {"expires": now + 8 * 3600, "role": role, "student": body.username}
    response.set_cookie("session", token, httponly=True, samesite="strict", secure=os.getenv("SECURE_COOKIE") == "1", max_age=8 * 3600)
    return {"role": role}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    sessions.pop(request.cookies.get("session"), None)
    response.delete_cookie("session")
    return {"ok": True}


def scored():
    """Model score + plain rules + change since the last upload + the mentor's review, highest risk first."""
    df = core.predict(bundle, store["data"])
    before = None
    if store["prev"] is not None:
        before = core.predict(bundle, store["prev"]).set_index("student")[["risk_percent", "risk_level"]].to_dict("index")
    decided = core.reviews(store["batch"])
    rows = []
    for r in df.to_dict("records"):
        flags = core.rule_flags(r)
        r.update(flags=flags, n_flags=len(flags), trend=core.trend(r),
                 signal=core.agreement(r["risk_level"], len(flags)),
                 change=core.change(r, before.get(r["student"]) if before else None),
                 review=decided.get(r["student"]))
        rows.append(r)
    return sorted(rows, key=lambda r: -r["risk_percent"])


@app.get("/api/stats")
def stats():
    """Public, aggregate only: how well the model did on data it never trained on."""
    return bundle["summary"]


@app.get("/api/me")
def me(s=Depends(session)):
    features = {c: {"label": v[0], "min": v[1], "max": v[2]} for c, v in core.FEATURES.items()}
    if s["role"] == "teacher":
        return {"role": "teacher", "features": features, "students": scored()}
    own = [r for r in scored() if r["student"] == s["student"]]
    if not own:
        raise HTTPException(404, "Your record is not in the current class. Ask your teacher.")
    own[0]["review"] = None  # a mentor's private decision is not shown to the student
    own[0]["change"] = ""
    return {"role": "student", "features": features, "students": own}


@app.post("/api/review")
def review(r: Review, s=Depends(teacher)):
    if r.student not in set(store["data"].student):
        raise HTTPException(404, "No such student.")
    core.set_review(store["batch"], r.student, r.decision, r.reason.strip())
    return {"ok": True}


@app.get("/api/export")
def export(s=Depends(teacher)):
    safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v
    rows = [{"student": safe(r["student"]), "section": safe(r["section"]), "risk_percent": r["risk_percent"],
             "risk_level": r["risk_level"], "rules_triggered": safe("; ".join(r["flags"])), "trend": r["trend"],
             "model_vs_rules": r["signal"], "change_since_last_upload": r["change"],
             "mentor_review": r["review"]["decision"] if r["review"] else ""} for r in scored()]
    csv = pd.DataFrame(rows).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="eduguard_class.csv"'})


@app.get("/api/code/{student}")
def code(student: str, s=Depends(teacher)):
    if student not in set(store["data"].student):
        raise HTTPException(404, "No such student.")
    return {"code": access_code(student)}


@app.post("/api/upload")
async def upload(request: Request, s=Depends(teacher)):
    raw = await request.body()
    if len(raw) > 1_000_000:
        raise HTTPException(413, "File is larger than 1 MB.")
    try:
        data = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(400, "Could not read that file as a CSV.")
    error = core.check_csv(data)
    if error:
        raise HTTPException(400, error)
    if "student" not in data:
        data.insert(0, "student", [f"Row {i + 1}" for i in range(len(data))])
    if "section" not in data:
        data.insert(1, "section", "All")
    data = data[["student", "section"] + core.COLS].copy()
    data[["student", "section"]] = data[["student", "section"]].astype(str)
    data[core.COLS] = data[core.COLS].astype(float)
    if USER in set(data.student):
        raise HTTPException(400, "A student ID cannot match the teacher username.")
    batch = core.save_roster(data)
    store.update(batch=batch, data=data, prev=comparable(data, core.load_roster(batch - 1)))
    return {"rows": len(data), "batch": batch}


@app.post("/api/analyze")
def analyze(student: Student, s=Depends(session)):
    row = student.model_dump()
    r = core.predict(bundle, pd.DataFrame([row])).iloc[0]
    why = core.explain(bundle, row)
    return {"risk_percent": float(r.risk_percent), "risk_level": r.risk_level,
            "why": [{"label": core.FEATURES[c][0], "value": float(v)} for c, v in why.items()],
            "plan": [{"week": w, "action": a} for w, a in core.study_plan(bundle, row)],
            "flags": core.rule_flags(row), "trend": core.trend(row),
            "signal": core.agreement(r.risk_level, len(core.rule_flags(row)))}


@app.post("/api/careers")
def careers(skills: Skills, s=Depends(session)):
    return [{"name": k, "score": float(v)} for k, v in core.careers(skills.model_dump()).items()]


@app.post("/api/report/{name}")
def report(name: str, student: Student, s=Depends(session)):
    if s["role"] == "student":
        name = s["student"]
    pdf = core.pdf_report(bundle, name[:100], student.model_dump())
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="report.pdf"'})


@app.post("/api/chat")
def chat(body: Chat, s=Depends(session)):
    return {"reply": assistant.reply(bundle, body.message, body.student.model_dump())}


@app.get("/api/interview")
def questions(s=Depends(session)):
    return {role: [q for q, _ in items] for role, items in assistant.QUESTIONS.items()}


@app.post("/api/interview")
def interview(a: Answer, s=Depends(session)):
    if a.role not in assistant.QUESTIONS or a.index >= len(assistant.QUESTIONS[a.role]):
        raise HTTPException(404, "No such question.")
    return assistant.evaluate(a.role, a.index, a.answer)


@app.post("/api/contact")
def send_message(m: Contact, request: Request):
    now = time.time()
    who = request.client.host if request.client else "?"
    contact_times[:] = [(c, t) for c, t in contact_times if now - t < 60]
    if sum(c == who for c, _ in contact_times) >= 3 or len(contact_times) >= 30:
        raise HTTPException(429, "Too many messages. Try again in a minute.")
    contact_times.append((who, now))
    core.add_message(m.name, m.email, m.message)
    return {"ok": True}


@app.get("/api/contact")
def read_messages(s=Depends(teacher)):
    return core.messages().to_dict("records")


@app.get("/api/followups")
def list_followups(s=Depends(session)):
    log = core.followups(batch=store["batch"])
    if s["role"] == "student":
        log = log[log.student == s["student"]]
    return log.to_dict("records")


@app.post("/api/followups")
def new_followup(f: Followup, s=Depends(teacher)):
    if f.student not in set(store["data"].student):
        raise HTTPException(404, "No such student in the current class.")
    core.add_followup(f.student, f.mentor, f.note, f.due, batch=store["batch"])
    return {"ok": True}


@app.post("/api/followups/{fid}/done")
def done(fid: int, s=Depends(teacher)):
    core.close_followup(fid)
    return {"ok": True}


@app.get("/api/models")
def models(s=Depends(teacher)):
    return {"name": bundle["name"], "table": bundle["table"].to_dict("records"),
            "matrix": bundle["matrix"].tolist(), "checks": bundle["checks"], "groups": bundle["groups"]}


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"),
                           html=True))

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
