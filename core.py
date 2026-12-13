"""ML and business logic for EduGuard AI. Trained on real, anonymised data (UCI dataset 697)."""
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fpdf import FPDF
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# column: (label, min, max, default)
FEATURES = {
    "admission_grade": ("Admission grade (0-200)", 0.0, 200.0, 126.0),
    "age": ("Age at enrolment", 15.0, 80.0, 20.0),
    "sem1_enrolled": ("Semester 1: units enrolled", 0.0, 30.0, 6.0),
    "sem1_approved": ("Semester 1: units passed", 0.0, 30.0, 5.0),
    "sem1_grade": ("Semester 1: average grade (0-20)", 0.0, 20.0, 12.0),
    "sem2_enrolled": ("Semester 2: units enrolled", 0.0, 30.0, 6.0),
    "sem2_approved": ("Semester 2: units passed", 0.0, 30.0, 5.0),
    "sem2_grade": ("Semester 2: average grade (0-20)", 0.0, 20.0, 12.0),
    "tuition_paid": ("Tuition fees up to date (1 = yes)", 0.0, 1.0, 1.0),
    "debtor": ("Has a debt (1 = yes)", 0.0, 1.0, 0.0),
    "scholarship": ("Scholarship holder (1 = yes)", 0.0, 1.0, 0.0),
}
COLS = list(FEATURES)
FLAG = 0.5  # Medium or High risk counts as flagged
MONEY = ["tuition_paid", "debtor", "scholarship"]
DATA = Path(__file__).with_name("data") / "data.csv"

# dataset column -> our column. Gender, nationality, family background etc. are left out on purpose.
SOURCE = {
    "Admission grade": "admission_grade", "Age at enrollment": "age",
    "Curricular units 1st sem (enrolled)": "sem1_enrolled",
    "Curricular units 1st sem (approved)": "sem1_approved",
    "Curricular units 1st sem (grade)": "sem1_grade",
    "Curricular units 2nd sem (enrolled)": "sem2_enrolled",
    "Curricular units 2nd sem (approved)": "sem2_approved",
    "Curricular units 2nd sem (grade)": "sem2_grade",
    "Tuition fees up to date": "tuition_paid", "Debtor": "debtor",
    "Scholarship holder": "scholarship",
}

ADVICE = {
    "admission_grade": "Join a foundation revision group for first-year subjects",
    "age": "Agree a study timetable that fits work and family duties",
    "sem1_enrolled": "Review the course load with an academic advisor",
    "sem1_approved": "Make a plan to clear first-semester units still pending",
    "sem1_grade": "Revisit weak first-semester topics with a tutor",
    "sem2_enrolled": "Choose a manageable number of units with an advisor",
    "sem2_approved": "List failed units and book the next exam attempt",
    "sem2_grade": "Solve past papers for the two weakest units",
    "tuition_paid": "Meet the accounts office about fee instalments",
    "debtor": "Ask student services about financial support",
    "scholarship": "Check which scholarships are open for application",
}

# career: subject weights (rule-based self-assessment, not learned from data)
CAREERS = {
    "Software Developer": {"programming": .6, "maths": .25, "communication": .15},
    "Data Analyst": {"maths": .5, "programming": .3, "communication": .2},
    "Business Analyst": {"communication": .5, "maths": .35, "programming": .15},
    "QA Engineer": {"programming": .45, "communication": .35, "maths": .2},
    "Technical Support": {"communication": .6, "programming": .3, "maths": .1},
}


def load_data():
    """UCI dataset 697 (CC BY 4.0). at_risk = the student dropped out."""
    raw = pd.read_csv(DATA, sep=";")
    raw.columns = raw.columns.str.strip()
    df = raw[list(SOURCE)].rename(columns=SOURCE).astype(float)
    df["at_risk"] = (raw["Target"] == "Dropout").astype(int)
    return df


def _split():
    df = load_data()
    return train_test_split(df[COLS], df.at_risk, test_size=0.2, random_state=1,
                            stratify=df.at_risk)


def sample_class(n=80):
    """Real, anonymous students from the test split, which the model never trained on."""
    df = _split()[1].head(n).reset_index(drop=True)
    df.insert(0, "student", [f"S{i:03d}" for i in range(1, len(df) + 1)])
    df.insert(1, "section", [("A", "B", "C", "D")[i % 4] for i in range(len(df))])
    return df


def train():
    """Choose among three models by cross-validated ROC AUC on the training split only."""
    x_tr, x_te, y_tr, y_te = _split()
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=1),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=1)
    rows, fitted = [], {}
    for name, model in models.items():
        cv = cross_val_score(model, x_tr, y_tr, cv=folds, scoring="roc_auc").mean()
        fitted[name] = model.fit(x_tr, y_tr)
        p = model.predict_proba(x_te)[:, 1]
        flag = p >= FLAG
        rows.append({"Model": name, "CV ROC AUC": cv, "Test ROC AUC": roc_auc_score(y_te, p),
                     "Accuracy": accuracy_score(y_te, flag),
                     "Precision": precision_score(y_te, flag), "Recall": recall_score(y_te, flag)})
    table = pd.DataFrame(rows).round(3)
    best = table.loc[table["CV ROC AUC"].idxmax(), "Model"]
    matrix = confusion_matrix(y_te, fitted[best].predict_proba(x_te)[:, 1] >= FLAG)

    checks = []  # how much the score depends on money fields and on late information
    for label, cols in [("All inputs", COLS),
                        ("Without money fields", [c for c in COLS if c not in MONEY]),
                        ("Before semester 2", [c for c in COLS if not c.startswith("sem2")])]:
        m = clone(fitted[best]).fit(x_tr[cols], y_tr)
        p = m.predict_proba(x_te[cols])[:, 1]
        checks.append({"Inputs used": label, "Test ROC AUC": round(roc_auc_score(y_te, p), 3),
                       "Recall": round(recall_score(y_te, p >= FLAG), 3),
                       "Precision": round(precision_score(y_te, p >= FLAG), 3)})
    return {"model": fitted[best], "name": best, "table": table, "matrix": matrix,
            "checks": checks, "typical": x_tr.median()}


def check_csv(df):
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        return "Missing columns: " + ", ".join(missing)
    if df.empty:
        return "The file has no rows."
    for c, (_, low, high, _) in FEATURES.items():
        if not pd.to_numeric(df[c], errors="coerce").between(low, high).all():
            return f"Column '{c}' needs numbers from {low:g} to {high:g} in every row."
    for sem in ("sem1", "sem2"):
        if (df[f"{sem}_approved"].astype(float) > df[f"{sem}_enrolled"].astype(float)).any():
            return f"{sem}_approved cannot be more than {sem}_enrolled."
    if "student" in df and df["student"].astype(str).duplicated().any():
        return "Each student ID must appear only once."
    return None


def level(p):
    return "High" if p >= 0.6 else "Medium" if p >= FLAG else "Low"


def predict(bundle, df):
    out = df.copy()
    p = bundle["model"].predict_proba(df[COLS].astype(float))[:, 1]
    out["risk_percent"] = (p * 100).round(1)
    out["risk_level"] = [level(v) for v in p]
    return out


def explain(bundle, row):
    """Impact of each value against a typical one, in log-odds (+ = raises risk).
    Log-odds keeps factors visible even when risk is close to 0% or 100%."""
    variants = [dict(row)] + [{**row, c: bundle["typical"][c]} for c in COLS]
    p = bundle["model"].predict_proba(pd.DataFrame(variants)[COLS])[:, 1]
    p = p.clip(1e-6, 1 - 1e-6)
    odds = np.log(p / (1 - p))
    return pd.Series(odds[0] - odds[1:], index=COLS).sort_values(ascending=False)


def study_plan(bundle, row):
    """Four weeks, strongest risk factors first. Returns a list of (week, action)."""
    weak = [c for c, v in explain(bundle, row).items() if v > 0.1][:4]
    if not weak:
        return []
    return [(f"Week {i + 1}", ADVICE[weak[i % len(weak)]]) for i in range(4)]


def careers(row):
    scores = {name: round(sum(row[s] * w for s, w in weights.items()), 1)
              for name, weights in CAREERS.items()}
    return pd.Series(scores).sort_values(ascending=False).head(3)


def pdf_report(bundle, student, row):
    r = predict(bundle, pd.DataFrame([row])).iloc[0]
    clean = lambda s: str(s).encode("latin-1", "replace").decode("latin-1")
    pdf = FPDF()
    pdf.add_page()

    def line(text, size=11, bold=""):
        pdf.set_font("Helvetica", bold, size)
        pdf.multi_cell(0, 7, clean(text), new_x="LMARGIN", new_y="NEXT")

    line(f"EduGuard AI report: {student}", 16, "B")
    line(f"Date: {date.today():%d %b %Y}")
    line(f"Risk: {r.risk_level} ({r.risk_percent}%)", 13, "B")
    line("Inputs", 13, "B")
    for c, (label, *_) in FEATURES.items():
        line(f"{label}: {row[c]:g}")
    line("4-week plan", 13, "B")
    for week, action in study_plan(bundle, row) or [("All weeks", "Keep the current routine")]:
        line(f"{week}: {action}")
    line("Estimate of dropout risk from a public dataset. For guidance only.", 9)
    return bytes(pdf.output())


def _db(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS followups(id INTEGER PRIMARY KEY, student TEXT, "
                "mentor TEXT, note TEXT, due TEXT, status TEXT)")
    return con


def add_followup(student, mentor, note, due, path="eduguard.db"):
    con = _db(path)
    with con:
        con.execute("INSERT INTO followups(student,mentor,note,due,status) VALUES(?,?,?,?,'Open')",
                    (student, mentor, note, str(due)))
    con.close()


def close_followup(fid, path="eduguard.db"):
    con = _db(path)
    with con:
        con.execute("UPDATE followups SET status='Done' WHERE id=?", (int(fid),))
    con.close()


def followups(path="eduguard.db"):
    con = _db(path)
    df = pd.read_sql("SELECT * FROM followups ORDER BY status DESC, due", con)
    con.close()
    return df


def add_message(name, email, message, path="eduguard.db"):
    con = _db(path)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS messages(name TEXT, email TEXT, message TEXT, sent TEXT)")
        con.execute("INSERT INTO messages VALUES(?,?,?,date('now'))", (name, email, message))
    con.close()


def messages(path="eduguard.db"):
    con = _db(path)
    con.execute("CREATE TABLE IF NOT EXISTS messages(name TEXT, email TEXT, message TEXT, sent TEXT)")
    df = pd.read_sql("SELECT * FROM messages ORDER BY rowid DESC", con)
    con.close()
    return df
