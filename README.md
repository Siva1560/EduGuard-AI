# EduGuard AI
Early warning and guidance system for student success (SVC Buildathon 2026, Problem Statement 01).

## Features
Public home page with contact form, teacher and student logins, class dashboard, explained dropout-risk prediction, what-if simulator,
4-week study plan, PDF report, mentor follow-ups, career self-assessment,
mentor chat (TF-IDF intent matching), mock interview practice (keyword rubric), model comparison, CSV upload.

## Run
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:8000. The teacher username and password are printed in the terminal.
A student's ID and access code are shown on the teacher's "Student analysis" page.
To keep passwords and codes fixed, copy `.env.example` to `.env` and edit it.

## Deploy (Render)
Build command: `pip install -r requirements.txt`. Start command: `python app.py`.
Set environment variables: `HOST=0.0.0.0`, `SECURE_COOKIE=1`, `ADMIN_PASSWORD`, `SECRET_KEY`.

## Tests
    pip install pytest && pytest

## Stack
HTML, CSS, JavaScript, Python, FastAPI, scikit-learn, SQLite. API docs: /docs

## Dataset
Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021). Predict Students' Dropout and
Academic Success. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/697
Licensed CC BY 4.0. Changes: 11 of 36 features used and renamed; target reduced to dropout vs. not.

`sample_class.csv` shows the upload format (rows come from the test split).

## Limits
Data comes from one institution, so results may differ elsewhere. The model uses two semesters of
results and money-related fields. Career matching and study plans are rule-based. Runs over local
HTTP: add HTTPS and proper user accounts before real use.
