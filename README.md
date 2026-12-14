# EduGuard AI
Early warning and guidance system for student success (SVC Buildathon 2026, Problem Statement 01).

## How it works: AI assists, people decide
Each student gets three separate opinions: (1) a model trained on real data, (2) plain rules anyone can check
(for example "passed fewer than half of the units"), and (3) the mentor's own Confirm or Dismiss decision, saved with a reason.
When the model and the rules disagree, the app says so, because that is where a human should look closest.
Nothing is automated: no grade, penalty or message is ever sent because of a score.

## Features
Public home page with contact form, teacher and student logins, class dashboard, explained dropout-risk prediction, what-if simulator,
4-week study plan, PDF report, mentor follow-ups, career self-assessment,
mentor chat (TF-IDF intent matching), mock interview practice (keyword rubric), model comparison, CSV upload,
rule-based checks next to the model, mentor review decisions, "what changed since the last upload", class CSV export,
age-group fairness check, and a class that is saved in SQLite so it survives a restart.

## Run
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:8000. The teacher username and password are printed in the terminal.
A student's ID and access code are shown on the teacher's "Student analysis" page.
To keep passwords and codes fixed, copy `.env.example` to `.env` and edit it.

## Deploy (Render)
Build command: `pip install -r requirements.txt`. Start command: `python app.py`.
Set environment variables: `HOST=0.0.0.0`, `SECURE_COOKIE=1`, `ADMIN_PASSWORD`, `SECRET_KEY`.
Set `DB_PATH` to a file on a persistent disk (for example `/var/data/eduguard.db`), otherwise Render erases the saved class,
follow-ups and decisions on every deploy.

## Tests
    pip install pytest && pytest

## Stack
HTML, CSS, JavaScript, Python, FastAPI, scikit-learn, SQLite. API docs: /docs

## Dataset
Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021). Predict Students' Dropout and
Academic Success. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/697
Licensed CC BY 4.0. Changes: 11 of 36 features used and renamed; target reduced to dropout vs. not.

`sample_class.csv` shows the upload format (rows come from the test split).

## Test results (data the model never trained on)
Recall about 80%, precision about 71%: it catches 4 in 5 dropouts, and about 1 in 3 flags is a false alarm.
That is why a flag means "have a conversation", not "this student will drop out". Model lab also shows results by age group.

## Limits
Dropout is the label, so students still enrolled count as "not dropout".
Data comes from one institution, so results may differ elsewhere. The model uses two semesters of
results and money-related fields. Career matching and study plans are rule-based. Runs over local
HTTP: add HTTPS and proper user accounts before real use.
