# 🎓 EduGuard AI
### AI-Powered Student Early Warning & Success Guidance Platform

<p align="center">
  <strong>Spot the struggle before it becomes a dropout.</strong>
</p>

<p align="center">
  An intelligent student-support platform that identifies potential dropout risks, explains contributing factors, and helps mentors take timely action.
</p>

<p align="center">
  <a href="https://eduguard-ai-c0wk.onrender.com/">🌐 Live Demo</a> •
  <a href="https://github.com/Siva1560/EduGuard-AI">💻 GitHub Repository</a>
</p>

---

## 📌 Overview

EduGuard AI is an AI-powered educational support platform developed for **SVC Buildathon 2026 – Problem Statement 01: AI-Powered Education & Career Intelligence Platform**.

The platform analyzes students' academic performance and selected financial indicators to estimate potential dropout risk. Instead of treating predictions as final decisions, EduGuard AI combines machine-learning predictions, transparent rule-based checks, and human mentor reviews.

Its goal is simple: identify students who may need support, understand why they may be struggling, and help educators take meaningful action before problems become worse.

## 🎯 Problem Statement

Educational institutions may struggle to identify students who are at risk of dropping out early.

Traditional academic monitoring often focuses on marks and attendance without providing sufficient insight into contributing factors or actionable support plans.

EduGuard AI addresses this challenge through:

- Early identification of potential dropout risk.
- Explainable academic risk indicators.
- Personalized four-week improvement plans.
- Teacher-led student monitoring.
- Career guidance and interview preparation.
- Follow-up tracking for continuous support.

## 💡 Proposed Solution

EduGuard AI follows a human-in-the-loop approach.

1. Teachers upload student academic records using a CSV file.
2. The machine-learning model estimates dropout risk.
3. Rule-based checks identify understandable academic and financial warning signs.
4. The platform explains contributing factors.
5. Teachers review, confirm, or dismiss risk flags with reasons.
6. Students receive guidance and improvement plans.
7. Mentors record follow-up actions and review dates.

**Important:** The system supports educational decisions. It does not automatically decide a student's academic future.

## ✨ Key Features

### 1. Early Warning System
- Predicts potential student dropout risk.
- Categorizes students into risk levels.
- Displays class-level risk information.
- Identifies newly flagged students after updated uploads.

### 2. Explainable AI
- Displays factors contributing to risk estimates.
- Shows model predictions alongside transparent rule-based checks.
- Highlights disagreements between model and rules.
- Helps mentors understand why a student needs attention.

### 3. Student Dashboard
- Individual risk information.
- Academic performance insights.
- Personalized four-week improvement plan.
- Career self-assessment.
- Mentor chat for common academic concerns.
- Mock interview practice.

### 4. Teacher Dashboard
- Class-level student monitoring.
- CSV upload and class export.
- Student-level risk analysis.
- Mentor confirmation and dismissal decisions.
- Follow-up notes and review dates.
- Individual PDF reports.

### 5. What-If Risk Simulator
Allows users to explore how changes in academic inputs may affect estimated risk.

### 6. Career Guidance
Provides rule-based career recommendations based on self-assessed mathematics, programming, and communication skills.

### 7. Mentor Chat
Uses TF-IDF-based intent matching to respond to common questions about academic risk, study plans, examinations, fees, and time management.

### 8. Mock Interview
Provides role-specific interview questions and keyword-based feedback for Software Developer, Data Analyst, and Business Analyst roles.

### 9. Model Comparison and Fairness Analysis
- Compares multiple machine-learning models.
- Displays performance metrics.
- Includes age-group performance analysis.

## 🧠 AI & Machine Learning

EduGuard AI uses supervised machine learning to estimate student dropout risk.

### Models Evaluated

- Logistic Regression
- Random Forest
- Gradient Boosting

The models are compared using five-fold stratified cross-validation and ROC-AUC. The final model is selected based on cross-validation ROC-AUC.

### Evaluation

The dataset is split into training and testing sets using stratified sampling (80:20).

The deployed application reports the following held-out test results:

| Metric | Result |
|---|---:|
| Dropout Recall | Approximately 80% |
| Dropout Precision | Approximately 71% |

These results mean the model identifies approximately four out of five dropout cases in the test data, while approximately 29% of its dropout flags are false positives.

A prediction is an estimate, not a guarantee of a student's future outcome.

### Explainability

The application uses feature contributions relative to typical student values to help explain risk estimates.

It also applies independent rule-based checks, including:
- Low semester pass rates.
- Declining academic performance.
- Unpaid tuition fees.
- Outstanding student debt.
- Changes in academic progress.

## 🏗️ System Architecture

```text
             STUDENT / TEACHER
                    |
                    v
          HTML / CSS / JavaScript
                    |
                    v
              FastAPI Backend
                    |
          +---------+---------+
          |                   |
          v                   v
    ML Prediction       Rule-Based Checks
          |                   |
          +---------+---------+
                    |
                    v
            Explainable Analysis
                    |
                    v
             Mentor Review
                    |
          +---------+---------+
          |                   |
          v                   v
    Student Guidance    Follow-up Tracking
          |                   |
          +---------+---------+
                    |
                    v
                SQLite DB
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| PDF Generation | FPDF2 |
| Model Evaluation | ROC-AUC, Precision, Recall, Accuracy |
| Testing | Pytest |
| Deployment | Render |

## 📊 Dataset Information

The project uses the publicly available **Predict Students' Dropout and Academic Success** dataset.

**Source:** UCI Machine Learning Repository – Dataset 697

https://archive.ics.uci.edu/dataset/697

- Original dataset: 4,424 student records.
- Source institution: One higher-education institution.
- License: CC BY 4.0.
- Selected input features: 11 out of the original 36 features.
- Target: Dropout versus non-dropout.

The selected features include admission grade, age at enrolment, semester performance, tuition status, debt status, and scholarship status.

Sensitive demographic attributes such as gender, nationality, and family background are excluded from the model inputs.

## ⚙️ Installation & Local Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- pip.

### 1. Clone the Repository

```bash
git clone https://github.com/Siva1560/EduGuard-AI.git
cd EduGuard-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and configure your credentials.

Example:

```env
ADMIN_USER=teacher
ADMIN_PASSWORD=your-strong-password
SECRET_KEY=your-random-secret-key
```

### 4. Run the Application

```bash
python app.py
```

### 5. Open in Browser

```text
http://127.0.0.1:8000
```

The teacher login credentials are printed in the terminal if an administrator password is not configured.

Student IDs and access codes can be obtained through the teacher's student analysis page.

## 🚀 Deployment

EduGuard AI is deployed on Render.

**Live Application:**  
https://eduguard-ai-c0wk.onrender.com/

For a Render deployment:

**Build Command**
```bash
pip install -r requirements.txt
```

**Start Command**
```bash
python app.py
```

Configure the required environment variables:

- `HOST=0.0.0.0`
- `SECURE_COOKIE=1`
- `ADMIN_PASSWORD`
- `SECRET_KEY`
- `DB_PATH` (point to a persistent disk location)

**Important:** Configure persistent storage for SQLite if uploaded student records, mentor follow-ups, and review decisions must survive redeployments.

## 🧪 Testing

Run the test suite using:

```bash
pip install pytest
pytest
```

The project includes tests for core prediction functionality and API behaviour.

## ⚠️ Limitations & Responsible AI

- The model is trained using data from one institution. Performance may differ when applied to other institutions.
- The target is historical dropout status, not a guaranteed prediction of future student behaviour.
- The model uses academic information from two semesters, so it is not a fully first-semester early-warning model.
- Some students may be incorrectly flagged. Every prediction requires human interpretation.
- Career recommendations and four-week study plans use rule-based logic rather than a trained recommendation model.
- Mentor chat uses TF-IDF intent matching; mock interview feedback uses keyword-based evaluation.
- The current application is a prototype and requires further security, privacy, and institutional validation before real-world student-data deployment.

**Our principle: AI should help educators understand students, not make decisions about them.**

## 🔮 Future Enhancements

- First-semester early-warning prediction.
- Integration with institutional student information systems.
- Improved personalized learning recommendations.
- Multilingual student support.
- More extensive model validation across institutions.
- Enhanced accessibility and mobile experience.
- Stronger authentication and privacy controls.

## 👩‍💻 Project Information

**Project:** EduGuard AI  
**Event:** SVC Buildathon 2026  
**Category:** AI-Powered Education & Career Intelligence Platform  
**Developer:** Sivaranjani Eswaran

## 📄 License & Attribution

The original student dataset is provided by the UCI Machine Learning Repository under the CC BY 4.0 license.

Dataset citation:

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.

---

<p align="center">
  <strong>EduGuard AI – Every student deserves an opportunity to succeed. 🎓</strong>
</p>
