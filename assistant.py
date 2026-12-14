"""Mentor chat (TF-IDF intent matching) and mock interview (keyword rubric). No external API."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import core

EXAMPLES = {
    "risk": ["what is my risk", "am i going to fail", "will i drop out", "how am i doing", "my risk level"],
    "why": ["why is my risk high", "what is the reason", "which factor affects me", "what is wrong", "my weak areas"],
    "plan": ["how can i improve", "what should i do", "give me a study plan", "how to reduce my risk", "help me study"],
    "exam": ["how to prepare for exams", "i failed a unit", "how to pass", "exam tips", "revision"],
    "fees": ["i cannot pay fees", "tuition problem", "money problem", "scholarship", "i have debt"],
    "time": ["i have no time", "time management", "how to make a timetable", "i keep procrastinating"],
}
_PAIRS = [(intent, text) for intent, texts in EXAMPLES.items() for text in texts]
_VECTOR = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
_MATRIX = _VECTOR.fit_transform([text for _, text in _PAIRS])

# A safety net only: it cannot catch every way of saying this.
DISTRESS = re.compile(
    r"suicid|self.?harm|\bkms\b|\b(kill|killing|hurt|hurting|harm|harming|cut|cutting)\s+(myself|me)\b|"
    r"\b(end|ending|take|taking)\s+(my\s+(own\s+)?life|it all)\b|\b(want|wish|going)\s+(to\s+|i\s+(was|were)\s+)?"
    r"(die|dead|disappear)\b|wanna die|no (reason|point)\s+(to|in)\s+liv|(don'?t|do not) want to (live|be alive|exist)|"
    r"can'?t (go on|take (it|this) any ?more)|better off (without me|dead)|life is not worth|not worth living", re.I)
SUPPORT = ("I'm really glad you said something, and you don't have to handle this alone. Please talk to "
           "someone now: a person you trust, your college counsellor, or Tele-MANAS on 14416 (free, India). "
           "If you are in immediate danger, call 112. Your marks can wait; you matter more.")


def reply(bundle, message, row):
    if DISTRESS.search(message):
        return SUPPORT
    scores = cosine_similarity(_VECTOR.transform([message.lower()]), _MATRIX)[0]
    best = scores.argmax()
    if scores[best] < 0.25:
        return "I can help with your risk, the reasons behind it, a study plan, exams, fees or time management."
    intent = _PAIRS[best][0]
    r = core.predict(bundle, core.pd.DataFrame([row])).iloc[0]
    if intent == "risk":
        return (f"The model estimates {r.risk_level.lower()} dropout risk ({r.risk_percent}%). "
                "It is an estimate, not a decision about you, and support can change things.")
    why = core.explain(bundle, row)
    if intent == "why":
        top = [core.FEATURES[c][0] for c, v in why.items() if v > 0.1][:3]
        text = ("The biggest factors are: " + "; ".join(top) + ".") if top else \
            "No factor stands out compared with a typical student."
        flags = core.rule_flags(row)
        return text + (" Simple checks also found: " + "; ".join(flags) + "." if flags else "")
    if intent == "plan":
        plan = core.study_plan(bundle, row)
        return " | ".join(f"{w}: {a}" for w, a in plan) if plan else "Keep your current routine."
    return {
        "exam": "List the units you need to pass, solve past papers under time limits, and ask a tutor about mistakes.",
        "fees": "Speak to the accounts office early about instalments, and ask student services about scholarships.",
        "time": "Pick three tasks a day, study in 45-minute blocks, and keep your phone in another room.",
    }[intent]


# role: [(question, {key point: words that show it})]
QUESTIONS = {
    "Software Developer": [
        ("What is the difference between a list and a dictionary?",
         {"order or index": "order index position", "key-value pairs": "key value", "lookup speed": "fast lookup speed constant o(1) search"}),
        ("How do you find and fix a bug?",
         {"reproduce it": "reproduce replicate", "read logs or debug": "log debug breakpoint trace error", "test the fix": "test verify"}),
        ("Explain a project you built.",
         {"the problem": "problem need goal", "your role": "i built my role developed designed", "the result": "result outcome users accuracy improved"}),
    ],
    "Data Analyst": [
        ("How do you handle missing values?",
         {"check why": "why reason pattern", "remove rows": "remove drop delete", "fill them": "fill impute mean median mode"}),
        ("When is the median better than the mean?",
         {"outliers": "outlier extreme", "skewed data": "skew", "example": "example salary income price"}),
        ("How would you explain a finding to a non-technical person?",
         {"simple words": "simple plain easy", "visuals": "chart graph visual", "action": "action decision recommend"}),
    ],
    "Business Analyst": [
        ("How do you gather requirements?",
         {"talk to stakeholders": "stakeholder user client interview meeting", "document": "document write record", "confirm": "confirm validate review sign"}),
        ("What would you do if two stakeholders disagree?",
         {"listen": "listen understand", "use facts": "data fact evidence goal", "agree a priority": "priority agree compromise decide"}),
        ("Why do you want this role?",
         {"interest": "interest enjoy like passion", "skills": "skill communication analysis", "growth": "learn grow career"}),
    ],
}


def evaluate(role, index, answer):
    _, points = QUESTIONS[role][index]
    text = answer.lower()
    hit = [name for name, words in points.items()
           if any(re.search(r"\b" + re.escape(w), text) for w in words.split())]
    length = min(len(text.split()) / 40, 1)
    score = round(7 * len(hit) / len(points) + 3 * length) if text.split() else 0
    return {"score": score, "covered": hit, "missing": [p for p in points if p not in hit],
            "tip": "Add an example and more detail." if length < 1 else "Good length. Keep it structured."}
