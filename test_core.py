import pandas as pd

import core

B = core.train()
GOOD = dict(zip(core.COLS, [150, 19, 6, 6, 15, 6, 6, 15, 1, 0, 1]))
WEAK = dict(zip(core.COLS, [100, 30, 6, 0, 0, 6, 0, 0, 0, 1, 0]))


def test_weak_student_scores_higher():
    p = core.predict(B, pd.DataFrame([GOOD, WEAK])).risk_percent
    assert p[1] > p[0]


def test_plan_and_report():
    assert len(core.study_plan(B, WEAK)) == 4
    assert core.pdf_report(B, "Test", WEAK).startswith(b"%PDF")


def test_validation():
    data = core.sample_class()
    assert core.check_csv(data) is None
    assert core.check_csv(data.drop(columns="age"))
    assert core.check_csv(data.assign(sem1_approved=30.0, sem1_enrolled=1.0))


def test_followups(tmp_path):
    db = str(tmp_path / "t.db")
    core.add_followup("S1", "M", "n", "2026-12-20", db)
    core.close_followup(1, db)
    assert core.followups(db).status[0] == "Done"


def test_chat_and_interview():
    import assistant
    assert "14416" in assistant.reply(B, "I want to die", WEAK)
    assert "Week 1" in assistant.reply(B, "how can i improve", WEAK)
    assert "I can help with" in assistant.reply(B, "zzzz qqqq", WEAK)
    good = assistant.evaluate("Data Analyst", 0, "I check why, then drop rows or fill with the median")
    assert good["score"] > assistant.evaluate("Data Analyst", 0, "")["score"] == 0


def test_distress_phrases():
    import assistant
    for text in ["I feel like ending my life", "i want to die", "I wish I was dead", "kms",
                 "I keep hurting myself", "I don't want to live", "there is no point in living",
                 "i cant take this anymore", "thinking of suicide", "I want to take my own life"]:
        assert assistant.reply(B, text, WEAK) == assistant.SUPPORT, text
    for text in ["how can i improve", "exam tips", "i failed a unit"]:
        assert assistant.reply(B, text, WEAK) != assistant.SUPPORT, text
