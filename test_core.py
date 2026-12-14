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


def test_rules_are_independent_of_the_model():
    assert core.rule_flags(GOOD) == []
    flags = core.rule_flags(WEAK)
    assert any("semester 2" in f for f in flags) and any("Tuition" in f for f in flags)
    assert core.rule_flags({**GOOD, "sem2_enrolled": 0, "sem2_approved": 0})[0].startswith("Not enrolled")


def test_agreement_and_change():
    assert core.agreement("High", 3).startswith("Model and rules agree")
    assert core.agreement("High", 0).startswith("Model flags")
    assert core.agreement("Low", 2).startswith("Rules flag")
    assert core.change({"risk_level": "High", "risk_percent": 80}, {"risk_level": "Low", "risk_percent": 10}) == "New flag"
    assert core.change({"risk_level": "High", "risk_percent": 80}, {"risk_level": "High", "risk_percent": 60}) == "Rising"
    assert core.change({"risk_level": "Low", "risk_percent": 5}, None) == ""


def test_followups_belong_to_one_class(tmp_path):
    db = str(tmp_path / "t.db")
    core.add_followup("S1", "M", "n", "2026-12-20", db, batch=1)
    assert len(core.followups(db, batch=1)) == 1 and core.followups(db, batch=2).empty


def test_roster_persists_and_versions(tmp_path):
    db = str(tmp_path / "t.db")
    data = core.sample_class(10)
    assert core.save_roster(data, db) == 1 and core.save_roster(data, db) == 2
    assert core.latest_batch(db) == 2 and len(core.load_roster(1, db)) == 10 and core.load_roster(3, db) is None


def test_fairness_table_covers_everyone():
    assert sum(g["Students"] for g in B["groups"]) == 885  # the whole test split
    assert 0.7 < B["summary"]["recall"] < 0.95
