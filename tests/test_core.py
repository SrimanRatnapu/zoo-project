import json
import random
from datetime import date

import pytest

from zookeepers import alerts, ask, check, db, life, notes, spec


@pytest.fixture(scope="module")
def world():
    first = date(2027, 1, 1)
    problems = [life.Problem("C3", "limp", date(2027, 1, 27), 4)]
    troop, problems, records, _ = life.simulate(days=32, seed=5, first=first, problems=problems)
    con = db.connect()
    db.add_chimps(con, troop)
    db.add_records(con, records)
    db.build_events(con)
    return con, records


def test_records_follow_the_rules(world):
    _, records = world
    for r in records[::50]:
        r.validate()
        assert not notes.note_problems(r.note, details=r.details, near=r.near, known_ids={f"C{i}" for i in range(1, 7)})


def test_one_record_per_chimp_per_minute(world):
    _, records = world
    keys = [(r.chimp_id, r.start) for r in records]
    assert len(keys) == len(set(keys))


def test_bad_records_are_refused():
    base = dict(chimp_id="C1", camera_id="cam1", start="2027-01-01T10:00:00", end="2027-01-01T10:00:10",
                behavior="walking", visibility="clear", note="Walks.")
    spec.Record(**base).validate()
    for change in ({"behavior": "flying"}, {"behavior": "resting", "details": ["limping"]}, {"visibility": "hidden"},
                   {"near": ["C1"]}, {"end": base["start"]}, {"note": " "}):
        with pytest.raises(ValueError):
            spec.Record(**{**base, **change}).validate()


def test_notes_that_guess_are_rejected():
    assert notes.note_problems("Sits alone because it is sad.")
    assert notes.note_problems("Walks, limping on the left hand.")
    assert notes.note_problems("Grooms C2.", known_ids={"C2"})
    rng = random.Random(0)
    for b in spec.LABELS:
        assert notes.make_note(b, "tree", rng, "C2")


def test_planted_limp_is_found_and_explained(world):
    con, _ = world
    found = [a for a in check.find_alerts(con) if a.chimp_id == "C3" and a.first_day in ("2027-01-27", "2027-01-28")]
    assert found and "limping" in found[0].signals
    d = alerts.describe(con, found[0])
    assert d["title"] == "Juno may be limping" and d["record_ids"]


def test_keeper_status_survives_a_rerun(world):
    con, _ = world
    found = check.find_alerts(con)
    alerts.save_alerts(con, found)
    con.execute("UPDATE alerts SET status='checked'")
    alerts.save_alerts(con, found)
    assert {r["status"] for r in con.execute("SELECT status FROM alerts")} == {"checked"}


def test_correction_keeps_the_first_answer(world):
    con, _ = world
    r = con.execute("SELECT id, behavior FROM records WHERE behavior='resting' LIMIT 1").fetchone()
    db.correct_record(con, r["id"], "sleeping")
    db.correct_record(con, r["id"], "eating")
    got = con.execute("SELECT behavior, corrected_from FROM records WHERE id=?", (r["id"],)).fetchone()
    assert tuple(got) == ("eating", "resting")
    with pytest.raises(ValueError):
        db.correct_record(con, r["id"], "flying")


def test_question_sql_cannot_write(world):
    con, _ = world
    n = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    for bad in ("DELETE FROM records", "ATTACH 'x.db' AS x", "PRAGMA writable_schema=1", "SELECT load_extension('x')", "SELECT 1; DROP TABLE records"):
        assert "error" in ask.run_sql(con, bad)
    assert con.execute("SELECT COUNT(*) FROM records").fetchone()[0] == n
    assert ask.run_sql(con, "SELECT COUNT(*) FROM records")["rows"] == [[n]]


def test_ask_runs_tools_and_cites(world):
    con, _ = world

    class Fake:
        def chat(self, messages, tools=None):
            if messages[-1]["role"] != "tool":
                return {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "query", "arguments": json.dumps({"sql": "SELECT MIN(id) FROM records"})}}]}
            i = json.loads(messages[-1]["content"])["rows"][0][0]
            return {"role": "assistant", "content": f"It rested. [rec {i}]"}

    out = ask.ask(con, "What did Juno do?", Fake())
    assert out["answer"] == "It rested." and len(out["records"]) == 1
    assert "No language model" in ask.ask(con, "hello there", None)["answer"]
