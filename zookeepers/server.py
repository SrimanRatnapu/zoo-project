"""The zookeeper app. Run: ZK_DB=data/demo.db uvicorn zookeepers.server:app

There is no sign-in yet, so keep it on your own computer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import ask as ask_mod
from . import check, db
from .llm import LLM
from .spec import GROUPS, LABELS

DB = os.getenv("ZK_DB", "data/demo.db")
app = FastAPI(title="Zookeepers.AI", docs_url=None, redoc_url=None)


def rows(sql: str, args=()) -> list[dict]:
    con = db.connect(DB, readonly=True)
    try:
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.close()


def _alert(a: dict) -> dict:
    return {**a, "signals": json.loads(a["signals"]), "record_ids": json.loads(a["record_ids"])}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "app.html")


@app.get("/api/setup")
def setup():
    span = rows("SELECT MIN(day) a, MAX(day) b FROM records")[0]
    return {"chimps": rows("SELECT * FROM chimps ORDER BY id"), "first_day": span["a"], "last_day": span["b"],
            "groups": GROUPS, "labels": LABELS, "llm": LLM.from_env() is not None}


@app.get("/api/day/{day}")
def one_day(day: str):
    alerts = [_alert(a) for a in rows("SELECT * FROM alerts WHERE ? BETWEEN first_day AND last_day ORDER BY severity DESC", (day,))]
    return {"alerts": alerts, "events": rows("SELECT chimp_id,start,end,behavior,location,n FROM events WHERE day=? ORDER BY chimp_id,start", (day,))}


@app.get("/api/chimp/{chimp_id}")
def one_chimp(chimp_id: str):
    con = db.connect(DB, readonly=True)
    try:
        chimps, days, feats = check.daily_features(con)
    finally:
        con.close()
    if chimp_id not in chimps:
        raise HTTPException(404, "No chimp with that id.")
    i = chimps.index(chimp_id)
    series = {f: [None if v != v else round(float(v), 4) for v in feats[f][i]] for f in feats}
    return {"days": days, "series": series, "labels": {f: v[2] for f, v in check.FEATURES.items()},
            "alerts": [_alert(a) for a in rows("SELECT * FROM alerts WHERE chimp_id=? ORDER BY first_day DESC", (chimp_id,))]}


@app.get("/api/records")
def records(chimp: str = "", behavior: str = "", day: str = "", text: str = "", ids: str = "", offset: int = Query(0, ge=0)):
    where, args = [], []
    for col, v in (("chimp_id", chimp), ("behavior", behavior), ("day", day)):
        if v:
            where.append(f"{col}=?")
            args.append(v)
    if text:
        where.append("note LIKE ? ESCAPE '\\'")
        args.append("%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    if ids:
        wanted = [int(x) for x in ids.split(",") if x.isdigit()][:50]
        where.append(f"id IN ({','.join('?' * len(wanted))})")
        args += wanted
    w = " WHERE " + " AND ".join(where) if where else ""
    total = rows(f"SELECT COUNT(*) n FROM records{w}", args)[0]["n"]
    got = rows(f"SELECT * FROM records{w} ORDER BY start DESC, chimp_id LIMIT 50 OFFSET ?", [*args, offset])
    for r in got:
        r["details"], r["near"] = json.loads(r["details"]), json.loads(r["near"])
    return {"total": total, "records": got}


class Fix(BaseModel):
    behavior: str


@app.post("/api/records/{record_id}/correct")
def correct(record_id: int, fix: Fix):
    con = db.connect(DB)
    try:
        db.correct_record(con, record_id, fix.behavior)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError:
        raise HTTPException(404, "No record with that id.")
    finally:
        con.close()
    return {"ok": True}


class Status(BaseModel):
    status: str = Field(pattern="^(open|checked|false_alarm)$")


@app.post("/api/alerts/{alert_id}/status")
def set_status(alert_id: int, s: Status):
    con = db.connect(DB)
    try:
        n = con.execute("UPDATE alerts SET status=? WHERE id=?", (s.status, alert_id)).rowcount
        con.commit()
    finally:
        con.close()
    if not n:
        raise HTTPException(404, "No alert with that id.")
    return {"ok": True}


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


@app.post("/api/ask")
def ask(q: Question):
    con = db.connect(DB, readonly=True)
    try:
        return ask_mod.ask(con, q.question, LLM.from_env())
    except Exception as e:
        raise HTTPException(502, f"The language model did not answer ({type(e).__name__}). Try again in a minute.")
    finally:
        con.close()
