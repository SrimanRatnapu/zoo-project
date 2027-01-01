"""SQLite storage for records, joined events, alerts and keeper corrections."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from .spec import LABELS, Record

SCHEMA = """
CREATE TABLE IF NOT EXISTS chimps(id TEXT PRIMARY KEY, name TEXT, sex TEXT, age INTEGER);
CREATE TABLE IF NOT EXISTS records(
  id INTEGER PRIMARY KEY, chimp_id TEXT NOT NULL, camera_id TEXT, day TEXT NOT NULL, start TEXT NOT NULL,
  end TEXT NOT NULL, behavior TEXT NOT NULL, details TEXT NOT NULL, near TEXT NOT NULL, location TEXT,
  visibility TEXT, note TEXT NOT NULL, clip TEXT, model_version TEXT, corrected_from TEXT);
CREATE INDEX IF NOT EXISTS rec_chimp_day ON records(chimp_id, day, start);
CREATE INDEX IF NOT EXISTS rec_day ON records(day);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, chimp_id TEXT, day TEXT, start TEXT, end TEXT, behavior TEXT, location TEXT,
  n INTEGER, first_record INTEGER);
CREATE INDEX IF NOT EXISTS ev_chimp_day ON events(chimp_id, day, start);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY, chimp_id TEXT, first_day TEXT, last_day TEXT, severity REAL,
  signals TEXT, title TEXT, summary TEXT, record_ids TEXT, status TEXT DEFAULT 'open');
"""


def connect(path: str | Path = ":memory:", readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, check_same_thread=False)
    else:
        con = sqlite3.connect(str(path), check_same_thread=False)
        con.executescript(SCHEMA)
    con.row_factory = sqlite3.Row
    return con


def add_chimps(con, chimps) -> None:
    con.executemany("INSERT OR REPLACE INTO chimps VALUES(?,?,?,?)", [(c.id, c.name, c.sex, c.age) for c in chimps])
    con.commit()


def add_records(con, records: Iterable[Record]) -> int:
    rows = []
    for r in records:
        r.validate()
        rows.append((r.chimp_id, r.camera_id, r.start[:10], r.start, r.end, r.behavior, json.dumps(r.details),
                     json.dumps(r.near), r.location, r.visibility, r.note, r.clip, r.model_version))
    con.executemany("INSERT INTO records(chimp_id,camera_id,day,start,end,behavior,details,near,location,visibility,"
                    "note,clip,model_version) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def build_events(con, max_gap_s: int = 90, chimp_id: str | None = None, day: str | None = None) -> int:
    """Join back-to-back records of the same behavior into events. Records are left untouched."""
    where, args = "", []
    for col, val in (("chimp_id", chimp_id), ("day", day)):
        if val:
            where += (" AND " if where else " WHERE ") + f"{col}=?"
            args.append(val)
    con.execute("DELETE FROM events" + where, args)
    cur, out = None, []
    for r in con.execute(f"SELECT id,chimp_id,day,start,end,behavior,location FROM records{where} ORDER BY chimp_id,start", args):
        gap = cur and (datetime.fromisoformat(r["start"]) - datetime.fromisoformat(cur[3])).total_seconds()
        if cur and cur[0] == r["chimp_id"] and cur[1] == r["day"] and cur[4] == r["behavior"] and gap <= max_gap_s:
            cur[3], cur[6] = r["end"], cur[6] + 1
        else:
            if cur:
                out.append(cur)
            cur = [r["chimp_id"], r["day"], r["start"], r["end"], r["behavior"], r["location"], 1, r["id"]]
    if cur:
        out.append(cur)
    con.executemany("INSERT INTO events(chimp_id,day,start,end,behavior,location,n,first_record) VALUES(?,?,?,?,?,?,?,?)", out)
    con.commit()
    return len(out)


def correct_record(con, record_id: int, behavior: str) -> None:
    """A keeper's fix. The model's first answer is kept for retraining."""
    if behavior not in LABELS:
        raise ValueError(f"unknown behavior {behavior!r}")
    row = con.execute("SELECT behavior,corrected_from,chimp_id,day FROM records WHERE id=?", (record_id,)).fetchone()
    if row is None:
        raise KeyError(record_id)
    con.execute("UPDATE records SET behavior=?, corrected_from=? WHERE id=?",
                (behavior, row["corrected_from"] or row["behavior"], record_id))
    con.commit()
    build_events(con, chimp_id=row["chimp_id"], day=row["day"])
