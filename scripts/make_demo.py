"""Build a demo database: 60 simulated days, events and alerts. Usage: python scripts/make_demo.py [path] [seed]"""
import json
import sys
from datetime import timedelta
from pathlib import Path

from zookeepers import alerts, check, db, life
from zookeepers.llm import LLM

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo.db")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    sys.exit(f"{path} already exists. Move or delete it first.")
troop, problems, records, _ = life.simulate(days=60, seed=seed)
con = db.connect(path)
db.add_chimps(con, troop)
print(db.add_records(con, records), "records,", db.build_events(con), "events")
alerts.save_alerts(con, check.find_alerts(con), LLM.from_env())
truth = [{"chimp": p.chimp_id, "kind": p.kind, "start": p.start.isoformat(), "end": (p.start + timedelta(days=p.days - 1)).isoformat()} for p in problems]
path.with_suffix(".truth.json").write_text(json.dumps(truth, indent=1))
for t in truth:
    print("planted", t)
for a in con.execute("SELECT * FROM alerts"):
    print("alert", a["chimp_id"], a["first_day"], a["last_day"], a["title"], "|", a["summary"])
