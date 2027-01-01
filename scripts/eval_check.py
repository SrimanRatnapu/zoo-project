"""Measure the daily check on simulated 60-day histories with planted problems.

Usage: python scripts/eval_check.py [first_seed] [n_seeds]
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date

from zookeepers import check, db, life


def run(seed):
    troop, problems, records, _ = life.simulate(days=60, seed=seed)
    con = db.connect()
    db.add_chimps(con, troop)
    db.add_records(con, records)
    alerts = check.find_alerts(con)
    found, used = [], set()
    for p in problems:
        delays = []
        for k, a in enumerate(alerts):
            if a.chimp_id != p.chimp_id:
                continue
            first, last = date.fromisoformat(a.first_day), date.fromisoformat(a.last_day)
            if last >= p.start and (first - p.start).days < p.days + 2:
                used.add(k)
                delays.append(max(0, (first - p.start).days))
        found.append((p.kind, min(delays) if delays else None))
    false = [tuple(a.signals) for k, a in enumerate(alerts) if k not in used]
    return found, false


if __name__ == "__main__":
    first, n = int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 8
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, range(first, first + n)))
    total, quick, hit = Counter(), Counter(), Counter()
    false = Counter()
    for found, fa in res:
        for kind, delay in found:
            total[kind] += 1
            hit[kind] += delay is not None
            quick[kind] += delay is not None and delay <= 1
        for f in fa:
            false["+".join(f)] += 1
    for k in total:
        print(f"{k:10s} caught within 2 days {quick[k]}/{total[k]}, ever {hit[k]}/{total[k]}")
    weeks = n * 6 * (60 - 10) / 7
    print(f"all        caught within 2 days {sum(quick.values())}/{sum(total.values())}")
    print(f"false alarms per chimp per week {sum(false.values()) / weeks:.3f}  {dict(false)}")
