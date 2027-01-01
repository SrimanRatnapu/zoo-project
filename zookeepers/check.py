"""The daily check: compare each chimp with its own recent normal and raise alerts.

Plain statistics, so it is fast, repeatable and explainable. The larger LLM only words the result.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .spec import CANT_TELL, GROUPS

# feature -> (direction that matters, smallest spread to assume, plain description)
# Shares are fractions of the time the chimp could be seen.
FEATURES: dict[str, tuple[int, float, str]] = {
    "eating": (-1, 0.018, "time eating"),
    "moving": (-1, 0.022, "time moving"),
    "still": (+1, 0.035, "time resting or asleep"),
    "social": (-1, 0.025, "time with other chimps"),
    "concern": (+1, 0.004, "time rocking or plucking hair"),
    "aggression": (+1, 0.008, "time in fights"),
    "limping": (+1, 0.012, "moving clips with a limp"),
    "hunched_slow": (+1, 0.012, "clips hunched or slow"),
}
ALWAYS_ABOUT_ONE_CHIMP = {"limping", "concern"}


@dataclass
class Signal:
    feature: str
    z: float
    value: float
    normal: float

    @property
    def text(self) -> str:
        what = FEATURES[self.feature][2]
        if self.normal >= 0.03:
            pct = round(100 * (self.value / self.normal - 1))
            return f"{abs(pct)}% {'more' if pct > 0 else 'less'} {what} than usual"
        return f"{what}: {self.value:.1%}, usually {self.normal:.1%}"


@dataclass
class Alert:
    chimp_id: str
    first_day: str
    last_day: str
    signals: dict[str, Signal] = field(default_factory=dict)

    @property
    def severity(self) -> float:
        return max(s.z for s in self.signals.values())


def daily_features(con) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    """Arrays of shape (chimps, days), NaN where a chimp was barely seen."""
    counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    group_of = {b: g for g, bs in GROUPS.items() for b in bs}
    for r in con.execute("SELECT chimp_id,day,behavior,details,COUNT(*) n FROM records GROUP BY chimp_id,day,behavior,details"):
        c, b, n = counts[r["chimp_id"], r["day"]], r["behavior"], r["n"]
        if b == CANT_TELL:
            continue
        g, det = group_of[b], json.loads(r["details"])
        c["seen"] += n
        if g in ("moving", "still", "social", "concern"):
            c[g] += n
        if b in ("eating", "aggression"):
            c[b] += n
        if "limping" in det:
            c["limping"] += n
        if "hunched" in det or "slow" in det:
            c["hunched_slow"] += n
    chimps = sorted({k[0] for k in counts})
    days = sorted({k[1] for k in counts})
    feats = {f: np.full((len(chimps), len(days)), np.nan) for f in FEATURES}
    for i, ch in enumerate(chimps):
        for j, d in enumerate(days):
            c = counts.get((ch, d))
            if not c or c["seen"] < 60:
                continue
            for f in FEATURES:
                base = max(c["moving"], 20) if f == "limping" else c["seen"]
                feats[f][i, j] = c[f] / base
    return chimps, days, feats


def score(feats: dict[str, np.ndarray], window: int = 21, min_days: int = 10,
          ignore: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each feature: (z, normal). z is positive when the change is in the worrying direction.

    Days in `ignore` (already alerted) are left out of the baseline, so a long illness does not
    become the new normal. A shift shared by the whole troop, such as a rainy day, is removed.
    """
    out = {}
    for f, x in feats.items():
        sign, floor, _ = FEATURES[f]
        z, normal = np.full_like(x, np.nan), np.full_like(x, np.nan)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                past = x[i, max(0, j - window):j]
                if ignore is not None:
                    past = past[~ignore[i, max(0, j - window):j]]
                past = past[~np.isnan(past)]
                if len(past) < min_days or np.isnan(x[i, j]):
                    continue
                med = np.median(past)
                spread = max(1.4826 * np.median(np.abs(past - med)), floor)
                normal[i, j] = med
                z[i, j] = sign * (x[i, j] - med) / spread
        if f not in ALWAYS_ABOUT_ONE_CHIMP and x.shape[0] >= 4:
            for j in range(x.shape[1]):
                col = z[:, j]
                if (~np.isnan(col)).sum() >= 4:
                    z[:, j] = col - np.nanmedian(col)
        out[f] = (z, normal)
    return out


def find_alerts(con, *, one_day: float = 4.5, two_day: float = 2.0, three_day: float = 1.7, window: int = 21, quiet_days: int = 2) -> list[Alert]:
    """Alert on one very unusual day, or the same smaller change two or three days running.

    Walks forward a day at a time, using only the past, exactly as it would run live.
    """
    chimps, days, feats = daily_features(con)
    ignore = np.zeros((len(chimps), len(days)), bool)
    alerts: list[Alert] = []
    current: dict[int, tuple[Alert, int]] = {}
    recent: list[dict[str, np.ndarray]] = []  # scores of the last two days, newest last
    for j in range(len(days)):
        lo = max(0, j - window)
        z_all = score({f: x[:, lo:j + 1] for f, x in feats.items()}, window, ignore=ignore[:, lo:j + 1])
        for i, ch in enumerate(chimps):
            hits = {}
            for f, (z, normal) in z_all.items():
                now = z[i, -1]
                run = [d[f][i] for d in recent] + [now]
                steady = (len(run) >= 2 and min(run[-2:]) >= two_day) or (
                    len(run) == 3 and np.mean(run) >= three_day and min(run) >= 0.6 * three_day)
                if now >= one_day or steady:
                    hits[f] = Signal(f, float(now), float(feats[f][i, j]), float(normal[i, -1]))
            if not hits:
                continue
            ignore[i, j] = True
            if i in current and j - current[i][1] <= quiet_days:
                a = current[i][0]
                a.last_day = days[j]
                for f, s in hits.items():
                    if f not in a.signals or s.z > a.signals[f].z:
                        a.signals[f] = s
            else:
                a = Alert(ch, days[j], days[j], hits)
                alerts.append(a)
            current[i] = (a, j)
        recent = (recent + [{f: z[:, -1].copy() for f, (z, _) in z_all.items()}])[-2:]
    return alerts
