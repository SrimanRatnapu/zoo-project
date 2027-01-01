"""Simulated daily life: who does what, where and with whom, with problems planted on known days.

Two uses: it writes long histories to test the daily check without any video, and its schedules
drive the 3D zoo. The record stream includes label mistakes and hidden chimps, because the
trained model will make mistakes too.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .notes import make_note
from .spec import BEHAVIORS, CANT_TELL, GROUPS, Record

OPEN_HOUR, CLOSE_HOUR = 7, 19
FEEDINGS = (8.5, 12.5, 16.5)
OUTDOOR = ("climbing frame", "tree", "feeding spot", "water trough", "rope", "grass", "far corner")
INDOOR = ("indoor platform", "indoor room floor", "indoor rope")
CAMERA = {**{p: "cam1" for p in OUTDOOR}, **{p: "cam2" for p in INDOOR}}

_SPOTS = {
    "climbing": ("climbing frame", "tree", "rope", "indoor rope"),
    "hanging": ("rope", "climbing frame", "indoor rope"),
    "drinking": ("water trough",),
    "eating": ("feeding spot", "grass"),
}
# Typical minutes per bout and relative chance of starting one.
_BOUT = {
    "walking": (2, 9), "running": (1, 2), "climbing": (3, 7), "hanging": (2, 3),
    "resting": (11, 9), "sleeping": (30, 1.2), "eating": (9, 5), "drinking": (1, 1.5),
    "handling_object": (5, 4), "grooming": (11, 5), "playing": (6, 4), "aggression": (1, 0.25),
    "rocking": (2, 0.12), "hair_plucking": (3, 0.15),
}
_CONFUSED_WITH = {
    "walking": ("running", "climbing", "resting"), "running": ("walking", "playing"),
    "climbing": ("hanging", "walking"), "hanging": ("climbing",),
    "resting": ("sleeping", "handling_object", "eating"), "sleeping": ("resting",),
    "eating": ("handling_object", "resting"), "drinking": ("eating", "resting"),
    "handling_object": ("eating", "resting"), "grooming": ("resting", "playing"),
    "playing": ("aggression", "grooming", "running"), "aggression": ("playing", "running"),
    "rocking": ("resting",), "hair_plucking": ("resting", "grooming"),
}


@dataclass
class Chimp:
    id: str
    name: str
    sex: str
    age: int
    taste: dict[str, float] = field(default_factory=dict)  # personal multiplier per behavior


@dataclass
class Problem:
    chimp_id: str
    kind: str  # limp | appetite | isolation | stress | lethargy
    start: date
    days: int
    strength: float = 1.0  # 0..1

    def active(self, d: date) -> bool:
        return self.start <= d < self.start + timedelta(days=self.days)


@dataclass
class Bout:
    """A stretch of one true behavior."""
    chimp_id: str
    start: datetime
    end: datetime
    behavior: str
    location: str
    partner: str | None
    details: tuple[str, ...]


def default_troop(rng: random.Random) -> list[Chimp]:
    people = [("C1", "Kofi", "m", 24), ("C2", "Amara", "f", 21), ("C3", "Juno", "f", 15),
              ("C4", "Bako", "m", 11), ("C5", "Zuri", "f", 7), ("C6", "Tumbo", "m", 32)]
    troop = []
    for cid, name, sex, age in people:
        taste = {b: math.exp(rng.gauss(0, 0.22)) for b in BEHAVIORS}
        young = age < 12
        taste["playing"] *= 2.0 if young else (0.4 if age > 20 else 1.0)
        taste["climbing"] *= 1.5 if young else (0.6 if age > 25 else 1.0)
        taste["resting"] *= 0.7 if young else (1.3 if age > 25 else 1.0)
        troop.append(Chimp(cid, name, sex, age, taste))
    return troop


def _problem_factor(p: Problem, behavior: str) -> float:
    s = p.strength
    down = 1 - 0.65 * s
    if p.kind == "limp" and behavior in ("walking", "running", "climbing", "hanging", "playing"):
        return down
    if p.kind == "appetite" and behavior == "eating":
        return 1 - 0.75 * s
    if p.kind == "isolation" and behavior in GROUPS["social"]:
        return 1 - 0.85 * s
    if p.kind == "stress" and behavior in GROUPS["concern"]:
        return 1 + 9 * s
    if p.kind == "lethargy":
        if behavior in GROUPS["still"]:
            return 1 + 1.6 * s
        if behavior in GROUPS["moving"] + ("playing",):
            return down
    return 1.0


def simulate_day(troop: list[Chimp], day: date, rng: random.Random, problems: list[Problem]) -> tuple[list[Bout], dict]:
    """One day for the whole troop, in one-minute steps."""
    rain = rng.random() < 0.25
    hot = not rain and rng.random() < 0.25
    bouts: list[Bout] = []
    t0 = datetime(day.year, day.month, day.day, OPEN_HOUR)
    minutes = (CLOSE_HOUR - OPEN_HOUR) * 60
    mood = {c.id: {g: math.exp(rng.gauss(0, 0.12)) for g in GROUPS} for c in troop}
    hunger = {c.id: rng.uniform(0.6, 1.0) for c in troop}
    busy_until = {c.id: 0 for c in troop}
    active = {c.id: [p for p in problems if p.chimp_id == c.id and p.active(day)] for c in troop}
    group_of = {b: g for g, bs in GROUPS.items() for b in bs}

    def details_for(c: Chimp, behavior: str) -> tuple[str, ...]:
        out = []
        for p in active[c.id]:
            if p.kind == "limp" and behavior in GROUPS["moving"] and rng.random() < 0.75 * p.strength:
                out.append("limping")
            if p.kind == "lethargy" and behavior in GROUPS["moving"] and rng.random() < 0.6 * p.strength:
                out.append("slow")
            if p.kind in ("lethargy", "appetite") and behavior == "resting" and rng.random() < 0.3 * p.strength:
                out.append("hunched")
        if not out and behavior == "walking" and rng.random() < 0.03:
            out.append("slow")
        return tuple(dict.fromkeys(out))

    for m in range(minutes):
        hour = OPEN_HOUR + m / 60
        order = [c for c in troop if busy_until[c.id] <= m]
        rng.shuffle(order)
        for c in order:
            if busy_until[c.id] > m:  # pulled into a social bout this minute
                continue
            weights = []
            for b in BEHAVIORS:
                w = _BOUT[b][1] * c.taste[b] * mood[c.id][group_of[b]]
                if b == "eating":
                    fed = max(math.exp(-((hour - f) / 0.45) ** 2) for f in FEEDINGS)
                    w *= hunger[c.id] * (0.25 + 5 * fed)
                elif b in GROUPS["still"]:
                    w *= 1 + 0.9 * math.exp(-((hour - 13.5) / 1.2) ** 2) + (0.5 if hot else 0) + (0.3 if rain else 0)
                elif b in GROUPS["moving"]:
                    w *= 0.7 if (rain or hot) else 1.0
                for p in active[c.id]:
                    w *= _problem_factor(p, b)
                weights.append(w)
            b = rng.choices(BEHAVIORS, weights)[0]
            length = max(1, round(_BOUT[b][0] * math.exp(rng.gauss(0, 0.55))))
            partner = None
            if b in GROUPS["social"]:
                shunned = {p.chimp_id for p in problems if p.kind == "isolation" and p.active(day)}
                free = [o for o in troop if o.id != c.id and busy_until[o.id] <= m + 1
                        and (o.id not in shunned or rng.random() < 0.2)]
                if not free:
                    b, length = "resting", max(1, length)
                else:
                    partner = rng.choices(free, [o.taste[b] for o in free])[0].id
            length = min(length, minutes - m)
            if b == "drinking":
                spot = "indoor room floor" if rain else "water trough"
            elif rain:
                spot = rng.choice([s for s in INDOOR if s in _SPOTS.get(b, INDOOR)] or INDOOR)
            else:
                spot = rng.choice(_SPOTS.get(b, OUTDOOR))
                if any(p.kind == "isolation" for p in active[c.id]) and b == "resting" and rng.random() < 0.7:
                    spot = "far corner"
            start, end = t0 + timedelta(minutes=m), t0 + timedelta(minutes=m + length)
            bouts.append(Bout(c.id, start, end, b, spot, partner, details_for(c, b)))
            busy_until[c.id] = m + length
            if partner:
                o = next(x for x in troop if x.id == partner)
                # Cut the partner's current bout short if it overlaps.
                for prev in reversed(bouts[:-1]):
                    if prev.chimp_id == partner:
                        prev.end = min(prev.end, start)
                        break
                back = "resting" if b == "grooming" and rng.random() < 0.5 else b
                bouts.append(Bout(partner, start, end, back, spot, c.id, details_for(o, back)))
                busy_until[partner] = m + length
            if b == "eating":
                hunger[c.id] = max(0.15, hunger[c.id] - 0.04 * length)
        for cid in hunger:
            hunger[cid] = min(1.0, hunger[cid] + 0.0035)
    return [b for b in bouts if b.end > b.start], {"rain": rain, "hot": hot}


def observe(bouts: list[Bout], rng: random.Random, *, every_s: int = 60, clip_s: int = 10,
            error_rate: float = 0.15, hidden_rate: float = 0.12) -> list[Record]:
    """What an imperfect camera and model would write down: one clip per chimp per `every_s`."""
    out: list[Record] = []
    by_time: dict[datetime, list[tuple[Bout, str]]] = {}
    for b in bouts:
        t = b.start
        while t < b.end:
            by_time.setdefault(t, []).append((b, b.location))
            t += timedelta(seconds=every_s)
    for t in sorted(by_time):
        here = by_time[t]
        for b, loc in here:
            near = sorted(o.chimp_id for o, l in here if l == loc and o.chimp_id != b.chimp_id)
            if b.partner and b.partner not in near:
                near = sorted(near + [b.partner])
            vis = "hidden" if rng.random() < hidden_rate else ("partial" if rng.random() < 0.2 else "clear")
            label, details = b.behavior, list(b.details)
            if vis == "hidden":
                label, details = CANT_TELL, []
            else:
                if rng.random() < error_rate * (1.6 if vis == "partial" else 1.0):
                    label = rng.choice(_CONFUSED_WITH[label])
                if label not in GROUPS["moving"]:
                    details = [d for d in details if d != "limping"]
                elif not details and rng.random() < 0.004:
                    details = ["limping"]
            end = t + timedelta(seconds=clip_s)
            cam = CAMERA[loc]
            out.append(Record(
                b.chimp_id, cam, t.isoformat(), end.isoformat(), label, vis,
                make_note(label, loc, rng, b.partner if label in GROUPS["social"] else None, details, visibility=vis),
                loc, near, details, f"{cam}/{t:%Y-%m-%d/%H%M%S}.mp4"))
    return out


PROBLEM_KINDS = ("limp", "appetite", "isolation", "stress", "lethargy")


def plant_problems(troop: list[Chimp], first: date, days: int, rng: random.Random, warmup: int = 22) -> list[Problem]:
    """One problem of each kind, each on a different chimp, after enough normal days to learn from."""
    chimps = rng.sample(troop, len(PROBLEM_KINDS))
    return [Problem(c.id, k, first + timedelta(days=rng.randint(warmup, days - 6)), rng.randint(4, 6), rng.uniform(0.7, 1.0))
            for c, k in zip(chimps, PROBLEM_KINDS)]


def simulate(days: int = 60, seed: int = 0, first: date = date(2027, 1, 1), problems: list[Problem] | None = None,
             **observe_kw) -> tuple[list[Chimp], list[Problem], list[Record], dict[str, dict]]:
    rng = random.Random(seed)
    troop = default_troop(rng)
    if problems is None:
        problems = plant_problems(troop, first, days, rng)
    records: list[Record] = []
    weather: dict[str, dict] = {}
    for i in range(days):
        d = first + timedelta(days=i)
        bouts, w = simulate_day(troop, d, rng, problems)
        weather[d.isoformat()] = w
        records += observe(bouts, rng, **observe_kw)
    return troop, problems, records, weather
