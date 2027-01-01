"""Decide what happens in a clip: enclosure, camera, light, and who does what where. Pure Python, repeatable from a seed."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..life import default_troop
from ..spec import BEHAVIORS, GROUPS
from . import motions
from .motions import TWO, Place
from .rig import V

CAST = {  # how each of the six looks
    "C1": dict(size=1.05, girth=1.12, fur=(0.016, 0.014, 0.013), skin_color=(0.060, 0.042, 0.034), gray=0.35),
    "C2": dict(size=0.93, girth=1.05, fur=(0.020, 0.015, 0.012), skin_color=(0.085, 0.055, 0.042), gray=0.1),
    "C3": dict(size=0.90, girth=0.95, fur=(0.014, 0.012, 0.011), skin_color=(0.120, 0.078, 0.058), gray=0.0),
    "C4": dict(size=0.84, girth=0.94, fur=(0.026, 0.017, 0.012), skin_color=(0.150, 0.100, 0.075), gray=0.0),
    "C5": dict(size=0.66, girth=0.95, fur=(0.017, 0.014, 0.012), skin_color=(0.260, 0.180, 0.140), gray=0.0),
    "C6": dict(size=1.02, girth=1.18, fur=(0.030, 0.026, 0.023), skin_color=(0.055, 0.040, 0.034), gray=1.0),
}


@dataclass
class Spot:
    name: str
    origin: tuple[float, float, float]
    yaw: float
    fits: tuple[str, ...]
    height: float = 2.2
    reach: float = 1.5


@dataclass
class Enclosure:
    name: str
    bounds: tuple[float, float, float, float]  # x0, x1, y0, y1
    obstacles: list[tuple[float, float, float]]  # x, y, radius
    spots: list[Spot]
    areas: dict[str, tuple[float, float]]  # named places on the floor
    cameras: dict[str, tuple[tuple, tuple, float]]  # position, look-at, field of view
    blockers: list[tuple[tuple, tuple]]  # boxes that hide what is behind them: low corner, high corner


SIT = ("resting", "eating", "handling_object", "rocking", "hair_plucking", "grooming")
YARD = Enclosure(
    "yard", (-6.3, 6.3, -4.3, 4.6),
    [(-3.9, 1.1, .25), (-1.5, 1.1, .25), (-3.9, 2.9, .25), (-1.5, 2.9, .25), (3.3, 2.3, .45), (4.3, -2.2, .6), (-5.4, -1.6, .8), (1.0, 3.6, .7)],
    [Spot("climbing frame", (-3.9, 0.79, 0), 0.0, ("climbing",), 3.0), Spot("climbing frame", (-1.5, 0.79, 0), 0.0, ("climbing",), 3.0),
     Spot("climbing frame", (-2.2, 0.5, 0), 3.14159, ("hanging",), 2.75, 1.0), Spot("climbing frame", (-2.9, 2.0, 1.66), 0.3, ("resting", "eating", "grooming", "sleeping", "rocking", "hair_plucking", "handling_object")),
     Spot("tree", (3.3, 1.87, 0), 0.0, ("climbing",), 2.9), Spot("tree", (3.0 - 0.43, 2.45, 0), -1.2, ("climbing",), 2.9),
     Spot("rope", (-0.9, 2.0, 0), 0.0, ("hanging",), 2.55, 2.6),
     Spot("water trough", (4.3, -3.17, 0), 0.0, ("drinking",)), Spot("water trough", (3.33, -2.2, 0), -1.5708, ("drinking",))],
    {"feeding spot": (0.4, -1.3), "far corner": (5.3, 3.6), "grass": (0.5, 0.8), "tree": (2.7, 1.1), "climbing frame": (-2.7, 0.2), "water trough": (3.6, -1.3)},
    {"cam1": ((-6.2, -6.0, 4.1), (0.2, 0.9, 0.3), 74), "cam2": ((6.3, -5.6, 3.6), (-0.4, 0.9, 0.5), 72), "cam3": ((0.2, -7.0, 4.6), (0, 0.9, 0.2), 78),
     "cam4": ((-6.5, 4.9, 3.9), (0.6, -0.4, 0.3), 74), "cam5": ((3.2, -6.6, 2.9), (-0.3, 0.6, 0.7), 60)},
    [((-4.0, 1.0, 1.45), (-1.4, 3.0, 1.6)), ((3.1, 2.1, 0), (3.5, 2.5, 4))],
)
ROOM = Enclosure(
    "room", (-3.7, 3.7, -2.7, 2.7),
    [(-2.6, 1.6, .9), (2.4, 1.3, .2), (3.2, -1.6, .55)],
    [Spot("indoor rope", (2.4, 0.99, 0), 0.0, ("climbing",), 2.7), Spot("indoor rope", (-0.8, 1.4, 0), 0.0, ("hanging",), 2.6, 2.2),
     Spot("indoor platform", (-2.6, 1.2, 0.93), 0.0, ("resting", "sleeping", "eating", "handling_object", "grooming", "rocking", "hair_plucking")),
     Spot("indoor room floor", (2.23, -1.6, 0), -1.5708, ("drinking",))],
    {"indoor room floor": (0.0, -0.4), "indoor rope": (1.7, 0.2), "indoor platform": (-1.8, 0.0)},
    {"cam6": ((-3.8, -2.9, 2.75), (0.6, 0.4, 0.4), 84), "cam7": ((3.8, -2.9, 2.75), (-0.6, 0.5, 0.4), 84), "cam8": ((3.8, 2.8, 2.75), (-0.7, -0.5, 0.3), 84)},
    [((-3.5, 0.9, 0.8), (-1.7, 2.3, 0.88))],
)
ENCLOSURES = {"yard": YARD, "room": ROOM}
TEST_ONLY_CAMERAS = {"cam5", "cam8"}


@dataclass
class Part:
    behavior: str
    chimps: list[str]
    seed: int
    place: dict
    location: str
    details: list[str] = field(default_factory=list)
    limb: str | None = None

    def act(self):
        p = Place(V(*self.place["origin"]), self.place["yaw"], self.place["reach"], self.place["height"])
        return motions.make(self.behavior, self.seed, p, self.details, [CAST[c]["size"] for c in self.chimps] + [1.0], self.limb)


@dataclass
class ClipPlan:
    seed: int
    enclosure: str
    camera: str
    camera_shift: tuple[float, float, float]
    aim: tuple[float, float, float]
    fov: float
    light: dict
    parts: list[Part]
    seconds: float = 10.0
    fps: int = 4

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{**d, "parts": [Part(**p) for p in d["parts"]]})


FINE = {"hair_plucking", "eating", "handling_object", "drinking", "grooming"}
# Rare behaviors are drawn as often as common ones, so the model sees enough of them.
DRAW = {**{b: 1.0 for b in BEHAVIORS}, "resting": 1.3, "walking": 1.3, "aggression": 0.8, "drinking": 0.8}


def _track(act, seconds):
    """Body positions through the clip, one array per chimp."""
    ts = np.linspace(0, seconds, 14)
    return [np.array([fn(t).pelvis for t in ts]) for fn in act.poses]


def _fits(enc: Enclosure, tracks, taken, behavior, on_spot):
    x0, x1, y0, y1 = enc.bounds
    for tr in tracks:
        if (tr[:, 0] < x0).any() or (tr[:, 0] > x1).any() or (tr[:, 1] < y0).any() or (tr[:, 1] > y1).any():
            return False
        if not on_spot:
            for ox, oy, r in enc.obstacles:
                if (np.hypot(tr[:, 0] - ox, tr[:, 1] - oy) < r + 0.42).any():
                    return False
        for other in taken:
            far = np.linalg.norm(tr[:, None, :2] - other[None, :, :2], axis=2).min()
            high = np.abs(tr[:, 2].mean() - other[:, 2].mean())
            if far < 0.95 and high < 1.1:
                return False
    return True


def _frame(rng, camera, taken, fine):
    """Aim and zoom. Some cameras cover everything and some are zoomed in on part of the enclosure."""
    at, look, wide = camera
    zoom = float(rng.choice([0.0, 0.5, 1.0], p=[0.0, 0.15, 0.85] if fine else [0.3, 0.35, 0.35]))
    busy = np.mean([t.mean(0) for t in taken], 0) if taken else np.array(look)
    one = taken[0].mean(0) if taken and (fine or zoom == 1.0) else busy
    aim = np.array(look) * (1 - zoom) + one * zoom
    tight = np.degrees(2 * np.arctan(rng.uniform(1.9, 2.9) / np.linalg.norm(aim - np.array(at))))
    return aim, float(np.clip(wide * (1 - zoom) + tight * zoom, 22, 88))


def seen(enc: Enclosure, cam: str, aim, fov, lead, others=()) -> float:
    """Rough share of the lead chimps' body points that are in the picture and not behind a platform or another chimp."""
    at = np.array(enc.cameras[cam][0], float)
    f = np.asarray(aim, float) - at
    f /= np.linalg.norm(f)
    r = np.cross(f, (0, 0, 1.0))
    r /= np.linalg.norm(r)
    half = np.tan(np.radians(fov) / 2)
    shares = []
    for tr in lead:
        p = (tr[:, None] + np.array([(0, 0, -0.2), (0, 0, 0.1), (0, 0, 0.35)])[None]).reshape(-1, 3)
        d = p - at
        z = d @ f
        ok = (z > 0.3) & (np.abs(d @ r) < 0.95 * half * z) & (np.abs(d @ np.cross(r, f)) < 0.95 * half * z * 9 / 16)
        for lo, hi in enc.blockers:
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (np.array(lo) - at) / d, (np.array(hi) - at) / d
            near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            ok &= ~((near < far) & (far > 0) & (near < 0.97))
        for o in others:
            c = o.mean(0) + (0, 0, 0.1) - at
            t = np.clip((d @ c) / (d * d).sum(1), 0, 1)
            ok &= ~((np.linalg.norm(d * t[:, None] - c, axis=1) < 0.33) & (t < 0.95))
        shares.append(ok.mean())
    return float(min(shares))


def make_plan(seed: int, *, must: str | None = None, split: str = "train", seconds: float = 10.0, fps: int = 4, crowd: int | None = None) -> ClipPlan:
    rng = np.random.default_rng(seed)
    enc = ENCLOSURES["yard" if rng.random() < 0.65 else "room"]
    cams = [c for c in enc.cameras if (c in TEST_ONLY_CAMERAS) == (split == "test")]
    cam = str(rng.choice(cams))
    ids = list(rng.permutation(list(CAST)))
    want = crowd or int(rng.integers(2, 6 if enc.name == "yard" else 5))
    parts, taken = [], []
    names, w = list(DRAW), np.array(list(DRAW.values()))
    queue = [must or str(rng.choice(names, p=w / w.sum()))]  # the clip is planned around this one
    tries = 0
    while len(parts) < want and ids and tries < 400:
        tries += 1
        b = queue[0] if queue else str(rng.choice(names, p=w / w.sum()))
        need = 2 if b in TWO else 1
        if need > len(ids):
            continue
        details = []
        if b in ("walking", "running", "climbing") and rng.random() < 0.28:
            details = ["limping"]
        elif b == "walking" and rng.random() < 0.3:
            details = ["slow"] + (["hunched"] if rng.random() < 0.5 else [])
        elif b == "resting" and rng.random() < 0.25:
            details = ["hunched"]
        spots = [s for s in enc.spots if b in s.fits]
        on_spot = bool(spots) and (b in ("climbing", "hanging", "drinking") or rng.random() < 0.25)
        if on_spot:
            s = spots[rng.integers(len(spots))]
            place, loc = dict(origin=list(s.origin), yaw=s.yaw, reach=s.reach, height=s.height), s.name
        elif b in ("climbing", "hanging", "drinking"):
            continue
        else:
            x0, x1, y0, y1 = enc.bounds
            if b == "eating" and "feeding spot" in enc.areas and rng.random() < 0.6:
                c = np.array(enc.areas["feeding spot"]) + rng.normal(0, 0.7, 2)
            else:
                c = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            loc = min(enc.areas, key=lambda a: np.hypot(*(np.array(enc.areas[a]) - c)))
            place = dict(origin=[float(c[0]), float(c[1]), 0.0], yaw=float(rng.uniform(-np.pi, np.pi)), reach=3.0, height=2.2)
        if queue and b in ("hair_plucking", "eating", "handling_object") and rng.random() < 0.8:
            # What the hands do can only be learned when they can be seen, so the lead mostly faces the camera's side.
            d = np.array(enc.cameras[cam][0][:2]) - place["origin"][:2]
            place["yaw"] = float(np.arctan2(-d[0], d[1]) + rng.normal(0, 0.7))
        if queue and b == "grooming" and rng.random() < 0.8:  # side on, so neither chimp hides the groomer's hands
            d = np.array(enc.cameras[cam][0][:2]) - place["origin"][:2]
            a, o = (f(0.0).pelvis[:2] for f in motions.make(b, 0, Place(V(0, 0, 0), 0.0, 1.5, 2.2)).poses)
            line = np.arctan2(*(o - a)[::-1])
            place["yaw"] = float(np.arctan2(d[1], d[0]) + rng.choice([-1, 1]) * np.pi / 2 - line + rng.normal(0, 0.35))
        limb = str(motions._limb_for(rng)) if "limping" in details else None
        part = Part(b, [str(i) for i in ids[:need]], int(rng.integers(1 << 30)), place, loc, details, limb)
        tracks = _track(part.act(), seconds)
        if not _fits(enc, tracks, taken, b, on_spot):
            continue
        parts.append(part)
        taken += tracks
        ids = ids[need:]
        if queue:
            queue.pop()
    fine = bool(parts) and parts[0].behavior in FINE  # small hand movements need a closer view to be worth rendering
    # Most clips must show what they were planned around; the rest keep whatever view they get, as real cameras do.
    picky = bool(taken) and rng.random() < 0.9
    stop = tries + 40
    lead = len(parts[0].chimps) if parts else 0
    best = (-1.0, cam, *_frame(rng, enc.cameras[cam], taken, fine))
    while picky and best[0] < 0.75 and tries < stop:
        tries += 1
        c = cam if tries % 3 else str(rng.choice(cams))
        aim, fov = _frame(rng, enc.cameras[c], taken, fine)
        best = max(best, (seen(enc, c, aim, fov, taken[:lead], taken[lead:]), c, aim, fov), key=lambda b: b[0])
    _, cam, aim, fov = best
    light = dict(elevation=float(rng.uniform(18, 70)), azimuth=float(rng.uniform(0, 360)), cloudy=bool(rng.random() < 0.35),
                 dim=float(rng.choice([1.0, 1.0, 0.7, 0.35])), ground=int(rng.integers(1000)))
    return ClipPlan(seed, enc.name, cam, tuple(float(x) for x in rng.normal(0, 0.18, 3)), tuple(float(x) for x in aim), fov, light, parts, seconds, fps)


TROOP_NAMES = {c.id: c.name for c in default_troop(__import__("random").Random(0))}
