"""Chimp movement as functions of time. Each behavior returns poses for one or two chimps.

Everything is worked out on flat local ground with the chimp facing +y, then placed in the world.
Planted hands and feet have fixed targets, so they cannot slide.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .rig import FINGERS, PALM, Limb, Pose, V, X, Y, Z, rot, solve, unit

PI = np.pi
TWO = {"grooming", "playing", "aggression"}


@dataclass
class Place:
    origin: np.ndarray
    yaw: float = 0.0
    reach: float = 2.0  # clear floor ahead, meters
    height: float = 2.2  # height of the bar or the top of the climb, above origin


@dataclass
class Act:
    poses: list[Callable[[float], Pose]]
    props: Callable[[float], list[tuple[str, np.ndarray]]] = lambda t: []
    roles: tuple[str, ...] = ()


def pitch(a):
    """Lean forward by a."""
    return rot(X, -a)


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


class Wobble:
    """Slow smooth random motion, different for every clip."""

    def __init__(self, rng, amp=1.0, speed=1.0):
        self.p, self.f = rng.uniform(0, 2 * PI, 3), speed * np.array([0.23, 0.41, 0.77]) * rng.uniform(0.8, 1.25, 3)
        self.a = amp * np.array([0.55, 0.3, 0.15])

    def __call__(self, t):
        return float((self.a * np.sin(2 * PI * self.f * t + self.p)).sum())


def moved(pose: Pose, at, yaw) -> Pose:
    R, at = rot(Z, yaw), np.asarray(at, float)
    limbs = {k: Limb(at + R @ l.target, R @ l.pole, R @ l.point, l.curl, None if l.palm is None else R @ l.palm) for k, l in pose.limbs.items()}
    return Pose(at + R @ pose.pelvis, R @ pose.body, pose.spine, pose.head, limbs)


def scaled(pose: Pose, s: float) -> Pose:
    """Poses are written for an average adult. Shrink or grow the targets with the chimp."""
    limbs = {k: Limb(l.target * s, l.pole, l.point, l.curl, l.palm) for k, l in pose.limbs.items()}
    return Pose(pose.pelvis * s, pose.body, pose.spine, pose.head, limbs)


def mouth(pose: Pose):
    J, R = solve(pose)
    return J["head"] + R["head"] @ V(0, 0.155, 0.0)


def _foot(x, y, z=0.052, knee=None, point=None):
    return Limb(V(x, y, z), V(np.sign(x) * 0.35, 1, 0.4) if knee is None else knee, unit(V(0.18 * np.sign(x), 1, -0.03)) if point is None else point)


def _knuckles(x, y, z=0.0):
    """Hand resting on its knuckles, the way chimps walk."""
    return Limb(V(x, y, PALM + 0.016 + z), V(np.sign(x) * 0.5, -1, 0), V(0, 0.12, -1), 0.95, V(0, -1, -0.1))


def sitting(rng, hunched=False):
    """A seated base pose, returned as a function of time with breathing and looking around."""
    lean, knee = rng.uniform(0.10, 0.30), rng.uniform(0.30, 0.40)
    fx, asym = rng.uniform(0.13, 0.22), rng.uniform(-0.05, 0.05)
    look, nod, sway = Wobble(rng, 0.75, 0.6), Wobble(rng, 0.14), Wobble(rng, 0.03, 0.6)
    bend, drop = (0.34, 0.62) if hunched else (rng.uniform(0.08, 0.2), 0.0)
    if hunched:
        look = Wobble(rng, 0.2, 0.3)
    arms = rng.integers(3)

    def at(t):
        breathe = 0.012 * np.sin(2 * PI * 0.32 * t)
        body = rot(Y, sway(t)) @ pitch(lean + sway(t))
        head = rot(Z, look(t)) @ pitch(-lean - 1.5 * bend + 0.12 + nod(t) + drop)
        limbs = {"foot_r": _foot(fx, knee + asym, knee=V(0.45, 0.35, 1)), "foot_l": _foot(-fx, knee - asym, knee=V(-0.45, 0.35, 1))}
        if arms == 0:  # forearms over the knees
            for n, s in (("r", 1), ("l", -1)):
                limbs[f"hand_{n}"] = Limb(V(0.17 * s, 0.37, 0.36 + breathe), V(s, -0.3, -0.4), V(-0.2 * s, 0.7, -0.6), 0.25, V(0, -0.5, -1))
        elif arms == 1:  # one hand on the ground, one in the lap
            limbs["hand_r"] = _knuckles(0.34, 0.05)
            limbs["hand_l"] = Limb(V(-0.06, 0.25, 0.22 + breathe), V(-1, -0.4, -0.2), V(0.7, 0.5, -0.2), 0.4, V(0, -0.3, -1))
        else:  # arms folded on the belly
            limbs["hand_r"] = Limb(V(-0.02, 0.24, 0.27 + breathe), V(1, -0.3, -0.5), V(-1, 0.3, 0), 0.4, -Y)
            limbs["hand_l"] = Limb(V(0.02, 0.27, 0.23 + breathe), V(-1, -0.3, -0.5), V(1, 0.3, 0), 0.4, -Y)
        return Pose(V(0, 0, 0.112), body, pitch(bend + breathe), head, limbs)

    return at


def _gait(rng, speed, limp=None, slow=False, hunched=False):
    """Four-limbed knuckle walk or run along a curve."""
    running = speed > 1.6
    T = (0.52 if running else 1.15 / (0.55 + 0.6 * speed)) * rng.uniform(0.93, 1.07)
    duty = 0.42 if running else 0.66
    phases = {"foot_l": 0.0, "foot_r": 0.12, "hand_l": 0.48, "hand_r": 0.60} if running else {"foot_l": 0, "hand_l": 0.27, "foot_r": 0.5, "hand_r": 0.77}
    rest = {"foot_l": V(-0.105, 0.04, 0), "foot_r": V(0.105, 0.04, 0), "hand_l": V(-0.15, 0.43, 0), "hand_r": V(0.15, 0.43, 0)}
    radius = rng.choice([-1, 1]) * (rng.uniform(1.7, 3.0) if running else rng.uniform(2.5, 9.0))
    held = limp and limp.startswith("hand") and rng.random() < 0.6
    lift = 0.13 if running else (0.045 if slow else 0.08)
    look, low = Wobble(rng, 0.3, 0.5), (0.06 if hunched else 0.0)
    start = rng.uniform(0, 1)

    def path(d):  # an arc, so long clips stay inside the enclosure
        yaw = d / radius
        return V(-radius * (1 - np.cos(yaw)), radius * np.sin(yaw), 0), yaw

    def plant(n, k, dut):
        tc = (k - phases[n] + dut / 2 - start) * T
        p, yaw = path(speed * tc)
        return p + rot(Z, yaw) @ rest[n], yaw

    def at(t):
        p, yaw = path(speed * t)
        cyc, limbs, dip = t / T + start, {}, 0.0
        for n in rest:
            sore = n == limp
            dut = duty * 0.5 if sore else duty
            u = cyc + phases[n]
            k, f = int(np.floor(u)), u % 1
            a, ya = plant(n, k, dut)
            z, yy = 0.0, ya
            if f >= dut:
                b, yb = plant(n, k + 1, dut)
                s = (f - dut) / (1 - dut)
                a, yy = a + (b - a) * smooth(s), ya + (yb - ya) * s
                z = lift * (0.7 if sore else 1.0) * np.sin(PI * s)
            elif sore:
                dip = np.sin(PI * f / dut)
            if sore and held:
                a, z = p + rot(Z, yaw) @ V(rest[n][0] * 0.5, 0.33, 0), 0.20 + 0.02 * np.sin(2 * PI * cyc)
            R = rot(Z, yy)
            if n.startswith("hand"):
                l = _knuckles(rest[n][0], 0, z)
                roll = 0.9 * np.sin(PI * np.clip((f - dut) / (1 - dut), 0, 1)) if f >= dut else 0
                point = V(0, 0.12 - 0.8 * roll, -1)
                limbs[n] = Limb(V(a[0], a[1], l.target[2]), R @ l.pole, R @ unit(point), l.curl, R @ l.palm)
            else:
                toe = -0.03 - (0.9 * np.sin(PI * min((f - dut) / (1 - dut) * 1.4, 1)) if f >= dut else 0)
                limbs[n] = Limb(V(a[0], a[1], 0.052 + z), R @ V(np.sign(rest[n][0]) * 0.3, 1, 0.2), R @ unit(V(0.1 * np.sign(rest[n][0]), 1, toe)))
        bob = (0.045 if running else 0.014) * np.sin(4 * PI * cyc if not running else 2 * PI * cyc)
        roll = 0.05 * np.sin(2 * PI * cyc) * (0.4 if running else 1)
        gallop = 0.16 * np.sin(2 * PI * cyc) if running else 0.02 * np.sin(4 * PI * cyc)
        side = -np.sign(rest[limp][0]) if limp else 0
        lean = (0.10 if held else 0.16 * dip) * side
        nod = (0.16 * dip + (0.06 * np.sin(2 * PI * cyc) if held else 0)) if limp else 0
        tilt = 1.06 + gallop + (0.10 if hunched else 0)
        body = rot(Z, yaw) @ rot(Y, roll + lean) @ pitch(tilt)
        head = rot(Z, look(t) * 0.7) @ pitch(-tilt + 0.12 + nod + (0.5 if hunched else 0))
        return Pose(p + V(0, 0, 0.452 + bob - low - 0.02 * dip), body, pitch(0.14 if hunched else 0.02), head, limbs)

    return at


def _limb_for(rng):
    return rng.choice(["hand_l", "hand_r", "hand_l", "hand_r", "foot_l", "foot_r"])


def walking(rng, place, details, limb=None):
    slow = "slow" in details
    v = rng.uniform(0.28, 0.42) if slow else rng.uniform(0.6, 0.95)
    return Act([_gait(rng, v, limb if "limping" in details else None, slow, "hunched" in details)])


def running(rng, place, details, limb=None):
    v = rng.uniform(2.0, 2.9) * (0.75 if "limping" in details or "slow" in details else 1)
    return Act([_gait(rng, v, limb if "limping" in details else None)])


def climbing(rng, place, details, limb=None):
    """Up or down a pole that stands 0.30 m in front of the origin."""
    down = rng.random() < 0.3
    rate = rng.uniform(0.28, 0.45) * (0.5 if "slow" in details else 1)
    step, y = rng.uniform(0.28, 0.36), 0.30
    top = max(place.height - 0.95, 0.5)
    T = step / rate
    sway, look = Wobble(rng, 0.05), Wobble(rng, 0.5, 0.6)
    sore = limb if "limping" in details else None
    limits = {"hand_r": 0.0, "foot_l": 0.08, "hand_l": 0.5, "foot_r": 0.58}
    base = {"hand_r": V(0.045, y - 0.035, 1.02), "hand_l": V(-0.045, y - 0.035, 1.02), "foot_r": V(0.07, y - 0.085, 0.24), "foot_l": V(-0.07, y - 0.085, 0.24)}

    def at(t):
        c = t / T
        c = min(c, top / step)  # stop and hold at the top
        if down:
            c = top / step - c
        limbs = {}
        for n, ph in limits.items():
            u = c + ph
            k, f = np.floor(u), u % 1
            s = smooth((f - 0.62) / 0.38)
            h = (k - ph + s) * step
            p = base[n] + V(0, -0.07 * np.sin(PI * s), h)
            if n == sore:
                p = p + V(0, -0.16, -0.25)
            if n.startswith("hand"):
                limbs[n] = Limb(p, V(np.sign(base[n][0]), -0.6, -0.5), unit(V(-0.25 * np.sign(base[n][0]), 0.55, 0.8)), 0.15 if n == sore else 0.65, V(0, 1, -0.3))
            else:
                limbs[n] = Limb(p, V(np.sign(base[n][0]) * 1.0, 0.5, 0.2), unit(V(-0.25 * np.sign(base[n][0]), 0.75, 0.5)), palm=unit(V(-0.3 * np.sign(base[n][0]), 0.5, -0.8)))
        bounce = 0.02 * np.sin(4 * PI * c)
        side = 0.045 * np.sin(2 * PI * c)
        return Pose(V(side, -0.10, 0.47 + c * step + bounce), rot(Y, side * 1.5 + sway(t)) @ pitch(0.24), pitch(0.02), rot(Z, look(t)) @ pitch(-0.5), limbs)

    return Act([at])


def hanging(rng, place, details, limb=None):
    """Under a bar that runs along x at place.height. Either swings in place or moves hand over hand."""
    H, style = place.height, rng.choice(["one", "two", "travel"])
    A, w = rng.uniform(0.10, 0.32), np.sqrt(9.8 / 0.95) * rng.uniform(0.9, 1.0)
    drop, look = 0.085 + 0.555 + 0.395, Wobble(rng, 0.6, 0.7)
    step, T, half = 0.42, rng.uniform(0.95, 1.3), 0.17
    free, legs = Wobble(rng, 0.12), rng.uniform(0.05, 0.3)
    turn = rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)

    def at(t):
        fade = 0.65 + 0.35 * np.sin(0.5 * t)
        a = A * np.sin(w * t) * fade
        x, yaw, limbs = 0.0, 0.0, {}
        grip = lambda gx: Limb(V(gx, 0, H - 0.075), V(0, -1, -0.2), V(0, 0.25, 1), 0.85, V(0, 1, -0.2))
        if style == "travel":
            span = max(place.reach, 1.0)
            c = t / T
            trip = int(span / step)
            c = min(c, trip)
            for n, ph, sx in (("hand_r", 0.0, half), ("hand_l", 0.5, -half)):
                u = c + ph
                k, f = np.floor(u), u % 1
                s = smooth((f - 0.55) / 0.45)
                g = grip((k - ph + s) * step + sx)
                g.target = g.target + V(0, 0.05, -0.16) * np.sin(PI * s)
                limbs[n] = g
            x, yaw = (c - 0.25) * step, 0.35 * np.sin(2 * PI * c)
            a *= 0.5
        elif style == "two":
            limbs = {"hand_r": grip(half), "hand_l": grip(-half)}
        else:
            limbs["hand_r"], yaw, x = grip(0.06), turn, -0.05
        body = rot(X, a) @ rot(Z, yaw) @ pitch(0.05)
        pelvis = V(x, 0, H) + rot(X, a) @ V(0, 0, -drop + 0.03)
        for n, s in (("foot_r", 1), ("foot_l", -1)):
            tuck = legs + 0.05 * np.sin(w * t + s)
            limbs[n] = Limb(pelvis + body @ V(0.10 * s, 0.10 + tuck * 0.8, -0.44 + tuck * 0.5), body @ V(0.4 * s, 1, 0), body @ unit(V(0, 0.8, -0.7)))
        if "hand_l" not in limbs:
            limbs["hand_l"] = Limb(pelvis + body @ V(-0.30, 0.10 + free(t), 0.05 + free(t + 3)), body @ V(-1, -0.5, 0), body @ unit(V(-0.1, 0.2, -1)), 0.3, body @ V(1, 0, 0))
        return Pose(pelvis, body, np.eye(3), rot(Z, look(t)) @ pitch(-0.15), limbs)

    return Act([at])


def resting(rng, place, details, limb=None):
    return Act([sitting(rng, "hunched" in details)])


def sleeping(rng, place, details, limb=None):
    """Lying on a side, on the back or on the belly, moving only to breathe."""
    style, side = rng.choice(["side", "side", "back", "belly"]), rng.choice([-1, 1])
    curl, kn, twitch = rng.uniform(0.15, 0.3), rng.uniform(0.14, 0.26), Wobble(rng, 0.01, 0.3)
    roll = {"side": side * 1.35, "back": PI, "belly": 0.0}[style]
    body = rot(Y, roll) @ pitch(PI / 2)

    def at(t):
        b = 0.02 * np.sin(2 * PI * 0.22 * t)
        pelvis = V(0, 0, 0.115 if style != "side" else 0.165)
        W = lambda *p: pelvis + body @ V(*p)  # body space: +y is the belly side, +z is headward
        limbs = {}
        for n, s in (("r", 1), ("l", -1)):
            if style == "side":
                limbs[f"foot_{n}"] = Limb(W(0.06 * s, 0.22 + 0.05 * s, -0.22 - kn * 0.3), body @ V(0, 1, 0.5) + 0.3 * Z, body @ unit(V(0, 0.5, -0.9)))
                limbs[f"hand_{n}"] = Limb(W(0.07 * s, 0.30, 0.40 + 0.08 * s), body @ V(0, 0.4, -1) + 0.5 * Z, body @ unit(V(0, 0.3, 1)), 0.5, body @ V(-s, 0, 0))
            else:
                up = 1 if style == "back" else -0.15
                out = W(0.20 * s, 0.02, -0.40)
                out[2] = 0.055
                limbs[f"foot_{n}"] = Limb(out, V(0.6 * s, -0.5, 1.0 * up), unit(V(0.5 * s, -0.5, 0.6 if style == "back" else -0.1)))
                h = W(0.36 * s, 0, 0.50 if n == "r" else 0.28)
                h[2] = 0.045
                limbs[f"hand_{n}"] = Limb(h, V(s, 0, 0.2), unit(V(0.4 * s, 0.9, 0)), 0.45, -Z if style == "belly" else Z)
        turn = rot(Z, 1.0 * side) if style != "side" else np.eye(3)
        return Pose(pelvis + V(0, 0, 0.3 * b), body @ rot(Z, twitch(t)), pitch((curl if style == "side" else 0) + b), turn @ pitch(0.2 if style == "side" else -0.05), limbs)

    return Act([at])


def eating(rng, place, details, limb=None):
    """Seated, bringing food from the ground or from a held pile to the mouth."""
    base, s = sitting(rng, "hunched" in details), rng.choice([-1, 1])
    n, o = ("r", "l") if s > 0 else ("l", "r")
    T, chew = rng.uniform(2.4, 4.2), rng.uniform(1.8, 2.6)
    pick = V(0.16 * s, rng.uniform(0.38, 0.5), 0.06)
    kind = rng.choice(["fruit", "leaves"])

    def parts(t):
        p = base(t)
        u = (t / T) % 1
        p.head = rot(Z, 0.35 * s * np.sin(2 * PI * t / T) * 0.4) @ pitch(-0.2 + 0.18 * (u < 0.3) + 0.035 * np.sin(2 * PI * chew * t))
        m = mouth(p)
        go = smooth(u / 0.16) if u < 0.5 else 1 - smooth((u - 0.62) / 0.16)
        wrist_m = m + V(0.035 * s, 0.085, -0.055)
        target = pick + V(0, 0, 0.09) + (wrist_m - pick - V(0, 0, 0.09)) * go + V(0.05 * s, 0.10, 0.02) * np.sin(PI * go)
        point = unit((1 - go) * V(-0.1 * s, 0.4, -0.9) + go * V(-0.45 * s, -0.75, 0.35))
        p.limbs[f"hand_{n}"] = Limb(target, V(s, -0.2, -0.8), point, 0.55, unit((1 - go) * V(0, -1, -0.3) + go * V(-0.6 * s, -0.2, 1)))
        p.limbs[f"hand_{o}"] = Limb(V(-0.13 * s, 0.33, 0.24), V(-s, -0.3, -0.4), unit(V(0.6 * s, 0.7, 0)), 0.45, Z)
        return p, target + point * (PALM + 0.3 * FINGERS), go, u

    def props(t):
        _, hand, go, u = parts(t)
        out = [(kind, V(-0.05 * s, 0.38, 0.27))] + [(kind, pick + V(0.07 * i * s, 0.04 * (i % 2), -0.03)) for i in range(3)]
        return out + ([(kind, hand)] if u < 0.42 else [])

    return Act([lambda t: parts(t)[0]], props)


def drinking(rng, place, details, limb=None):
    """Crouched with the face lowered to a trough 0.62 m ahead and 0.16 m high."""
    sip, look = rng.uniform(0.8, 1.2), Wobble(rng, 0.06)
    lift_at = rng.uniform(3, 8)

    def at(t):
        up = smooth(1 - abs(t - lift_at) / 1.0) * 0.8
        bob = 0.012 * np.sin(2 * PI * sip * t)
        tilt = 1.62 - 0.35 * up
        limbs = {"foot_r": _foot(0.13, 0.05), "foot_l": _foot(-0.13, 0.0), "hand_r": _knuckles(0.24, 0.40), "hand_l": _knuckles(-0.24, 0.38)}
        return Pose(V(0, 0, 0.40), pitch(tilt + bob), pitch(0.05), rot(Z, look(t)) @ pitch(-0.72 - 0.35 * up), limbs)

    return Act([at])


def handling_object(rng, place, details, limb=None):
    base, kind = sitting(rng, "hunched" in details), rng.choice(["stick", "box", "ball"])
    a, b, spin, f = Wobble(rng, 0.08, 2.2), Wobble(rng, 0.08, 2.2), Wobble(rng, 0.8, 1.6), rng.uniform(0.7, 1.3)
    c0 = V(0, 0.36, 0.36)

    def at(t):
        p = base(t)
        p.head = rot(Z, 0.5 * a(t)) @ pitch(0.28)
        c = c0 + V(a(t), 0.3 * b(t), 0.5 * b(t + 2))
        for n, s in (("r", 1), ("l", -1)):
            poke = 0.03 * np.sin(2 * PI * f * t + (0 if s > 0 else PI))
            off = V(0.115 * s, -0.05, poke)
            p.limbs[f"hand_{n}"] = Limb(c + rot(Y, 0.4 * spin(t)) @ off, V(s, -0.3, -0.7), unit(V(-0.55 * s, 0.75, 0.1)), 0.5, V(-s, 0, 0))
        return p

    return Act([at], lambda t: [(kind, c0 + V(a(t), 0.05 + 0.3 * b(t), 0.5 * b(t + 2)))])


def rocking(rng, place, details, limb=None):
    """Seated, holding the knees, tipping back and forth in a steady rhythm."""
    T, A, still = rng.uniform(1.1, 1.9), rng.uniform(0.14, 0.24), Wobble(rng, 0.08, 0.3)

    def at(t):
        a = A * np.sin(2 * PI * t / T)
        limbs = {"foot_r": _foot(0.10, 0.30, knee=V(0.1, 0.4, 1)), "foot_l": _foot(-0.10, 0.30, knee=V(-0.1, 0.4, 1))}
        for n, s in (("r", 1), ("l", -1)):
            limbs[f"hand_{n}"] = Limb(V(0.07 * s, 0.40 + 0.10 * a, 0.27), V(s, -0.2, -0.3), unit(V(-1, 0.25 * s, 0) * s), 0.4, -Y)
        return Pose(V(0, 0.10 * a, 0.112 - 0.012 * abs(a)), pitch(0.18 + a), pitch(0.16 + 0.15 * a), rot(Z, still(t)) @ pitch(-0.05), limbs)

    return Act([at])


def hair_plucking(rng, place, details, limb=None):
    """One arm held across the body while the other hand pulls at it in quick tugs, sometimes to the mouth."""
    base, s, T = sitting(rng, "hunched" in details), rng.choice([-1, 1]), rng.uniform(0.9, 1.5)
    n, o = ("r", "l") if s > 0 else ("l", "r")
    spot = Wobble(rng, 0.05, 0.5)
    every = int(rng.integers(3, 6))

    def at(t):
        p = base(t)
        p.head = rot(Z, -0.35 * s) @ pitch(0.30)
        held = V(0.02 * s, 0.34, 0.33)
        p.limbs[f"hand_{o}"] = Limb(held, V(-s, -0.2, -0.5), unit(V(0.9 * s, 0.35, 0.1)), 0.3, V(0, -0.4, -1))
        J, _ = solve(p)
        arm = J[f"elbow_{o}"] + (J[f"wrist_{o}"] - J[f"elbow_{o}"]) * (0.55 + spot(t))
        k, u = int(t / T), (t / T) % 1
        tug = smooth((u - 0.45) / 0.12) * (1 - smooth((u - 0.7) / 0.3))
        target = arm + V(0.075 * s, 0.03, 0.115) + V(0.07 * s, 0.03, 0.10) * tug
        if k % every == every - 1:
            m = mouth(p) + V(0.05 * s, 0.10, -0.05)
            target = target + (m - target) * np.sin(PI * u)
        p.limbs[f"hand_{n}"] = Limb(target, V(s, -0.3, -0.5), unit(V(-0.6 * s, 0.05, -0.8)), 0.7, V(-0.3 * s, -0.9, 0))
        return p

    return Act([at])


def grooming(rng, place, details, limb=None):
    """The first chimp sits behind or beside the second and works through its hair."""
    me, other = sitting(rng, "hunched" in details), sitting(rng)
    gap, turn = rng.uniform(0.50, 0.58), rng.uniform(-0.7, 0.7)
    f, zone = rng.uniform(1.0, 1.7), Wobble(rng, 0.07, 0.35)
    lie = rng.random() < 0.3
    other_pose = sleeping(rng, place, ()).poses[0] if lie else other
    yaw = PI / 2 if lie else turn
    at_o = V(0.05, gap + (0.06 if lie else 0), 0)
    touch = 0.24 if lie else 0.42

    def groomer(t):
        p = me(t)
        p.head = rot(Z, 0.5 * zone(t)) @ pitch(0.18)
        p.body = pitch(0.30)
        for n, s in (("r", 1), ("l", -1)):
            u = (f * t + (0 if s > 0 else 0.5)) % 1
            pinch = np.sin(PI * smooth(u / 0.6)) if u < 0.6 else 0
            target = V(0.075 * s + zone(t), gap - 0.215 - 0.05 * pinch, touch + 0.5 * zone(t + 5) + 0.03 * pinch)
            p.limbs[f"hand_{n}"] = Limb(target, V(s, -0.2, -0.6), unit(V(-0.25 * s, 0.9, -0.25)), 0.35 + 0.5 * pinch, V(-0.5 * s, 0, -0.9))
        return p

    def groomed(t):
        q = other_pose(t)
        if not lie:
            q.head = pitch(0.25) @ rot(Z, 0.3 * zone(t + 9))
        return moved(q, at_o, yaw)

    return Act([groomer, groomed], roles=("grooming", "sleeping" if lie else "resting"))


def playing(rng, place, details, limb=None):
    """Loose wrestling. One may roll onto its back while the other paws at it."""
    T, rolled = rng.uniform(1.0, 1.6), rng.random() < 0.5
    w = [[Wobble(rng, 0.16, 2.6) for _ in range(6)] for _ in range(2)]
    gap = rng.uniform(0.74, 0.90)

    def crouched(k, t):
        q = w[k]
        beat = np.sin(2 * PI * t / T + k * PI)
        pelvis = V(0.5 * q[0](t), 0.05 + 0.35 * q[1](t), 0.25 + 0.05 * beat)
        body = rot(Z, q[2](t) * 1.5) @ rot(Y, q[3](t)) @ pitch(0.45 + 0.15 * beat)
        limbs = {"foot_r": _foot(0.17, 0.10), "foot_l": _foot(-0.17, 0.02)}
        for n, s in (("r", 1), ("l", -1)):
            slap = max(0, np.sin(2 * PI * t / T + k * PI + (0 if s > 0 else PI)))
            limbs[f"hand_{n}"] = Limb(V(0.16 * s + q[4](t), 0.36 + 0.14 * slap, 0.34 + 0.24 * slap + 0.5 * q[5](t)), V(s, -0.5, -0.2), unit(V(-0.2 * s, 1, -0.3)), 0.35, V(0, 0.2, -1))
        return Pose(pelvis, body, pitch(0.10), rot(Z, 2 * q[2](t + 1)) @ pitch(-0.45), limbs)

    def on_back(t):
        q = w[1]
        body = rot(Y, 0.35 * np.sin(2 * PI * t / T * 0.5)) @ rot(X, 1.35)
        pelvis = V(0.3 * q[0](t), 0.05, 0.13)
        limbs = {}
        for n, s in (("r", 1), ("l", -1)):
            k = np.sin(2 * PI * t / T + (0 if s > 0 else PI))
            limbs[f"foot_{n}"] = Limb(pelvis + V(0.13 * s, 0.22 + 0.10 * k, 0.28 + 0.07 * k), V(0.7 * s, 0, 1), unit(V(0, 0.5, 1)), palm=Y)
            limbs[f"hand_{n}"] = Limb(pelvis + V(0.17 * s + q[4](t), -0.05 + 0.13 * k, 0.44 - 0.08 * k), V(s, -0.6, 0), unit(V(-0.2 * s, 0.7, 0.7)), 0.4, V(0, 1, -0.4))
        return Pose(pelvis, body, pitch(0.16), pitch(0.55), limbs)

    second = on_back if rolled else (lambda t: crouched(1, t))
    return Act([lambda t: crouched(0, t), lambda t: moved(second(t), V(0, gap, 0), PI)], roles=("playing", "playing"))


def aggression(rng, place, details, limb=None):
    """An upright charge with arms swinging; the other chimp backs off and crouches."""
    hit, flee = rng.uniform(1.6, 2.4), rng.uniform(0.9, 1.5)
    T, w = rng.uniform(0.42, 0.55), Wobble(rng, 0.12, 1.5)
    far = 1.9

    def charger(t):
        d = far - 0.75
        go = d * smooth(t / hit) + 0.5 * smooth((t - hit - 0.8) / 1.5)
        moving = 1.0 if t < hit + 2.3 else 0.35
        limbs = {}
        for n, s, ph in (("r", 1, 0), ("l", -1, 0.5)):
            c = np.sin(2 * PI * (t / T + ph)) * moving
            limbs[f"foot_{n}"] = _foot(0.14 * s, go + 0.16 * c, 0.052 + 0.07 * max(0, np.cos(2 * PI * (t / T + ph))) * moving)
            up = 0.5 + 0.5 * np.sin(2 * PI * (t / (1.7 * T) + ph))
            limbs[f"hand_{n}"] = Limb(V((0.36 - 0.08 * up) * s, go + 0.22 + 0.16 * up, 0.55 + 0.55 * up), V(s, -0.6, 0), unit(V(0.1 * s, 0.6, 0.5 * up)), 0.5, V(0, 0.5, -1))
        return Pose(V(0.3 * w(t), go, 0.47 + 0.025 * np.sin(4 * PI * t / T) * moving), rot(Z, w(t)) @ pitch(0.42), pitch(0.03), pitch(-0.45), limbs)

    def target(t):
        back = flee * smooth((t - hit * 0.55) / 1.3)
        cow = smooth((t - hit * 0.5) / 0.6)
        shake = 0.01 * np.sin(2 * PI * 6 * t) * cow
        limbs = {}
        for n, s in (("r", 1), ("l", -1)):
            step = 0.06 * abs(np.sin(2 * PI * 2.2 * t + s)) * (0 < t - hit * 0.55 < 1.3)
            limbs[f"foot_{n}"] = _foot(0.15 * s, -back + 0.05, 0.052 + step)
            g, c = _knuckles(0.19 * s, 0.34 - back), V(0.10 * s, 0.30 - back, 0.46)
            limbs[f"hand_{n}"] = Limb(g.target + (c - g.target) * cow * (s > 0), g.pole, g.point if s < 0 or cow < 0.5 else unit(V(-0.3, 0.5, 0.8)), 0.6, g.palm)
        return Pose(V(shake, -back, 0.33 - 0.10 * cow), pitch(0.85 - 0.25 * cow), pitch(0.05 + 0.18 * cow), pitch(-0.75 + 0.45 * cow), limbs)

    return Act([charger, lambda t: moved(target(t), V(0, far, 0), PI)], roles=("aggression", "aggression"))


MAKERS = {f.__name__: f for f in (walking, running, climbing, hanging, resting, sleeping, eating, drinking, handling_object,
                                  grooming, playing, aggression, rocking, hair_plucking)}


def make(behavior: str, seed: int, place: Place, details=(), sizes=(1.0, 1.0), limb: str | None = None) -> Act:
    """World-space poses for a behavior. Sizes are the chimps' scale factors."""
    rng = np.random.default_rng(seed)
    if "limping" in details and limb is None:
        limb = _limb_for(rng)
    # Heights such as a bar are fixed in the world, so express them in this chimp's units.
    s0 = sizes[0]
    local = Place(V(0, 0, 0), 0, place.reach / s0, place.height / s0)
    act = MAKERS[behavior](rng, local, tuple(details), limb)
    wrap = lambda fn, s: (lambda t: moved(scaled(fn(t), s), place.origin, place.yaw))
    pair = sizes if behavior not in TWO else (s0, s0 if behavior == "grooming" else sizes[1])
    R = rot(Z, place.yaw)
    props = act.props
    return Act([wrap(fn, s) for fn, s in zip(act.poses, pair)], lambda t: [(k, place.origin + R @ (p * s0)) for k, p in props(t)], act.roles or (behavior,))
