"""Chimp skeleton, limb solver and skinning in plain numpy. No Blender needed, so it can be tested anywhere.

Body space: +x is the chimp's right, +y is forward, +z is up. Units are meters for an average adult.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

V = lambda *a: np.array(a, float)
X, Y, Z = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
UPPER_ARM, FOREARM, PALM, FINGERS = 0.29, 0.29, 0.10, 0.10
THIGH, SHIN, FOOT = 0.265, 0.245, 0.21
_ARM = V(0.80, 0, -0.60)
_LEG = V(0.16, 0, -0.987)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def rot(axis, angle):
    a, c, s = unit(axis), np.cos(angle), np.sin(angle)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) * c + s * k + (1 - c) * np.outer(a, a)


def frame(direction, side):
    """Rotation whose first column is `direction` and whose second leans toward `side`."""
    d = unit(direction)
    s = np.asarray(side, float) - np.dot(side, d) * d
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(d, Z if abs(d[2]) < 0.9 else X)
    s = unit(s)
    return np.column_stack([d, s, np.cross(d, s)])


def _rest():
    j = {"pelvis": V(0, 0, 0.57), "spine": V(0, 0, 0.68), "chest": V(0, 0, 0.84), "neck": V(0, 0.02, 1.02),
         "head": V(0, 0.055, 1.09), "head_tip": V(0, 0.09, 1.24)}
    for s, name in ((1, "r"), (-1, "l")):
        arm, leg = _ARM * V(s, 1, 1), _LEG * V(s, 1, 1)
        sh, hip = V(0.155 * s, 0, 0.965), V(0.085 * s, 0, 0.545)
        el = sh + UPPER_ARM * arm
        wr = el + FOREARM * arm
        kn = wr + PALM * arm
        j |= {f"shoulder_{name}": sh, f"elbow_{name}": el, f"wrist_{name}": wr, f"knuckle_{name}": kn, f"finger_{name}": kn + FINGERS * arm}
        knee = hip + THIGH * leg
        ankle = knee + SHIN * leg
        j |= {f"hip_{name}": hip, f"knee_{name}": knee, f"ankle_{name}": ankle, f"toe_{name}": ankle + FOOT * unit(V(0.1 * s, 1, -0.12))}
    return j


REST = _rest()
BONES: dict[str, tuple[str, str]] = {
    "pelvis": ("pelvis", "spine"), "spine": ("spine", "chest"), "chest": ("chest", "neck"),
    "neck": ("neck", "head"), "head": ("head", "head_tip"),
}
for _s in "rl":
    BONES |= {f"upper_arm_{_s}": (f"shoulder_{_s}", f"elbow_{_s}"), f"forearm_{_s}": (f"elbow_{_s}", f"wrist_{_s}"),
              f"palm_{_s}": (f"wrist_{_s}", f"knuckle_{_s}"), f"fingers_{_s}": (f"knuckle_{_s}", f"finger_{_s}"),
              f"thigh_{_s}": (f"hip_{_s}", f"knee_{_s}"), f"shin_{_s}": (f"knee_{_s}", f"ankle_{_s}"),
              f"foot_{_s}": (f"ankle_{_s}", f"toe_{_s}")}
BONE_NAMES = list(BONES)


@dataclass
class Limb:
    """Where a hand or foot should be. `target` is the wrist or ankle."""
    target: np.ndarray
    pole: np.ndarray  # the elbow or knee leans this way
    point: np.ndarray  # direction of the palm or foot
    curl: float = 0.2  # fingers only: 0 straight, 1 fist
    palm: np.ndarray | None = None  # direction the palm faces


@dataclass
class Pose:
    pelvis: np.ndarray
    body: np.ndarray  # pelvis rotation, 3x3
    spine: np.ndarray = field(default_factory=lambda: np.eye(3))  # extra bend, applied at spine and again at chest
    head: np.ndarray = field(default_factory=lambda: np.eye(3))  # extra rotation, half at neck and half at head
    limbs: dict[str, Limb] = field(default_factory=dict)  # hand_r, hand_l, foot_r, foot_l


def _half(r):
    """Half of a rotation."""
    ang = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return np.eye(3)
    ax = V(r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    return rot(ax, ang / 2)


def two_bone(root, target, a, b, pole):
    """Middle and end joint for a limb of lengths a and b, bending toward `pole`."""
    d = target - root
    dist = np.linalg.norm(d)
    u = d / max(dist, 1e-9)
    dist = np.clip(dist, abs(a - b) + 1e-3, (a + b) * 0.999)
    along = (a * a - b * b + dist * dist) / (2 * dist)
    out = np.sqrt(max(a * a - along * along, 0))
    side = np.asarray(pole, float) - np.dot(pole, u) * u
    side = unit(side) if np.linalg.norm(side) > 1e-6 else unit(np.cross(u, X))
    return root + u * along + side * out, root + u * dist


def solve(pose: Pose, scale: float = 1.0) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Joint positions and bone rotations (relative to rest). `scale` is the chimp's size."""
    R, J = {}, {}
    off = lambda a, b: (REST[b] - REST[a]) * scale
    J["pelvis"] = np.asarray(pose.pelvis, float)
    R["pelvis"] = pose.body
    J["spine"] = J["pelvis"] + R["pelvis"] @ off("pelvis", "spine")
    R["spine"] = R["pelvis"] @ pose.spine
    J["chest"] = J["spine"] + R["spine"] @ off("spine", "chest")
    R["chest"] = R["spine"] @ pose.spine
    J["neck"] = J["chest"] + R["chest"] @ off("chest", "neck")
    h = _half(pose.head)
    R["neck"] = R["chest"] @ h
    J["head"] = J["neck"] + R["neck"] @ off("neck", "head")
    R["head"] = R["neck"] @ h
    J["head_tip"] = J["head"] + R["head"] @ off("head", "head_tip")
    for s, sx in (("r", 1), ("l", -1)):
        arm_rest, leg_rest = _ARM * V(sx, 1, 1), _LEG * V(sx, 1, 1)
        sh = J["chest"] + R["chest"] @ off("chest", f"shoulder_{s}")
        L = pose.limbs[f"hand_{s}"]
        # The shoulder girdle slides a little toward far targets, as it does in apes.
        reach = L.target - sh
        sh = sh + unit(reach) * np.clip(np.linalg.norm(reach) - 0.9 * (UPPER_ARM + FOREARM) * scale, 0, 0.06 * scale)
        el, wr = two_bone(sh, L.target, UPPER_ARM * scale, FOREARM * scale, L.pole)
        J |= {f"shoulder_{s}": sh, f"elbow_{s}": el, f"wrist_{s}": wr}
        R[f"upper_arm_{s}"] = frame(el - sh, L.pole) @ frame(arm_rest, -Y).T
        R[f"forearm_{s}"] = frame(wr - el, L.pole) @ frame(arm_rest, -Y).T
        face = L.palm if L.palm is not None else np.cross(unit(L.point), X)
        palm_rest = frame(arm_rest, -Z)  # at rest the palm faces down and in
        R[f"palm_{s}"] = frame(L.point, face) @ palm_rest.T
        J[f"knuckle_{s}"] = wr + unit(L.point) * PALM * scale
        ax = np.cross(unit(L.point), unit(face))
        R[f"fingers_{s}"] = rot(ax, L.curl * 2.0) @ R[f"palm_{s}"]
        J[f"finger_{s}"] = J[f"knuckle_{s}"] + R[f"fingers_{s}"] @ arm_rest * FINGERS * scale
        hip = J["pelvis"] + R["pelvis"] @ off("pelvis", f"hip_{s}")
        L = pose.limbs[f"foot_{s}"]
        kn, an = two_bone(hip, L.target, THIGH * scale, SHIN * scale, L.pole)
        J |= {f"hip_{s}": hip, f"knee_{s}": kn, f"ankle_{s}": an}
        R[f"thigh_{s}"] = frame(kn - hip, L.pole) @ frame(leg_rest, Y).T
        R[f"shin_{s}"] = frame(an - kn, L.pole) @ frame(leg_rest, Y).T
        foot_rest = unit(REST[f"toe_{s}"] - REST[f"ankle_{s}"])
        sole = L.palm if L.palm is not None else -Z
        R[f"foot_{s}"] = frame(L.point, sole) @ frame(foot_rest, -Z).T
        J[f"toe_{s}"] = an + unit(L.point) * FOOT * scale
    return J, R


def skin(verts, weights, idx, pose: Pose, scale: float = 1.0):
    """Linear blend skinning. weights and idx have shape (n, k); idx points into BONE_NAMES."""
    J, R = solve(pose, scale)
    Rm = np.stack([R[b] for b in BONE_NAMES])
    head_rest = np.stack([REST[BONES[b][0]] for b in BONE_NAMES])
    head_pose = np.stack([J[BONES[b][0]] for b in BONE_NAMES])
    T = head_pose - np.einsum("bij,bj->bi", Rm, head_rest) * scale
    out = np.zeros_like(verts)
    for k in range(idx.shape[1]):
        b, w = idx[:, k], weights[:, k:k + 1]
        out += w * (np.einsum("nij,nj->ni", Rm[b], verts) * scale + T[b])
    return out, J
