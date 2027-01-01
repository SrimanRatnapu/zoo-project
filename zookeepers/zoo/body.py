"""Build the chimp's surface from blended shapes around the skeleton, with skin weights, color and fur."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rig import BONE_NAMES, BONES, REST, V, frame, unit

FUR, FACE, HAND, EAR = 0, 1, 2, 3


def _shapes():
    """(kind, part, a, b, radius_a, radius_b) capsules and (kind, part, center, axes, radii) ellipsoids."""
    J, out = REST, []
    cap = lambda part, a, b, ra, rb: out.append(("cap", part, a, b, ra, rb))
    ell = lambda part, c, r, axes=np.eye(3): out.append(("ell", part, c, axes, V(*r)))
    ell(FUR, V(0, -0.01, 0.57), (0.118, 0.10, 0.10))
    ell(FUR, V(0, 0.035, 0.70), (0.135, 0.125, 0.15))
    ell(FUR, V(0, 0.015, 0.88), (0.158, 0.118, 0.16))
    cap(FUR, V(-0.12, -0.01, 0.965), V(0.12, -0.01, 0.965), 0.07, 0.07)
    cap(FUR, V(0, -0.01, 0.97), V(0, 0.04, 1.10), 0.078, 0.066)
    # head
    ell(FUR, V(0, 0.050, 1.170), (0.074, 0.088, 0.072))
    ell(FACE, V(0, 0.100, 1.148), (0.060, 0.050, 0.050))
    cap(FACE, V(-0.038, 0.132, 1.186), V(0.038, 0.132, 1.186), 0.015, 0.015)
    ell(FACE, V(0, 0.150, 1.122), (0.046, 0.050, 0.031))
    ell(FACE, V(0, 0.186, 1.120), (0.036, 0.022, 0.022))
    ell(FACE, V(0, 0.150, 1.100), (0.036, 0.040, 0.020))
    ell(FACE, V(0, 0.162, 1.146), (0.016, 0.012, 0.008))
    for sx, s in ((1, "r"), (-1, "l")):
        ell(EAR, V(0.082 * sx, 0.045, 1.158), (0.010, 0.026, 0.035), frame(V(1, 0.45 * sx, 0), V(0, 1, 0)))
        sh, el, wr, kn = (J[f"{n}_{s}"] for n in ("shoulder", "elbow", "wrist", "knuckle"))
        d = unit(wr - el)
        cap(FUR, sh, el, 0.062, 0.046)
        cap(FUR, el, el + d * 0.12, 0.049, 0.046)
        cap(FUR, el + d * 0.12, wr, 0.046, 0.028)
        across = np.cross(d, unit(np.cross(d, V(0, 1, 0))))  # toward the thumb side
        across = unit(across) * (1 if across[1] > 0 else -1)
        F = frame(d, across)
        ell(HAND, wr + d * 0.055, (0.058, 0.040, 0.019), F)
        for i, off in enumerate((-0.030, -0.010, 0.010, 0.030)):
            base = kn + across * off - d * 0.01
            cap(HAND, base, base + d * (0.092 if i in (1, 2) else 0.078), 0.0125, 0.0095)
        cap(HAND, wr + d * 0.03 + across * 0.03, wr + d * 0.075 + across * 0.062, 0.012, 0.009)
        hip, knee, ank, toe = (J[f"{n}_{s}"] for n in ("hip", "knee", "ankle", "toe"))
        cap(FUR, hip, knee, 0.083, 0.054)
        cap(FUR, knee, knee + (ank - knee) * 0.4, 0.052, 0.050)
        cap(FUR, knee + (ank - knee) * 0.4, ank, 0.050, 0.031)
        f = unit(toe - ank)
        low = V(0, 0, -0.022)
        cap(HAND, ank - f * 0.035 + low * 0.9, ank + f * 0.11 + low, 0.025, 0.030)
        side = unit(np.cross(f, V(0, 0, 1)))
        for off in (-0.026, -0.009, 0.009, 0.026):
            cap(HAND, ank + f * 0.11 + side * off + low, ank + f * 0.19 + side * off * 1.1 + low, 0.0125, 0.010)
        cap(HAND, ank + f * 0.05 - side * sx * 0.02 + low, ank + f * 0.12 - side * sx * 0.066 + low, 0.014, 0.011)
    return out


def _distance(shape, p):
    if shape[0] == "cap":
        _, _, a, b, ra, rb = shape
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)
    _, _, c, axes, r = shape
    q = (p - c) @ axes
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def build(voxel: float = 0.0085, hairs: int = 34000, seed: int = 0) -> dict[str, np.ndarray]:
    from skimage.measure import marching_cubes

    shapes = _shapes()
    lo, hi = V(-0.86, -0.2, -0.02), V(0.86, 0.32, 1.30)
    n = np.ceil((hi - lo) / voxel).astype(int)
    field = np.full(n, 1.0)
    for s in shapes:  # evaluate each shape only near itself
        pts = np.stack([s[2], s[3]]) if s[0] == "cap" else s[2][None]
        rad = (max(s[4], s[5]) if s[0] == "cap" else s[4].max()) + 0.07
        a = np.maximum(((pts.min(0) - rad - lo) / voxel).astype(int), 0)
        b = np.minimum(np.ceil((pts.max(0) + rad - lo) / voxel).astype(int), n)
        ax = [lo[i] + np.arange(a[i], b[i]) * voxel for i in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        box = tuple(slice(a[i], b[i]) for i in range(3))
        k = {FUR: 0.035, FACE: 0.016, HAND: 0.006, EAR: 0.006}[s[1]]
        field[box] = _smin(field[box].ravel(), _distance(s, g), k).reshape(field[box].shape)
    verts, faces, _, _ = marching_cubes(field, 0.0)
    verts = verts * voxel + lo
    faces = faces[:, ::-1]
    tri = verts[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(verts)
    for i in range(3):
        np.add.at(normals, faces[:, i], nrm)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    if ((verts - verts.mean(0)) * normals).sum() < 0:
        faces, normals = faces[:, ::-1], -normals

    dist = np.stack([_distance(s, verts) for s in shapes])
    part = np.array([s[1] for s in shapes])[dist.argmin(0)]
    weights, idx = skin_weights(verts)
    face_part = part[faces]
    rng = np.random.default_rng(seed)
    furry = (face_part == FUR).all(1)
    area = np.linalg.norm(nrm, axis=1) * furry
    pick = rng.choice(len(faces), hairs, p=area / area.sum())
    bc = rng.dirichlet((1, 1, 1), hairs)
    root = np.einsum("nk,nkd->nd", bc, verts[faces[pick]])
    rn = np.einsum("nk,nkd->nd", bc, normals[faces[pick]])
    bone = idx[faces[pick, 0], 0]
    tail = np.stack([REST[BONES[b][1]] - REST[BONES[b][0]] for b in BONE_NAMES])
    groom = tail[bone] / np.linalg.norm(tail[bone], axis=1, keepdims=True)
    trunk = np.isin(bone, [BONE_NAMES.index(b) for b in ("pelvis", "spine", "chest", "neck", "head")])
    groom[trunk] = V(0, -0.35, -1)
    d = rn * 0.55 + groom * 0.75 + rng.normal(0, 0.16, (hairs, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    length = rng.uniform(0.022, 0.045, hairs)
    length[root[:, 2] > 1.13] *= 0.55
    wide = np.cross(d, rn + rng.normal(0, 0.3, (hairs, 3)))
    wide = wide / np.linalg.norm(wide, axis=1, keepdims=True) * 0.0022
    hv = np.stack([root - wide, root + wide, root + d * length[:, None]], 1).reshape(-1, 3)
    near = faces[pick, bc.argmax(1)]
    eyes = np.array([[0.026, 0.1385, 1.164], [-0.026, 0.1385, 1.164]])
    return {"verts": verts.astype(np.float64), "faces": faces.astype(np.int32), "part": part.astype(np.int8),
            "weights": weights, "idx": idx, "hair_verts": hv, "hair_weights": np.repeat(weights[near], 3, 0),
            "hair_idx": np.repeat(idx[near], 3, 0), "eyes": eyes}


def skin_weights(verts, keep: int = 4):
    rad = {"pelvis": .10, "spine": .12, "chest": .13, "neck": .07, "head": .07, "upper_arm": .05, "forearm": .04,
           "palm": .03, "fingers": .02, "thigh": .065, "shin": .042, "foot": .03}
    w = np.zeros((len(verts), len(BONE_NAMES)))
    for i, b in enumerate(BONE_NAMES):
        a, c = REST[BONES[b][0]], REST[BONES[b][1]]
        ab = c - a
        t = np.clip(((verts - a) @ ab) / (ab @ ab), 0, 1)
        d = np.linalg.norm(verts - a - t[:, None] * ab, axis=1)
        base = b.rsplit("_", 1)[0] if b[-2:] in ("_r", "_l") else b
        w[:, i] = np.exp(-(np.maximum(d, 0) / (rad[base] * 0.62)) ** 2) + 1e-12
        if b.endswith("_r"):
            w[:, i] *= verts[:, 0] > (0.0 if "thigh" in b else 0.02)
        if b.endswith("_l"):
            w[:, i] *= verts[:, 0] < (0.0 if "thigh" in b else -0.02)
    head = (verts[:, 2] > 1.12) | ((verts[:, 1] > 0.10) & (verts[:, 2] > 1.05))  # keep the face rigid
    w[head] = 0
    w[head, BONE_NAMES.index("head")] = 1
    idx = np.argsort(-w, axis=1)[:, :keep]
    top = np.take_along_axis(w, idx, 1)
    return top / top.sum(1, keepdims=True), idx


def load(cache: str | Path = "data/chimp_body.npz") -> dict[str, np.ndarray]:
    """Build once, then reuse. Delete the file after changing this module."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **build())
    with np.load(cache) as f:
        return {k: f[k] for k in f.files}
