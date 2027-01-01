"""Render a planned clip and write its labels.

Each clip folder gets clean.mp4, camera.mp4 (with zoo camera effects) and labels.json.
Usage: python -m zookeepers.zoo.render OUT_DIR --count 2 [--first 0] [--split train] [--must eating] [--gpu]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .. import camera_fx
from ..notes import make_note, note_problems
from ..spec import CANT_TELL, GROUPS
from . import body as body_mod
from . import plan as plan_mod
from .plan import CAST, ENCLOSURES, ClipPlan

PROP = {"fruit": ((0.55, 0.16, 0.04), 0.042), "leaves": ((0.10, 0.24, 0.05), 0.055), "stick": ((0.25, 0.16, 0.09), 0.03),
        "box": ((0.40, 0.28, 0.16), 0.075), "ball": ((0.60, 0.07, 0.05), 0.085)}
# Smallest height, in usable sensor lines (see Look.usable), at which each action can be told apart.
NEEDS = {"hair_plucking": 40, "eating": 26, "handling_object": 26, "drinking": 22, "grooming": 25}
LOOKS_LIKE = {"hair_plucking": "resting", "eating": "resting", "handling_object": "resting", "drinking": CANT_TELL, "grooming": "resting"}
MIN_LINES = 13


def _in_sight(scene, deps, cam, eye, p) -> bool:
    """Whether a hand can be seen: in the picture, and not behind its own body or anything else."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    s, d = world_to_camera_view(scene, cam, Vector(p)), p - eye
    L = float(np.linalg.norm(d))
    return 0 < s.x < 1 and 0 < s.y < 1 and not scene.ray_cast(deps, Vector(eye), Vector(d / L), distance=L - 0.1)[0]


def render(plan: ClipPlan, width=640, height=360, samples=6, gpu=False):
    """Returns clean frames and the raw facts per chimp: boxes and how much of it shows."""
    import tempfile

    import bpy
    import cv2
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    from . import sets, stage

    scene = stage.reset(width, height, samples)
    if gpu:
        stage.use_gpu()
    getattr(sets, plan.enclosure)(plan.light["ground"])
    sets.lights(plan)
    at = ENCLOSURES[plan.enclosure].cameras[plan.camera][0]
    shift = np.array(plan.camera_shift) * (0.4 if plan.enclosure == "room" else 1)
    cam = stage.camera(np.array(at) + shift * (1, 1, 0.3), np.array(plan.aim) + shift * 0.5, plan.fov)
    shape = body_mod.load()
    actors = []  # (chimp id, mesh, pose function, part index, role)
    for k, part in enumerate(plan.parts):
        act = part.act()
        for c, fn, role in zip(part.chimps, act.poses, act.roles):
            actors.append((c, stage.ChimpMesh(shape, c, seed=int(c[1:]), **CAST[c]), fn, k, role))
    acts, props = [p.act() for p in plan.parts], {}
    n = int(round(plan.seconds * plan.fps))
    facts = {a[0]: {"boxes": [], "shown": [], "hands": []} for a in actors}
    frames = []
    rng = np.random.default_rng(plan.seed)
    probe = {a[0]: rng.choice(len(shape["verts"]), 70, replace=False) for a in actors}
    M = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            t = i / plan.fps
            for c, m, fn, _, _ in actors:
                m.update(fn(t))
            used = set()
            for k, act in enumerate(acts):
                for j, (kind, pos) in enumerate(act.props(t)):
                    key = (k, j)
                    if key not in props:
                        col, r = PROP[kind]
                        mat = stage.material(f"prop_{kind}", col, 0.6)
                        props[key] = stage.ball(f"prop{k}_{j}", pos, r, mat, (3.6, .4, .4) if kind == "stick" else (1, 1, .55) if kind == "leaves" else (1, 1, 1))
                    props[key].location = pos
                    props[key].hide_render = False
                    used.add(key)
            for key, ob in props.items():
                if key not in used:
                    ob.hide_render = True
            bpy.context.view_layer.update()
            if M is None:
                # Camera matrix once; the camera never moves.
                deps = bpy.context.evaluated_depsgraph_get()
                P = np.array(cam.calc_matrix_camera(deps, x=width, y=height))
                M = P @ np.array(cam.matrix_world.inverted())
            for c, m, *_ in actors:
                q = np.column_stack([m.v, np.ones(len(m.v))]) @ M.T
                ahead = q[:, 3] > 0.05
                if not ahead.any():
                    facts[c]["boxes"].append(None)
                    continue
                xy = q[ahead, :2] / q[ahead, 3:4]
                px = np.column_stack([(xy[:, 0] + 1) / 2 * width, (1 - xy[:, 1]) / 2 * height])
                x0, y0 = px.min(0)
                x1, y1 = px.max(0)
                inside = ((px[:, 0] > 0) & (px[:, 0] < width) & (px[:, 1] > 0) & (px[:, 1] < height)).mean()
                b = [float(np.clip(x0, 0, width)), float(np.clip(y0, 0, height)), float(np.clip(x1, 0, width)), float(np.clip(y1, 0, height))]
                facts[c]["boxes"].append(b if inside > 0.02 and b[2] - b[0] > 2 and b[3] - b[1] > 2 else None)
            if i % max(1, n // 6) == 0:
                deps = bpy.context.evaluated_depsgraph_get()
                eye = np.array(cam.matrix_world.translation)
                for c, m, *_ in actors:
                    mine, seen = {m.ob.name, m.hair.name}, 0
                    pts = m.v[probe[c]]
                    for p in pts:
                        d = p - eye
                        L = np.linalg.norm(d)
                        hit, loc, _, _, ob, _ = scene.ray_cast(deps, Vector(eye), Vector(d / L), distance=L + 0.02)
                        s = world_to_camera_view(scene, cam, Vector(p))
                        seen += (not hit or ob.name in mine or (np.array(loc) - eye) @ d / L > L - 0.05) and 0 < s.x < 1 and 0 < s.y < 1
                    facts[c]["shown"].append(seen / len(pts))
                    facts[c]["hands"].append(max(_in_sight(scene, deps, cam, eye, m.J[f"knuckle_{s}"]) for s in "rl"))
            stage.save(f"{tmp}/f.png")
            frames.append(cv2.imread(f"{tmp}/f.png"))
    return frames, {c: {**facts[c], "part": k, "role": role} for c, _, _, k, role in actors}


def contrast(frames, boxes) -> float:
    """How far a chimp stands out from its surroundings, in units of local noise."""
    out = []
    for f, b in list(zip(frames, boxes))[::5]:
        if b is None:
            continue
        g = f.astype(np.float32).mean(2)
        x0, y0, x1, y1 = (int(v) for v in b)
        w, h = max(x1 - x0, 4), max(y1 - y0, 4)
        core = g[y0 + h // 4:y1 - h // 4 + 1, x0 + w // 4:x1 - w // 4 + 1]
        X0, Y0 = max(x0 - w // 2, 0), max(y0 - h // 2, 0)
        ring = g[Y0:y1 + h // 2, X0:x1 + w // 2].copy()
        ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = np.nan
        ring = ring[~np.isnan(ring)]
        if core.size and ring.size:
            out.append(abs(core.mean() - ring.mean()) / (6 + 0.35 * ring.std()))
    return float(np.median(out)) if out else 0.0


def label(plan: ClipPlan, facts: dict, look: camera_fx.Look, video, width=640, height=360) -> list[dict]:
    """What a careful person could say from the degraded video, which can be less than what really happened."""
    rng = random.Random(plan.seed * 7 + look.seed)
    out = []
    mid = {c: np.mean([plan.parts[f["part"]].place["origin"]], 0) for c, f in facts.items()}
    for c, f in facts.items():
        part = plan.parts[f["part"]]
        boxes = [None if b is None else [round(v, 1) for v in camera_fx.bend_box(b, look.bend, width, height)] for b in f["boxes"]]
        ok = [b for b in boxes if b]
        lines = look.usable(float(np.median([b[3] - b[1] for b in ok])) * look.height / height) if ok else 0.0
        # The lens bend pushes the edges of the picture out of view.
        kept = [(b[2] - b[0]) * (b[3] - b[1]) / max((q[2] - q[0]) * (q[3] - q[1]), 1e-6)
                for b, q in ((b, camera_fx.bend_box(r, look.bend, width, height, clip=False)) for b, r in zip(boxes, f["boxes"]) if b)]
        shown = float(np.median(f["shown"])) * (float(np.median(kept)) if kept else 0.0)
        vis = "hidden" if shown < 0.2 or len(ok) < len(boxes) / 2 else "partial" if shown < 0.75 else "clear"
        stands_out = contrast(video, boxes)
        truth = f["role"]
        seen = truth
        if vis == "hidden" or lines < MIN_LINES or stands_out < 0.6:
            seen, vis = CANT_TELL, "hidden" if vis == "hidden" else "partial"
        elif lines < NEEDS.get(truth, 0) or (truth in NEEDS and truth != "drinking" and np.mean(f["hands"]) < 0.5):  # too small, or the hands are out of sight
            seen = LOOKS_LIKE[truth]
        mine = part.details if c == part.chimps[0] else []
        details = [d for d in mine if seen != CANT_TELL and lines >= 24 and (d != "limping" or seen in GROUPS["moving"])]
        partner = next((x for x in part.chimps if x != c), None)
        near = sorted(o for o in facts if o != c and np.linalg.norm(mid[o] - mid[c]) < 2.0)
        words = (part.limb or "hand_l").split("_")
        # The note names the partner as "another chimp": the small model sees one box and no ids.
        note = make_note(seen, part.location, rng, None, details, f"{'right' if words[1] == 'r' else 'left'} {words[0]}", vis, receiving=c != part.chimps[0])
        assert not note_problems(note, details=details), note
        out.append({"chimp_id": c, "behavior": seen, "true_behavior": truth, "details": details, "visibility": vis, "note": note, "location": part.location,
                    "near": near, "partner": partner, "shown": round(shown, 2), "sensor_lines": round(lines, 1), "contrast": round(stands_out, 2), "boxes": boxes})
    return out


def write_clip(plan: ClipPlan, out: Path, width=640, height=360, samples=6, gpu=False, looks=1) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frames, facts = render(plan, width, height, samples, gpu)
    camera_fx.write_video(out / "clean.mp4", frames, plan.fps, 16)
    views = []
    for k in range(looks):
        look = camera_fx.Look.sample(plan.seed * 100 + k, plan.enclosure == "room", plan.light["dim"])
        r = random.Random(look.seed)
        clock = f"2027-{r.randint(1, 12):02d}-{r.randint(1, 28):02d} {r.randint(7, 18):02d}:{r.randint(0, 59):02d}:{r.randint(0, 49):02d}"
        name = f"camera{k or ''}.mp4"
        video = camera_fx.apply(frames, look, plan.fps, clock, plan.camera.upper().replace("CAM", "CAM "))
        camera_fx.write_video(out / name, video, plan.fps, look.crf)
        views.append({"file": name, "look": camera_fx.look_dict(look), "chimps": label(plan, facts, look, video, width, height)})
    info = {"plan": plan.to_dict(), "width": width, "height": height, "views": views, "facts": facts, "render_seconds": round(time.time() - t0, 1)}
    (out / "labels.json").write_text(json.dumps(info))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--must")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--looks", type=int, default=1, help="camera versions per scene")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    for s in range(a.first, a.first + a.count):
        d = Path(a.out) / f"{a.split}_{s:06d}"
        if (d / "labels.json").exists():
            continue  # so an interrupted run can pick up where it stopped
        p = plan_mod.make_plan(s + (10_000_000 if a.split == "test" else 0), must=a.must, split=a.split, seconds=a.seconds, fps=a.fps)
        info = write_clip(p, d, samples=a.samples, gpu=a.gpu, looks=a.looks)
        print(d.name, f"{info['render_seconds']}s", [(c["chimp_id"], c["behavior"], c["visibility"]) for c in info["views"][0]["chimps"]], flush=True)
