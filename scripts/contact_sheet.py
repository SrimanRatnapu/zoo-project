"""Draw each behavior as a strip of frames, to check the movement by eye.

Usage: python scripts/contact_sheet.py out.png [behavior ...] [--frames 4] [--seed 1] [--detail limping]
"""
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

from zookeepers.zoo import body, motions, stage
from zookeepers.zoo.rig import V

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("behaviors", nargs="*", default=list(motions.MAKERS))
ap.add_argument("--frames", type=int, default=4)
ap.add_argument("--step", type=float, default=0.45)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--detail", action="append", default=[])
ap.add_argument("--size", type=int, default=260)
ap.add_argument("--view", default="side")
a = ap.parse_args()
b = body.load()
rows = []
with tempfile.TemporaryDirectory() as tmp:
    for name in a.behaviors:
        stage.reset(a.size, a.size, 10)
        stage.sun()
        stage.mesh("floor", [(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [(0, 1, 2, 3)], stage.material("floor", (0.22, 0.27, 0.13), noise=0.3))
        place = motions.Place(V(0, 0, 0), 0, 3.0, 2.3)
        act = motions.make(name, a.seed, place, a.detail)
        chimps = [stage.ChimpMesh(b, f"C{i}", seed=i) for i in range(len(act.poses))]
        if name == "climbing":
            stage.mesh("pole", [(x * 0.05, 0.30 + y * 0.05, z) for z in (0, 3) for x, y in ((-.7, -.7), (.7, -.7), (.7, .7), (-.7, .7))],
                       [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], stage.material("wood", (0.25, 0.15, 0.08)))
        if name == "hanging":
            stage.mesh("bar", [(x, y * 0.025, 2.3 + z * 0.025) for x in (-3, 4) for y, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                       [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], stage.material("wood", (0.25, 0.15, 0.08)))
        cam = None
        cells = []
        for i in range(a.frames):
            t = 0.3 + i * a.step
            pts = np.concatenate([c.update(p(t))[0] for c, p in zip(chimps, act.poses)])
            mid = (pts.min(0) + pts.max(0)) / 2
            if cam:
                stage.bpy.data.objects.remove(cam)
            away = {"side": V(2.3, 1.4, 0.7), "front": V(0.5, 2.6, 0.6), "high": V(2.2, 1.2, 2.2), "back": V(1.2, -2.3, 0.6)}[a.view] * (1.35 if len(chimps) > 1 else 1)
            cam = stage.camera(mid + away, mid, 32)
            stage.save(f"{tmp}/x.png")
            cells.append(cv2.imread(f"{tmp}/x.png"))
        row = np.hstack(cells)
        cv2.putText(row, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        rows.append(row)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, np.vstack(rows))
