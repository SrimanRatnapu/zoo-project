"""Turn rendered clips and real clips into training examples and a fixed real test set.

Each example is a short video of one chimp, cropped around it with room to see its surroundings and with its box drawn,
plus the JSON answer the small model should give. The output uses the chat layout that Qwen trainers accept.

Usage: python -m zookeepers.dataset synthetic out/batch data/sets/train
       python -m zookeepers.dataset real data/real/panaf500 data/sets
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .camera_fx import write_video
from .spec import LABELS, MODEL_FIELDS, PROMPT

SIDE = 448


def crop_window(boxes, w: int, h: int, pad: float = 0.6) -> tuple[int, int, int, int]:
    """One fixed square for the whole clip, so the chimp's own movement stays visible."""
    b = np.array([x for x in boxes if x])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max((x1 - x0), (y1 - y0)) * (1 + pad)
    side = min(max(side, h * 0.3), max(w, h))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(cx - side / 2), int(cy - side / 2), int(side), int(side)


def chimp_video(frames, boxes, out: Path, fps: float) -> None:
    h, w = frames[0].shape[:2]
    x, y, s, _ = crop_window(boxes, w, h)
    made = []
    for f, b in zip(frames, boxes):
        f = f.copy()
        if b:
            cv2.rectangle(f, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), max(1, round(s / 300)))
        canvas = np.zeros((s, s, 3), np.uint8)
        X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + s, w), min(y + s, h)
        canvas[Y0 - y:Y1 - y, X0 - x:X1 - x] = f[Y0:Y1, X0:X1]
        made.append(cv2.resize(canvas, (SIDE, SIDE), interpolation=cv2.INTER_AREA if s > SIDE else cv2.INTER_LINEAR))
    write_video(out, made, fps, 18)


def chat(video: str, answer: dict | None, meta: dict) -> dict:
    m = [{"role": "user", "content": [{"type": "video", "video": video}, {"type": "text", "text": PROMPT}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer)}]})
    return {"messages": m, "meta": meta}


def synthetic(src: Path, out: Path) -> Counter:
    from .camera_fx import read_video

    (out / "videos").mkdir(parents=True, exist_ok=True)
    seen = Counter()
    with open(out / "examples.jsonl", "w") as f:
        for lab in sorted(src.glob("*/labels.json")):
            info = json.loads(lab.read_text())
            for view in info["views"]:
                frames = None
                for c in view["chimps"]:
                    if sum(b is not None for b in c["boxes"]) < len(c["boxes"]) * 0.4:
                        continue  # the tracker would not have found this one
                    frames = frames or read_video(lab.parent / view["file"])
                    name = f"{lab.parent.name}_{Path(view['file']).stem}_{c['chimp_id']}.mp4"
                    chimp_video(frames, c["boxes"], out / "videos" / name, info["plan"]["fps"])
                    f.write(json.dumps(chat(f"videos/{name}", {k: c[k] for k in MODEL_FIELDS},
                                            {"source": "sim", "scene": lab.parent.name, "true_behavior": c["true_behavior"], "accept": [c["behavior"]]})) + "\n")
                    seen[c["behavior"]] += 1
    return seen


def real(root: Path, out: Path, test_size: int = 300, fps: int = 4, seed: int = 7) -> dict[str, Counter]:
    """A test set balanced across labels as far as the footage allows, and a training set from the remaining videos.

    Splits are by video, so nothing in the test set is ever seen in training.
    """
    from . import real_data

    rng = random.Random(seed)
    train = real_data.clips(root, "train", per_ape=3)
    test = real_data.clips(root, "test", per_ape=3) + real_data.clips(root, "validation", per_ape=3)
    # The official test and validation videos give only about 100 clips, so some training videos move to the test set:
    # first those with rare movements, which the 3D zoo can teach but only real video can test.
    rare = sorted({c["video"] for c in train if c["source_label"] in real_data.BRIEF})
    common = sorted({c["video"] for c in train} - set(rare))
    rng.shuffle(rare)
    rng.shuffle(common)
    moved = set(rare[: len(rare) * 2 // 3] + common[: len(common) * 2 // 5])
    pools = {"real_test": test + [c for c in train if c["video"] in moved], "real_train": [c for c in train if c["video"] not in moved]}
    limits = {"real_test": test_size, "real_train": 500}
    done = {}
    for name, pool in pools.items():
        rng.shuffle(pool)
        by: dict[str, list] = {}
        for c in pool:
            by.setdefault(c["source_label"], []).append(c)
        chosen = []
        while len(chosen) < limits[name] and any(by.values()):  # round robin keeps rare labels in
            for k in list(by):
                if by[k] and len(chosen) < limits[name]:
                    chosen.append(by[k].pop())
        d = out / name
        (d / "videos").mkdir(parents=True, exist_ok=True)
        with open(d / "examples.jsonl", "w") as f:
            for i, c in enumerate(sorted(chosen, key=lambda c: (c["video"], c["ape"], c["first_frame"]))):
                cap = cv2.VideoCapture(c["video"])
                step = (cap.get(cv2.CAP_PROP_FPS) or 24) / fps
                cap.set(cv2.CAP_PROP_POS_FRAMES, c["first_frame"] - 1)
                got = [cap.read() for _ in range(c["frames"])]
                keep = [int(k) for k in np.arange(0, c["frames"], step)]
                frames, boxes = [got[k][1] for k in keep if got[k][0]], [c["boxes"][k] for k in keep if got[k][0]]
                if len(frames) < 8:
                    continue
                v = f"videos/{name}_{i:04d}.mp4"
                chimp_video(frames, boxes, d / v, fps)
                # Real labels have no notes, so training on these teaches the behavior only.
                answer = {"behavior": c["behavior"]} if name == "real_train" else None
                f.write(json.dumps(chat(v, answer, {"source": "panaf500", "video": Path(c["video"]).stem, "source_label": c["source_label"], "accept": c["accept"]})) + "\n")
        done[name] = Counter(c["source_label"] for c in chosen)
    return done


def parse(text: str) -> dict | None:
    """Read a model's answer. Returns None when it is not usable."""
    a, b = text.find("{"), text.rfind("}")
    try:
        d = json.loads(text[a:b + 1])
        d["behavior"] = str(d["behavior"]).strip().lower().replace(" ", "_").replace("'", "")
        return d if d["behavior"] in LABELS else None
    except (ValueError, KeyError, TypeError):
        return None


def grade(examples: list[dict], answers: list[str]) -> dict:
    """Average per-label accuracy, so common behaviors do not hide failures on rare ones."""
    right, total, bad = Counter(), Counter(), 0
    for e, t in zip(examples, answers, strict=True):
        k = e["meta"].get("source_label") or e["meta"]["accept"][0]
        total[k] += 1
        d = parse(t)
        bad += d is None
        right[k] += d is not None and d["behavior"] in e["meta"]["accept"]
    per = {k: right[k] / total[k] for k in total}
    return {"balanced_accuracy": sum(per.values()) / max(len(per), 1), "accuracy": sum(right.values()) / max(sum(total.values()), 1),
            "unreadable": bad / max(len(examples), 1), "per_label": per, "counts": dict(total)}


if __name__ == "__main__":
    kind, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    print(synthetic(src, out) if kind == "synthetic" else real(src, out))
