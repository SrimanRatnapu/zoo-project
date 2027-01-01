"""Real chimp video: download PanAf500 and match its labels to ours.

PanAf500 is wild camera-trap footage under a Non-Commercial Government Licence, so it is for research use only and is
never stored in this repo. Cite Brookes et al., PanAf20K, IJCV 2024. Source: data.bris.ac.uk

Usage: python -m zookeepers.real_data data/real/panaf500
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://data.bris.ac.uk/datasets/1h73erszj3ckn2qjwm4sqmr2wt/PanAf500"
# PanAf500 labels posture, not activity: a "sitting" chimp may be eating. So each label maps to every answer that
# would be right, with the plainest one first.
SEATED = ("resting", "eating", "handling_object", "grooming", "hair_plucking", "rocking", "drinking")
ACCEPT = {
    "sitting": SEATED, "standing": SEATED + ("walking",), "walking": ("walking",), "running": ("running",),
    "climbing_up": ("climbing",), "climbing_down": ("climbing",), "hanging": ("hanging", "climbing"),
}
BRIEF = {"running", "climbing_up", "climbing_down", "hanging"}  # these rarely last long, so shorter clips are allowed
# camera_interaction and sitting_on_back have no match here and are skipped


def fetch(url: str, to: Path) -> None:
    if to.exists():
        return
    part = to.with_suffix(to.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.rename(to)


def listing(path: str, ext: str) -> list[str]:
    html = urllib.request.urlopen(f"{BASE}/{path}/", timeout=60).read().decode()
    return re.findall(rf'href="([A-Za-z0-9_\-]+\.{ext})"', html)


def download(root: Path, splits=("test", "validation", "train"), workers: int = 4) -> None:
    jobs = []
    for s in splits:
        (root / "annotations" / s).mkdir(parents=True, exist_ok=True)
        for f in listing(f"annotations/{s}", "json"):
            jobs.append((f"{BASE}/annotations/{s}/{f}", root / "annotations" / s / f))
            jobs.append((f"{BASE}/videos/{f[:-4]}mp4", root / "videos" / f"{f[:-4]}mp4"))
    (root / "videos").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))


def clips(root: Path, split: str, fps: float = 24.0, seconds: float = 4.0, brief_seconds: float = 2.25, per_ape: int = 1) -> list[dict]:
    """Stretches where one chimpanzee keeps one label for `seconds`, with its box in every frame."""
    out = []
    for f in sorted((root / "annotations" / split).glob("*.json")):
        d = json.loads(f.read_text())
        tracks: dict[int, dict[int, dict]] = defaultdict(dict)
        for fr in d["annotations"]:
            for det in fr["detections"]:
                if str(det.get("species", "")).startswith("chimp"):
                    tracks[det["ape_id"]][fr["frame_id"]] = det
        for ape, tr in tracks.items():
            runs, run = [], []
            for k in sorted(tr):
                b = tr[k]["behaviour"]
                if run and (k != run[-1] + 1 or b != tr[run[-1]]["behaviour"]):
                    runs.append(run)
                    run = []
                run.append(k)
            runs.append(run)
            got = Counter()
            for r in runs:
                b = tr[r[0]]["behaviour"].replace(" ", "_")
                if b not in ACCEPT or got[b] >= per_ape or len(r) < int((brief_seconds if b in BRIEF else seconds) * fps):
                    continue
                n = min(len(r), int(seconds * fps))
                got[b] += 1
                a = r[(len(r) - n) // 2]
                out.append({"video": str(root / "videos" / f"{d['video']}.mp4"), "ape": ape, "split": split, "first_frame": a, "frames": n,
                            "source_label": b, "behavior": ACCEPT[b][0], "accept": list(ACCEPT[b]), "boxes": [tr[a + i]["bbox"] for i in range(n)]})
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/real/panaf500")
    download(root)
    for s in ("train", "validation", "test"):
        c = clips(root, s)
        print(s, len(c), "clips", dict(Counter(x["source_label"] for x in c)))
