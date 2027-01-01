"""A grid video of rendered clips as the camera sees them, with each chimp's label. Usage: python scripts/preview.py out.mp4 CLIP_DIR..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from zookeepers.camera_fx import read_video, write_video

out, dirs = sys.argv[1], [Path(d) for d in sys.argv[2:]]
tiles = []
for d in dirs:
    view = json.loads((d / "labels.json").read_text())["views"][0]
    made = []
    for i, f in enumerate(read_video(d / view["file"])):
        f = cv2.resize(f, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        for c in view["chimps"]:
            b = c["boxes"][i] if i < len(c["boxes"]) else None
            if not b or c["behavior"] == "cant_tell":
                continue
            x0, y0, x1, y1 = (int(v * 1.5) for v in b)
            word = c["behavior"].replace("_", " ")
            (w, h), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            x, y = min(x0, f.shape[1] - w - 8), max(y0 - 6, h + 6)
            cv2.rectangle(f, (x0, y0), (x1, y1), (0, 220, 255), 2)
            cv2.rectangle(f, (x, y - h - 6), (x + w + 8, y + 6), (0, 220, 255), -1)
            cv2.putText(f, word, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        made.append(f)
    tiles.append(made)
n = min(map(len, tiles))
cols = 2
tiles += [[np.zeros_like(tiles[0][0])] * n] * (-len(tiles) % cols)
write_video(out, [np.vstack([np.hstack([t[i] for t in tiles[r:r + cols]]) for r in range(0, len(tiles), cols)]) for i in range(n)], 4, 24)
