"""Make a clean render look like a real zoo camera. Boxes are moved to match the lens bend."""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Look:
    height: int = 240  # lines the sensor really resolves
    bend: float = 0.12  # wide-angle lens
    soft: float = 0.6  # blur in pixels at sensor size
    trail: float = 0.25  # share of the previous frame left in this one
    noise: float = 0.03
    wash: float = 0.1  # lifted blacks, weak color
    warm: float = 0.0  # negative is blue, positive is yellow
    gain: float = 1.0
    gray: bool = False  # night mode
    dirt: float = 0.0
    rain: float = 0.0
    crf: int = 34  # video compression; higher is blockier
    stamp: bool = True
    seed: int = 0

    def usable(self, lines: float) -> float:
        """Lines of real detail left on something `lines` tall, after blur and noise. A good camera keeps nearly all of them."""
        return lines / (1 + 0.45 * max(self.soft - 0.2, 0) + 7 * max(self.noise - 0.008, 0))

    @classmethod
    def sample(cls, seed: int, indoor=False, dim=1.0) -> "Look":
        r = np.random.default_rng(seed)
        bad = r.beta(1.6, 1.8)  # 0 is a good modern camera, 1 is a very poor one
        mix = lambda a, b: float(a + (b - a) * np.clip(bad + r.normal(0, 0.15), 0, 1))
        return cls(height=int(mix(360, 130)), bend=float(r.uniform(0.02, 0.22)), soft=mix(0.2, 1.1), trail=mix(0.05, 0.42),
                   noise=mix(0.008, 0.05) * (1.7 if dim < 0.5 else 1.0), wash=mix(0.0, 0.28), warm=float(r.normal(0, 0.06)),
                   gain=float(r.uniform(0.85, 1.2)), gray=bool(dim < 0.5 and r.random() < 0.6), dirt=float(r.choice([0, 0, 0.5, 1.0]) * bad),
                   rain=0.0 if indoor else float(r.choice([0, 0, 0, 0.7])), crf=int(mix(25, 40)), stamp=bool(r.random() < 0.75), seed=seed)


def bend_box(box, k, w, h, clip=True):
    """Where a box lands after the lens bend. With clip=False the part pushed out of the picture is kept."""
    if k == 0:
        return box
    x0, y0, x1, y1 = box
    pts = np.array([(x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)], float)
    c, s = np.array([w / 2, h / 2]), w / 2
    rc2 = 1 + (h / w) ** 2
    src = (pts - c) / s * (1 + k * rc2)
    d = src.copy()
    for _ in range(12):
        d = src / (1 + k * (d ** 2).sum(1, keepdims=True))
    out = d * s + c
    if not clip:
        return [float(v) for v in (*out.min(0), *out.max(0))]
    return [float(np.clip(out[:, 0].min(), 0, w)), float(np.clip(out[:, 1].min(), 0, h)), float(np.clip(out[:, 0].max(), 0, w)), float(np.clip(out[:, 1].max(), 0, h))]


def apply(frames: list[np.ndarray], look: Look, fps: float, clock: str = "2027-01-14 10:32:10", name: str = "CAM 1") -> list[np.ndarray]:
    """BGR uint8 frames in, same size out."""
    from datetime import datetime, timedelta

    r = np.random.default_rng(look.seed)
    H, W = frames[0].shape[:2]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = (gx - W / 2) / (W / 2), (gy - H / 2) / (W / 2)
    f = (1 + look.bend * (nx * nx + ny * ny)) / (1 + look.bend * (1 + (H / W) ** 2))
    mx, my = nx * f * W / 2 + W / 2, ny * f * W / 2 + H / 2
    h, w = look.height, int(round(look.height * W / H / 2) * 2)
    vign = 1 - 0.22 * (nx * nx + ny * ny)
    smudge = np.zeros((H, W), np.float32)
    for _ in range(int(look.dirt * 7)):
        cv2.circle(smudge, (int(r.integers(W)), int(r.integers(H))), int(r.integers(8, 42)), float(r.uniform(0.15, 0.5)), -1)
    smudge = cv2.GaussianBlur(smudge, (0, 0), 9)
    start, out, prev = datetime.fromisoformat(clock), [], None
    for i, img in enumerate(frames):
        x = cv2.remap(img, mx, my, cv2.INTER_LINEAR).astype(np.float32) / 255
        if prev is not None:
            x = x * (1 - look.trail) + prev * look.trail
        prev = x
        x = x * look.gain * vign[..., None]
        if look.rain:
            layer = np.zeros((H, W), np.float32)
            for _ in range(int(160 * look.rain)):
                a, b, n = int(r.integers(W)), int(r.integers(H)), int(r.integers(8, 24))
                cv2.line(layer, (a, b), (a + n // 6, b + n), float(r.uniform(0.1, 0.3)), 1)
            x = x + layer[..., None]
        x = x * (1 - smudge[..., None]) + 0.55 * smudge[..., None]
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
        if look.soft > 0.05:
            x = cv2.GaussianBlur(x, (0, 0), look.soft)
        g = x.mean(2, keepdims=True)
        x = g + (x - g) * (0.0 if look.gray else 1 - look.wash)
        x = x * (1 - 0.5 * look.wash) + 0.28 * look.wash
        if not look.gray:
            x = x * np.array([1 - look.warm, 1, 1 + look.warm], np.float32)
        grain = r.normal(0, 1, (h, w, 1)) * 0.8 + r.normal(0, 1, (h, w, 3)) * (0.0 if look.gray else 0.6)
        x = x + grain * look.noise * (1.3 - np.clip(x, 0, 1))
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR)
        if look.stamp:
            s = (start + timedelta(seconds=i / fps)).strftime("%Y-%m-%d %H:%M:%S") + "  " + name
            k = H / 720
            (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_PLAIN, 2.0 * k, 1)
            cv2.rectangle(x, (int(10 * k), int(28 * k) - th), (int(22 * k) + tw, int(42 * k)), (20, 20, 20), -1)
            cv2.putText(x, s, (int(16 * k), int(34 * k)), cv2.FONT_HERSHEY_PLAIN, 2.0 * k, (240, 240, 240), 1, cv2.LINE_AA)
        out.append(x)
    return out


def write_video(path, frames, fps, crf=20):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")


def read_video(path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


look_dict = asdict
