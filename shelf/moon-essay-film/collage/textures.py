"""Procedural paper, card, cloth and chalkboard, plus cut-paper shapes."""
import zlib
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter


def _noise(rng, w, h, cell):
    small = rng.random((max(2, int(h / cell)), max(2, int(w / cell)))).astype(np.float32)
    im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255 - 0.5


@lru_cache(maxsize=64)
def paper(color, w, h, kind="card", seed=0, strength=1.0):
    rng = np.random.default_rng(zlib.crc32(f"{color}{kind}{seed}".encode()))
    base = np.array(ImageColor.getrgb(color)[:3], np.float32)
    v = _noise(rng, w, h, 90) * 16 + _noise(rng, w, h, 14) * 9 + (rng.random((h, w)).astype(np.float32) - 0.5) * 20
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    if kind == "laid":        # horizontal ribbed stock
        v = v + np.sin(y * 2 * np.pi / 11) * 7
    elif kind == "linen":     # woven cloth
        v = v + np.sin(y * 2 * np.pi / 6) * 6 + np.sin(x * 2 * np.pi / 6) * 6 + _noise(rng, w, h, 3) * 18
    elif kind == "stripe":
        v = v + np.where((x // 70) % 2 == 0, 7.0, -7.0) + _noise(rng, w, h, 4) * 10
    elif kind == "chalk":
        v = v * 1.5 + np.clip(_noise(rng, w, h, 220), 0, 1) * 60
    elif kind == "flat":
        v = v * 0.25
    rgb = base[None, None, :] + (v * strength)[..., None]
    if kind in ("card", "laid", "chalk"):   # stray pale flecks
        flecks = (rng.random((h, w)) > 0.9996)
        flecks = np.asarray(Image.fromarray((flecks * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
        rgb[flecks] += 45
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")


def _wobble(points, rng, amp, step=18):
    """Resample a closed outline and roughen it like hand-cut paper."""
    out = []
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        n = max(1, int(np.hypot(x1 - x0, y1 - y0) / step))
        for i in range(n):
            t = i / n
            out.append((x0 + (x1 - x0) * t + rng.normal(0, amp), y0 + (y1 - y0) * t + rng.normal(0, amp)))
    return out


def shape(kind, color, w, h, texture="card", seed=1, points=None, edge=1.6, tail=(0.25, 1.0)):
    """A paper shape of size w x h: rect, ellipse, hill, bubble, roof, polygon."""
    ss = 2
    W, H = w * ss, h * ss
    rng = np.random.default_rng(seed)
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    m = 6 * ss
    ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    if kind == "rect":
        d.polygon(_wobble([(m, m), (W - m, m), (W - m, H - m), (m, H - m)], rng, edge * ss), fill=255)
    elif kind == "ellipse":
        pts = [(W / 2 + np.cos(a) * (W / 2 - m), H / 2 + np.sin(a) * (H / 2 - m)) for a in ang]
        d.polygon(_wobble(pts, rng, edge * ss), fill=255)
    elif kind == "hill":
        top = [(x, H * 0.02 + H * 0.16 * ((x / W - 0.5) * 2) ** 2 + m) for x in np.linspace(m, W - m, 40)]
        d.polygon(_wobble(top + [(W - m, H - m), (m, H - m)], rng, edge * ss), fill=255)
    elif kind == "bubble":
        pts = [(W / 2 + np.cos(a) * (W / 2 - m), H * 0.4 + np.sin(a) * (H * 0.4 - m)) for a in ang]
        d.polygon(_wobble(pts, rng, edge * ss), fill=255)
        tx, ty = tail[0] * W, tail[1] * H - m
        d.polygon([(W * 0.36, H * 0.7), (W * 0.54, H * 0.74), (tx, ty)], fill=255)
    elif kind == "roof":
        d.polygon(_wobble([(W / 2, m), (W - m, H - m), (m, H - m)], rng, edge * ss), fill=255)
    elif kind == "polygon":
        d.polygon(_wobble([(x * W, y * H) for x, y in points], rng, edge * ss), fill=255)
    else:
        raise ValueError(kind)
    out = paper(color, w, h, texture, seed).copy()
    out.putalpha(mask.resize((w, h), Image.LANCZOS))
    return out
