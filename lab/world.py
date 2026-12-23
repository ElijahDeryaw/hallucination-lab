"""Making places. A world is one painting; pieces are traced by hand and set INTO it.
No outlines, no drop shadows: a thing belongs because something in the room is in front of it."""
import cv2
import numpy as np
from PIL import Image

from lab import kit

Image.MAX_IMAGE_PIXELS = None
_c = {}


def src(name):
    if name not in _c:
        p = kit.ART / f"{name}.png"
        _c[name] = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    return _c[name]


def world(name, width):
    a = src(name)
    return cv2.resize(a, (width, round(width * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA).copy()


def mask(shape, *polys):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.float32(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255


def disc(cx, cy, r, seed, wobble=0.012, n=40):
    """A circle as scissors make it."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + rng.normal(0, wobble, n))
    return np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)]


def matrix(anchor, at, scale, angle=0.0, flip=False):
    """Reference coordinates of the piece -> page. angle is anticlockwise."""
    t = np.deg2rad(-angle)
    sx = -scale if flip else scale
    A = np.array([[np.cos(t) * sx, -np.sin(t) * scale], [np.sin(t) * sx, np.cos(t) * scale]])
    return np.hstack([A, (np.array(at) - A @ np.array(anchor))[:, None]])


def send(M, pts):
    return (np.asarray(pts, np.float64) @ M[:, :2].T + M[:, 2]).astype(np.float32)


def lay(img, ref, M, shape, border=cv2.BORDER_REPLICATE):
    """Warp a picture (whose traces are in `ref`-wide coordinates) onto the page, cleanly downsampled."""
    s = abs(np.linalg.det(M[:, :2])) ** 0.5
    want = max(8, ref * s)
    if img.shape[1] > want * 1.15:
        img = cv2.resize(img, (round(want), max(1, round(want * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    f = ref / img.shape[1]
    N = M.copy()
    N[:, :2] = M[:, :2] * f
    N[:, 2] = M[:, 2] + M[:, :2] @ np.array([f / 2 - 0.5 * f, f / 2 - 0.5 * f])
    return np.clip(cv2.warpAffine(img, N, (shape[1], shape[0]), flags=cv2.INTER_CUBIC, borderMode=border), 0, 1)


def over(c, img, a):
    a = a[..., None] if a.ndim == 2 else a
    c[:] = c * (1 - a) + img * a


def tone(im, mult=(1, 1, 1), black=0.0, white=1.0, sat=1.0, gamma=1.0):
    """Match a piece to the ink and varnish of its world."""
    x = np.clip(im, 0, 1) ** gamma
    g = x.mean(-1, keepdims=True)
    x = g + (x - g) * sat
    return np.clip((black + x * (white - black)) * np.array(mult, np.float32), 0, 1).astype(np.float32)
