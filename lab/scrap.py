"""The scrapbook table: scissors, torn edges, tape, glue-down shadows.
Every surface here is a scan of something real. Arrays are float32 0..1."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from lab import kit

W, H = 1440, 1080                      # 4:3, like the set in the corner of the room
_cache = {}
_sessions = {}


def art(name):
    if name not in _cache:
        p = kit.ART / f"{name}.png"
        if not p.exists():
            p = kit.SURF / f"{name}.jpg"
        _cache[name] = kit.load(p)[..., :3]
    return _cache[name]


def crop(im, l, t, r, b):
    h, w = im.shape[:2]
    return im[int(t * h):int(b * h), int(l * w):int(r * w)].copy()


def cover(im, w, h, fx=0.5, fy=0.5, zoom=1.0):
    """Scale a texture to fill w x h."""
    k = max(w / im.shape[1], h / im.shape[0]) * zoom
    big = cv2.resize(im, (int(np.ceil(im.shape[1] * k)), int(np.ceil(im.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    x, y = int((big.shape[1] - w) * fx), int((big.shape[0] - h) * fy)
    return np.clip(big[y:y + h, x:x + w].copy(), 0, 1)


def grade(im, mult=(1, 1, 1), sat=1.0, gamma=1.0, add=0.0):
    out = np.power(np.clip(im[..., :3], 0, 1), gamma)
    g = out.mean(-1, keepdims=True)
    out = g + (out - g) * sat
    out = np.clip(out * np.array(mult, np.float32) + add, 0, 1).astype(np.float32)
    return out if im.shape[-1] == 3 else np.dstack([out, im[..., 3]])


def tint(im, dark, light):
    """Hand-tinting for black-and-white engravings and photographs."""
    g = im[..., :3].mean(-1, keepdims=True)
    out = np.array(dark, np.float32) + g * (np.array(light, np.float32) - np.array(dark, np.float32))
    return out if im.shape[-1] == 3 else np.dstack([out, im[..., 3]])


# ---------------------------------------------------------------- cutting
def ai_cut(rgb, model="isnet-general-use", threshold=None):
    from rembg import new_session, remove
    if model not in _sessions:
        _sessions[model] = new_session(model)
    pil = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    m = np.asarray(remove(pil, session=_sessions[model], only_mask=True), np.float32) / 255
    if threshold is not None:
        m = np.clip((m - threshold) * 6 + 0.5, 0, 1)
    return trim(np.dstack([rgb, m]).astype(np.float32))


def poly_cut(rgb, pts):
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.int32([(x * w, y * h) for x, y in pts])], 255, cv2.LINE_AA)
    return trim(np.dstack([rgb, m.astype(np.float32) / 255]).astype(np.float32))


def oval_cut(rgb, cx=0.5, cy=0.5, rx=0.48, ry=0.48):
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(cx * w), int(cy * h)), (int(rx * w), int(ry * h)), 0, 0, 360, 255, -1, cv2.LINE_AA)
    return trim(np.dstack([rgb, m.astype(np.float32) / 255]).astype(np.float32))


def trim(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 0.04)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()


def largest(rgba, solid=0.6):
    """Drop crumbs: keep the biggest connected piece of a matte."""
    core = ndimage.binary_opening(rgba[..., 3] > solid, iterations=3)
    lab, _ = ndimage.label(core)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = ndimage.binary_dilation(lab == sizes.argmax(), iterations=4)
    out = rgba.copy()
    out[..., 3] *= keep
    return trim(out)


def size(rgba, height=None, width=None):
    k = height / rgba.shape[0] if height else width / rgba.shape[1]
    pre = rgba.copy()
    pre[..., :3] *= pre[..., 3:4]
    out = cv2.resize(pre, (max(1, round(rgba.shape[1] * k)), max(1, round(rgba.shape[0] * k))),
                     interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    out = np.clip(out, 0, 1)
    out[..., :3] /= np.maximum(out[..., 3:4], 1e-3)
    return np.clip(out, 0, 1)


def paper_tex(w, h, seed=0, name="paper001", tone=(0.97, 0.94, 0.86)):
    t = art(name)
    rng = np.random.default_rng(seed)
    big = np.tile(t, (h // t.shape[0] + 2, w // t.shape[1] + 2, 1))
    x, y = rng.integers(0, t.shape[1]), rng.integers(0, t.shape[0])
    p = big[y:y + h, x:x + w].mean(-1, keepdims=True)
    p = 1 + (p - p.mean()) * 1.4
    return np.clip(p * np.array(tone, np.float32), 0, 1).astype(np.float32)


def scissor(rgba, border=12, seed=1, facet=3.2):
    """A white paper margin snipped with straight, slightly careless cuts."""
    pad = border * 2 + 8
    big = np.pad(rgba, ((pad, pad), (pad, pad), (0, 0)))
    mask = (big[..., 3] > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border * 2 + 1, border * 2 + 1))
    fat = cv2.dilate(mask, k)
    contours, _ = cv2.findContours(fat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rng = np.random.default_rng(seed)
    sheet = np.zeros(mask.shape, np.uint8)
    for c in contours:
        c = cv2.approxPolyDP(c, facet, True).astype(np.float32)
        c += rng.normal(0, border * 0.14, c.shape)
        cv2.fillPoly(sheet, [c.astype(np.int32)], 255, cv2.LINE_AA)
    sheet = sheet.astype(np.float32) / 255
    paper = paper_tex(big.shape[1], big.shape[0], seed)
    a = big[..., 3:4]
    rgb = paper * (1 - a) + big[..., :3] * a
    return trim(np.dstack([rgb, np.maximum(sheet, big[..., 3])]).astype(np.float32))


def torn(tex, seed=2, rough=9.0, core=7, sides="tblr", profile=None):
    """Tear a rectangle out of a sheet: ragged edge with the white fibre core showing."""
    h, w = tex.shape[:2]
    pad = 24
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(w + 2 * pad, dtype=np.float32), np.arange(h + 2 * pad, dtype=np.float32))

    def noise(cell, amp):
        n = rng.standard_normal((gx.shape[0] // cell + 2, gx.shape[1] // cell + 2)).astype(np.float32)
        return cv2.resize(n, (gx.shape[1], gx.shape[0]), interpolation=cv2.INTER_CUBIC) * amp

    rag = noise(38, rough) + noise(9, rough * 0.45) + noise(3, rough * 0.22)
    far = 10_000.0
    top = 0.0 if profile is None else np.pad(np.asarray(profile, np.float32), pad, mode="edge")[None, :]
    d = np.minimum.reduce([
        gy - pad - top if "t" in sides else np.full_like(gy, far),
        h + pad - gy if "b" in sides else np.full_like(gy, far),
        gx - pad if "l" in sides else np.full_like(gy, far),
        w + pad - gx if "r" in sides else np.full_like(gy, far)]) + rag
    outer = np.clip(d + 0.5, 0, 1)
    inner = np.clip(d - core - noise(6, core * 0.45) + 0.5, 0, 1)[..., None]
    body = np.pad(tex[..., :3], ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    paper = paper_tex(w + 2 * pad, h + 2 * pad, seed)
    rgb = paper * (1 - inner) + body * inner
    return trim(np.dstack([rgb, outer]).astype(np.float32))


# ---------------------------------------------------------------- gluing down
def paste(canvas, rgba, x, y, angle=0.0, shadow=10, softness=None, strength=0.42, anchor=(0.5, 0.5)):
    """Put a piece on the page with its centre (or anchor) at (x, y)."""
    h, w = rgba.shape[:2]
    pre = rgba.copy()
    pre[..., :3] *= pre[..., 3:4]
    ax, ay = anchor[0] * w, anchor[1] * h
    M = cv2.getRotationMatrix2D((ax, ay), angle, 1.0)
    M[0, 2] += x - ax
    M[1, 2] += y - ay
    ch, cw = canvas.shape[:2]
    layer = np.clip(cv2.warpAffine(pre, M, (cw, ch), flags=cv2.INTER_LINEAR), 0, 1)
    a = layer[..., 3:4]
    if shadow:
        S = np.float32([[1, 0, shadow * 0.7], [0, 1, shadow]])
        sh = cv2.GaussianBlur(cv2.warpAffine(a[..., 0], S, (cw, ch)), (0, 0), softness or max(1.0, shadow * 0.55))
        canvas *= 1 - (sh * strength)[..., None] * np.array([0.75, 0.9, 1.0], np.float32)
    canvas *= 1 - a
    canvas += layer[..., :3]
    return canvas


def tape(canvas, x, y, length=120, width=40, angle=30, seed=5):
    """Old masking tape: translucent, fibrous, ripped at both ends."""
    tex = paper_tex(length, width, seed, "paper005", (0.93, 0.85, 0.62))
    gx, gy = np.meshgrid(np.arange(length), np.arange(width))
    rng = np.random.default_rng(seed)
    jag_l = ndimage.gaussian_filter1d(rng.standard_normal(width), 1.2) * 9 + 6
    jag_r = ndimage.gaussian_filter1d(rng.standard_normal(width), 1.2) * 9 + 6
    a = ((gx > jag_l[:, None]) & (gx < length - jag_r[:, None])).astype(np.float32)
    a *= 0.72 + 0.12 * np.sin(gy / width * np.pi)
    return paste(canvas, np.dstack([tex, a]).astype(np.float32), x, y, angle, shadow=3, strength=0.18)


def old_tv(img, seed=0):
    """A soft, warm memory of a public-television broadcast."""
    ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    for c in (1, 2):                                       # colour bleeds sideways, as on tape
        smeared = cv2.GaussianBlur(ycc[..., c], (0, 0), sigmaX=4.0, sigmaY=0.8)
        ycc[..., c] = np.roll(smeared, 2, axis=1)
    ycc[..., 0] = cv2.GaussianBlur(ycc[..., 0], (0, 0), 0.7)
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    glow = cv2.GaussianBlur(np.clip(out - 0.62, 0, 1), (0, 0), 14)
    out = out + glow * 0.45
    out = 0.035 + out * np.array([0.975, 0.945, 0.885], np.float32)
    h, w = out.shape[:2]
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    out *= (1 - 0.22 * np.clip(x ** 4 + y ** 4 - 0.12, 0, 1))[..., None]
    out *= (1 - 0.028 * (np.arange(h) % 3 == 0))[:, None, None]
    return np.clip(out + kit.grain(out.shape, seed, 2.0, 0.016), 0, 1)
