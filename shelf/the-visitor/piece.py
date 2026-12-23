"""THE VISITOR — a silk moth rests on a sitter's face, its eyes where hers should be.
It opens the curtain of its wings; she looks out, blinks once, and is covered again.

Corneille de Lyon, Portrait of a Woman (Cleveland Museum of Art, CC0)
S. belina, Proceedings of the Zoological Society, plate by J. O. Westwood (public domain)
"""
import cv2
import numpy as np

from lab import kit
from lab.kit import N, TAU, smooth

W, H = 1440, 1690
lady = kit.load(kit.ART / "lady.png", W)
lady = cv2.resize(lady, (W, H), interpolation=cv2.INTER_AREA)
K = W / 2897
EYES = np.array([[1001, 1069], [1367, 1069]]) * K
MID = EYES.mean(0)


# ------------------------------------------------------------ the moth
def build_moth():
    plate = kit.load(kit.ART / "saturnia.png")
    m = kit.matte(plate, tol=0.13, band=3, box=(0.11, 0.30, 0.95, 0.77))
    e1, e2 = np.array([714, 258]), np.array([1098, 582])          # eyespot centres in the matte
    d = e2 - e1
    ang = np.degrees(np.arctan2(d[1], d[0]))
    mid = (e1 + e2) / 2
    size = 2200
    R = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), float(ang), 1.0)
    R[:, 2] += np.array([size / 2, size / 2]) - mid
    pre = m.copy()
    pre[..., :3] *= pre[..., 3:4]
    rot = cv2.warpAffine(pre, R, (size, size), flags=cv2.INTER_CUBIC)
    scale = 1.08 * (EYES[1, 0] - EYES[0, 0]) / np.hypot(*d)
    s = int(size * scale)
    rot = np.clip(cv2.resize(rot, (s, s), interpolation=cv2.INTER_AREA), 0, 1)
    a = rot[..., 3:4]
    rgb = rot[..., :3] / np.maximum(a, 1e-3)

    # press the panel's own craquelure and varnish into the specimen so both share one surface
    patch = lady[int(H * 0.50):int(H * 0.585), int(W * 0.40):int(W * 0.62)]
    lum = patch.mean(-1)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 2.2)
    tile = np.tile(np.block([[hp, hp[:, ::-1]], [hp[::-1], hp[::-1, ::-1]]]), (8, 5))[:s, :s]
    rgb = cv2.GaussianBlur(rgb, (0, 0), 0.6)
    grey = rgb.mean(-1, keepdims=True)
    rgb = grey + (rgb - grey) * 0.90
    rgb = 0.012 + np.power(np.clip(rgb, 0, 1), 1.12) * np.array([0.86, 0.79, 0.65], np.float32)
    rgb = np.clip(rgb + tile[..., None] * 1.25, 0, 1)
    return np.dstack([rgb, a]).astype(np.float32), s


MOTH, S = build_moth()
AX = S / 2                                     # symmetry axis (between the eyespots)
CY = S / 2
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)


def part(mask):
    p = MOTH.copy()
    p[..., 3] *= mask
    return p


# the furry body: an ellipse on the axis, running from below the eyes to the head
BODY = np.clip(1.6 - 1.6 * np.sqrt(((xx - AX) / (S * 0.038)) ** 2 + ((yy - (CY + S * 0.075)) / (S * 0.135)) ** 2), 0, 1)
LEFT = part(np.clip((AX + 2 - xx) / 4 + 0.5, 0, 1))
RIGHT = part(np.clip((xx - AX + 2) / 4 + 0.5, 0, 1))
body = part(BODY)

ORIGIN = MID - np.array([AX, CY])              # moth texture -> canvas
DIST = 4200.0                                  # camera distance for perspective
LIGHT = np.array([-0.42, -0.62, 0.66])
LIGHT /= np.linalg.norm(LIGHT)


def wing_points(theta, side, lift):
    """Four corners of a half-wing rotated about the body axis, as 3D canvas points."""
    x0, x1 = (0, AX) if side < 0 else (AX, S)
    src = np.float32([[x0, 0], [x1, 0], [x1, S], [x0, S]])
    pts = []
    for x, y in src:
        u = x - AX
        # hind tips lag a little behind the leading edge: the wing has some give
        t = theta * (1.0 - 0.10 * (y / S))
        pts.append((ORIGIN[0] + AX + u * np.cos(t), ORIGIN[1] + y, abs(u) * np.sin(t) + lift))
    return src, np.array(pts)


def project(p3):
    c = np.array([MID[0], MID[1] + S * 0.075])    # lens pinned on the thorax
    k = DIST / (DIST - p3[:, 2:3])
    return np.float32(c + (p3[:, :2] - c) * k)


def cast(p3):
    return np.float32(p3[:, :2] - LIGHT[:2] / LIGHT[2] * p3[:, 2:3])


def warp(tex, src, dst):
    pre = tex.copy()
    pre[..., :3] *= pre[..., 3:4]
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(pre, M, (W, H), flags=cv2.INTER_CUBIC)
    return np.clip(out, 0, 1)


def put(canvas, premult, shade=1.0):
    a = premult[..., 3:4]
    canvas *= 1 - a
    canvas += premult[..., :3] * shade


# ------------------------------------------------------------ her blink
def blink(img, c):
    if c <= 0.001:
        return img
    mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    lash = np.zeros((H, W), np.float32)
    for (ex, ey), a in zip(EYES + np.array([[2, 3], [-2, 3]]) * (W / 1440), (44.0, 43.0)):
        b = 15.0
        dx = (mx - ex) / a
        arch = np.sqrt(np.clip(1 - dx * dx, 0, 1))
        top, bottom, brow = ey - b * arch, ey + b * 0.8 * arch, ey - 46
        lid = top + c * (bottom - top)
        region = (np.abs(dx) < 1) & (my > brow) & (my < lid)
        stretched = brow + (my - brow) * (top - brow) / np.maximum(lid - brow, 1e-3)
        my = np.where(region, stretched, my).astype(np.float32)
        yy_ = np.arange(H, dtype=np.float32)[:, None]
        lash = np.maximum(lash, np.exp(-((yy_ - lid) / 2.0) ** 2) * arch ** 0.5 * (np.abs(dx) < 1) * min(1, c * 2.5))
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
    return out * (1 - lash[..., None] * np.array([0.45, 0.55, 0.6], np.float32))


# ------------------------------------------------------------ performance
def key(i, table):
    """Piecewise eased curve through (frame, value) keys."""
    for (a, va), (b, vb) in zip(table, table[1:]):
        if a <= i <= b:
            return va + (vb - va) * smooth((i - a) / max(1, b - a))
    return table[-1][1]


REST = 0.11
ANGLE = [(0, REST), (20, REST + 0.05), (25, REST - 0.03), (52, 1.47), (58, 1.42), (80, 1.45),
         (104, REST - 0.07), (110, REST + 0.05), (116, REST - 0.01), (120, REST)]
BLINK = [(0, 0), (62, 0), (67, 1), (69, 1), (75, 0), (120, 0)]


def frame(i):
    theta = key(i, ANGLE)
    breathe = 0.022 * np.sin(TAU * 2 * i / N)
    tremor = 0.035 * np.sin(i * 2.4) * np.exp(-((i - 22) / 3.5) ** 2)
    theta_w = theta + breathe * (1 - min(1, theta)) + tremor

    img = blink(lady.copy(), key(i, BLINK))

    # shadows first: wings and body onto the sitter, softer the higher they are
    shadow = np.zeros((H, W), np.float32)
    for tex, side in ((LEFT, -1), (RIGHT, 1)):
        src, p3 = wing_points(theta_w, side, 14)
        sh = warp(tex, src, cast(p3))[..., 3]
        shadow = np.maximum(shadow, cv2.GaussianBlur(sh, (0, 0), 7 + 26 * np.sin(min(theta, 1.5))))
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    bsh = warp(body, src, np.float32(src + ORIGIN + np.array([14, 20])))[..., 3]
    shadow = np.maximum(shadow, cv2.GaussianBlur(bsh, (0, 0), 9))
    shadow *= 1 - 0.45 * np.sin(min(theta, 1.5))       # a higher wing throws a fainter shadow
    img *= 1 - shadow[..., None] * np.array([0.40, 0.50, 0.52], np.float32)

    for tex, side in ((LEFT, -1), (RIGHT, 1)):
        src, p3 = wing_points(theta_w, side, 12)
        normal = np.array([-side * np.sin(theta_w), 0, np.cos(theta_w)])
        shade = float(np.clip(1 + 0.55 * (normal @ LIGHT - LIGHT[2]), 0.55, 1.18))
        put(img, warp(tex, src, project(p3)), shade)

    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    pulse = 1 + 0.012 * np.sin(TAU * 3 * i / N)
    dst = np.float32((src - [AX, CY]) * [pulse, 1] + [AX, CY] + ORIGIN)
    put(img, warp(body, src, dst))
    return kit.finish(img, i, vignette=0.12, grain_amp=0.008)


if __name__ == "__main__":
    kit.render("the-visitor", frame, (W, H), stills=kit.study_frames())
