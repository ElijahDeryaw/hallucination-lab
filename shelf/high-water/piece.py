"""HIGH WATER — the card party continues.
The drawing room has filled to the sitters' shoulders. Nobody has mentioned it.
Fish from a natural history drift between them and the fire burns on underwater.

Johan Zoffany, The Dutton Family (Cleveland Museum of Art, CC0)
Fish from M. E. Bloch, Ichthyologie, 1785-97 (public domain)
"""
import cv2
import numpy as np

from lab import kit
from lab.kit import N, TAU

W, H = 1600, 1274
_full = kit.load(kit.ART / "room.png")
_m = 34
room = cv2.resize(_full[_m:-_m, _m:-_m], (W, H), interpolation=cv2.INTER_AREA)
Y0 = 0.578 * H
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
depth = np.clip((gy - Y0) / (H - Y0), 0, 1)

# canvas weave and craquelure borrowed from the painted wall, to press onto the fish
_wall = room[int(H * .30):int(H * .42), int(W * .45):int(W * .62)].mean(-1)     # plain teal paint
_wall = room[int(H * .42):int(H * .50), int(W * .17):int(W * .24)].mean(-1)
WEAVE = _wall - cv2.GaussianBlur(_wall, (0, 0), 2.0)
WEAVE = np.tile(np.block([[WEAVE, WEAVE[:, ::-1]], [WEAVE[::-1], WEAVE[::-1, ::-1]]]), (8, 8))


class Fish:
    def __init__(self, name, width, pos, face, drift, phase, beat, soft=0.7, tilt=0.0):
        m = kit.load(kit.CUT / f"{name}.png")
        h = int(width * m.shape[0] / m.shape[1])
        pre = m.copy()
        pre[..., :3] *= pre[..., 3:4]
        pre = cv2.resize(pre, (width, h), interpolation=cv2.INTER_AREA)
        a = pre[..., 3:4]
        rgb = pre[..., :3] / np.maximum(a, 1e-3)
        rgb = cv2.GaussianBlur(rgb, (0, 0), soft)
        rgb = 0.02 + np.power(np.clip(rgb, 0, 1), 1.15) * np.array([0.90, 0.83, 0.68], np.float32)
        rgb = np.clip(rgb + WEAVE[:h, :width, None] * 1.3, 0, 1)
        # paint volume: belly falls into shadow, back catches the room's light
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        rgb *= 1.10 - 0.42 * np.clip((yy - 0.42) / 0.55, 0, 1)
        if face < 0:
            rgb, a = rgb[:, ::-1], a[:, ::-1]
        pad = 60
        self.tex = cv2.copyMakeBorder(np.dstack([rgb * a, a]).astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        self.h, self.w = self.tex.shape[:2]
        self.pos, self.face, self.drift, self.phase, self.beat, self.tilt = np.array(pos, np.float32), face, drift, phase, beat, tilt

    def draw(self, i):
        """Return premultiplied sprite and its top-left corner for frame i."""
        t = i / N
        x, y = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        u = x / (self.w - 1)
        if self.face > 0:
            u = 1 - u                                   # u: 0 at the head, 1 at the tail
        swing = TAU * (self.beat * t + self.phase) - 3.4 * u
        flex = np.clip(u - 0.18, 0, 1) ** 2
        mapx = x + (np.cos(swing) * flex * self.w * 0.040).astype(np.float32)   # tail foreshortens
        mapy = y - (np.sin(swing) * flex * self.h * 0.085).astype(np.float32)   # and sweeps
        img = cv2.remap(self.tex, mapx, mapy, cv2.INTER_LINEAR)
        ax, ay = self.drift
        p = TAU * (t + self.phase)
        cx = self.pos[0] + ax * np.sin(p) * self.face
        cy = self.pos[1] + ay * np.sin(2 * p + 0.9)
        ang = self.tilt + 3.0 * np.sin(p + 1.3)
        M = cv2.getRotationMatrix2D((self.w / 2, self.h / 2), ang, 1.0)
        M[0, 2] += cx - self.w / 2
        M[1, 2] += cy - self.h / 2
        return np.clip(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR), 0, 1)


# composition: one great carp low and near, others rising in a slow S toward the surface
FISH = [
    Fish("tang", 205, (1262, 862), -1, (26, 9), 0.55, 3, soft=0.9, tilt=6),
    Fish("orf", 250, (905, 905), -1, (36, 8), 0.20, 4, soft=0.9, tilt=-4),
    Fish("angel", 300, (175, 930), 1, (20, 14), 0.75, 2, soft=0.7),
    Fish("carp", 560, (960, 1115), 1, (42, 10), 0.0, 2, soft=0.6, tilt=-2),
]


def periodic_noise(t, sx, sy, seeds):
    out = 0
    for (fx, fy, k, ph) in seeds:
        out = out + np.sin(TAU * (sx * fx + sy * fy + k * t + ph))
    return out / len(seeds)


def caustics(t):
    s = 4
    x, y = gx[::s, ::s], gy[::s, ::s] * 1.6
    wx = x + 28 * np.sin(TAU * (y / 230 + t))
    wy = y + 28 * np.sin(TAU * (x / 270 - t + .3))
    a = periodic_noise(t, wx, wy, [(1 / 190, 1 / 310, 1, 0), (-1 / 240, 1 / 170, -1, .37), (1 / 330, -1 / 140, 1, .71)])
    c = np.clip(1 - np.abs(a) * 2.6, 0, 1) ** 3
    return cv2.resize(c.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)


def surface(t):
    x = np.arange(W, dtype=np.float32)
    return (Y0 + 3.6 * np.sin(TAU * (x / 530 + t)) + 1.8 * np.sin(TAU * (x / 190 - 2 * t))
            + 1.0 * np.sin(TAU * (x / 83 + 3 * t))).astype(np.float32)


rng = np.random.default_rng(4)
BUBBLES = [(1478 + rng.uniform(-24, 24), rng.uniform(0, 1), rng.uniform(3.5, 8.5), rng.uniform(0, 1)) for _ in range(16)]


def bubbles(img, i):
    t = i / N
    for x0, ph, r, sw in BUBBLES:
        u = (t * 1 + ph) % 1.0                      # one full rise per loop
        y = 905 - u * (905 - Y0 - 8)
        x = x0 + 9 * np.sin(TAU * (2 * u + sw)) - 36 * u
        rr = r * (0.7 + 0.5 * u)
        fade = min(1, u * 10, (1 - u) * 14)
        x0i, y0i = int(x) - 14, int(y) - 14
        yy, xx = np.mgrid[y0i:y0i + 28, x0i:x0i + 28].astype(np.float32)
        d = np.hypot(xx - x, yy - y)
        rim = np.exp(-((d - rr) / 1.3) ** 2) * 0.55
        spark = np.exp(-(((xx - x + rr * .35) ** 2 + (yy - y + rr * .35) ** 2) / (rr * .22) ** 2)) * 0.9
        a = ((rim + spark) * fade)[..., None].astype(np.float32)
        patch = img[y0i:y0i + 28, x0i:x0i + 28]
        patch += a * (np.array([0.88, 0.96, 0.90], np.float32) - patch)


_hot = np.clip((room[..., 0] - room[..., 2] - 0.12) * 3.6, 0, 1)
_hearth = np.zeros((H, W), np.float32)
_hearth[712:885, 1385:1560] = 1
EMBER = (cv2.GaussianBlur(_hot * cv2.GaussianBlur(_hearth, (0, 0), 6), (0, 0), 1.5))[..., None].astype(np.float32)


def fire(img, i):
    """The hearth breathes: warm light pulses in the flames and on what faces them."""
    t = i / N
    x0, x1, y0, y1 = 1395, 1545, 720, 870
    roi = img[y0:y1, x0:x1]
    x, y = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
    hot = np.clip((roi[..., 0] - roi[..., 2] - 0.18) * 3, 0, 1)
    lick_x = (3.0 * np.sin(TAU * (y / 34 + 5 * t)) * hot).astype(np.float32)
    lick_y = (5.0 * np.sin(TAU * (x / 27 + 7 * t)) * np.abs(np.sin(TAU * (y / 80 + 3 * t))) * hot).astype(np.float32)
    moved = cv2.remap(img, x + lick_x, y + lick_y, cv2.INTER_LINEAR)
    roi[:] = moved * (1 + hot[..., None] * (0.20 * np.sin(TAU * 7 * t) + 0.12 * np.sin(TAU * 11 * t + 1)))
    glow = np.exp(-(((gx - 1455) / 320) ** 2 + ((gy - 800) / 240) ** 2))
    flick = 0.5 * np.sin(TAU * 6 * t) + 0.3 * np.sin(TAU * 11 * t + 2) + 0.2 * np.sin(TAU * 17 * t)
    img *= 1 + glow[..., None] * np.array([0.085, 0.045, 0.012], np.float32) * (1 + flick)


def frame(i):
    t = i / N
    base = room.copy()
    fire(base, i)
    dry = base.copy()
    ys = surface(t)[None, :]

    # everything below the surface is seen through moving water
    wet = base.copy()
    shoal = np.zeros((H, W, 4), np.float32)
    for f in FISH:
        spr = f.draw(i)
        a = spr[..., 3:4]
        sh = cv2.GaussianBlur(cv2.warpAffine(a[..., 0], np.float32([[1, 0, 22], [0, 1, 30]]), (W, H)), (0, 0), 14)
        wet *= 1 - (sh * 0.34)[..., None]
        shoal = shoal * (1 - a) + spr
    bubbles(wet, i)

    amp = (2.2 + 3.0 * depth) * np.clip((gy - ys) / 30, 0, 1)
    dx = amp * (np.sin(TAU * (gy / 61 + 2 * t)) + 0.6 * np.sin(TAU * (gx / 210 + gy / 120 - t)))
    dy = amp * 0.55 * (np.sin(TAU * (gx / 150 - 2 * t + gy / 190)))
    mx, my = (gx + dx).astype(np.float32), (gy + dy).astype(np.float32)
    wet = cv2.remap(wet, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    shoal = cv2.remap(shoal, mx, my, cv2.INTER_LINEAR)
    embers = cv2.remap(EMBER * base, mx, my, cv2.INTER_LINEAR)

    # water colour: red is swallowed first, then everything sinks toward deep green-blue
    absorb = np.stack([0.60 - 0.20 * depth, 0.87 - 0.14 * depth, 0.85 - 0.11 * depth], -1)
    wet = wet * absorb + np.array([0.004, 0.055, 0.062], np.float32) * (0.5 + depth[..., None])
    # the fire will not go out: it is added back on top of the water's colour, haloed
    wet = wet * (1 - EMBER * 0.85) + embers * np.array([1.38, 1.10, 0.70], np.float32)
    wet += cv2.GaussianBlur(embers[..., 0], (0, 0), 26)[..., None] * np.array([1.05, 0.46, 0.06], np.float32)
    a = shoal[..., 3:4]
    tint = np.stack([0.95 - 0.16 * depth, 0.96 - 0.07 * depth, 0.90 - 0.06 * depth], -1)
    wet = wet * (1 - a) + shoal[..., :3] * tint
    light = caustics(t) * (0.48 - 0.30 * depth) * np.clip((gy - ys) / 45, 0, 1)
    wet += light[..., None] * (wet * 0.9 + 0.05) * np.array([0.75, 1.0, 0.85], np.float32)

    # underside of the surface mirrors the dry room just above it
    d = gy - ys
    ripple = 5 * np.sin(TAU * (gy / 17 - 3 * t)) * np.clip(d / 40, 0, 1)
    mirror = cv2.remap(dry, (gx + ripple).astype(np.float32), (ys - d * 1.5).astype(np.float32), cv2.INTER_LINEAR)
    k = (np.clip(1 - d / 85, 0, 1) * (d > 0) * (0.55 + 0.20 * np.sin(TAU * (gy / 11 + 2 * t + gx / 640))))[..., None]
    wet = wet * (1 - k) + mirror * np.array([0.62, 0.86, 0.84], np.float32) * k

    cover = np.clip(d + 0.5, 0, 1)[..., None]
    img = base * (1 - cover) + wet * cover
    # the line of the surface: a bright lip with a dark seam under it, glinting as it moves
    glint = 0.55 + 0.45 * np.sin(TAU * (gx / 370 - t)) * np.sin(TAU * (gx / 119 + 2 * t))
    lip = np.exp(-((d + 0.6) / 1.5) ** 2) * (0.30 + 0.45 * glint)
    seam = np.exp(-((d - 5.0) / 3.4) ** 2) * 0.34
    img = img * (1 - seam[..., None])
    img += lip[..., None] * (np.array([0.86, 0.95, 0.88], np.float32) - img)
    return kit.finish(img, i, vignette=0.16, grain_amp=0.007)


if __name__ == "__main__":
    kit.render("high-water", frame, (W, H), crf=18, stills=kit.study_frames())
