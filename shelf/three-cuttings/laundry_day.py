"""LAUNDRY DAY — the faces came out of the wash. One of them would like a word."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import lab
from lab import kit
from lab import scrap as s
import new_heads as fam
from lab.scrap import H, W


def cut(name):
    return kit.load(kit.CUT / f"{name}.png")


def line_y(x):
    return 236 + 96 * (1 - ((x - 720) / 760) ** 2)


def twine(c):
    xs = np.linspace(-20, W + 20, 90)
    rng = np.random.default_rng(3)
    pts = np.int32([(x, line_y(x) + rng.normal(0, 0.7)) for x in xs])
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [pts], False, 255, 6, cv2.LINE_AA)
    rgb = s.paper_tex(W, H, 9, "paper005", (0.42, 0.26, 0.14))
    s.paste(c, np.dstack([rgb, m.astype(np.float32) / 255]).astype(np.float32), 720, 540, shadow=12, strength=0.35)


def head(name, height, seed, engraved=False):
    im = cut(name)
    if engraved:
        im = s.tint(im, (0.17, 0.09, 0.12), (1.0, 0.88, 0.78))
    return s.scissor(s.size(im, height=height), border=9, seed=seed, facet=2.6)


def hang(c, piece, x, angle, drop=18, shadow=20):
    """Hang a piece so that its top edge sits just over the line."""
    s.paste(c, piece, x, line_y(x) - drop, angle, shadow=shadow, anchor=(0.5, 0.0))


def peg(c, kind, x, dy=0, tilt=0):
    im = cut(f"peg_{kind}")
    base = {"wood": -17, "blue": 114, "dolly": 56}[kind]
    length = {"wood": 150, "blue": 138, "dolly": 165}[kind]
    k = length / max(im.shape[:2])
    s.paste(c, s.size(im, height=int(im.shape[0] * k)), x, line_y(x) + dy, base + tilt, shadow=12)


def wave_strip(width, height, seed, mult):
    tex = s.grade(s.cover(s.art("combed"), width, height, zoom=1.0), mult, sat=1.0)
    x = np.arange(width)
    prof = 16 * (1 - np.abs(np.sin(x / 34.0 + seed)))
    return s.torn(tex, seed=seed, rough=2.5, core=5, sides="t", profile=prof)


def balloon(text):
    w, h = 330, 150
    paper = s.paper_tex(w, h, 31, "paper001", (1.0, 0.97, 0.90))
    pil = Image.fromarray((paper * 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype("C:/Windows/Fonts/Inkfree.ttf", 58)
    d.text((w / 2, h / 2), text, font=font, fill=(52, 34, 30), anchor="mm", stroke_width=1, stroke_fill=(52, 34, 30))
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2 + 6, h // 2 + 6), (w // 2 - 14, h // 2 - 14), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.fillPoly(m, [np.int32([(52, 52), (4, 6), (104, 30)])], 255, cv2.LINE_AA)
    return np.dstack([np.asarray(pil, np.float32) / 255, m.astype(np.float32) / 255]).astype(np.float32)


def page():
    c = s.cover(s.art("pinkcloud"), W, H, fy=0.35, zoom=1.12).copy()
    c = s.grade(c, (1.02, 1.0, 1.0), sat=1.1, add=0.02).copy()

    # the sun, who is the child, still watching
    ang = np.linspace(0, 2 * np.pi, 33)[:-1]
    rad = np.where(np.arange(32) % 2 == 0, 126, 96)
    star = np.zeros((270, 270), np.uint8)
    cv2.fillPoly(star, [np.int32(np.c_[135 + rad * np.cos(ang), 135 + rad * np.sin(ang)])], 255, cv2.LINE_AA)
    rays = s.grade(s.cover(s.art("orange"), 270, 270, zoom=1.6), (1.08, 0.98, 0.55), sat=1.1, add=0.05)
    s.paste(c, np.dstack([rays, star.astype(np.float32) / 255]).astype(np.float32), 620, 128, 7, shadow=12)
    face = s.oval_cut(s.crop(fam.card, 0.502, 0.583, 0.588, 0.718), 0.5, 0.5, 0.47, 0.49)
    s.paste(c, s.scissor(s.size(face, height=132), border=6, seed=2, facet=1.6), 620, 130, -4, shadow=8)

    # hills torn out of marbled paper
    x = np.arange(W + 80)
    for seed, art, mult, y, h, prof in [
            (41, "pebble", (0.95, 1.25, 0.80), 930, 330, 70 - 70 * np.sin(x / 300 + 1.0)),
            (42, "swirl", (0.55, 1.15, 0.62), 1010, 250, 50 - 50 * np.sin(x / 230 + 4.0))]:
        tex = s.grade(s.cover(s.art(art), W + 80, h, zoom=1.0), mult, sat=0.85, gamma=0.85)
        s.paste(c, s.torn(tex, seed=seed, rough=6, sides="t", profile=prof), 720, y, 0, shadow=14)

    twine(c)

    # the washing
    suit = s.poly_cut(fam.dress(fam.base, fam.GRANDPA, fam.mustard, 1.5, lift=1.8, floor=0.50, thresh=0.42),
                      [(.722, .462), (.762, .452), (.778, .49), (.80, .455), (.875, .462), (.915, .60), (.915, .74),
                       (.94, .82), (.93, .998), (.65, .998), (.64, .82), (.645, .69), (.665, .53)])
    suit = s.scissor(s.size(suit, height=455), border=9, seed=6, facet=2.4)
    hang(c, suit, 420, 2.5, drop=22)
    peg(c, "dolly", 336, 8, 6)
    peg(c, "wood", 500, 6, -5)

    hang(c, head("h_doze", 236, 3, engraved=True), 168, -8)
    peg(c, "blue", 160, 2, -6)
    hang(c, head("h_grump", 262, 4), 700, 5)
    peg(c, "wood", 712, 6, 8)
    hang(c, head("h_eyeroll", 244, 5, engraved=True), 942, -5)
    peg(c, "dolly", 930, 10, -8)

    # one more going up, held by somebody enormous
    hang(c, head("h_startled", 262, 8), 1190, 9, drop=10, shadow=34)
    peg(c, "blue", 1198, -2, 12)
    hand = s.scissor(s.size(fam.traced_hand(), height=520), border=8, seed=13)
    s.paste(c, hand, 1292, 172, -24, shadow=34, strength=0.36)

    reach = s.scissor(s.size(s.largest(cut("pointhand")), height=300), border=7, seed=17)
    s.paste(c, reach, 82, 600, -38, shadow=30, strength=0.36)

    s.paste(c, balloon("excuse me."), 800, 640, -4, shadow=16)

    # one is still soaking, in the good china
    cup = s.size(cut("teacup"), width=390)
    ch_, cw_ = cup.shape[:2]
    cx, cy = 1185, 915
    top = cy - ch_ / 2
    s.paste(c, cup, cx, cy, 0, shadow=24)
    soak = head("h_tongue", 230, 9)
    s.paste(c, soak, cx - 14, top - 118, -9, shadow=10)
    s.paste(c, wave_strip(350, 52, 2, (0.55, 0.95, 1.45)), cx, top + 16, 1.5, shadow=10)
    s.paste(c, wave_strip(300, 40, 5, (0.75, 1.15, 1.5)), cx - 8, top + 40, -2, shadow=8)

    # drips
    for i, (dx, dy, sz) in enumerate([(170, 532, 15), (158, 584, 9), (726, 724, 13), (962, 590, 13), (948, 642, 9), (322, 790, 12), (540, 778, 9)]):
        m = np.zeros((sz * 4, sz * 3), np.uint8)
        cv2.circle(m, (sz * 3 // 2, sz * 5 // 2), sz, 255, -1, cv2.LINE_AA)
        cv2.fillPoly(m, [np.int32([(sz * 3 // 2, 2), (sz * 3 // 2 - sz + 2, sz * 2), (sz * 3 // 2 + sz - 2, sz * 2)])], 255, cv2.LINE_AA)
        tex = s.grade(s.cover(s.art("combed"), sz * 3, sz * 4, zoom=4), (0.6, 1.0, 1.5))
        s.paste(c, np.dstack([tex, m.astype(np.float32) / 255]).astype(np.float32), dx, dy, 4 - i * 2, shadow=5)

    return s.old_tv(c, seed=2)


if __name__ == "__main__":
    out = lab.HOME / "2-laundry-day.jpg"
    kit.save(page(), out)
    print(out)
