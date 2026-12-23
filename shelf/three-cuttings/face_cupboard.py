"""THE FACE CUPBOARD — she opens. A small man is ironing in there. He opens too."""
import cv2
import numpy as np
from PIL import Image

import lab
from lab import kit
from lab import scrap as s
import new_heads as still_family
from lab.scrap import H, W

# the portrait as it sat on the viewing sheet: faces were traced there
VX, VY, VW, VH = 671, 4, 458, 592
K = 3.5


def page_pt(x, y):
    return 720 + (x - 896) * K, 440 + (y - 170) * K


def frac(x, y):
    return (x - VX) / VW, (y - VY) / VH


LEFT = [(893, 101), (885, 101), (862, 110), (847, 136), (843, 172), (850, 206), (870, 232), (893, 241)]
RIGHT = [(893, 101), (915, 101), (938, 114), (949, 140), (950, 176), (940, 206), (916, 232), (893, 241)]
FACE = RIGHT + LEFT[::-1][1:-1]


def page_mask(pts, feather=True):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.int32([page_pt(*p) for p in pts])], 255, cv2.LINE_AA if feather else cv2.LINE_8)
    return m.astype(np.float32) / 255


def sitter():
    """The painted sitter, placed on the page and lifted off her brown background."""
    rgb = s.art("ruff_lady")
    cut_file = kit.CUT / "sitter.png"
    if not cut_file.exists():
        from rembg import new_session, remove
        pil = Image.fromarray((rgb * 255).astype(np.uint8))
        m = np.asarray(remove(pil, session=new_session("isnet-general-use"), only_mask=True), np.float32) / 255
        kit.save(np.dstack([rgb, np.clip((m - 0.5) * 6 + 0.5, 0, 1)]).astype(np.float32), cut_file)
    full = kit.load(cut_file)
    h, w = full.shape[:2]
    x0, y0 = page_pt(VX, VY)
    k = VW * K / w
    small = cv2.resize(full, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    M = np.float32([[1, 0, x0], [0, 1, y0]])
    return cv2.warpAffine(small, M, (W, H))


def margin_layer(rgba, border, seed):
    """Give a full-page layer its white scissored margin without moving it."""
    a = rgba[..., 3]
    fat = cv2.dilate((a > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border * 2 + 1,) * 2))
    contours, _ = cv2.findContours(fat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sheet = np.zeros((H, W), np.uint8)
    for c in contours:
        cv2.fillPoly(sheet, [cv2.approxPolyDP(c, 2.6, True)], 255, cv2.LINE_AA)
    paper = s.paper_tex(W, H, seed)
    rgb = paper * (1 - a[..., None]) + rgba[..., :3] * a[..., None]
    return np.dstack([rgb, np.maximum(sheet / 255.0, a)]).astype(np.float32)


def door(canvas, portrait, pts, side):
    """One half of her face, swung out of the way."""
    m = page_mask(pts)
    ys, xs = np.nonzero(m > 0.02)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    half = np.dstack([portrait[y0:y1, x0:x1, :3], m[y0:y1, x0:x1]]).astype(np.float32)
    half = s.scissor(half, border=9, seed=50 + side, facet=1.8)
    h, w = half.shape[:2]
    wide, tall = w * 0.74, h * 0.09
    cy = (y0 + y1) / 2
    if side < 0:
        inner = x0 + 4
        dst = [(inner - wide, cy - h / 2 - tall), (inner, cy - h / 2), (inner, cy + h / 2), (inner - wide, cy + h / 2 + tall)]
    else:
        inner = x1 - 4
        dst = [(inner, cy - h / 2), (inner + wide, cy - h / 2 - tall), (inner + wide, cy + h / 2 + tall), (inner, cy + h / 2)]
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(dst))
    pre = half.copy()
    pre[..., :3] *= pre[..., 3:4]
    layer = np.clip(cv2.warpPerspective(pre, M, (W, H), flags=cv2.INTER_LINEAR), 0, 1)
    a = layer[..., 3:4]
    shade = cv2.GaussianBlur(cv2.warpAffine(a[..., 0], np.float32([[1, 0, side * 22], [0, 1, 30]]), (W, H)), (0, 0), 14)
    canvas *= 1 - 0.45 * shade[..., None]
    edge = cv2.warpAffine(a[..., 0], np.float32([[1, 0, side * 7], [0, 1, 4]]), (W, H))[..., None]
    canvas *= 1 - edge
    canvas += edge * np.array([0.36, 0.22, 0.14], np.float32)                  # the thickness of the door
    canvas *= 1 - a
    canvas += layer[..., :3]
    plate = s.oval_cut(s.crop(s.art("cupboard"), 0.07, 0.165, 0.185, 0.255))
    for dy in (-0.27, 0.27):
        s.paste(canvas, s.size(plate, height=66), inner, cy + h * dy, 0, shadow=6)


def moustache(height):
    """The man in profile, turned to face his work, with the top of his head hinged."""
    im = kit.load(kit.CUT / "profile.png")
    h, w = im.shape[:2]
    fx, fy = w / 1328, h / 1715

    def mask(pts):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.int32([(x * fx, y * fy) for x, y in pts])], 255, cv2.LINE_AA)
        return m.astype(np.float32) / 255

    head = im.copy()
    head[..., 3] *= mask([(135, 0), (1328, 0), (1328, 1715), (230, 1715), (340, 1480), (335, 1240), (270, 1165),
                          (130, 995), (45, 770), (28, 560), (60, 390), (135, 240)])
    above = mask([(0, 0), (1328, 0), (1328, 230), (1130, 245), (900, 285), (640, 340), (400, 420), (0, 540)])
    lid, base = head.copy(), head.copy()
    lid[..., 3] *= above
    base[..., 3] *= 1 - above
    k = height / h
    flip = lambda a: s.size(a[:, ::-1].copy(), height=height) if False else cv2.resize(a[:, ::-1], (round(w * k), height), interpolation=cv2.INTER_AREA)
    hinge = ((1328 - 70) * fx * k, 520 * fy * k)
    return flip(base), flip(lid), hinge


def place(layer, rgba, x, y, angle=0.0, anchor=(0.5, 0.5), shadow=8):
    s.paste(layer, rgba, x, y, angle, shadow=shadow, anchor=anchor)


def room(portrait):
    m = page_mask(FACE)
    ys, xs = np.nonzero(m > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx = (x0 + x1) // 2
    sheet = s.art("marigold")
    tile = cv2.resize(sheet, (250, round(250 * sheet.shape[0] / sheet.shape[1])), interpolation=cv2.INTER_AREA)
    tile = np.tile(tile, (H // tile.shape[0] + 2, W // tile.shape[1] + 2, 1))[60:60 + H, 30:30 + W]
    r = s.tint(tile, (0.62, 0.40, 0.14), (1.0, 0.93, 0.66)).astype(np.float32).copy()

    # a shelf, a very small pot
    board = s.grade(s.cover(s.art("cardboard002"), 150, 20), (0.75, 0.55, 0.38))
    s.paste(r, s.torn(board, seed=61, rough=1.2, core=2), x0 + 62, y0 + 165, -2, shadow=8)
    s.paste(r, s.size(kit.load(kit.CUT / "teapot.png"), width=78), x0 + 78, y0 + 117, -3, shadow=6)

    # the ironer's body, borrowed from Vuillard
    pic = s.art("ironing")
    ph, pw = pic.shape[:2]
    trace = [(145, 862), (190, 862), (218, 872), (262, 880), (292, 905), (318, 962), (338, 1050), (304, 1056),
             (282, 992), (262, 985), (270, 1012), (292, 1042), (298, 1100), (148, 1100), (130, 1015), (95, 1052),
             (58, 1072), (42, 1060), (60, 1032), (90, 990), (110, 918), (125, 880)]
    body = s.poly_cut(pic, [((x - 4) / 592, (y - 688) / 492) for x, y in trace])
    body = s.scissor(s.size(body, width=232), border=5, seed=62, facet=1.6)
    s.paste(r, body, cx + 36, y1 - 58, 0, shadow=10, anchor=(0.55, 1.0))

    # his head, open
    base, lid, hinge = moustache(158)
    hx, hy = cx + 14, y1 - 302
    hw, hh = base.shape[1], base.shape[0]
    left, top = hx - hw / 2, hy - hh / 2
    hollow = np.zeros((60, int(hw * 0.86)), np.uint8)
    cv2.ellipse(hollow, (hollow.shape[1] // 2, 30), (hollow.shape[1] // 2 - 3, 24), 0, 0, 360, 255, -1, cv2.LINE_AA)
    red = s.grade(s.cover(s.art("redblue"), hollow.shape[1], 60, zoom=2), (0.75, 0.28, 0.25), gamma=1.3)
    s.paste(r, np.dstack([red, hollow.astype(np.float32) / 255]).astype(np.float32), hx + 2, top + hh * 0.185, -9, shadow=4)

    # ...and inside him, her
    lady = s.art("ruff_lady")
    pts = [(815, 100), (832, 56), (882, 40), (940, 46), (998, 82), (1026, 128), (1080, 190), (1078, 248),
           (1010, 308), (940, 342), (872, 348), (802, 320), (760, 270), (772, 222), (818, 198)]
    her = s.poly_cut(lady, [frac(*p) for p in pts])
    s.paste(r, s.scissor(s.size(her, width=124), border=5, seed=63, facet=1.4), hx - 4, top - 22, -6, shadow=10)

    place(r, base, hx, hy, 0, shadow=10)
    # lid hinged at the back of the skull, which after turning is on the right
    s.paste(r, lid, left + hinge[0] + 6, top + hinge[1] - 8, -54, shadow=12, anchor=(hinge[0] / hw, hinge[1] / hh))

    # the board, and a spare head being pressed flat
    cloth = s.grade(s.cover(s.art("combed"), int((x1 - x0) * 1.1), 100, zoom=1.4), (0.85, 1.05, 1.25))
    s.paste(r, s.torn(cloth, seed=64, rough=2.5, core=4), cx - 8, y1 - 36, -2.5, shadow=14)
    old = s.oval_cut(s.crop(s.crop(s.art("fam_warm"), 0.10, 0.025, 0.93, 0.985), .722, .275, .846, .435), 0.5, 0.5, 0.45, 0.48)
    old = s.scissor(s.size(old, height=124), border=5, seed=65)
    old = cv2.resize(old, (old.shape[1], int(old.shape[0] * 0.62)), interpolation=cv2.INTER_AREA)
    s.paste(r, old, cx - 66, y1 - 68, 76, shadow=5)

    # a flat iron snipped out of brass
    brass = s.cover(s.crop(s.art("cupboard"), 0.42, 0.24, 0.57, 0.35), 120, 90, zoom=1.0)
    brass = s.grade(brass, (0.34, 0.37, 0.44), sat=0.15, gamma=0.75, add=0.02)
    iron = np.zeros((90, 120), np.uint8)
    cv2.fillPoly(iron, [np.int32([(4, 72), (34, 46), (112, 46), (116, 74)])], 255, cv2.LINE_AA)
    cv2.ellipse(iron, (74, 46), (32, 30), 0, 180, 360, 255, 11, cv2.LINE_AA)
    s.paste(r, s.size(s.scissor(np.dstack([brass, iron.astype(np.float32) / 255]).astype(np.float32), border=5, seed=66, facet=1.4), width=146), cx - 24, y1 - 116, -9, shadow=12)

    # depth: the walls of the cupboard shade what is inside
    inside = cv2.warpAffine(m, np.float32([[1, 0, 10], [0, 1, 20]]), (W, H))
    wall = cv2.GaussianBlur(np.clip(1 - inside, 0, 1), (0, 0), 16)
    r *= 1 - 0.62 * wall[..., None]
    return r, m


def page():
    wall = s.tint(s.cover(s.art("strawberry"), W, H, zoom=1.15), (0.10, 0.19, 0.30), (1.0, 0.78, 0.46))
    c = s.grade(wall, (1.0, 0.98, 0.92), sat=1.0).copy()
    portrait = sitter()
    lady = margin_layer(portrait, 11, 70)
    s.paste(c, lady, W / 2, H / 2, 0, shadow=24)

    inside, m = room(portrait)
    rim = cv2.dilate(m, np.ones((15, 15), np.uint8))[..., None]                # pale cut edge of the opening
    c = c * (1 - rim) + s.paper_tex(W, H, 71, "paper001", (0.93, 0.86, 0.72)) * rim
    c = c * (1 - m[..., None]) + inside * m[..., None]
    c = c.astype(np.float32)

    door(c, portrait, LEFT, -1)
    door(c, portrait, RIGHT, +1)

    hand = s.scissor(s.size(still_family.traced_hand(), height=520), border=8, seed=13)
    s.paste(c, hand, 1270, 640, -76, shadow=30, strength=0.36)
    return s.old_tv(c, seed=3)


if __name__ == "__main__":
    out = lab.HOME / "3-face-cupboard.jpg"
    kit.save(page(), out)
    print(out)
