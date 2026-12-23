"""THE NEW HEADS — a family portrait, mid-reassembly. Everyone has been improved but the child."""
import cv2
import numpy as np

import lab
from lab import kit
from lab import scrap as s
from lab.scrap import H, W

card = s.crop(s.art("fam_warm"), 0.10, 0.025, 0.93, 0.985)
ch, cw = card.shape[:2]


def region(pts):
    m = np.zeros((ch, cw), np.uint8)
    cv2.fillPoly(m, [np.int32([(x * cw, y * ch) for x, y in pts])], 255)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.0)


def dress(photo, pts, fabric, zoom, lift=1.9, floor=0.30, thresh=0.44):
    """Re-clothe a sitter: real cloth for colour, the photograph for folds and light."""
    lum = photo.mean(-1)
    dark = cv2.GaussianBlur(np.clip((thresh - lum) * 14 + 0.5, 0, 1).astype(np.float32), (0, 0), 0.8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = (region(pts) * dark)[..., None]
    cloth = s.cover(fabric, cw, ch, zoom=zoom)
    shade = np.clip(cv2.GaussianBlur(lum, (0, 0), 0.6) * lift + floor, 0, 1.15)[..., None]
    return photo * (1 - m) + np.clip(cloth * shade, 0, 1) * m


base = s.grade(card, mult=(1.02, 1.0, 0.95), sat=0.75, gamma=0.88)

MOTHER = [(.482, .197), (.538, .197), (.60, .205), (.622, .34), (.633, .50), (.633, .60), (.648, .97), (.40, .97),
          (.42, .60), (.42, .47), (.385, .452), (.362, .45), (.367, .40), (.405, .31), (.435, .225)]
GRANDMA = [(.285, .442), (.375, .442), (.412, .475), (.43, .56), (.44, .68), (.487, .76), (.47, .815), (.44, .79),
           (.488, .99), (.18, .99), (.165, .80), (.19, .63), (.215, .52), (.235, .475)]
GRANDPA = [(.752, .428), (.815, .428), (.875, .462), (.915, .60), (.915, .74), (.94, .82), (.93, .998), (.65, .998),
           (.64, .82), (.645, .69), (.665, .53), (.715, .455)]
CHILD = [(.502, .60), (.545, .573), (.59, .60), (.602, .685), (.622, .715), (.625, .80), (.602, .83), (.64, .995),
         (.475, .995), (.49, .845), (.466, .80), (.468, .71), (.498, .695)]


def traced_hand():
    src = s.crop(s.art("drawnhand"), 0.60, 0.0, 0.97, 0.93)
    h, w = src.shape[:2]
    pts = [(155,295),(175,260),(215,200),(300,150),(400,135),(480,155),(545,190),(580,235),(575,290),(560,350),(545,365),
           (548,420),(555,475),(580,520),(602,590),(626,660),(642,740),(668,790),(674,832),(657,880),(646,925),(630,947),
           (608,945),(602,900),(608,850),(588,800),(582,800),(592,880),(594,960),(590,1030),(576,1088),(558,1102),(541,1085),
           (538,1030),(528,940),(524,915),(522,965),(532,1050),(532,1112),(519,1140),(498,1137),(486,1100),(476,1000),
           (460,900),(448,875),(443,895),(442,965),(440,1080),(434,1137),(418,1150),(401,1137),(389,1080),(376,990),
           (366,900),(360,840),(346,775),(326,718),(305,686),(268,672),(226,674),(202,702),(178,750),(152,792),(126,815),
           (100,818),(80,802),(88,770),(108,730),(133,678),(153,640),(168,590),(198,548),(240,508),(284,468),(306,428),
           (308,385),(294,368),(250,352),(200,322)]
    return s.poly_cut(src, [(x / 740, y / 1290) for x, y in pts])


def lift_out(img, pts, seed):
    return s.scissor(s.poly_cut(img, pts), border=8, seed=seed, facet=2.4)


mother = lift_out(dress(base, MOTHER, s.crop(s.art("strawberry"), .03, .03, .97, .97), 2.6, lift=2.0, floor=0.30), MOTHER, 4)
grandma = lift_out(dress(base, GRANDMA, s.art("redcloth") if False else kit.load(kit.SURF / "redcloth.png")[..., :3], 1.7, lift=1.7, floor=0.62), GRANDMA, 5)
mustard = s.tint(s.cover(s.art("marigold"), 900, 900), (0.62, 0.38, 0.05), (1.0, 0.80, 0.30))
grandpa = lift_out(dress(base, GRANDPA, mustard, 1.5, lift=1.8, floor=0.50, thresh=0.42), GRANDPA, 6)

# the child keeps her own head; only her dress and cheeks are hand-coloured
kid = base.copy()
lum = kid.mean(-1)
FROCK = [(.470, .722), (.505, .702), (.545, .722), (.585, .702), (.620, .722), (.630, .775), (.612, .825),
         (.645, .998), (.470, .998), (.488, .848), (.462, .790)]
pale = (region(FROCK) * np.clip((lum - 0.46) * 6, 0, 1))[..., None]
kid = kid * (1 - pale) + np.clip(kid * np.array([1.16, 1.00, 0.45], np.float32), 0, 1) * pale
for x, y in [(.522, .688), (.568, .690)]:
    spot = np.zeros((ch, cw), np.float32)
    cv2.circle(spot, (int(x * cw), int(y * ch)), 9, 1.0, -1)
    spot = cv2.GaussianBlur(spot, (0, 0), 6)[..., None]
    kid = kid * (1 - 0.6 * spot) + np.clip(kid * np.array([1.12, 0.62, 0.56], np.float32), 0, 1) * 0.6 * spot
child = lift_out(kid, CHILD, 8)


def mid(pts):
    xs, ys = zip(*pts)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


K = 1.25


def at(fx, fy):
    """Photo fraction -> page position."""
    return 720 + (fx * cw - 471) * K, 992 - (ch - fy * ch) * K


def page():
    # the wall: William Morris marigolds, printed teal
    c = s.tint(s.cover(s.art("marigold"), W, H, zoom=1.25), (0.05, 0.22, 0.25), (0.62, 0.80, 0.62)).copy()

    # the window, and who is looking through it
    frame = s.torn(s.grade(s.cover(s.art("orange"), 330, 390, zoom=1.4), (1.0, 0.92, 0.6), sat=0.9), seed=8, rough=4)
    s.paste(c, frame, 190, 330, 2.0, shadow=16)
    night = s.grade(s.cover(s.art("swirl"), 262, 318, zoom=1.7), (0.35, 0.45, 0.85), sat=0.8, gamma=1.2)
    face = s.size(kit.load(kit.CUT / "eyeface.png"), height=370)
    face = s.scissor(face, border=5, seed=3)
    pane = night.copy()
    s.paste(pane, face, 196, 190, -6, shadow=12)
    s.paste(c, np.dstack([pane, np.ones(pane.shape[:2], np.float32)]), 190, 332, 2.0, shadow=4)
    bar = s.grade(s.cover(s.art("orange"), 16, 330, zoom=3), (0.95, 0.82, 0.5))
    s.paste(c, s.torn(bar, seed=21, rough=1.5, core=3), 190, 332, 2.0, shadow=5)
    s.paste(c, s.torn(np.rot90(bar)[:, :272].copy(), seed=22, rough=1.5, core=3), 190, 300, 2.0, shadow=5)
    s.tape(c, 52, 148, 150, 44, 42, seed=11)
    s.tape(c, 334, 150, 130, 42, -38, seed=12)

    # a crazy quilt for a floor
    floor = s.torn(s.cover(s.crop(s.art("crazy"), .17, .17, .83, .83), W + 80, 300, zoom=1.0), seed=6, rough=7, sides="t")
    s.paste(c, floor, 720, 1018, -0.6, shadow=18)

    for piece, pts, k, turn, lift in [(mother, MOTHER, K, 0.6, 16), (grandma, GRANDMA, K, -1.2, 22), (grandpa, GRANDPA, K, 1.0, 22)]:
        s.paste(c, s.size(piece, height=int(piece.shape[0] * k)), *at(*mid(pts)), turn, shadow=lift)
    x, y = at(*mid(CHILD))
    s.paste(c, s.size(child, height=int(child.shape[0] * K * 1.14)), x, y - 16, -0.8, shadow=26)

    # new heads
    pot = s.scissor(s.size(kit.load(kit.CUT / "teapot.png"), width=292), border=8, seed=7)
    gx, gy = at(.33, .442)
    s.paste(c, pot, gx + 2, gy - 84, 7, shadow=16)
    leaf = s.tint(kit.load(kit.CUT / "cabbage.png"), (0.05, 0.20, 0.11), (0.80, 0.90, 0.52))
    leaf = s.scissor(s.size(leaf, width=345), border=9, seed=9)
    mx, my = at(.51, .197)
    s.paste(c, leaf, mx + 2, my - 76, -3, shadow=18)

    moon = s.grade(kit.load(kit.SURF / "moon.png"), (1.06, 0.98, 0.72), sat=1.0, gamma=1.15)
    moon = s.scissor(s.size(moon, height=218), border=8, seed=10, facet=2.0)
    px, py = at(.783, .425)
    s.paste(c, moon, px + 22, py - 108, -14, shadow=30, strength=0.34)     # not yet stuck down

    hand = s.scissor(s.size(traced_hand(), height=455), border=7, seed=13)
    s.paste(c, hand, px + 148, py - 298, -38, shadow=30, strength=0.36)

    # grandfather's previous head, not yet tidied away
    old = s.oval_cut(s.crop(card, .722, .275, .846, .435), 0.5, 0.5, 0.45, 0.48)
    old = s.scissor(s.size(old, height=158), border=8, seed=14)
    s.paste(c, old, 1282, 992, -64, shadow=8)

    s.tape(c, at(.30, .99)[0], 1000, 140, 42, 8, seed=15)
    s.tape(c, at(.82, .99)[0], 1004, 130, 40, -11, seed=16)
    return s.old_tv(c, seed=1)


if __name__ == "__main__":
    out = lab.HOME
    out.mkdir(exist_ok=True)
    kit.save(page(), out / "1-new-heads.jpg")
    print(out / "1-new-heads.jpg")
