"""ONE FLOWER.
World: American 19th century, the green parlour (NGA, CC0), whole. Nothing is pasted on. He hands her a flower and the feeling goes
through the walls: their two outlines, repeated outward in old papers until they are one outline. Only the faces keep still."""
import cv2, numpy as np
from lab import world as w, reel as r
from lab.reel import N, TAU

R = 1600
art = w.world("w_greenroom2", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
T = lambda *p: [(x / .95, y / .95) for x, y in p]
MK = lambda *p: w.mask(sh, *p)
cr, cg, cb = art[..., 0], art[..., 1], art[..., 2]; lum = art.mean(-1)

MUM = T((950,312),(1010,335),(1050,390),(1052,460),(1030,520),(1030,580),(1000,610),(1060,660),(1140,685),(1180,740),(1185,860),(1165,960),(1205,1050),(1215,1130),(1190,1190),(1130,1225),(1050,1235),(1075,1380),(1085,1500),(1080,1590),(1030,1630),(900,1658),(780,1655),(680,1635),(590,1600),(545,1530),(530,1420),(533,1300),(560,1200),(620,1110),(700,1040),(800,970),(870,905),(815,825),(740,880),(660,935),(600,970),(560,965),(570,935),(640,905),(720,820),(760,720),(790,665),(870,640),(890,590),(850,520),(826,450),(832,390),(880,335))
BOY = T((375,673),(415,685),(430,730),(415,790),(415,805),(455,825),(480,880),(520,945),(545,970),(520,985),(480,960),(445,925),(452,1050),(450,1200),(445,1310),(450,1340),(400,1340),(385,1310),(370,1100),(357,1310),(335,1340),(290,1340),(302,1300),(300,1100),(302,960),(270,1010),(235,1035),(225,1020),(265,960),(280,860),(300,820),(345,800),(325,745),(320,700))


def sdf(p):
    m = (MK(p) > .5).astype(np.uint8); o = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return o
da, db = sdf(MUM), sdf(BOY)
k = 70.0; hmix = np.clip(.5 + .5 * (db - da) / k, 0, 1); D = db * (1 - hmix) + da * hmix - k * hmix * (1 - hmix)      # two outlines growing into one
D = np.where(D > 0, G(D, 9), D); D = G(D, 2)
ca, cb_ = np.array([960., 1000.]), np.array([395., 1010.])
gy, gx = np.gradient(G(D, 12)); 

# ---- what is what: the painting tells us itself by its colours
wall = st(cg - cr, .015, .05) * st(cg - cb, .05, .10) * (1 - MK(T((385,245),(675,245),(675,625),(385,625)))) * (1 - MK(T((525,900),(600,900),(600,1010),(525,1010)))) * st(1345 / .95 - YY + np.maximum(0, XX - 1240 / .95) * .62, 0, 6)
wall = np.maximum(wall, st(.42 - lum, 0, .05) * st(cg - cr, .02, .05) * st(XX, 1185, 1200) * st(cg - cb, .0, .03) * (1 - MK(MUM)) * st(1400 - YY + np.maximum(0, XX - 1300) * .6, 0, 6))
wall = G(cv2.morphologyEx(wall.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5))), .8)
# her dress and his suit: dark, inside the outline
grow = lambda p: cv2.dilate(MK(p), np.ones((15, 15)))
cloth = st(.40 - lum, 0, .07) * st(cb - cr, -.09, -.04)
dress = cloth * grow(MUM) * st(YY, 655, 690) ; suit = cloth * grow(BOY) * st(YY, 858, 880) * (1 - st(YY, 1378, 1386))
fill = lambda m: G(cv2.morphologyEx(cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_CLOSE, np.ones((13, 13))), cv2.MORPH_OPEN, np.ones((5, 5))), .8)
keep = MK(T((835,1030),(925,1030),(925,1130),(835,1130)), T((520,920),(605,920),(605,1005),(520,1005)))
dress, suit = fill(dress) * (1 - keep), fill(suit) * (1 - keep)
red = G(cv2.morphologyEx((st(cr - cg, .16, .26) * st(cr - cb, .16, .26) * MK(T((0,0),(1520,0),(1520,745),(1280,745),(1275,500),(1060,440),(1015,140),(380,140),(375,470),(215,500),(215,830),(0,830)))).astype(np.float32), cv2.MORPH_CLOSE, np.ones((9, 9))), 1)
floor = MK(T((0,1300),(560,1325),(560,1310),(1060,1300),(1230,1312),(1520,1530),(1520,1815),(0,1815))) * st(cr - cb, .10, .18) * st(lum, .34, .44) * (1 - MK(MUM)) * st(YY, 1385, 1392)
floor = G(cv2.morphologyEx(floor.astype(np.float32), cv2.MORPH_OPEN, np.ones((5, 5))), 1)

# ---- papers
crop = lambda im, a, b, c, d: im[int(a * im.shape[0]):int(b * im.shape[0]), int(c * im.shape[1]):int(d * im.shape[1])]
sm = w.src("starmap"); lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB); lab[..., 0] = np.clip(112 - lab[..., 0] * 1.1, 6, 98); lab[..., 1:] *= 1.8; lab[..., 2] -= 14
STAR = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
SRC = [(w.src("orange"), 520, 1.05), (None, 0, 1), (crop(w.src("strawberry"), .05, .93, .06, .94), 620, 1.35), (crop(w.src("pinkcloud"), .02, .55, .02, .98), 900, 1.0), (w.src("redblue"), 480, 1.25), (None, 0, 1)]
PAPER = [None if a is None else np.clip(cv2.resize(a, (wd, round(a.shape[0] * wd / a.shape[1])), interpolation=cv2.INTER_AREA) * g, 0, 1).astype(np.float32) for a, wd, g in SRC]
NB, BW = len(PAPER), 58.0
star = cv2.resize(crop(STAR, .16, .84, .16, .84), (900, 900), interpolation=cv2.INTER_AREA).astype(np.float32)
sp = w.src("spots"); sp = crop(sp, .36, 1, 0, 1); spots = cv2.resize(sp, (420, round(420 * sp.shape[0] / sp.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32)
cloud = cv2.resize(crop(w.src("pinkcloud"), .02, .75, .02, .98), (900, 590), interpolation=cv2.INTER_AREA).astype(np.float32)

wl = G(lum * wall, 14) / np.maximum(G(wall, 14), .03); WS = np.clip(wl / .36, .42, 1.35) ** .75
WT = np.clip(lum / np.maximum(wl, .05), .8, 1.2)                             # the brushwork of the wall comes through every paper
ang = np.arctan2(YY - 1010, XX - 830)


def smp(p, u, v): return cv2.remap(p, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101 if False else cv2.BORDER_REFLECT)


def bands(dist, shift, width):
    x = (dist - shift) / width; j = np.floor(x); f = x - j
    return (j % NB).astype(int), f


def frame(i):
    q = i % N; t = TAU * q / N; go = q / N
    c = art.copy()
    # ---- the walls: outline upon outline, travelling
    breathe = 9 * np.sin(D / 95 - 2 * t) + 7 * np.sin(ang * 5 + t)
    dd = D + breathe; shift = go * NB * BW
    x = (dd - shift) / BW; j = np.floor(x); f = x - j; kind = np.mod(j, NB).astype(np.int32)
    out = np.zeros_like(c)
    # each strip carries its paper along with it
    push = f * BW; px, py = XX - gx * (dd - push), YY - gy * (dd - push)
    for n, p in enumerate(PAPER):
        m = kind == n
        if p is None: L = art * (1.12 if n == 1 else .72)
        else: L = smp(p, XX - gx * shift * 1.0 + n * 131, YY - gy * shift * 1.0 + n * 77) * (WS * WT)[..., None]
        out[m] = L[m]
    aa = np.clip(np.minimum(f, 1 - f) * BW / 1.6, 0, 1)
    round_ = .80 + .30 * np.sin(np.pi * np.clip(f, 0, 1)) ** .7                # each one rolled a little, like the folds of her skirt
    out = out * (round_ * (.35 + .65 * aa))[..., None]
    c = c * (1 - wall[..., None]) + out * wall[..., None]
    # ---- inside the clothes it runs the other way, inward, and it is night
    for m, dist, p, wd, gain, hub in ((dress, -da, star, 74.0, 1.15, ca), (suit, -db, spots, 34.0, .95, cb_)):
        dist = np.maximum(dist, 0); s2 = go * 2 * wd; x = (dist + 5 * np.sin(dist / 30 + 2 * t) - s2) / wd; ff = x - np.floor(x); odd = np.mod(np.floor(x), 2)
        a = np.deg2rad(9 * np.sin(t)); u = np.cos(a) * (XX - hub[0]) + np.sin(a) * (YY - hub[1]); v = -np.sin(a) * (XX - hub[0]) + np.cos(a) * (YY - hub[1])
        L = smp(p, u * (1 + .05 * np.sin(t)) + p.shape[1] / 2, v * (1 + .05 * np.sin(t)) + p.shape[0] / 2) * gain
        fold = np.clip(lum / .17, .45, 2.0)[..., None] ** .6; edge = np.clip(np.minimum(ff, 1 - ff) * wd / 2.0, 0, 1)
        crest = (.55 + .6 * np.sin(np.pi * ff) ** 1.2)[..., None]
        L = np.where(odd[..., None] > .5, L * fold * crest, art * 1.5 * crest + L * .10); L = L * (.4 + .6 * edge)[..., None]
        c = c * (1 - m[..., None]) + np.clip(L, 0, 1) * m[..., None]
    # ---- the boards take it up more quietly
    fd = np.hypot((XX - 830) * .55, (YY - 1560) * 1.5); x = (fd - go * 4 * 46) / 46; ff = x - np.floor(x); od = np.mod(np.floor(x), 2)
    fl = art * (.80 + .34 * np.sin(np.pi * ff) ** .8)[..., None] * np.where(od[..., None] > .5, np.float32([1.10, .86, .74]), np.float32([1.0, 1.02, .98]))
    c = c * (1 - floor[..., None]) + fl * floor[..., None]
    # ---- the curtains pour
    cu = r.bend(art, XX, YY, 13 * np.sin(YY / 62 - 2 * t + XX / 170) * red, 8 * np.sin(XX / 48 + 2 * t) * red)
    hot = cu * np.float32([1.08, 1.0, 1.0]) * (1 + .20 * np.sin(XX / 26 + YY / 90 - 3 * t))[..., None]
    c = c * (1 - red[..., None]) + np.clip(hot, 0, 1) * red[..., None]
    X, Y, ox, oy = r.field(sh, [(996,480,140,170, 0, 3 * np.sin(t), 1.6 * np.sin(t + .6)), (394,800,75,90, 0, 2 * np.sin(t + 1), 2.2 * np.sin(t + 1.4)), (573,985,42,55, 0, -4 * abs(np.sin(t)), 8 * np.sin(2 * t))])
    return r.lamp(i, r.bend(np.clip(c, 0, 1).astype(np.float32), X, Y, ox, oy))[8:-8, 8:-8]


if __name__ == "__main__":
    r.go(frame, face=8)
