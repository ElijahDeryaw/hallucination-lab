"""BE NOT AFRAID.
World: American 19th century, the green parlour (NGA, CC0), whole. A small boy hands a flower to someone very large.
For as long as she looks at it she is what she is to him: wheels within wheels, and the rims full of eyes round about."""
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease
from lab.world import disc

R = 1600
art = w.world("w_greenroom2", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
T = lambda *p: [(x / .95, y / .95) for x, y in p]
MK = lambda *p: w.mask(sh, *p)
cr, cg, cb = art[..., 0], art[..., 1], art[..., 2]; lum = art.mean(-1)
MUM = T((950,312),(1010,335),(1050,390),(1052,460),(1030,520),(1030,580),(1000,610),(1060,660),(1140,685),(1180,740),(1185,860),(1165,960),(1205,1050),(1215,1130),(1190,1190),(1130,1225),(1050,1235),(1075,1380),(1085,1500),(1080,1590),(1030,1630),(900,1658),(780,1655),(680,1635),(590,1600),(545,1530),(530,1420),(533,1300),(560,1200),(620,1110),(700,1040),(800,970),(870,905),(815,825),(740,880),(660,935),(600,970),(560,965),(570,935),(640,905),(720,820),(760,720),(790,665),(870,640),(890,590),(850,520),(826,450),(832,390),(880,335))
HUB = np.array([943., 478.]) / .95; FLOWER = np.array([572., 965.]) / .95

# ---- what stands in front is decided by the painting's own colours
red = st(cr - cg, .14, .24) * MK(T((0,0),(1520,0),(1520,745),(1280,745),(1275,500),(1060,440),(1015,140),(380,140),(378,470),(215,500),(215,840),(0,840)))
red = G(cv2.morphologyEx(red.astype(np.float32), cv2.MORPH_CLOSE, np.ones((9, 9))), .8)
low = np.where(XX < 1240 / .95, 1290 / .95, 1290 / .95 + (XX - 1240 / .95) * .66)
wall = st(cg - cr, -.025, .005) * st(cg - cb, .055, .10) * st(low - YY, 0, 5)
cap = MK(T((820,300),(1062,300),(1062,625),(820,625)))
wall = wall * (1 - G(cv2.erode(MK(MUM), np.ones((25, 25))), 2))
wall = np.maximum(wall, 0) * (1 - MK(T((382,690),(400,672),(430,690),(432,800),(320,800),(318,700)), T((528,820),(590,820),(600,1010),(520,1010))) * st(.12 - (cg - cb), 0, .05))
WINDOW = cv2.dilate(MK(T((372,184),(748,188),(713,224),(711,626),(738,664),(374,667),(346,628),(346,325),(362,250))), np.ones((9, 9)))
BOYHEAD = MK(T((375,671),(400,672),(424,690),(432,730),(428,752),(418,765),(415,792),(340,792),(328,752),(318,735),(322,700),(345,678)))
THINGS = MK(T((638,972),(662,972),(680,1000),(675,1035),(620,1035),(618,1000)), T((520,890),(812,890),(820,1190),(440,1190),(440,900)))
SIDE = MK(T((600,680),(770,668),(752,705),(738,755),(705,808),(672,850),(620,897),(600,897)))
show = np.clip(np.maximum.reduce([wall, WINDOW, SIDE]), 0, 1) * (1 - red)
show = G(cv2.morphologyEx(show.astype(np.float32), cv2.MORPH_CLOSE, np.ones((7, 7))), .7)
show = show * (1 - G(BOYHEAD, 1)) * (1 - THINGS)
HAND = MK(T((846,1107),(866,1054),(888,1048),(903,1026),(922,1030),(927,1062),(918,1090),(897,1126),(870,1120)))
dress = G(st(.40 - lum, 0, .08) * cv2.erode(MK(MUM), np.ones((5, 5))) * st(YY, 660, 700) * (1 - HAND), 1.2)
floor = MK(T((0,1300),(560,1325),(560,1310),(1060,1300),(1230,1312),(1520,1530),(1520,1815),(0,1815))) * st(cr - cb, .10, .18) * st(lum, .30, .40) * (1 - MK(MUM)) * st(YY, 1385, 1395); floor = G(floor, 1.2)

# ---- wheels
sm = w.src("starmap"); lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
lab[..., 0] = np.clip(108 - lab[..., 0] * 1.10, 5, 96); lab[..., 1] *= 1.7; lab[..., 2] = lab[..., 2] * 1.7 - 20 * np.clip((40 - lab[..., 0]) / 30, 0, 1)
neg = np.clip(cv2.cvtColor(cv2.bilateralFilter(lab.astype(np.float32), 5, 14, 2), cv2.COLOR_LAB2RGB), 0, 1); col = st(sm.max(-1) - sm.min(-1), .10, .30)[..., None]
neg = np.clip(neg * (1 - col) + np.clip(sm * np.float32([.98, .88, .76]), 0, 1) * col + np.float32([.01, .02, .06]) * (1 - col), 0, 1).astype(np.float32)
C1 = (989, 998); OUT = 660
heaven = Piece(neg, 1991, [disc(*C1, 903, 3, .0008, 160)], scale=OUT / 903)
gold = w.tone(w.src("moonprint"), (1.10, .98, .68), black=.28, white=1.12); C2 = (803, 968)


def rim(r0, r1, teeth=0, depth=0.0, n=240):
    a = np.linspace(0, TAU, n, endpoint=False); q = np.abs(((a * teeth / TAU) % 1) * 2 - 1) if teeth else 0
    rad = r1 * (1 - depth * q); return np.column_stack([C2[0] + rad * np.cos(a), C2[1] + rad * np.sin(a)]), np.column_stack([C2[0] + r0 * np.cos(a), C2[1] + r0 * np.sin(a)])
o1, i1 = rim(585, 648); outer = Piece(gold, 1625, [o1], holes=[i1], scale=OUT / 648)
o2, i2 = rim(330, 648, 36, .30); rays = Piece(gold, 1625, [o2], holes=[i2], scale=262 / 648)
o3, i3 = rim(560, 648); band = Piece(gold, 1625, [o3], holes=[i3], scale=452 / 648)
night = Piece(np.clip(w.tone(w.src("frigate"), (.42, .50, .80), black=.05, sat=.8), 0, 1), 1000, [disc(420, 250, 235, 3, .001, 120)], scale=440 / 235)

eye = kit.load(kit.CUT / "eyeface.png"); EY = w.tone(eye[..., :3], (1.02, .92, .78)); IR = (672, 935); EK = .235
ALM = [(405,950),(470,890),(560,845),(672,828),(790,842),(880,885),(950,950),(870,1005),(770,1032),(672,1038),(570,1026),(480,995)]
LIDS = [(425,950),(500,895),(580,860),(672,848),(760,862),(850,905),(928,950),(850,990),(760,1010),(672,1015),(580,1005),(500,980)]
lash = Piece(EY, 1467, [[(400,955),(440,870),(540,790),(672,765),(800,785),(900,850),(958,950),(880,1030),(780,1075),(672,1090),(560,1070),(460,1025)]], scale=EK)
white = Piece(np.ones_like(EY) * np.float32([.94, .90, .76]), 1467, [LIDS], scale=EK); iris = Piece(EY, 1467, [disc(672, 935, 90, 5, .008, 30)], scale=EK)
NE = 12


def squash(M, o, op): A = M[:, :2] @ np.diag([1, max(op, .06)]); return np.column_stack([A, o - A @ np.array(IR, float)])


def host(c, q, up, seen):
    """Everything that is behind her, painted on its own sheet and shown only where there is wall to show it on."""
    t = TAU * q / N; o = lambda a, b: float(ease((up - a) / (b - a)))
    k1, k2, k3, k4 = o(.10, .85), o(.28, 1.0), o(.15, .8), o(0, .55)
    if k1 > .02:
        heaven.put(c, at(heaven, HUB, OUT / 903 * k1, 26 - q * 3.0, anchor=C1)); outer.put(c, at(outer, HUB, OUT / 648 * k1, q * 1.5, anchor=C2))
    if k3 > .02:
        night.put(c, at(night, HUB, 440 / 235 * k3, -q * 2.2, anchor=(420, 250))); band.put(c, at(band, HUB, 452 / 648 * k3, -q * 2.2, anchor=C2))
        for n in range(NE):
            ph = TAU * n / NE - np.deg2rad(-q * 2.2 * -1) ; a = ph; p = HUB + 338 * k3 * np.array([np.cos(a), np.sin(a)])
            wake = float(ease((seen * 1.5 - ((n * 5) % NE) / NE * .5)))
            if (q * 2 + n * 7) % 41 < 2: wake *= .2
            tilt = -np.degrees(a) - 90
            M = w.matrix(IR, p, EK * k3, angle=tilt); Z = squash(M, p, .16 + .84 * wake); lash.put(c, Z)
            if wake > .12:
                Z2 = squash(M, p, wake); white.put(c, Z2); d = FLOWER - p; d = d / np.hypot(*d); L = np.linalg.inv(M[:, :2]) @ d; L = L / np.hypot(*L) * [100, 26]
                iris.put(c, w.matrix(IR, p + M[:, :2] @ L, EK * k3, angle=tilt), clip=MK(w.send(Z2, LIDS)))
    if k4 > .02: rays.put(c, at(rays, HUB, 262 / 648 * k4 * (1 + .03 * np.sin(t * 6)), q * 3.0, anchor=C2))


def frame(i):
    q = i % N; t = TAU * q / N
    give = bump(q, 1, 5, 27, 32); up = bump(q, 4, 14, 28, 37); up = up if q < 28 else up; seen = bump(q, 11, 16, 27, 30); dusk = bump(q, 4, 12, 29, 38)
    # ---- the room goes dim, and is lit by her
    d = np.hypot((XX - HUB[0]) * .9, YY - HUB[1]); near = np.maximum(np.exp(-(d / 640) ** 2), .88 * np.exp(-(np.hypot((XX - 470) * 1.05, (YY - 940) * .72) / 270) ** 2))[..., None]
    dark = art * (np.float32([.30, .36, .56]) * (1 - near) + np.float32([.98, .86, .66]) * near)
    c = art * (1 - dusk) + dark * dusk
    # her folds open inward, and there is sky in them, worn thin over the black
    x = DM / 40 + q * 2 / N; f = x - np.floor(x); w0 = .30 * up; lit = np.clip((w0 - np.abs(f - .5)) * 40 / 1.6 + .5, 0, 1) * (up > .02)
    a = np.deg2rad(-q * 1.2); u = np.cos(a) * (XX - 900) + np.sin(a) * (YY - 1250); v = -np.sin(a) * (XX - 900) + np.cos(a) * (YY - 1250)
    sk = cv2.remap(SKY, (u + 700).astype(np.float32), (v + 700).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    sk = sk * (np.clip(lum / .14, .5, 1.9) ** .8)[..., None] * (.55 + .45 * np.cos((f - .5) * 3.0))[..., None] * .92
    m = (dress * lit)[..., None]; c = c * (1 - m) + np.clip(sk, 0, 1) * m
    # gold leaf let into the boards, ring after ring
    fd = np.hypot((XX - 860) * .55, (YY - 1690) * 1.55); x = fd / 62 - q * 3 / N; f = x - np.floor(x); g = np.clip((.13 * up - np.abs(f - .5)) * 62 / 1.5 + .5, 0, 1) * (up > .02) * floor * np.clip(1.25 - fd / 760, 0, 1)
    leaf = GOLD * (np.clip(lum / .45, .6, 1.3))[..., None] * (1 - .35 * dusk); c = c * (1 - g[..., None]) + leaf * g[..., None]
    # the curtains draw breath
    pull = 16 * up; cu = r.bend(c.astype(np.float32), XX, YY, (np.where(XX < 760, -1, 1) * pull * st(YY, 60, 500) + 9 * np.sin(YY / 62 - 2 * t + XX / 170)) * red, 6 * np.sin(XX / 48 + 2 * t) * red)
    c = c * (1 - red[..., None]) + cu * red[..., None] * (1 + .14 * np.sin(XX / 26 + YY / 90 - 3 * t) * (.4 + .6 * up))[..., None]
    if up > 0:
        b = c.astype(np.float32).copy(); host(b, q, up, seen); c = c * (1 - show[..., None]) + b * show[..., None]
    lk = bump(q, 8, 11, 26, 29)
    X, Y, ox, oy = r.field(sh, [(960,494,15,14, -5 * lk, 4 * lk, 0), (1018,494,15,14, -5 * lk, 4 * lk, 0), (602,1000,60,70, 3 * give, -15 * give, 5 * give), (396,775,75,85, 5 * give, -5 * give, -4 * give), (396,757,14,12, 0, 0, 0),
                                (992,420,170,110, 0, -5 * up, 1.2 * np.sin(t * 2) * up)])
    return r.lamp(i, r.bend(np.clip(c, 0, 1).astype(np.float32), X, Y, ox, oy))[8:-8, 8:-8]

SKY = cv2.resize(neg[300:1700, 300:1700], (1400, 1400)); GOLD = cv2.resize(gold[int(gold.shape[0] * .22):int(gold.shape[0] * .72), int(gold.shape[1] * .22):int(gold.shape[1] * .78)], (W, H), interpolation=cv2.INTER_CUBIC)
_m = (MK(MUM) > .5).astype(np.uint8); DM = G(cv2.distanceTransform(_m, cv2.DIST_L2, 5), 5)

if __name__ == "__main__":
    r.go(frame, face=20)
