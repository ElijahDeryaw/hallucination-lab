"""SOMETHING BIG ON THE LINE.
World: Rousseau, Tropical Forest with Monkeys, 1910 (NGA, public domain). Night: a hand-coloured star map (Wellcome), turned to its negative.
He reels in the moon, hat and all. The night comes up with it, being attached. It gets away."""
import cv2, numpy as np
from scipy.interpolate import CubicSpline
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease, jit, span
from lab.world import disc

# father's top hat, traced in w_parlor at 1920 wide
HAT = [(228,228),(240,222),(260,212),(272,208),(290,205.5),(320,206),(340,208),(352,214),(360,221),(364.5,228),(364,250),(363,270),
       (362,284),(368,277),(376,270),(384,269),(391,273),(394,280),(392,290),(386,299),(378,304),(366,312),(358,315),(357,309),
       (345,306),(320,306),(290,305),(268,301),(250,294),(238,289),(234,276),(227,262),(225,245)]

R = 1920
wood = w.world("w_monkeys", R); sh = wood.shape
MK = lambda *p: w.mask(sh, *p)
YY, XX = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float32)
lum = wood.mean(-1); red = wood[..., 0] - wood[..., 1]; blu = wood[..., 2]
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)

# ---- his old line and rod come out of the picture
u8 = (np.clip(wood, 0, 1) * 255).astype(np.uint8); hole = np.zeros(sh[:2], np.uint8)
cv2.polylines(hole, [np.int32([(1101,934),(1098,960),(1099,1090),(1097,1160),(1098,1260),(1101,1310),(1112,1345),(1121,1372)])], False, 255, 9)
cv2.polylines(hole, [np.int32([(912,975),(1000,958),(1102,934)])], False, 255, 13)
fill = cv2.inpaint(u8, hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
bg = wood.copy(); w.over(bg, fill, cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 1))

# ---- what glows: anything that was already warm or white
pale = lambda x0, y0, x1, y1: MK([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
LOT = [(170,825,118,785,243,868), (360,942,306,900,418,982), (582,958,516,912,655,1004), (852,1035,795,975,922,1084)]
lot = sum(pale(*b[2:]) for b in LOT) * st(lum, .50, .60) * st(.16 - np.abs(red), 0, .04)
ORL = [(1410,800,1360,748,1456,850), (1492,838,1436,796,1546,880), (1715,870,1670,830,1756,916), (1797,855,1734,804,1860,902)]
orl = sum(pale(*b[2:]) for b in ORL) * st(red, .06, .14) * st(wood[..., 0], .55, .65)
leaves = st(red, .13, .22) * MK([(0,930),(1150,930),(1150,1533),(0,1533)])
apes = st(red, .10, .18) * st(wood[..., 0], .28, .36) * np.maximum(MK([(1200,480),(1360,480),(1380,840),(1200,840)], [(1385,400),(1500,400),(1490,600),(1390,600)]), 0)
ORANG = [(1268,1056),(1285,1053),(1302,1058),(1312,1068),(1318,1088),(1330,1102),(1345,1118),(1354,1140),(1362,1165),(1366,1195),(1372,1230),(1374,1262),(1370,1290),(1378,1305),(1386,1325),(1390,1350),(1392,1385),(1395,1415),(1402,1425),(1398,1440),(1390,1455),(1365,1462),(1360,1450),(1352,1400),(1345,1383),(1330,1385),(1318,1400),(1325,1425),(1338,1448),(1336,1466),(1290,1467),(1282,1455),(1286,1420),(1276,1395),(1272,1370),(1268,1350),(1258,1345),(1250,1376),(1235,1373),(1222,1355),(1210,1335),(1218,1315),(1216,1280),(1210,1240),(1208,1200),(1210,1165),(1220,1140),(1228,1115),(1226,1092),(1240,1072),(1255,1060)]
orang = MK(ORANG)
warm = np.clip(np.maximum.reduce([lot * .85, orl, leaves, apes, orang * st(red, .05, .12) * .9, MK([(700,790),(735,770),(800,772),(860,850),(870,900),(925,975),(910,1000),(740,1040),(705,960),(712,880)]) * st(lum, .30, .48) * .75]), 0, 1)
warm = cv2.GaussianBlur(warm.astype(np.float32), (0, 0), .8)[..., None]
sky = st(lum, .50, .60) * st(560 - YY, 0, 60) * (1 - np.clip(apes * 2, 0, 1))
sky = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), .6)
ROCK = [(1098,1385),(1112,1392),(1134,1372),(1140,1355),(1160,1350),(1172,1345),(1172,1322),(1186,1318),(1190,1302),(1215,1300),(1222,1355),(1290,1370),(1290,1462),(1100,1462),(1085,1432)]
rock = MK(ROCK); redf = cv2.GaussianBlur(leaves.astype(np.float32), (0, 0), .7)

# ---- the night, on a wheel
sm = w.src("starmap"); lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
lab[..., 0] = np.clip(108 - lab[..., 0] * 1.10, 5, 96); lab[..., 1] *= 1.7; lab[..., 2] = lab[..., 2] * 1.7 - 20 * np.clip((40 - lab[..., 0]) / 30, 0, 1)
lab = cv2.bilateralFilter(lab.astype(np.float32), 5, 14, 2)
neg = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
col = st(sm.max(-1) - sm.min(-1), .10, .30)[..., None]                       # the painted beasts keep their own colours, lamplit
neg = np.clip(neg * (1 - col) + np.clip(sm * np.float32([.95, .88, .80]), 0, 1) * col + np.float32([.02, .035, .09]) * (1 - col), 0, 1).astype(np.float32)
wheel = Piece(neg, 1991, [disc(989, 998, 903, 3, .0008, 160)], scale=1.27)

# ---- the catch
moonp = w.tone(w.src("moonprint"), (1.05, .97, .72), black=.30, white=1.15)
MR = 104
moon = Piece(moonp, 1625, [disc(803, 968, 652, 7)], scale=MR / 652)
hat = Piece(w.tone(w.world("w_parlor", R), (1, 1, 1.05), black=.02), R, [HAT], scale=1.25)
eye = kit.load(kit.CUT / "eyeface.png"); EY = w.tone(eye[..., :3], (1.02, .95, .82))
ALM = [(405,950),(470,890),(560,845),(672,828),(790,842),(880,885),(950,950),(870,1005),(770,1032),(672,1038),(570,1026),(480,995)]
LIDS = [(425,950),(500,895),(580,860),(672,848),(760,862),(850,905),(928,950),(850,990),(760,1010),(672,1015),(580,1005),(500,980)]
IR = (672, 935)
almond = Piece(EY, 1467, [ALM], scale=.14); white = Piece(np.ones_like(EY) * np.float32([.92, .88, .70]), 1467, [LIDS], scale=.14); iris = Piece(EY, 1467, [disc(672, 935, 88, 5, .01, 26)], scale=.14)
skin = Piece(EY, 1467, [[(430,770),(560,720),(700,705),(840,740),(930,830),(850,850),(672,842),(500,850)]], scale=.14)
EYES = [(118,600,.085,-8), (262,690,.075,6), (470,640,.10,-4), (665,545,.075,10), (905,640,.095,-6), (1010,770,.07,8), (1085,560,.08,-5), (1560,600,.095,6), (1700,700,.08,-8), (1440,960,.075,5), (1620,1010,.10,-5), (1830,560,.075,8), (1330,380,.065,0), (60,860,.075,4), (445,800,.065,-9)]
headtone = dict(mult=(1.04, .93, .74), black=.06)
faces = [r.cutout(n, wd, headtone) for n, wd in (("h_doze", 62), ("h_tongue", 56), ("h_startled", 74), ("h_eyeroll", 62))]
gale = w.tone(w.src("frigate"), (.90, 1.10, .98), black=.08, white=1.25, sat=.9, gamma=.7)
gale = cv2.resize(gale, (1920, round(1920 * gale.shape[0] / gale.shape[1])), interpolation=cv2.INTER_AREA)


CREST = [(612,452),(622,438),(640,420),(655,400),(672,385),(690,398),(705,405),(722,392),(742,388),(752,365),(765,345),(782,325),(800,308),(822,296),(833,318),(830,345),(818,368),(806,388),(792,412),(778,434),(772,452)]
crown = Piece(w.tone(w.src("frigate"), (.92, 1.06, .97), black=.08, white=1.25, sat=.9, gamma=.75), 1000, [CREST], scale=1.0)


def splash(c, sx, sy):
    """One breaking wave out of the storm, and the same wave turned over."""
    keep = 1 - np.clip(orang + st(YY, 1424, 1430), 0, 1)
    for s in (1, -1): crown.put(c, at(crown, (1172 + s * 8, 1428), 1, 0, sx=s * sx, sy=sy, anchor=(640, 450)), clip=keep.astype(np.float32))


def reel_in(i):
    """0 = under the pond, 1 = as high as he can get it. Hauled in heaves; lost at once."""
    q = i % N
    if q < 5: return 0.0
    if q < 17:
        s = (q - 5) / 12 * 3; k = int(s); return min(1.0, (k + float(ease((s - k) * 1.5))) / 3)
    if q < 30: return 1.0 + .015 * np.sin((q - 17) * 1.3)
    if q < 34: return max(0.0, 1 - ((q - 29) / 3.4) ** 2)
    return 0.0


def frame(i):
    q = i % N; t = TAU * i / N
    up = reel_in(i); nig = float(ease((up - .12) / .75)) if q < 30 else (1.0 if q < 31 else (.62 if q < 33 else (.25 if q < 35 else 0.0)))
    strain = max(0, up - reel_in(i - 1)) * 4 if q < 18 else 0
    # ---- the forest is always slightly moving
    heave = up if q < 30 else up * .5
    nud = [(1272,700,80,130, 15 * np.sin(t * 2), 0, -4 * np.sin(t * 2)), (1430,500,50,70, 8 * np.sin(t * 2 + 1.2), 0, 7 * np.sin(t * 2 + 1.2)), (752,830,75,75, 5 * heave, -4 * heave, -6 * heave + 1.5 * np.sin(t * 3)),
           (840,930,120,55, 0, -16 * heave - 8 * strain, 7 * heave), (970,1012,70,34, 0, 9 * np.sin(t * 3), 0), (1282,1095,62,62, -5 * nig, -3 * nig, 9 * nig + 1.5 * np.sin(t * 2)),
           (520,540,60,46, 0, 0, 6 * np.sin(t * 2)), (505,1120,55,34, 6 * np.sin(t * 3), 0, 6 * np.sin(t * 3))]
    X, Y, ox, oy = r.field(sh, nud)
    lw = st(YY, 940, 1100) * st(1180 - XX, 0, 80)
    oy += lw * 7 * np.sin(XX / 78 - 2 * t) ; ox += lw * 5 * np.sin(YY / 60 + 2 * t)
    gw = st(XX, 1330, 1500) * st(YY, 1050, 1250); ox += gw * 9 * np.sin(YY / 160 + XX / 220 - 2 * t)
    tw = st(900 - YY, 0, 300) * (.4 + .6 * np.abs(XX / 960 - 1)); ox += tw * 4 * np.sin(YY / 120 + t * 2 + XX / 300); oy += tw * 3 * np.sin(XX / 110 - t * 2)
    c = r.bend(bg, X, Y, ox, oy); wm = r.bend(warm[..., 0], X, Y, ox, oy)[..., None]; sk = r.bend(sky, X, Y, ox, oy); rf = r.bend(redf, X, Y, ox, oy)

    # ---- night: painted cold, except what was warm
    blue = c * np.float32([.20, .33, .50]) + np.float32([.004, .012, .035])
    hot = np.clip(c * np.float32([1.12, 1.02, .92]) + .02, 0, 1)
    c = c * (1 - nig) + (blue * (1 - wm) + hot * wm) * nig; c = c.astype(np.float32)
    # the wheel of beasts comes up behind the trees
    if nig > 0 or up > 0:
        v = up if q < 30 else (1 if q < 31 else max(0, 1 - ((q - 30) / 4.5) ** 1.5))
        if v > 0:
            hub = np.array([960., 640. + 1560 * (1 - float(ease(v)))])
            wheel.put(c, at(wheel, hub, 1.27, angle=30 - i * 2.6), clip=sk)
    # ---- eyes in the leaves, all on the moon
    tipbase = np.array([905., 985. - 14 * heave])
    ang = np.deg2rad(10 + 38 * heave + 3 * np.sin(t * 3) - 10 * strain); ln = 212
    bow = 26 * (up > 0) * (1 if q < 30 else 0) + 14 * strain
    tip = tipbase + ln * np.array([np.cos(ang), -np.sin(ang)]) + [0, bow * .8]
    swing = 14 * np.sin(q * .9) * min(1, up * 1.5)
    if q < 30: mc = np.array([tip[0] + 70 * (1 - up) + swing, 1540 * (1 - up) + (tip[1] + 60 + MR + 58) * up])
    else: mc = np.array([1150., 1000 + (1 - up) * 560])
    for n, (x, y, k, a) in enumerate(EYES):
        o0 = 14 + (n * 5 % 9) * .8; op = bump(q, o0, o0 + 2, 30.2, 32)
        if op <= 0: continue
        if (q * 3 + n * 11) % 37 < 2: op *= .25
        k = k * 1.15; ex = float(ox[y, x]); ey = float(oy[y, x]); o = np.array([x + ex, y + ey])
        M = w.matrix(IR, o, k, angle=a, flip=n % 2 == 1); M = M.copy()
        Z = np.column_stack([M[:, :2] @ np.diag([1, max(op, .12)]), o - M[:, :2] @ np.diag([1, max(op, .12)]) @ np.array(IR, float)])
        almond.put(c, Z, tint=(.62, .66, .80))
        if op > .3:
            white.put(c, Z); d = mc - o; d = d / (np.hypot(*d) + 1) * k * 105 * np.array([1, .35])
            I = w.matrix(IR, o + d, k); iris.put(c, I, clip=MK(w.send(Z, LIDS)))
    # ---- the flowers have people in them
    for n, ((cx, cy, x0, y0, x1, y1), H) in enumerate(zip(LOT, faces)):
        op = bump(q, 16 + n * 1.5, 19 + n * 1.5, 29.5, 31.5)
        if op <= 0: continue
        e = float(ox[cy, cx]), float(oy[cy, cx])
        before = c[y0 - 70:y1 + 10, x0 - 20:x1 + 20].copy()
        H.put(c, at(H, (cx + e[0], cy - 6 + e[1] - 44 * op - 3 * np.sin(q * 1.1 + n)), 1, 8 * np.sin(t * 3 + n)))
        petal = r.bend(lot, X, Y, ox, oy)[y0 - 70:y1 + 10, x0 - 20:x1 + 20]
        w.over(c[y0 - 70:y1 + 10, x0 - 20:x1 + 20], before, np.clip(petal * 1.2, 0, 1))
        low = MK([(x0 - 20, cy + 22), (x1 + 20, cy + 22), (x1 + 20, y1 + 10), (x0 - 20, y1 + 10)])[y0 - 70:y1 + 10, x0 - 20:x1 + 20]
        w.over(c[y0 - 70:y1 + 10, x0 - 20:x1 + 20], before, low)

    # ---- the catch, behind the rock, the red leaves and the other fellow
    clean = c.copy()
    water = MK([(0, 0), (1920, 0), (1920, 1418), (0, 1418)])
    hatm = lambda a: w.matrix((303, 357), mc, MR / 86, angle=a)
    a = -8 * np.sin(q * .9) * min(1, up * 1.4) if q < 30 else 24 * (1 - up)
    if up > 0:
        glowc = 1 + .16 * nig
        moon.put(c, w.matrix((803, 968), mc, MR / 652, angle=a), clip=water, tint=(glowc,) * 3)
        lag = 0 if q < 30 else -60 * (1 - up)                      # the hat falls a little slower
        H = hatm(a); H = H.copy(); H[:, 2] += [0, lag]; hat.put(c, H, clip=water)
    fr = np.clip(rock + orang, 0, 1); fr = np.maximum(fr, rf)
    w.over(c, clean, fr)
    size = {5: (.45, .30), 6: (.60, .38), 7: (.5, .2), 32: (.55, .75), 33: (.72, 1.45), 34: (.90, 1.15), 35: (1.0, .55), 36: (.9, .22)}.get(q)
    if size: splash(c, *size)

    # ---- rod and line
    bend_ = tipbase + (tip - tipbase) * .55 - np.array([-np.sin(ang), -np.cos(ang)]) * -bow
    s = np.linspace(0, 1, 14)[:, None]; rod = (1 - s) ** 2 * tipbase + 2 * s * (1 - s) * bend_ + s ** 2 * tip
    m = np.zeros(sh[:2], np.uint8)
    for j in range(13): cv2.line(m, tuple(np.int32(rod[j] * 16)), tuple(np.int32(rod[j + 1] * 16)), 255, 7 - j // 3, cv2.LINE_AA, 4)
    bark = np.float32([.42, .42, .20]) * (1 - .45 * nig); grainy = .75 + .5 * wood[940:980, 940:1000].mean() + .4 * (lum - .3)
    w.over(c, np.clip(np.ones_like(c) * bark * grainy[..., None], 0, 1), m.astype(np.float32) / 255)
    m[:] = 0
    if q < 30: end = mc + np.array([0, -MR * 1.72]) if up > 0 else np.array([1140., 1412.]); L = [tip, (tip + end) / 2 + [0 if up > .05 else 5 * np.sin(t * 4), 0], end]
    elif q < 36:
        d = np.linspace(0, 1, 9)[:, None]; k = q - 30                       # the broken line curls up like hair
        L = tip + np.hstack([26 * np.sin(d * 7 + k * 1.3) * d + 30 * d, 150 * d - (26 - 4 * k) * np.sin(d * 5) * d])
    else: L = [tip, tip + [10 + 3 * np.sin(q), 210], np.array([1140., 1412.])]
    L = np.float64(L); d = np.linspace(0, 1, 40); from_ = np.linspace(0, 1, len(L))
    fc = CubicSpline(from_, L)(d); cx, cy = fc[:, 0], fc[:, 1]
    r.POS[q] = [float(mc[0]), float(mc[1]), float(a)]
    cv2.polylines(m, [np.int32(np.column_stack([cx, cy]) * 16)], False, 255, 2, cv2.LINE_AA, 4)
    lineclip = 1 - (rf * (up <= 0) if q < 30 else 0) - 0
    w.over(c, np.ones_like(c) * np.float32([.90, .90, .84]), m.astype(np.float32) / 255 * .9 * np.clip(lineclip, 0, 1))
    return r.lamp(i, c)[6:-6, 6:-6]


if __name__ == "__main__":
    r.go(frame, face=22)
