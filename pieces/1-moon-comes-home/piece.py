"""THE MOON COMES HOME FOR TEA, moving.
The moon is full: high tide, and the wallpaper's flowers have become moths and gone to him.
He wanes: the tide goes out, they come home and are flowers. When he is quite dark, somebody looks in from the day."""
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease, jit, span
import still as S
from lab.world import disc

R = 1920
room0 = w.world("w_parlor", R); sh = room0.shape
MK = lambda *p: w.mask(sh, *p)
CEN = np.array([304., 350.]); MR = 86

# ---------------------------------------------------------------- take the painting apart
room = room0.copy()
u8 = (np.clip(room, 0, 1) * 255).astype(np.uint8)
hole = np.zeros(sh[:2], np.uint8)
cv2.polylines(hole, [np.int32([(1131,706),(1120,740),(1108,765),(1098,786),(1088,812),(1080,830),(1062,866),(1030,915),(1000,962),(976,998)])], False, 255, 7)
cv2.polylines(hole, [np.int32([(1066,858),(1030,915),(1000,962),(976,998)])], False, 255, 17)
cv2.circle(hole, (966, 1022), 32, 255, -1); cv2.circle(hole, (980, 998), 14, 255, -1)
fill = cv2.inpaint(u8, hole, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255
weave = room[880:950, 940:1010] - cv2.GaussianBlur(room[880:950, 940:1010], (0, 0), 5)
fill[987:1057, 931:1001] += weave
hs = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 1.2)
w.over(room, fill, hs)

# the wall: find every painted flower
wall = MK([(503,4),(740,4),(716,335),(782,395),(772,528),(1180,528),(1183,425),(1218,425),(1226,300),(1210,4),(1916,4),(1916,545),(1890,520),(1800,488),(1690,482),(1690,350),(1590,330),(1480,390),(1410,400),(1440,520),(1500,565),(503,562)])
wall *= 1 - MK([(512,50),(712,50),(712,322),(512,322)], [(1234,50),(1440,50),(1440,336),(1234,336)])
base = cv2.medianBlur((room * 255).astype(np.uint8), 5).astype(np.float32) / 255
broad = cv2.blur(base, (61, 61))
diff = np.abs(cv2.GaussianBlur(base, (0, 0), 1.5) - broad).sum(-1)
m = ((diff > 0.20) & (wall > .9)).astype(np.uint8)
m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((15, 13)))
nl, lab, st, ce = cv2.connectedComponentsWithStats(m)
flowers = []
for j in range(1, nl):
    x, y, bw, bh, area = st[j]
    if 420 < area < 2600 and 18 < bw < 62 and 26 < bh < 74 and x + bw < 1905 and y > 9:
        flowers.append((j, x, y, bw, bh, ce[j]))
rng = np.random.default_rng(12)
order = rng.permutation(len(flowers))
go = [flowers[k] for k in order][:30]
bare = room.copy()
for j, x, y, bw, bh, c in go:        # behind a flower that has left: the same wall, from just beside it
    p = 7; X0, Y0, X1, Y1 = x - p, y - p, x + bw + p, y + bh + p
    best = None
    for dx, dy in [(s * (bw + d), e) for s in (1, -1) for d in (12, 20, 28) for e in (-24, 0, 24)] + [(e, s * (bh + 14)) for s in (1, -1) for e in (-20, 0, 20)]:
        a, b = X0 + dx, Y0 + dy
        if a < 503 or b < 4 or a + X1 - X0 > 1916 or b + Y1 - Y0 > 560: continue
        dirt = m[b:b + Y1 - Y0, a:a + X1 - X0].mean() + (wall[b:b + Y1 - Y0, a:a + X1 - X0] < .9).mean() * 3
        if best is None or dirt < best[0]: best = (dirt, a, b)
    _, a, b = best
    patch = room[b:b + Y1 - Y0, a:a + X1 - X0]
    k = cv2.GaussianBlur(cv2.dilate((lab[Y0:Y1, X0:X1] == j).astype(np.uint8), np.ones((9, 9))).astype(np.float32), (0, 0), 2)[..., None]
    ring = (k[..., 0] < .05)
    patch = patch + (np.median(room[Y0:Y1, X0:X1][ring], 0) - np.median(patch, (0, 1))) if ring.any() else patch
    bare[Y0:Y1, X0:X1] = bare[Y0:Y1, X0:X1] * (1 - k) + patch * k
petals = []
for j, x, y, bw, bh, c in go:
    a = cv2.GaussianBlur(cv2.dilate((lab == j).astype(np.uint8), np.ones((3, 3))).astype(np.float32), (0, 0), .8)
    petals.append(Piece(room, R, [], alpha=a))
moth = r.Moth(64, dict(mult=(1.06, 1.06, .98), black=.04, white=1.05, sat=1.05))

# what may ripple
floor = np.zeros(sh[:2], np.float32); floor[1008:] = 1
floor *= 1 - MK([(0,960),(505,960),(500,1100),(470,1225),(445,1275),(425,1275),(300,1250),(292,1306),(250,1306),(240,1150),(228,1010),(0,1010)] , [(228,1000),(345,1000),(335,1090),(330,1190),(392,1225),(392,1245),(300,1245),(296,1306),(246,1306),(250,1200),(232,1080)],
                [(480,1000),(445,1200),(425,1275),(470,1275),(490,1215),(560,1240),(690,1222),(785,1192),(750,1110),(715,1055),(705,1000)], [(795,1000),(870,1000),(868,1130),(840,1130),(835,1060),(800,1068)],
                [(898,1000),(895,1080),(830,1110),(835,1160),(770,1210),(700,1195),(695,1250),(725,1290),(700,1372),(860,1372),(840,1300),(850,1255),(925,1222),(1005,1195),(1005,1150),(1070,1130),(1110,1105),(1165,1060),(1170,1000)],
                [(1250,900),(1190,1060),(1125,1180),(1150,1215),(1210,1245),(1220,1285),(1270,1315),(1420,1338),(1510,1315),(1600,1285),(1640,1248),(1710,1240),(1750,1150),(1775,1040),(1775,900)], [(1785,900),(1850,900),(1885,1215),(1840,1215)])
floor = cv2.GaussianBlur(cv2.erode(floor, np.ones((9, 9))), (0, 0), 6)
wsoft = cv2.GaussianBlur(cv2.erode(wall, np.ones((9, 9))), (0, 0), 6)
YY, XX = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float32)
rad = np.hypot(XX - 270, (YY - 1060) * 1.5) + 1; ux, uy = (XX - 270) / rad, (YY - 1060) * 1.5 / rad
fade = np.exp(-rad / 1100)


def crawl(x, y, i):
    t = TAU * i / N
    return 5 * np.sin(y / 74 + t) + 2 * np.sin(x / 50 - 2 * t), 4 * np.sin(x / 95 + t)


# ---------------------------------------------------------------- night, sea, day
night = w.src("catlin")
sky = w.tone(w.lay(night, R, w.matrix((430, 250), (800, 10), .52), sh), (0.92, 1.0, 0.94), black=0.05, white=1.25)
out = w.tone(w.lay(night, R, w.matrix((700, 330), (300, 60), 0.62), sh), (0.92, 1.0, 0.94), black=0.05, white=1.25)
gale = w.tone(w.src("frigate"), (0.84, 1.10, 1.04), black=0.05, white=1.22, sat=0.95, gamma=0.72)
gale_s = cv2.resize(gale, (1920, round(1920 * gale.shape[0] / gale.shape[1])), interpolation=cv2.INTER_AREA)


def crest(x0, x1, y, step, h, seed, bottom):
    """A row of paper waves, scissored one after another."""
    g = np.random.default_rng(seed); pts, x = [], x0
    while x < x1:
        s = step * g.uniform(.8, 1.2); a = h * g.uniform(.75, 1.2)
        pts += [(x, y), (x + s * .30, y - a * .55), (x + s * .52, y - a), (x + s * .68, y - a * .92), (x + s * .80, y - a * .35)]; x += s
    return pts + [(x, y), (x, bottom), (x0, bottom)]


def row(src_at, k, page_at, poly, dark=1.0):
    M = w.matrix(src_at, page_at, k); inv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
    return Piece(gale_s * dark, R, [w.send(inv, poly)], scale=k), M


win_rows = [row((560,1130), .50, (985,470), crest(740,1200,462,62,20,1,540), .62), row((620,1200), .55, (985,480), crest(740,1200,482,78,24,2,560), .82), row((520,1180), .60, (985,490), crest(740,1200,505,95,27,3,580), 1.05)]
door_rows = [row((1450,1050), .55, (330,560), crest(140,470,500,60,22,4,1010), .45), row((1500,800), .60, (330,700), crest(140,470,610,74,30,5,1010), .60), row((1560,800), .62, (330,900), crest(140,470,745,86,36,6,1010), .78), row((600,1100), .7, (330,960), crest(140,470,880,100,38,7,1015), .98)]
glass = MK(*S.GLASS); door = MK(S.DOOR, S.CARPET)
day = w.lay(w.tone(w.src("w_village"), (1.06, 1.06, 1.04), black=0.05, white=1.15, sat=1.25), R, w.matrix((1395, 520), (987, 366), 0.34), sh)
rim, peep = disc(985, 364, 57, 3), disc(987, 366, 54.5, 3)
rimm, peepm = MK(rim), MK(peep)
eye = kit.load(kit.CUT / "eyeface.png"); eye = np.dstack([w.tone(eye[..., :3], (1.0, .93, .82)), eye[..., 3]])
EW = 1467
face = Piece(eye[..., :3], EW, [[(120,60),(1250,60),(1250,1480),(640,1480),(240,1420),(120,1150)]], scale=.20)
# iris loose under the lids; coordinates in the eye's own scan
IR = (672, 935)
LIDS = [(425,950),(500,895),(580,860),(672,848),(760,862),(850,905),(928,950),(850,990),(760,1010),(672,1015),(580,1005),(500,980)]
white = Piece(np.ones_like(eye[..., :3]) * np.float32([.86, .85, .78]), EW, [LIDS], scale=.3)
iris = Piece(eye[..., :3], EW, [disc(IR[0], IR[1], 90, 5, .01, 26)], scale=.3)
lid = Piece(eye[..., :3], EW, [[(430,770),(560,720),(700,705),(840,740),(930,830),(850,850),(672,842),(500,850)]], scale=.4)

# ---------------------------------------------------------------- pieces
TIDE_L = [(38,965),(163,965),(165,990),(240,998),(238,1022),(236,1060),(233,1092)]
flood_src = gale_s
ship = Piece(w.tone(w.src("frigate"), (1.05, 1.02, 0.96), black=0.06, white=1.2, gamma=.78), 1000, [S.SHIP], [S.UNDER_SAIL], scale=.36)
legs = MK([(240,998),(341,998),(332,1050),(326,1090),(314,1150),(309,1178),(325,1192),(345,1204),(374,1217),(384,1226),(382,1236),(345,1238),(318,1232),(295,1229),(286,1240),(290,1262),(284,1286),(270,1298),(258,1290),(249,1262),(249,1236),(259,1220),(259,1192),(252,1150),(243,1112),(233,1078),(236,1040),(240,1016)])
girl_l = MK([(490,900),(482,1000),(474,1050),(468,1100),(466,1140),(452,1178),(450,1198),(462,1208),(458,1222),(446,1240),(441,1256),(449,1270),(462,1260),(480,1230),(492,1212),(560,1238),(560,900)])
jamb = MK([(438,900),(490,900),(484,998),(440,998)])
coatm = MK([(150,560),(340,560),(440,560),(420,745),(404,790),(398,820),(385,880),(372,930),(362,962),(341,1012),(240,1002),(165,990),(163,965)])
bars = np.clip((room0[..., 0] - room0[..., 1]) / .07, 0, 1) * np.clip((.50 - room0.mean(-1)) / .06, 0, 1)
bars *= 1 - MK([(588,150),(650,146),(650,205),(588,208)]) * (1 - MK([(533,163),(692,164),(692,172),(533,172)]))
fish = r.cutout("orf", 118)
moonp = w.tone(w.src("moonprint"), (1.02, 0.95, 0.73), black=0.27, white=1.12)
ball = Piece(moonp, 1625, [disc(803, 968, 652, 7)], scale=MR / 652)
dark = Piece(w.tone(moonp, (.20, .27, .38), black=.08), 1625, [disc(803, 968, 652, 7)], scale=MR / 652)
small = Piece(w.tone(w.src("moonprint"), (1.0, 0.88, 0.58), black=0.24, white=1.08), 1625, [disc(803, 968, 640, 11, n=26)], scale=.05)
hatm, collarm = MK(S.HAT), MK(S.COLLAR)
pot = Piece(w.tone(w.src("pot_blue"), (1.06, 1.12, 1.10), black=.02, white=.97, sat=1.1), 1000, [S.POT_BODY], [S.POT_HOLE], scale=.36)
cap = Piece(room0, R, [S.CAP]); kerch = MK(S.KERCHIEF)
clear = room0.copy(); g = np.tile(room0[430:560, 1440:1512], (2, 3, 1))
clear[330:530, 1505:1690] = np.tile(room0[355:455, 1440:1500], (2, 4, 1))[:200, :185]
clear[430:580, 1512:1617] = g[:150, :105]
clearm = cv2.GaussianBlur(cv2.dilate(MK(S.CAP), np.ones((5, 5))), (0, 0), 1); facem = MK(S.FACE)
chair_front = MK([(1636,520),(1650,495),(1690,482),(1720,486),(1720,560),(1640,560)])
w.over(clear, room0, chair_front)
CL = w.tone(w.src("frigate"), (1.02, 1.0, .92), black=.16, white=1.25, gamma=.6)
puffs = [Piece(CL, 1000, [p], scale=1.0) for p in ([(262,178),(272,170),(280,158),(284,146),(296,138),(312,136),(322,142),(318,155),(310,165),(300,172),(286,178),(272,182)],
         [(333,118),(332,108),(340,102),(352,108),(358,120),(362,134),(356,144),(345,138),(338,130)], [(366,130),(362,112),(370,100),(385,92),(398,95),(404,112),(400,135),(392,152),(380,148),(370,140)])]


def flood(i, lit):
    dx, dy = 16 * np.cos(TAU * i / N), 9 * np.sin(TAU * i / N)
    return w.lay(flood_src, R, w.matrix((520, 1120), (240 + dx, 1060 + dy), .75), sh)


def frame(i):
    p = i / N; t = TAU * p
    lit = .5 + .5 * np.cos(t)
    whistle = bump(i, 22, 25, 30, 34)
    # the painting breathes
    a = TAU * 2 * p
    X, Y, ox, oy = r.field(sh, [(625,668,70,75, 3 * np.sin(t), -2, 2.4 * np.sin(t)), (968,668,72,82, 0, 0, 3.0 * np.sin(a + .6)), (1365,705,52,52, 0, 0, 4 * np.sin(a)), (1577,658,58,60, 0, 0, -4 * np.sin(a + 1)),
                                (882,1108,52,52, 4 * np.sin(a), 0, 9 * np.sin(a)), (748,1225,34,44, 0, 0, 14 * np.sin(TAU * 5 * p)), (1143,695,42,42, 3 * np.sin(a), 0, 0),
                                (765,300,60,110, 6 * np.sin(t + 1), 0, 0), (1185,330,60,110, -6 * np.sin(t), 0, 0), (870,905,36,40, 0, 3 * np.sin(a), 0)])
    cx, cy = crawl(XX, YY, i); ox += wsoft * cx; oy += wsoft * cy
    wave = 6.5 * np.sin(rad / 23 - 2 * t * 2) * fade * floor; ox += wave * ux; oy += wave * uy
    c = r.bend(bare, X, Y, ox, oy)

    # the middle one blinks
    if i % N in (13, 14, 33):
        for ex, ey, rx in ((943, 681, 11), (983, 680, 13)):
            rot = np.deg2rad(3.0 * np.sin(a + .6)); ex, ey = ex + rot * (ey - 668), ey - rot * (ex - 968)
            e = np.zeros(sh[:2], np.uint8); cv2.ellipse(e, (int(ex * 16), int(ey * 16)), (int(rx * 16), int(6.5 * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4)
            w.over(c, np.roll(c, -14, 0), e.astype(np.float32) / 255)
            e[:] = 0; cv2.ellipse(e, (int(ex * 16), int((ey - 1) * 16)), (int((rx - 1) * 16), 5 * 16), 0, 15, 165, 200, 2, cv2.LINE_AA, 4)
            w.over(c, np.ones_like(c) * np.float32([.42, .28, .16]), e.astype(np.float32) / 255)

    # ---- window: sea, and the hole where he used to be
    pane = sky.copy()
    w.over(pane, np.ones(sh, np.float32) * np.float32([.86, .80, .64]), rimm)
    w.over(pane, day, peepm)
    up = bump(i, 13, 17, 25, 28)
    if up > 0:
        k = .19; look = np.array([1, .12]) * 85 * np.sin(TAU * (i - 14) / 14) * k * 1.0
        o = np.array([987., 368 + 130 * (1 - up)]); A = IR
        face.put(pane, w.matrix(A, o, k), peepm); white.put(pane, w.matrix(A, o, k), peepm)
        iris.put(pane, w.matrix(A, o + look, k), peepm * MKw(o, k)); 
        if i in (18, 19, 23):         # a paper eyelid comes down, half and whole
            lid.put(pane, np.column_stack([np.diag([k * 1.03, k * (2.15 if i == 19 else 1.35)]), o - np.diag([k * 1.03, k * (2.15 if i == 19 else 1.35)]) @ np.array([672., 706.]) - [0, (935 - 720) * k]]), peepm)
    for n, (P, M) in enumerate(win_rows):
        q = M.copy(); q[:, 2] += [13 * np.cos(t * 2 + n * 2.1), 7 * np.sin(t * 2 + n * 2.1) + 16 * (1 - lit)]; P.put(pane, q)
    w.over(c, pane, glass)
    # ---- door
    o2 = out.copy()
    for n, (P, M) in enumerate(door_rows):
        q = M.copy(); q[:, 2] += [15 * np.cos(t * 2 + n * 1.9), 8 * np.sin(t * 2 + n * 1.9) + 40 * (1 - lit)]; P.put(o2, q)
    w.over(c, o2, door)

    # ---- the tide on the floor
    fl = flood(i, lit); rg = np.random.default_rng(40 + (i % N) // 2)
    L = [(x, 1000 + (y - 1000) * (.25 + 1.95 * lit) + rg.normal(0, 2)) for x, y in [(224,1104),(206,1098),(192,1112),(172,1108),(158,1122),(134,1116),(118,1126),(96,1112),(78,1116),(60,1098),(40,1100),(22,1082),(-4,1086)]]
    L[0] = (238, L[0][1])
    F = [(x, 1000 + (y - 1000) * (.35 + .80 * lit) + rg.normal(0, 2)) for x, y in [(452,1206),(430,1212),(413,1206),(398,1214),(384,1206),(372,1192),(352,1190),(334,1180),(322,1184),(300,1172)]]
    deep = MK(TIDE_L + [(262, L[0][1])] + L + [(-4,1003),(36,1000)], S.TEAL_L, [(300,960),(436,960),(440,1002),(495,1000)] + [(495, F[0][1])] + F)
    front = np.clip(legs + girl_l + jamb + coatm, 0, 1)
    dm = deep * (1 - front)
    lip = np.clip(cv2.GaussianBlur(deep, (0, 0), 1) - np.roll(np.roll(deep, -5, 0), 2, 1), 0, 1) * (YY > 1012) * (1 - front)     # a rim of its own foam
    w.over(c, fl, dm); w.over(c, np.clip(fl * .45 + np.float32([.48, .56, .50]), 0, 1), lip * .85)
    # the ship goes by, behind his leg and behind her dress
    s = span(i if i < 20 else i - N, -13, 13)
    if 0 < s < 1:
        q = w.matrix((570, 440), (300 + 215 * s, 1092 + 5 * np.sin(a * 2)), .34, angle=5 + 5 * np.cos(a * 2))
        gap = (1 - front) * (YY < 1095 + 4 * np.sin(XX / 9 + t * 3)) * (XX > 325)
        ship.put(c, q, gap)

    # ---- cage
    level = 150 + 5 * np.sin(t * 2)
    tk = MK([(533, level + 5 * np.sin(t * 2)), (572, level - 3), (612, level + 4), (652, level - 3), (692, level - 5 * np.sin(t * 2)), (692, 288), (533, 288)])
    tank = np.clip(w.lay(flood_src, R, w.matrix((1000, 1190), (610 + 8 * np.sin(t), 230), 1.1), sh) * 1.35, 0, 1)
    v = np.cos(t); fish.put(tank, at(fish, (612 + 22 * np.sin(t), 205 + 6 * np.sin(a)), 1, 5 * np.sin(a), sx=np.sign(v) * max(abs(v) ** .5, .2)))
    w.over(c, tank, tk * (1 - bars))

    # ---- moths, half of them behind him
    behind, before = [], []
    for n, (j, x, y, bw, bh, cc) in enumerate(go):
        h = np.array(cc, float); hx, hy = crawl(h[0], h[1], i); h = h + [hx, hy]
        far = np.hypot(*(h - [1450, 440])) / 900
        q = i if i >= 18 else i + N                     # 18 (all flowers) .. 57
        leave, land = 24 + 5 * far + (n % 3) * .7, 46 + 5 * far + (n % 4) * .8
        if q <= leave or q >= land + 7:
            petals[n].put(c, at(petals[n], h, 1, sx=1)); continue
        e = float(span(q, leave, leave + 8) * (1 - span(q, land, land + 7)))
        if q - leave < 1.2 or land + 7 - q < 1.2:        # the flower folds and is not a flower
            petals[n].put(c, at(petals[n], h, 1, sx=.35)); continue
        th = TAU * (n / len(go) + (q - 18) / 26) + n
        el, tl = 128 + 20 * (n % 7), np.deg2rad(-24 + 6 * (n % 6))
        ob = np.array([el * np.cos(th), .40 * el * np.sin(th)]); ob = np.array([ob[0] * np.cos(tl) - ob[1] * np.sin(tl), ob[0] * np.sin(tl) + ob[1] * np.cos(tl)]) + CEN + [0, 6]
        arc = np.array([0, -70 * np.sin(np.pi * e) * (1 if n % 2 else -.4)])
        pos = h * (1 - e) + ob * e + arc
        d = (pos - CEN); hd = np.rad2deg(np.arctan2(-d[1], d[0])) * e * .25
        fold = (1.0, .62, .25, .62)[(i + n) % 4] if 0.03 < e else 1.0
        (behind if np.sin(th) < 0 and e > .8 else before).append((pos, 25 * np.sin(n + q * .7) + hd, fold, .9 + .25 * e + .12 * np.sin(th) * e))
    for b in behind: moth.put(c, *b, tint=(.86, .88, .92))

    # ---- father
    tilt = 14 + 7 * np.sin(t)
    M = w.matrix((803, 968), CEN, MR / 652, angle=tilt)
    dark.put(c, M)
    yy = np.linspace(-1, 1, 15); xt = np.cos(t) * np.sqrt(1 - yy ** 2) * 1.04
    side = -1 if p < .5 else 1
    if side < 0: poly = [(CEN[0] + MR * a_, CEN[1] + MR * 1.03 * b_) for a_, b_ in zip(xt, yy)] + [(150, 450), (150, 250)]
    else: poly = [(CEN[0] - MR * a_, CEN[1] + MR * 1.03 * b_) for a_, b_ in zip(xt, yy)] + [(460, 450), (460, 250)]
    if lit > .012: ball.put(c, M, MK(poly))
    w.over(c, room0, collarm); w.over(c, room0, hatm)

    # ---- mother comes to the boil
    w.over(c, clear, np.maximum(facem, clearm * (1 - chair_front)))
    rock = 2 + 1.2 * np.sin(a) + whistle * (4 if i % 2 else -4); hop = -5 * whistle * (i % 2)
    M = w.matrix((482, 640), (1568, 568 + hop), .36, angle=rock, flip=True)
    pot.put(c, M); w.over(c, room0, kerch)
    cap.put(c, at(cap, np.array(cap.mid) + [2 * np.sin(a), -2 + hop * 1.6 - 9 * whistle], 1, -rock * .8 + 2))
    tip = w.send(M, [(868, 225)])[0]
    for n in range(6):
        age = ((i - 23 - n * 1.9) % N) / 13
        if age < 1:
            e = age; pf = puffs[n % 3]
            pos = tip + np.array([-34 * e - 62 * e * e + 9 * np.sin(n * 2 + e * 6), -26 * e - 130 * e * e])
            z = (.25 + 1.25 * e) * (1 if e < .72 else max(0.05, (1 - e) / .28)); pf.put(c, at(pf, pos, z, 40 * e * (-1) ** n, sx=(-1) ** n))

    # ---- the small moon she is practising with
    hand = np.array([1131. + 3 * np.sin(a), 702.]); an = np.deg2rad(13 + 15 * np.sin(a)); ln = 352
    bp = hand + ln * np.array([-np.sin(an), np.cos(an)])
    lag = hand + .5 * ln * np.array([-np.sin(an + .03 * np.cos(a)), np.cos(an + .03 * np.cos(a))])
    ts = np.linspace(0, 1, 9)[:, None]; cur = (1 - ts) ** 2 * hand + 2 * ts * (1 - ts) * lag + ts ** 2 * bp
    ln_ = np.zeros(sh[:2], np.uint8); cv2.polylines(ln_, [np.int32(cur * 16)], False, 255, 2, cv2.LINE_AA, 4)
    w.over(c, np.ones_like(c) * np.float32([.40, .20, .07]), ln_.astype(np.float32) / 255 * .9)
    small.put(c, w.matrix((803, 968), bp + [0, 22], .0415, angle=-30 + 40 * np.sin(a)))

    # ---- the room knows how much moon there is; the day behind the hole does not care
    bright = np.float32([.70, .80, .96]) * (1 - lit) + np.float32([1.02, 1.01, .98]) * lit
    keep = c[300:430, 920:1050].copy() if True else None
    c *= bright
    km = (peepm * (1 - MKrows))[300:430, 920:1050, None]
    c[300:430, 920:1050] = c[300:430, 920:1050] * (1 - km) + keep * km
    for b in before: moth.put(c, *b, tint=tuple(bright * .5 + .5))
    return r.lamp(i, c)


def MKw(o, k):
    """The opening between the lids, wherever the eye is."""
    return MK(w.send(w.matrix(IR, o, k), LIDS))


MKrows = MK([(780,430),(1160,430),(1160,520),(780,520)])
if __name__ == "__main__":
    print(len(flowers), "flowers,", len(go), "moths")
    r.go(frame, face=0)
