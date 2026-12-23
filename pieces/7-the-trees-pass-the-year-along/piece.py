"""THE TREES PASS THE YEAR ALONG.
World: American, Farmhouse in Mahantango Valley, late 19th century (NGA, CC0), whole. Its three trees were already three seasons.
What happens: they hand the leaves on, crown to crown, down across the yard and up again. It has always been going on."""
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, ease

R = 1800
art = w.world("w_farmhouse", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
MK = lambda *p: w.mask(sh, *p)
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
rng = np.random.default_rng(1886)

# ---- the three crowns, as painted; and the holes in them where the wood shows
CROWN = {"L": [(-5,135),(60,138),(160,152),(250,180),(330,226),(400,288),(455,345),(492,398),(503,500),(512,785),(300,792),(-5,800)],
         "M": [(486,420),(496,330),(540,240),(610,185),(720,150),(860,138),(970,148),(1070,180),(1130,232),(1170,310),(1205,410),(1238,510),(1228,620),(1204,720),(1170,795),(490,795)],
         "R": [(1168,290),(1235,232),(1330,190),(1430,160),(1560,160),(1650,200),(1740,250),(1805,290),(1805,830),(1760,885),(1690,880),(1600,850),(1460,872),(1300,892),(1210,880),(1160,790),(1195,690),(1215,560),(1190,420)]}
HOLE = {"L": [(-5,330),(130,300),(215,330),(300,420),(290,560),(330,640),(260,720),(200,800),(-5,800)],
        "M": [(800,325),(840,320),(905,360),(985,470),(1000,560),(968,650),(955,800),(655,800),(690,640),(682,560),(712,470),(750,390)],
        "R": [(1465,560),(1575,560),(1590,860),(1450,880),(1440,700)]}
HUB = {"L": (95, 470), "M": (862, 480), "R": (1525, 520)}
ROOF = MK([(305,786),(1128,786),(1262,995),(200,1000)], [(700,722),(740,720),(739,800),(699,800)])

# ---- wood is red, sky is not: the trees come apart along their own colours
red, grn = art[..., 0] - art[..., 1], art[..., 1] - art[..., 0]
wood = st(red, .055, .11) * (1 - st(art.mean(-1), .62, .70))
crownR = MK(CROWN["R"], [(1475,840),(1570,840),(1560,905),(1480,905)])
branches = wood * crownR * (1 - MK(CROWN["M"], [(1140,700),(1200,700),(1200,900),(1140,900)]))                                               # the right-hand tree, without a leaf on it

known = MK([(-5,-5),(1805,-5),(1805,900),(-5,900)]) * (1 - MK(*CROWN.values())) * (1 - st(np.abs(art - np.float32([.49, .65, .60])).max(-1), .10, .16))
known[880:] = 0
def spread(s):
    f = 1 / 8; a = cv2.resize(np.dstack([art * known[..., None], known]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA); a = cv2.GaussianBlur(a, (0, 0), s * f, borderType=cv2.BORDER_REPLICATE)
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC); return a[..., :3] / np.maximum(a[..., 3:4], 1e-6), a[..., 3:4]
near, sure = spread(60); far, _ = spread(330); sure = st(sure, .02, .25)
flat = near * sure + far * (1 - sure)                                 # behind the big crowns the sky is only guessed from its edges
strip = art[4:132, 560:1500]; grain = strip - cv2.GaussianBlur(strip, (0, 0), 14)
grain = np.vstack([grain, grain[::-1]]); grain = np.hstack([grain, grain[:, ::-1]]); grain = np.tile(grain, (H // grain.shape[0] + 1, 1, 1))[:H, :W]
sky = np.clip(flat + grain, 0, 1)

fat = lambda m, k: G(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), 2)
WIDE = {k: fat(MK(CROWN[k]), 45) for k in CROWN}; WIDE["M"][800:] = 0
RANGE = [(1225,960),(1238,938),(1310,903),(1357,912),(1398,903),(1430,884),(1485,886),(1503,898),(1580,848),(1615,831),(1655,858),(1712,923),(1760,893),(1810,874),(1810,1010),(1225,1010)]
WIDE["R"] *= (1 - MK(RANGE)) * (1 - MK([(1120,770),(1140,782),(1272,1000),(1100,1000)]))
WIDE["L"] *= 1 - ROOF; WIDE["L"][782:] = 0


def bare():
    """The same afternoon with nothing on the trees."""
    c = art.copy()
    mount = st(art[..., 2] - art[..., 0], .13, .18) * MK([(-5,780),(420,780),(420,1010),(-5,1010)])
    leafL = WIDE["L"] * (1 - wood * MK(HOLE["L"], [(0,130),(230,150),(385,350),(400,640),(300,800),(0,800)])) * (1 - mount)
    w.over(c, sky, leafL); w.over(c, sky, WIDE["M"] * (1 - ROOF)); w.over(c, sky, WIDE["R"] * (1 - wood))
    rgb = art[140:905, 1150:1800]; b = branches[140:905, 1150:1800]
    def graft(M, clip, tint):
        ink = cv2.warpAffine(np.dstack([rgb * b[..., None], b]), M, (W, H), flags=cv2.INTER_AREA)
        a = ink[..., 3] * clip; c[:] = c * (1 - a[..., None]) + ink[..., :3] * np.float32(tint) * clip[..., None]
    # its trunk stands at (375, 765) in the cutting
    k = 1.03; graft(np.float32([[k, 0, 862 - k * 375], [0, k * .92, 806 - k * .92 * 765]]), MK(CROWN["M"]) * (1 - ROOF), (.86, .92, .70))
    k = .98; graft(np.float32([[-k, 0, 88 + k * 375], [0, k * .95, 830 - k * .95 * 765]]), MK(CROWN["L"]) * (1 - wood) * (1 - mount) * (1 - st(np.arange(H, dtype=np.float32), 730, 785))[:, None], (.98, 1.0, .96))
    return c
BARE = bare()

# ---- the people and small animals stand in front of the weather
IN_FRONT = MK([(136,1508),(150,1503),(160,1512),(160,1530),(173,1545),(177,1580),(166,1600),(163,1625),(157,1672),(131,1674),(129,1625),(118,1668),(116,1600),(127,1560),(136,1532)],
              [(413,1385),(425,1372),(447,1376),(449,1390),(443,1402),(445,1412),(454,1440),(470,1462),(468,1505),(459,1500),(457,1530),(447,1537),(412,1535),(414,1490),(404,1470),(410,1430),(422,1408)],
              [(668,1497),(692,1500),(697,1507),(690,1515),(690,1540),(694,1572),(676,1574),(674,1552),(664,1584),(640,1580),(636,1558),(624,1548),(630,1542),(648,1530),(676,1518)],
              [(768,1788),(778,1794),(797,1790),(799,1810),(816,1838),(820,1858),(812,1868),(786,1866),(770,1857),(775,1825),(769,1808)],
              [(250,1490),(262,1477),(284,1486),(304,1496),(306,1510),(262,1514),(247,1502)])

# ---- leaves: scissored from printed cotton, endpapers and a quilt. Two sides, so they can turn over.
def sheet(name, box, mult=(1, 1, 1), wd=700, **k):
    im = w.src(name); h, d = im.shape[:2]; im = im[int(box[0] * h):int(box[1] * h), int(box[2] * d):int(box[3] * d)]
    im = cv2.resize(im, (wd, round(im.shape[0] * wd / im.shape[1])), interpolation=cv2.INTER_AREA if im.shape[1] > wd else cv2.INTER_CUBIC)
    return w.tone(np.clip(im, 0, 1).astype(np.float32), mult, **k)
PAPERS = {"L": [sheet("marigold", (.05, .95, .06, .94), (.70, .98, .52), sat=.9), sheet("strawberry", (.05, .93, .06, .94), (.72, 1.0, .50), sat=.9, wd=620), sheet("w_equator", (.1, .9, .35, .98), (.74, 1.02, .54), sat=.95, wd=900)],
          "M": [sheet("orange", (.02, .98, .03, .97), (1.02, .84, .46), sat=.82), sheet("spots", (.38, .98, .03, .97), (1.0, .84, .48), sat=.8, wd=460), sheet("redblue", (.02, .98, .03, .97), (1.02, .66, .44), sat=.75, wd=460), sheet("crazy", (.16, .84, .15, .85), (1.12, .90, .52), sat=.8)],
          "R": [sheet("pinkcloud", (.02, .60, .02, .98), (1.12, .98, .90), black=-.02, sat=.8), sheet("toile", (.06, .94, .08, .92), (1.02, .92, .86)), sheet("pinkroom", (.22, .74, .56, .83), (1.05, .98, .94), wd=420)],
          "G": [sheet("orange", (.02, .98, .03, .97), (1.0, .74, .36)), sheet("crazy", (.16, .84, .15, .85), (1.05, .74, .40)), sheet("spots", (.38, .98, .03, .97), (.95, .70, .36), wd=460)]}
S = 64                                                                 # a leaf is cut at this size and shrunk to the tree

def cut(paper, g):
    """One leaf: a blade with a crease down the middle, which is all the shading it gets."""
    y, x = g.integers(0, paper.shape[0] - S), g.integers(0, paper.shape[1] - S)
    im = paper[y:y + S, x:x + S].copy(); t = np.linspace(0, np.pi, 9); wd = g.uniform(10, 14)
    up = np.c_[4 + 56 * t / np.pi, 32 - wd * np.sin(t) ** .8 * (1 + .25 * np.cos(t)) + g.normal(0, .5, 9)]; dn = np.c_[4 + 56 * t / np.pi, 32 + wd * np.sin(t) ** .8 * (1 + .25 * np.cos(t)) + g.normal(0, .5, 9)]
    a = w.mask((S, S, 3), np.vstack([up, dn[::-1]])); im[:32] *= 1.10; im[32:] *= .80; im[31:33] *= .9
    return np.dstack([np.clip(im, 0, 1) * a[..., None], a]).astype(np.float32)

# ---- where each leaf lives, in each tree. Number j has the same place on every wheel.
def places(k):
    m = MK(CROWN[k]) * (1 - .86 * MK(HOLE[k])); 
    if k == "M": m *= 1 - cv2.dilate(ROOF, np.ones((9, 9)))
    gap = {"L": 15, "M": 19, "R": 19}[k]; P, near = [], {}
    q = np.c_[rng.uniform(-8, W + 8, 60000), rng.uniform(130, 900, 60000)]; keep = rng.random(60000) < m[np.clip(q[:, 1], 0, H - 1).astype(int), np.clip(q[:, 0], 0, W - 1).astype(int)]
    for x, y in q[keep]:
        u, v = int(x // gap), int(y // gap)
        if any((x - a) ** 2 + (y - b) ** 2 < gap * gap for du in (-1, 0, 1) for dv in (-1, 0, 1) for a, b in near.get((u + du, v + dv), ())): continue
        P.append((x, y)); near.setdefault((u, v), []).append((x, y))
    P = np.array(P); a = np.arctan2(*(P - HUB[k]).T[::-1]) % TAU
    return P[np.argsort(a)], np.sort(a)
SLOT, WHEN = {}, {}
for k in "LMR":
    SLOT[k], WHEN[k] = places(k)
n = min(len(v) for v in SLOT.values())
for k in "LMR":
    q = np.linspace(0, len(SLOT[k]) - 1, n).round().astype(int); SLOT[k], WHEN[k] = SLOT[k][q], WHEN[k][q]
lawn = st(grn, .03, .07) * st(art[..., 1] - art[..., 2], .05, .10); lawn[:1440] = 0; lawn = cv2.erode(lawn, np.ones((7, 7)))
ys, xs = np.nonzero(lawn > .9); q = rng.choice(len(ys), n); LAWN = np.c_[xs[q], ys[q]].astype(float)
OUT = rng.random(n) < .55                                              # these blow out of the picture and come back in on the other side
print(n, "leaves on each tree")

T0 = (np.arange(n) / n * N + rng.normal(0, 1.1, n)) % N               # the hour at which j lets go
AIR = {"L": 14, "M": 14, "R": 16, "G": 17}; NEXT = {"L": "M", "M": "R", "R": "G", "G": "L"}
LEAF = {k: [cut(PAPERS[k][rng.integers(len(PAPERS[k]))], rng) for _ in range(n)] for k in "LMRG"}
SIZE = {"L": .78, "M": .92, "R": .82, "G": .74}
REST = {k: (rng.uniform(0, 360, n), SIZE[k] * rng.uniform(.82, 1.2, n)) for k in "LMRG"}
for k in "LMR": REST[k] = (np.degrees(WHEN[k]) + rng.normal(0, 38, n), REST[k][1])       # they point out from the wood
rad = {k: np.clip(np.hypot(*(SLOT[k] - HUB[k]).T) / 360, 0, 1.1) for k in "LMR"}
LIT = {k: (.74 + .34 * rad[k] * (.75 - .25 * np.sin(WHEN[k]))) for k in "LMR"}; LIT["G"] = np.full(n, .86)
CURL = rng.normal(0, 1, (n, 4))


def stamp(c, im, p, size, ang, fold=1.0, lit=1.0):
    t = np.deg2rad(ang); ca, sa = np.cos(t) * size, np.sin(t) * size
    A = np.array([[ca, -sa * fold], [sa, ca * fold]]); h = int(S * size * .72) + 2
    x0, y0 = int(p[0]) - h, int(p[1]) - h; X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + 2 * h, W), min(y0 + 2 * h, H)
    if X1 <= X0 or Y1 <= Y0: return
    L = cv2.warpAffine(im, np.column_stack([A, np.array(p) - [X0, Y0] - A @ [S / 2, S / 2]]), (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
    d = c[Y0:Y1, X0:X1]; d[:] = d * (1 - L[..., 3:4]) + L[..., :3] * lit


def ends(k, j):
    a = LAWN[j] if k == "G" else SLOT[k][j]; b = LAWN[j] if k == "R" else SLOT[NEXT[k]][j] if k != "R" else None
    c = CURL[j]
    if k in "LM": m = (a + b) / 2 + [c[0] * 60, -330 - 90 * abs(c[1]) - .5 * (min(a[1], b[1]) - 200)]
    elif k == "R":
        if OUT[j]: b = np.array([1900 + 60 * abs(c[2]), a[1] + 260 + 150 * c[3]])
        m = np.array([max(a[0], b[0]) + 60 + 40 * c[0], (a[1] + b[1]) / 2 - 80])
    else:
        if OUT[j]: a = np.array([-80 - 60 * abs(c[2]), b[1] + 420 + 160 * c[3]])
        m = np.array([-30 + 70 * c[0] + .12 * a[0], a[1] - 60 + 40 * c[1]])
    return a, m, b


def frame(i):
    c = BARE.copy(); air = []
    for k in "GLMR":
        prev = {"M": "L", "R": "M", "G": "R", "L": "G"}[k]
        for j in range(n):
            t = (i - T0[j]) % N                                        # poses since j let go
            if t < AIR[k]: air.append((k, j, t / AIR[k]))
            if t < AIR[prev]: continue                                 # nothing here yet
            if k == "G" and OUT[j]: continue
            due = N - t; g = np.random.default_rng(j * 31 + (i // 2) * 7 + ord(k)).normal(0, 1, 3)
            loose = max(0, 1 - due / 4)                                # it knows
            p = (LAWN[j] if k == "G" else SLOT[k][j]) + g[:2] * (.5 + 1.6 * loose)
            stamp(c, LEAF[k][j], p, REST[k][1][j], REST[k][0][j] + g[2] * (2.5 + 16 * loose), .55 if k == "G" else 1.0, LIT[k][j])
    for k, j, t in air:
        a, m, b = ends(k, j); u = t * t * (3 - 2 * t) * .55 + t * .45
        p = (1 - u) ** 2 * a + 2 * u * (1 - u) * m + u * u * b + np.array([np.sin(TAU * t * 1.0 + CURL[j, 0] * 3), np.cos(TAU * t + CURL[j, 1] * 3)]) * 16 * np.sin(np.pi * t)
        turns = 1 + int(abs(CURL[j, 2]) > .8); f = np.cos(np.pi * u * (2 * turns - 1)); K = NEXT[k]
        side = k if f > 0 else K; fold = max(abs(f), .16) * (1 + (.55 - 1) * (u if K == "G" else (1 - u) if k == "G" else 0))
        ang = REST[k][0][j] + ((REST[K][0][j] - REST[k][0][j] + 180) % 360 - 180 + 360 * np.sign(CURL[j, 3])) * u
        size = REST[k][1][j] * (1 - u) + REST[K][1][j] * u; size *= 1 + (.8 if k in "RG" else .30) * np.sin(np.pi * t)
        stamp(c, LEAF[side][j], p, size, ang, fold, LIT[k][j] * (1 - u) + LIT[K][j] * u)
    w.over(c, art, IN_FRONT)
    return np.clip(c, 0, 1)


if __name__ == "__main__":
    kit.save(BARE, r.lab.SCRATCH / "trees-bare.jpg")
    r.go(frame, face=35)
