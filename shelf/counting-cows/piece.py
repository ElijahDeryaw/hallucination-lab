"""COUNTING COWS.
World: Edward Hicks, The Cornell Farm, 1848 (NGA, CC0), whole. Sleeper: Odilon Redon, Closed Eyes, 1890 (Cleveland, CC0).
The farm is the counterpane. Someone very large is under it, breathing, and the prize herd goes over one at a time."""
import cv2, numpy as np
from lab import world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease

R = 1920
art = w.world("w_cornell", R); sh = art.shape; H, W = sh[:2]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
A = lambda *p: [(x / 1.7, 880 + y / 1.7) for x, y in p]
B = lambda *p: [(920 + x / 1.7, 880 + y / 1.7) for x, y in p]

BULL = A((1325,490),(1340,478),(1358,492),(1375,487),(1385,472),(1400,480),(1402,500),(1430,482),(1480,474),(1530,480),(1580,500),(1640,515),(1700,518)) + B((200,518),(300,512),(345,512),(375,525),(388,545),(392,620),(390,700),(396,770),(386,835),(377,790),(377,720),(372,692),(354,740),(360,770),(373,800),(368,860),(370,887),(335,888),(345,860),(340,812),(318,778),(296,772),(280,790),(275,830),(264,857),(229,858),(240,835),(256,812),(258,770),(245,738),(200,737),(140,754)) + A((1660,747),(1562,754),(1560,790),(1545,820),(1531,860),(1533,887),(1487,888),(1505,860),(1510,800),(1500,772),(1492,800),(1493,845),(1482,862),(1450,863),(1465,843),(1470,800),(1465,765),(1440,720),(1430,660),(1415,620),(1390,600),(1360,592),(1335,602),(1310,596),(1307,580),(1322,565),(1312,530))
SPOT = A((318,465),(330,462),(336,490),(350,502),(345,472),(356,460),(368,480),(378,502),(410,498),(427,513),(405,530),(500,522),(600,530),(700,545),(780,535),(840,522),(890,530),(915,560),(921,620),(922,700),(915,770),(905,828),(898,800),(905,740),(905,640),(896,605),(890,680),(880,740),(890,780),(898,840),(893,882),(862,884),(871,850),(868,800),(850,770),(833,757),(830,790),(810,792),(802,835),(796,858),(765,861),(782,825),(784,785),(757,745),(700,742),(620,745),(566,755),(555,800),(550,850),(548,880),(520,879),(532,850),(535,790),(526,766),(523,830),(511,865),(485,866),(500,840),(500,790),(490,760),(468,730),(460,690),(440,640),(410,610),(370,600),(340,606),(318,580),(330,555),(335,520),(322,490))
PINK = A((945,558),(1000,555),(1080,570),(1200,578),(1290,600),(1340,612),(1365,605),(1385,599),(1389,611),(1371,626),(1381,640),(1391,680),(1385,693),(1360,690),(1340,676),(1310,680),(1290,700),(1280,740),(1250,770),(1241,790),(1251,820),(1263,846),(1240,851),(1225,830),(1228,790),(1215,755),(1205,762),(1191,790),(1199,838),(1172,839),(1172,800),(1180,770),(1170,750),(1060,748),(1030,766),(978,766),(986,800),(1003,833),(985,836),(970,815),(965,772),(951,775),(948,805),(963,846),(938,849),(930,820),(930,760),(940,735),(930,690),(925,610),(928,575))
FOAL = B((1058,502),(1070,512),(1090,512),(1130,525),(1170,555),(1195,590),(1225,610),(1270,612),(1350,605),(1385,605),(1396,640),(1385,692),(1371,662),(1365,690),(1351,720),(1368,745),(1373,800),(1371,850),(1350,858),(1358,800),(1345,752),(1350,790),(1331,830),(1318,862),(1293,866),(1310,835),(1325,790),(1320,740),(1295,706),(1230,716),(1176,722),(1167,770),(1163,830),(1166,872),(1145,877),(1152,830),(1150,770),(1144,726),(1137,726),(1141,780),(1136,850),(1118,867),(1122,800),(1118,730),(1108,680),(1105,610),(1085,566),(1060,561),(1040,576),(1018,583),(1015,570),(1030,545),(1045,520))
PIG = B((231,322),(240,300),(238,284),(262,282),(268,262),(300,251),(380,250),(425,265),(439,300),(432,340),(412,361),(390,350),(300,345),(291,359),(280,345),(255,332))
RAM = A((189,282),(240,273),(280,276),(298,265),(318,274),(316,298),(300,305),(287,318),(281,334),(195,334),(188,302))
MAN = B((593,60),(618,60),(613,76),(621,112),(612,132),(611,180),(597,182),(594,176),(581,179),(583,150),(589,132),(574,132),(590,100),(592,75))
hi = np.clip(w.src("w_cornell"), 0, 1)


def trim(p):
    """Scissors go just inside the line, so no meadow comes along."""
    m = w.mask(hi.shape, np.float32(p) * hi.shape[1] / R); return G(cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), .8)


JUMP = [Piece(hi, R, [], alpha=trim(p), scale=1.0) for p in (BULL, PIG, FOAL, SPOT, RAM, PINK)]
#        size, faces left?
HOW = [(.60, 1), (1.15, 1), (.68, 1), (.56, 1), (1.45, 0), (.68, 0)]

# ---- under the covers
SLEEP = [(475,170),(560,160),(640,170),(712,198),(764,250),(782,310),(802,390),(838,450),(854,540),(850,640),(858,760),(855,900),(872,1040),(880,1198),(60,1198),(58,1120),(100,1040),(180,983),(290,988),(300,960),(288,880),(303,820),(290,740),(262,640),(250,560),(220,470),(223,390),(248,320),(310,238),(390,192)]
red = w.src("closedeyes").mean(-1); red = np.clip((red - .50) / .40, 0, 1)
RR = np.dstack([red] * 3).astype(np.float32); HK = .70
sy, sx = RR.shape[:2]; sm_ = w.mask(RR.shape, np.float32(SLEEP) * sx / 1200)
soft_ = np.clip(cv2.GaussianBlur(sm_, (0, 0), 30 * sx / 1200) * 1.9 - .72, 0, 1)                # no edge: he comes and goes like weather
sleeper = Piece(RR, 1200, [], alpha=np.maximum(soft_, 1e-3).astype(np.float32), scale=HK)
# ---- the counterpane itself: a crazy quilt laid along the slope, wearing the meadow's own light
qu = w.src("crazy"); qh, qw = qu.shape[:2]; qu = cv2.resize(qu[int(.15 * qh):int(.85 * qh), int(.14 * qw):int(.86 * qw)], (1500, 1460), interpolation=cv2.INTER_AREA)
qu = np.hstack([qu[:, ::-1], qu, qu[:, ::-1], qu])
QM = cv2.getPerspectiveTransform(np.float32([[1500, 0], [4500, 0], [4500, 1460], [1500, 1460]]), np.float32([[330, 690], [1620, 690], [2500, 1330], [-560, 1330]]))
QL = cv2.warpPerspective(qu, QM, (W, H), flags=cv2.INTER_AREA)
lab_ = cv2.cvtColor(np.clip(QL, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB); lab_[..., 0] = 42 + lab_[..., 0] * .57; lab_[..., 1:] *= 1.15
QL = np.clip(cv2.cvtColor(lab_, cv2.COLOR_LAB2RGB), 0, 1)
LAWN = w.mask(sh, [(0,790),(120,770),(270,745),(420,755),(600,792),(700,835),(800,838),(930,850),(1000,858),(1100,850),(1250,800),(1400,768),(1450,765),(1560,835),(1700,925),(1919,1040),(1919,1140),(0,1140)])
path = w.mask(sh, [(985,848),(1012,852),(905,950),(850,1000),(800,1040),(640,1075),(680,1040),(790,985),(900,905)])
a0, a1, a2 = (G(art[..., k], 1.2) for k in range(3))
tight = st(YY, 1000, 1050)                                               # among the animals only what is truly green
gr = st(a1 - a2, .10, .16) * st(a1 - a0, -.17 + .08 * tight, -.11 + .07 * tight) * st(art.mean(-1), .22, .32) * LAWN * (1 - G(path, 5)) * st(1128 - YY, 0, 25)
folk = np.clip(sum(w.mask(sh, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) for x0, y0, x1, y1 in ((940,950,1045,1040), (1082,952,1188,1042), (1252,908,1326,992), (1386,818,1412,874), (478,1018,586,1115), (14,905,116,964))), 0, 1)
body = cv2.morphologyEx(((art.mean(-1) < .44) | (a1 - a0 < -.125) | (a1 - a2 < .13)).astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3)))
gr = gr * (1 - G(cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((9, 9))) * folk, .8))
gr = cv2.morphologyEx(cv2.morphologyEx(gr.astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((3, 3)))
gr = G(gr, .9) * st(YY, 742, 775)
gl = art.mean(-1); shade = np.clip(gl / np.percentile(gl[gr > .9], 75), .35, 1.25)[..., None]
art0 = art.copy(); art = art * (1 - gr[..., None] * .90) + np.clip(QL * shade * np.float32([1.02, 1.0, .88]), 0, 1) * gr[..., None] * .90
art = art.astype(np.float32)
# the hills, brought up to the chin
HOR = [(0,300),(0,560),(690,600),(760,622),(831,634),(916,634),(1021,631),(1179,638),(1284,625),(1358,617),(1400,598),(1700,610),(1919,600),(1919,H),(0,H)]
ground = G(w.mask(sh, HOR[1:]), 2.2)
# what stands against the sky on the left keeps standing in front of everybody
skyish = cv2.inpaint((np.clip(cv2.resize(art, (W // 4, H // 4), interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8), (cv2.resize(w.mask(sh, [(0,470),(170,440),(230,340),(560,380),(720,470),(880,560),(880,720),(0,720)]), (W // 4, H // 4)) > .3).astype(np.uint8), 7, cv2.INPAINT_TELEA)
skyish = cv2.resize(skyish, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
twig = np.clip(1 - (art / np.maximum(skyish, .05)).min(-1), 0, 1); twig = st(twig, .10, .34) * st(880 - XX, 0, 30) * st(760 - YY, 0, 20)


def arc(u):
    """Up from behind the barn, over the sleeper, down behind the trees."""
    x = 1465 - 960 * u; return np.array([x, 720 - 600 * (1 - abs(2 * u - 1) ** 2.1)])


def frame(i):
    q = i % N; t = TAU * q / N
    br = .5 - .5 * np.cos(t)                                     # one long breath: in, and out
    out = max(0, np.sin(t + np.pi)) ** 1.5
    c = art.copy()
    # the sleeper is printed on the sky itself
    M = at(sleeper, (1010 + 3 * np.sin(t), 742 - 9 * br), HK * (1 + .012 * br), 7 + 1.5 * np.sin(t - .6), anchor=(545, 1010))
    ink = np.ones_like(c); sleeper.put(ink, M)
    mk = np.zeros_like(c); MASKP.put(mk, M); mk = mk[..., :1]
    ink = np.clip(ink * 1.12, 0, 1); tone = np.float32([.50, .30, .33]) + (np.float32([1.16, 1.12, 1.08]) - np.float32([.50, .30, .33])) * ink
    mk = mk * (1 - .55 * st(YY, 520, 650))[..., None]                 # and sinks into the haze at the chin
    c = c * (1 - mk) + np.clip(c * tone, 0, 1) * mk
    # the herd
    base = c.copy()
    order = sorted(range(6), key=lambda n: -(((q + n * N / 6) % N) / N))
    near = 0
    for n in order:
        u = ((q + n * N / 6) % N) / N; p = arc(u); k, left = HOW[n]
        d = arc(min(u + .02, 1)) - arc(max(u - .02, 0)); a = np.degrees(np.arctan2(-d[1], -d[0])) * .62
        kick = 5 * np.sin(q * np.pi / 2 + n * 2)                  # paper legs: the whole beast rocks
        P = JUMP[n]; j = r.jit(q, 40 + n, .9)
        P.put(c, at(P, p + j[:2], k, -a + kick, sx=(1 if left else -1)))
        near = max(near, float(np.exp(-((p[0] - 985) / 70) ** 2)))
    c = c * (1 - twig[..., None]) + base * twig[..., None]
    # ---- the counterpane, lifting
    X, Y, ox, oy = r.field(sh, [(1580,330,330,190, 26 * out - 8, -6 * out, 0, .10 * out, .08 * out), (1300,240,110,110, 0, 0, 0)])
    down = st(YY, 560, 700)
    chest = np.exp(-((XX - 1000) / 560) ** 2)
    lift = down * chest * (30 * br - 4) * (1 - .55 * st(YY, 760, 1400))
    wave = st(YY, 740, 1000) * 15 * np.sin(t * 1 - (YY - 700) / 210 + (XX - 1000) / 420)
    edge = st(XX, 0, 60) * st(W - 1 - XX, 0, 60)
    oy2 = oy - lift - wave * st(H - YY, 0, 120)
    ox2 = ox + st(YY, 700, 950) * 7 * np.cos(t - (YY - 700) / 210) * edge
    sway = st(720 - YY, 0, 300) * st(860 - XX, 0, 160) * st(YY, 300, 420); ox2 += sway * (6 * np.sin(t + 2.4) - 5 * out)
    land = r.bend(art, X, Y, ox2, oy2); gm = r.bend(ground, X, Y, ox2, oy2)[..., None]
    skybit = r.bend(c, X, Y, ox2 * (1 - down), oy)
    c = skybit * (1 - gm) + land * gm
    return r.lamp(i, c.astype(np.float32))[30:-16, 10:-10]

MASKP = Piece(np.ones_like(RR), 1200, [], alpha=np.maximum(soft_, 1e-3).astype(np.float32), scale=HK)

if __name__ == "__main__":
    r.go(frame, face=16)
