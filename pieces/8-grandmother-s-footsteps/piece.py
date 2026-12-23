"""GRANDMOTHER'S FOOTSTEPS.
World: Henri Rousseau, The Equatorial Jungle, 1909 (NGA, CC0), whole. Nothing is brought in from outside.
What happens: the flowers creep up on the two animals. They may only move on the side nobody is looking at. Caught, they have to go back to the start."""
import cv2, numpy as np
from scipy.spatial import cKDTree
from lab import kit, world as w, reel as r
from lab.reel import N, Piece, at, ease

R = 1650
art = w.world("w_equator", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
hi = np.clip(w.src("w_equator"), 0, 1)
MK = lambda *p: w.mask(sh, *p)
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
box = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

# ---- the players, lifted out by their own pink and cream
def pinkness(im): return st(im[..., 0] - im[..., 1], .055, .10) * st(im[..., 0], .34, .42)
def creaminess(im, a=.33, b=.41): return st(im.min(-1), a, b)
def solid(m, k=5):
    """Fill the pinholes the weave leaves, and keep one piece."""
    b = cv2.morphologyEx((m > .45).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    _, lab, s, _ = cv2.connectedComponentsWithStats(b); keep = np.isin(lab, [j for j in range(1, len(s)) if s[j, 4] > .012 * b.sum()])
    cs, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, [c for c in cs if len(c) > 60], -1, 1, -1); return G(out, .9)
K = hi.shape[1] / R; HMK = lambda *p: w.mask(hi.shape, *[np.float32(q) * K for q in p])
LADY = [[(1253,850),(1258,848),(1264,852),(1270,847),(1276,853),(1284,848),(1288,852),(1291,880),(1288,895),(1284,912),(1262,912),(1255,895),(1252,875)],     # traced petal by petal, from the bud down
        [(1209,896),(1231,901),(1251,903),(1260,911),(1249,935),(1236,951),(1212,950),(1200,948),(1203,944),(1210,932),(1203,931),(1204,923),(1212,911)],
        [(1285,913),(1312,903),(1331,899),(1332,906),(1326,915),(1333,922),(1330,933),(1320,937),(1333,943),(1328,948),(1301,949),(1295,927)],
        [(1257,911),(1285,909),(1295,927),(1301,954),(1308,973),(1301,981),(1289,977),(1274,983),(1262,981),(1255,977),(1242,975),(1247,961),(1250,935)],
        [(1195,969),(1207,978),(1232,979),(1255,979),(1266,983),(1255,1000),(1251,1010),(1235,1023),(1212,1032),(1189,1032),(1188,1027),(1197,1017),(1185,1015),(1186,1008),(1199,998),(1202,988)],
        [(1293,979),(1320,973),(1337,956),(1343,958),(1341,969),(1332,983),(1350,990),(1350,998),(1335,1002),(1355,1006),(1355,1013),(1343,1019),(1324,1019),(1308,1010),(1299,992)],
        [(1262,981),(1278,976),(1297,981),(1303,1000),(1308,1023),(1322,1046),(1308,1054),(1289,1058),(1280,1064),(1270,1058),(1255,1054),(1242,1050),(1251,1027),(1253,1004)],
        [(1191,1039),(1199,1048),(1228,1052),(1255,1052),(1276,1062),(1276,1071),(1262,1085),(1247,1098),(1224,1106),(1201,1108),(1188,1120),(1183,1108),(1185,1094),(1195,1083),(1177,1081),(1178,1073),(1191,1065)],
        [(1281,1065),(1299,1054),(1328,1050),(1343,1038),(1353,1025),(1359,1031),(1358,1050),(1355,1065),(1370,1075),(1369,1085),(1353,1088),(1365,1104),(1366,1115),(1347,1112),(1320,1104),(1299,1092)],
        [(1270,1058),(1287,1062),(1301,1092),(1308,1119),(1318,1142),(1332,1153),(1312,1162),(1297,1162),(1289,1171),(1280,1175),(1270,1162),(1251,1160),(1223,1148),(1239,1140),(1247,1123),(1253,1104),(1262,1080)],
        [(1191,1146),(1201,1146),(1216,1156),(1247,1160),(1278,1169),(1285,1175),(1264,1200),(1247,1227),(1242,1235),(1235,1219),(1204,1220),(1205,1208),(1216,1198),(1188,1190),(1189,1183),(1199,1177),(1189,1162)],
        [(1258,1200),(1280,1169),(1301,1169),(1316,1185),(1330,1208),(1333,1223),(1324,1238),(1312,1229),(1305,1240),(1291,1244),(1282,1237),(1274,1227),(1253,1233),(1243,1234)],
        [(1281,1171),(1305,1158),(1335,1158),(1351,1138),(1363,1125),(1365,1135),(1362,1162),(1374,1171),(1378,1183),(1366,1190),(1347,1194),(1362,1212),(1363,1231),(1358,1248),(1351,1250),(1333,1235),(1326,1208),(1306,1179)]]
LEGS = [(1238,1215),(1346,1215),(1340,1300),(1318,1410),(1300,1500),(1262,1500),(1246,1410),(1226,1300)]
lady = Piece(hi, R, [], alpha=HMK(*LADY, LEGS), scale=2.0)
pk = pinkness(hi); pk = np.maximum(pk, creaminess(hi) * cv2.dilate((pk > .5).astype(np.uint8), np.ones((9, 9))))
def bloom(b): return Piece(hi, R, [], alpha=solid(pk * HMK(b), 15), scale=2.0)
two = bloom(box(178, 832, 346, 948))
FLOWER = [(two, (247, 941), -1), (two, (247, 941), 1), (two, (247, 941), 1)]    # one is behind a trunk and one behind a fern, so the second lends them its cut-out

# ---- the jungle with nobody in it
pw = pinkness(art) * MK(box(-5, 805, 165, 945), box(178, 832, 346, 948), box(344, 905, 562, 1032)); gone = np.maximum(pw, MK(*LADY))
gone = np.maximum(gone, creaminess(art) * cv2.dilate((pw > .3).astype(np.uint8), np.ones((7, 7))))
hole = cv2.dilate((gone > .2).astype(np.uint8), np.ones((9, 9)))
fill = cv2.inpaint((art[..., ::-1] * 255).astype(np.uint8), hole, 7, cv2.INPAINT_TELEA)[..., ::-1].astype(np.float32) / 255
bark = art[1019:1050, 1143:1192]; grain = bark - cv2.GaussianBlur(bark, (0, 0), 2.5); grain = np.where(np.abs(grain).max(-1, keepdims=True) > .05, 0, grain); grain = np.vstack([np.hstack([grain, grain[:, ::-1]]), np.hstack([grain[::-1], grain[::-1, ::-1]])]); grain = np.tile(grain, (H // 62 + 1, W // 98 + 1, 1))[:H, :W]
soft = cv2.GaussianBlur(fill, (0, 0), 5); h_ = G(hole, 1.5)[..., None]
EMPTY = art * (1 - h_) + np.clip(soft * .96 + grain * 1.2, 0, 1) * h_
behind = art[832:1268, 960:1190][:, ::-1]; m_ = G(cv2.dilate(MK(*LADY), np.ones((15, 15))), 4)[832:1268, 1165:1395][..., None]      # what was behind her: the leaves that were beside her
EMPTY[832:1268, 1165:1395] = EMPTY[832:1268, 1165:1395] * (1 - m_) + behind * m_

# ---- what stands in front of them: the two animals, and the floor
BIG = [(664,1212),(684,1180),(700,1193),(728,1189),(752,1196),(772,1206),(777,1202),(776,1232),(800,1240),(840,1280),(880,1300),(920,1315),(960,1335),(988,1352),(984,1330),(955,1285),(935,1250),(918,1205),(914,1165),(921,1160),(932,1205),(950,1245),(975,1285),(1000,1320),(1012,1350),(1017,1400),(1015,1480),(1003,1600),(680,1600),(694,1420),(688,1360),(668,1330),(660,1300),(656,1250)]
SMALL = [(496,1330),(500,1300),(512,1270),(560,1262),(575,1268),(585,1290),(588,1340),(584,1400),(580,1560),(500,1560),(498,1380)]
BLADES = [[(505,1275),(540,1245),(580,1222),(620,1212),(660,1212),(700,1215),(740,1208),(775,1200),(800,1185),(812,1182),(775,1207),(740,1219),(700,1227),(660,1231),(600,1241),(550,1259),(512,1290)],
          [(440,1302),(500,1296),(540,1285),(570,1272),(610,1267),(650,1270),(680,1283),(705,1294),(722,1296),(690,1298),(640,1297),(590,1297),(545,1297),(515,1311),(490,1319),(440,1323)],
          [(500,1200),(560,1178),(620,1165),(680,1160),(740,1165),(800,1178),(812,1183),(760,1186),(700,1181),(640,1184),(580,1197),(530,1216),(505,1236)]]
SPIKES = [[(812,1375),(835,1395),(880,1455),(878,1400),(886,1347),(905,1395),(925,1450),(935,1400),(957,1345),(962,1400),(965,1440),(975,1390),(993,1353),(1000,1450),(1003,1560),(990,1700),(860,1700),(840,1560),(825,1450)],
          [(1108,1364),(1060,1410),(1030,1460),(1012,1520),(1000,1640),(1050,1640),(1065,1520),(1090,1430)]]
TIPS = [[(505,1340),(530,1385),(560,1450),(568,1390),(573,1325),(590,1375),(615,1440),(628,1380),(638,1300),(652,1365),(670,1440),(690,1390),(727,1320),(728,1400),(740,1440),(800,1382),(806,1500),(500,1500)]]
FLOOR = [(-5,1050),(100,1050),(200,1062),(330,1085),(420,1120),(470,1185),(498,1290),(500,1500),(800,1520),(1000,1560),(1045,1543),(1090,1490),(1140,1463),(1200,1468),(1270,1492),(1400,1470),(1500,1480),(1655,1520),(1655,1800),(-5,1800)]
PADS = [[(-5,1013),(25,992),(54,990),(75,1001),(77,1038),(83,1067),(54,1088),(-5,1105)], [(108,984),(142,972),(179,967),(208,974),(225,992),(227,1030),(225,1053),(183,1053),(167,1045),(125,1009)], [(254,984),(283,979),(317,980),(342,997),(387,1028),(350,1053),(292,1053),(250,1038)]]
FRONT = MK(BIG, SMALL, *BLADES, *SPIKES, FLOOR, *TIPS, *PADS)
FIXED = MK(*BLADES, *SPIKES, *TIPS)                                    # these do not turn when a head turns

# ---- heads that turn, eyes that go first
EYES = [((688, 1235), 8.0), ((731, 1238), 8.0), ((524, 1311), 7.0), ((555, 1303), 7.0)]
pup = [Piece(hi, R, [w.disc(x, y, q, 5, .02, 24)], scale=2.0) for (x, y), q in EYES]
sock = np.zeros((H, W), np.uint8)
for (x, y), q in EYES: cv2.circle(sock, (x, y), int(q + 2.5), 1, -1)
leaf = cv2.dilate((FIXED > .02).astype(np.uint8), np.ones((5, 5))); leaf[:1120] = 0       # a face can move behind a leaf only if there is face there
blank = cv2.inpaint((art[..., ::-1] * 255).astype(np.uint8), leaf, 5, cv2.INPAINT_TELEA)[..., ::-1].astype(np.float32) / 255
s_ = G(sock, 1.0)[..., None]; cream = art[1165:1165 + 40, 1200:1240].mean((0, 1)) * 1.12   # the white of the eye is the white of the lily
weft = 1 + (art - cv2.GaussianBlur(art, (0, 0), 3)) * 1.5
blank = blank * (1 - s_) + np.clip(cream * weft, 0, 1) * s_
YY, XX = np.mgrid[1120:1480, 440:860].astype(np.float32)
HEADS = [((712, 1262), 40, 15), ((543, 1318), 27, 10)]


def heads(gx, gy, wide, duck=0):
    """The two animals looking (gx, gy); wide opens the eyes."""
    c = blank.copy()
    for (p, ((x, y), q)) in zip(pup, EYES): p.put(c, at(p, (x + gx * q * .72, y + gy * q * .6), 1.0 + .18 * wide))
    u, v = XX.copy(), YY.copy()
    for (hx, hy), s, d in HEADS:
        g = np.exp(-((XX - hx) ** 2 + (YY - hy) ** 2) / (2 * s * s)); u -= gx * d * g; v -= (gy * .8 * d + duck * s * .42) * g
    for k, ((x, y), q) in enumerate(EYES):                             # the eyes are drawn as large as they feel
        (hx, hy), s, d = HEADS[0 if k < 2 else 1]; g0 = np.exp(-((x - hx) ** 2 + (y - hy) ** 2) / (2 * s * s)); ex, ey = x + gx * d * g0, y + (gy * .8 * d + duck * s * .42) * g0
        dd = np.hypot(XX - ex, YY - ey); m = np.exp(-(dd / (q * 2.3)) ** 4) * (.50 + .12 * wide); u -= (XX - ex) * m; v -= (YY - ey) * m
    out = cv2.remap(c, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC); lay = art.copy(); lay[1120:1480, 440:860] = np.clip(out, 0, 1)
    f = FIXED[..., None]; return lay * (1 - f) + art * f

# ---- necks: a strip of the painting's own trunk, bent
strip = cv2.resize(art[800:960, 107:119], (20, 200), interpolation=cv2.INTER_CUBIC); strip = np.vstack([strip, strip[::-1]] * 4)


def neck(c, P, wd):
    t = np.linspace(0, 1, 160)[:, None]; P = [np.array(p, float) for p in P]
    q = (1 - t) ** 3 * P[0] + 3 * t * (1 - t) ** 2 * P[1] + 3 * t * t * (1 - t) * P[2] + t ** 3 * P[3]; d = np.gradient(q, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-6
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    x0, y0 = np.maximum(q.min(0) - wd, 0).astype(int); x1, y1 = np.minimum(q.max(0) + wd, [W, H]).astype(int)
    if x1 <= x0 or y1 <= y0: return
    X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); D, j = cKDTree(q).query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=wd)
    ok = D < wd; j = np.where(ok, j, 0); e = np.c_[X.ravel(), Y.ravel()] - q[j]; v = e[:, 0] * -d[j, 1] + e[:, 1] * d[j, 0]; u = L[j] + (e * d[j]).sum(1); w_ = wd * (.5 - .12 * j / 160)
    a = (np.clip(w_ - np.abs(v), 0, 1) * ok).reshape(X.shape); s = cv2.remap(strip, ((v / w_ + 1) * 9.5).astype(np.float32).reshape(X.shape), (u % 2000).astype(np.float32).reshape(X.shape), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    s = s * np.float32([1.20, 1.20, 1.10]) * (1.06 - .30 * np.clip(v / w_, -1, 1).reshape(X.shape))[..., None]
    z = c[y0:y1, x0:x1]; z[:] = z * (1 - a[..., None]) + np.clip(s, 0, 1) * a[..., None]

# ---- the game. Each stand: where the base of the flower is, how big, how far it leans
PINK = [[(75, 937, 1.0, 0), (175, 800, 1.35, 14), (330, 600, 2.0, 58), (440, 515, 2.9, 118)],
        [(247, 941, 1.0, 0), (345, 800, 1.35, 18), (470, 725, 1.9, 70), (600, 765, 2.6, 138)],
        [(438, 1006, 1.0, 0), (455, 930, 1.25, 6), (440, 925, 1.7, 48), (392, 925, 2.3, 100)]]
ROOT = [(40, 1040), (178, 1030), (312, 1030)]; LIFT = (1, 1, .45)
HERS = [(1281, 1497, 1.0, 0), (1190, 1510, 1.22, -7), (1090, 1535, 1.62, 6), (985, 1575, 2.05, -4)]
# pose: (gaze x, gaze y), pink stand, her stand
LOOK = [(0, 0)] * 4 + [(-1, .1)] * 7 + [(1, .1)] * 6 + [(-1, .1)] * 6 + [(1, .1)] * 6 + [(-1, -.1)] * 4 + [(-.4, -.2), (0, -.75), (0, -.8), (0, -.8), (0, -.4), (0, 0), (0, 0)]
P_AT = [0] * 12 + [.35, .8, 1, 1, 1] + [1] * 6 + [1.3, 1.75, 2.3, 2.8, 3, 3] + [3] * 8 + [2.1, .9, .15]
H_AT = [0] * 5 + [.3, .75, 1, 1, 1, 1] + [1] * 6 + [1.25, 1.7, 2, 2, 2, 2] + [2] * 6 + [2.25, 2.7, 3, 3] + [3] * 4 + [2.0, .8, .12]
assert len(LOOK) == len(P_AT) == len(H_AT) == N
WIDE = [0] * 34 + [.6, 1, 1, .3, 0, 0]; DUCK = [0] * 34 + [.8, 1, 1, .7, .3, 0]


def stand(S, s):
    a = int(min(np.floor(s), len(S) - 2)); f = s - a; p, q = np.float32(S[a]), np.float32(S[a + 1])
    out = p + (q - p) * f; out[1] -= 46 * np.sin(np.pi * f) * out[2]; return out


def frame(i):
    s, h = P_AT[i], H_AT[i]; c = EMPTY.copy() if (s > 0 or h > 0) else art.copy()
    if s == 0 and h > 0: m = MK(box(-5, 800, 565, 1040))[..., None]; c = c * (1 - m) + art * m
    if h == 0 and s > 0: m = MK(box(1165, 835, 1390, 1262))[..., None]; c = c * (1 - m) + art * m
    if h > 0:
        x, y, k, a = stand(HERS, h); moving = h % 1 > 0
        lady.put(c, at(lady, (x, y), k, a + (9 if moving else 0) * np.sign(a or 1), anchor=(1281, 1497)))
    if s > 0:
        for j in (0, 1, 2):
            piece, anc, flip = FLOWER[j]; x, y, k, a = stand(PINK[j], s); t = np.deg2rad(a); up = np.array([np.sin(t), -np.cos(t)])
            b = np.array([x, y]); reach = (60 + 95 * k) * (1, 1, .42)[j]
            neck(c, [ROOT[j], np.array(ROOT[j]) + [-10 * k, -153 * k * LIFT[j]], b - up * reach, b], 13 + 9 * k)
            piece.put(c, at(piece, (x, y), k, -a, sx=flip, anchor=anc))   # at() turns the other way
    f = FRONT[..., None]; hd = heads(*LOOK[i], WIDE[i], DUCK[i])
    c = c * (1 - f) + hd * f
    return np.clip(c, 0, 1)


if __name__ == "__main__":
    r.go(frame, face=35)
