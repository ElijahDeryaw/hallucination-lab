"""EVERYBODY BORROWS A COAT.
World: Edward Hicks, Peaceable Kingdom, c. 1834 (NGA, CC0), whole. A finger touches a nose and the whole kingdom is papered,
patch by patch; the finger lets go and they are themselves again."""
import cv2, numpy as np
from scipy.spatial import cKDTree
from lab import world as w, reel as r
from lab.reel import N, TAU, bump, ease, span

R = 1920
art = w.world("w_peace", R); sh = art.shape; H, W = sh[:2]
MK = lambda *p: w.mask(sh, *p)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
lum = art.mean(-1)

HEAD_OX = [(800,700),(840,680),(880,672),(925,674),(950,690),(955,730),(980,765),(978,800),(985,850),(995,880),(990,905),(965,925),(930,922),(905,905),(870,895),(830,870),(800,840),(795,790),(800,745)]
HORNS = [[(802,532),(780,540),(752,570),(735,610),(733,650),(745,680),(775,702),(803,706),(803,724),(775,722),(740,700),(718,665),(715,620),(730,575),(765,540)], [(905,510),(940,510),(975,525),(1000,555),(1012,600),(1005,645),(980,685),(955,705),(945,692),(975,665),(992,625),(990,570),(965,535)], [(705,755),(740,730),(800,730),(800,775),(760,785),(720,775)]]
OX = [(728,670),(790,612),(840,583),(870,572),(920,570),(970,576),(1010,568),(1050,552),(1080,543),(1105,556),(1130,585),(1112,625),(1100,690),(1090,745),(1100,800),(1112,850),(1122,900),(1120,935),(1060,985),(1000,1020),(965,1045),(955,1085),(935,1105),(905,1098),(905,1075),(885,1085),(868,1070),(850,1078),(845,1098),(825,1112),(815,1075),(800,1050),(795,1025),(740,980),(690,920),(655,865),(640,810),(645,765),(665,725),(700,690)]
FACE_L = [(1140,595),(1170,590),(1210,585),(1245,590),(1262,625),(1268,680),(1266,730),(1258,770),(1246,800),(1236,822),(1226,812),(1216,846),(1204,828),(1192,858),(1180,832),(1168,846),(1160,815),(1146,808),(1138,780),(1125,750),(1128,690),(1130,640)]
LION = [(1128,565),(1150,570),(1160,550),(1200,543),(1245,545),(1280,560),(1310,590),(1335,630),(1345,680),(1355,715),(1390,740),(1425,770),(1455,805),(1480,850),(1505,905),(1518,960),(1519,1000),(1508,1040),(1490,1070),(1465,1088),(1435,1098),(1400,1098),(1365,1080),(1340,1055),(1320,1030),(1312,985),(1270,982),(1255,1000),(1245,1030),(1240,1070),(1228,1100),(1215,1118),(1150,1135),(1120,1110),(1122,1080),(1160,1068),(1178,1050),(1175,1000),(1165,950),(1140,915),(1122,870),(1110,825),(1100,790),(1092,740),(1095,690),(1105,640),(1122,600)]
TIGER = [(1478,560),(1500,470),(1530,455),(1555,450),(1590,475),(1630,505),(1700,512),(1760,508),(1800,515),(1835,535),(1848,565),(1838,600),(1815,640),(1800,690),(1800,730),(1815,755),(1800,775),(1760,795),(1735,800),(1725,785),(1765,755),(1760,730),(1735,700),(1722,665),(1722,630),(1690,645),(1640,660),(1600,672),(1550,690),(1500,705),(1485,730),(1483,770),(1490,800),(1468,798),(1455,760),(1455,700),(1475,675),(1520,655),(1510,610)]
TAILT = [(1850,565),(1868,575),(1870,610),(1858,660),(1845,710),(1840,760),(1838,800),(1825,790),(1818,740),(1835,680),(1848,620)]
WOLF = [(1565,800),(1590,820),(1625,830),(1650,790),(1658,775),(1690,790),(1730,830),(1790,855),(1830,870),(1870,905),(1895,960),(1888,1000),(1908,1010),(1912,1030),(1880,1050),(1860,1090),(1835,1095),(1830,1080),(1855,1040),(1868,1020),(1830,1000),(1790,990),(1770,960),(1720,955),(1660,940),(1620,920),(1605,880),(1580,855),(1540,870),(1535,900),(1515,900),(1512,880),(1540,845),(1562,835)]
LAMB = [(1545,985),(1560,995),(1580,960),(1600,955),(1650,962),(1700,960),(1735,962),(1768,985),(1772,1020),(1765,1035),(1750,1030),(1700,1005),(1690,1030),(1640,1030),(1590,1040),(1560,1065),(1540,1070),(1534,1040)]
BEARG = [(800,1120),(840,1100),(900,1095),(950,1108),(990,1140),(1010,1180),(1015,1215),(990,1240),(1010,1258),(995,1275),(970,1262),(930,1250),(900,1240),(880,1228),(872,1235),(878,1248),(865,1260),(830,1245),(790,1235),(775,1235),(785,1210),(778,1170)]
HEAD_B = [(893,1218),(890,1200),(898,1160),(900,1135),(912,1122),(925,1128),(930,1138),(950,1135),(975,1140),(980,1160),(970,1180),(975,1195),(960,1208),(935,1205),(915,1215),(903,1224)]
CALF = [(1090,1145),(1120,1140),(1180,1138),(1230,1132),(1270,1142),(1305,1165),(1313,1200),(1305,1235),(1280,1250),(1245,1285),(1215,1290),(1210,1275),(1235,1250),(1210,1255),(1165,1260),(1130,1262),(1160,1230),(1170,1190),(1162,1160),(1130,1150)]
LEOP = [(1315,1240),(1355,1235),(1385,1232),(1440,1205),(1500,1185),(1552,1180),(1550,1200),(1525,1240),(1505,1290),(1500,1340),(1497,1400),(1490,1425),(1440,1430),(1370,1430),(1300,1432),(1260,1448),(1235,1445),(1218,1420),(1235,1400),(1290,1395),(1370,1380),(1410,1355),(1395,1330),(1345,1320),(1360,1290),(1340,1262)]
BEARB = [(1500,1330),(1515,1270),(1545,1215),(1575,1170),(1620,1140),(1680,1120),(1740,1115),(1800,1112),(1860,1100),(1919,1105),(1919,1255),(1890,1280),(1870,1310),(1840,1300),(1800,1290),(1770,1295),(1755,1340),(1740,1380),(1720,1420),(1700,1400),(1692,1370),(1665,1350),(1625,1370),(1600,1395),(1610,1430),(1615,1470),(1590,1470),(1560,1490),(1510,1500),(1495,1480),(1495,1400)]
COW = [(1775,1335),(1850,1340),(1880,1350),(1919,1345),(1919,1470),(1870,1470),(1830,1485),(1770,1485),(1750,1440),(1765,1400),(1780,1415),(1810,1410),(1815,1390),(1800,1370)]
OXR = [(1690,340),(1760,325),(1860,325),(1919,310),(1919,420),(1860,405),(1810,425),(1800,470),(1740,465),(1690,460),(1670,420),(1672,370)]

# who wears what: poly, cut-outs, paper, the paper's width on the page, its drift in px per pose, turn per pose about (cx,cy)
neg = w.src("starmap"); lab = cv2.cvtColor(neg, cv2.COLOR_RGB2LAB); lab[..., 0] = np.clip(112 - lab[..., 0] * 1.1, 10, 98); lab[..., 1:] *= 1.8; lab[..., 2] -= 14
STAR = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
crop = lambda im, a, b, c_, d: im[int(a * im.shape[0]):int(b * im.shape[0]), int(c_ * im.shape[1]):int(d * im.shape[1])]
P = {"swirl": crop(w.src("swirl"), .02, .98, .02, .96), "toile": crop(w.src("toile"), .06, .94, .08, .92), "thief": crop(w.src("strawberry"), .05, .93, .06, .94), "redblue": w.src("redblue"),
     "crazy": crop(w.src("crazy"), .16, .84, .15, .85), "spots": np.vstack([crop(w.src("spots"), .36, 1, 0, 1), crop(w.src("spots"), .36, 1, 0, 1)[::-1]]), "orange": w.src("orange"), "star": crop(STAR, .2, .8, .2, .8),
     "cloud": crop(w.src("pinkcloud"), .02, .52, .02, .98), "quilt": crop(w.src("starquilt"), .12, .88, .12, .88)}
COATS = [("leopard", [LEOP], [], "toile", 560, (-5, 1), 0, None, 1.15), ("calf", [CALF], [], "crazy", 330, (3, 0), 0, None, 1.1), ("bearg", [BEARG], [HEAD_B], "star", 420, (0, 0), 3.0, (900, 1185), 1.25),
         ("lion", [LION], [FACE_L], "swirl", 860, (0, 0), -6.0, (1400, 930), 1.15), ("bearb", [BEARB], [], "spots", 470, (0, -6), 0, None, 1.35), ("lamb", [LAMB], [], "cloud", 300, (3, 0), 0, None, 1.12),
         ("wolf", [WOLF], [], "redblue", 330, (-4, -3), 0, None, 1.25), ("cow", [COW], [], "quilt", 420, (0, 0), 2.5, (1850, 1420), 1.05), ("ox", [OX], [HEAD_OX, *HORNS], "thief", 640, (4, -2), 0, None, 1.2),
         ("tiger", [TIGER, TAILT], [], "orange", 420, (7, 0), 0, None, 1.2)]


def tile(im, wd):
    """The sheet turned over at each edge, so it never runs out."""
    s = wd / im.shape[1]; im = cv2.resize(im, (wd, max(2, round(im.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return np.clip(im, 0, 1).astype(np.float32)


class Coat:
    def __init__(s, name, polys, cut, paper, wd, drift, turn, hub, gain):
        m = np.clip(sum(MK(p) for p in polys), 0, 1)
        for c in cut: m = m * (1 - MK(c))
        ys, xs = np.nonzero(m > .01); s.b = (max(0, ys.min() - 4), min(H, ys.max() + 5), max(0, xs.min() - 4), min(W, xs.max() + 5)); y0, y1, x0, x1 = s.b
        m = m[y0:y1, x0:x1]; a = lum[y0:y1, x0:x1]; hard = (m > .5).astype(np.float32)
        soft = G(a * hard, 9) / np.maximum(G(hard, 9), .02); ref = np.percentile(soft[hard > 0], 88)
        fur = a - G(a, 3.5)                                               # keep the brush, lose the spots
        s.shade = (np.clip(soft / ref, 0, 1.15) ** .72 * gain * (1 + np.clip(fur / (soft + .06), -.45, .45) * .7))[..., None]
        s.m = m; s.paper = tile(P[paper], wd); s.drift, s.turn, s.hub = np.array(drift, float), turn, hub
        d = np.minimum(cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5), 60); d = G(d, 5)
        gy, gx = np.gradient(d); k = (1 - d / 60) ** 2 * 46              # the sheet goes round the animal, not across it
        s.u, s.v = XX[y0:y1, x0:x1] - gx * k, YY[y0:y1, x0:x1] - gy * k
        s.mid = ((x0 + x1) / 2, (y0 + y1) / 2)

    def lay(s, i):
        u, v = s.u - s.drift[0] * i, s.v - s.drift[1] * i
        if s.hub:
            t = np.deg2rad(s.turn * i); a, b = u - s.hub[0], v - s.hub[1]
            u = np.cos(t) * a + np.sin(t) * b + s.paper.shape[1] * .5; v = -np.sin(t) * a + np.cos(t) * b + s.paper.shape[0] * .5
        return cv2.remap(s.paper, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * s.shade
WARD = [Coat(*c) for c in COATS]

# ---- the patches: scraps, each pasted when the touch reaches it
rng = np.random.default_rng(12); pts = np.column_stack([rng.uniform(0, W, 2600), rng.uniform(0, H, 2600)])
wx, wy = (G(rng.normal(0, 1, (H, W)), 14) * 14 * 9 for _ in range(2))
TOUCH = np.array([1238., 1322.])
(dd, idx) = cKDTree(pts).query(np.column_stack([(XX + wx).ravel(), (YY + wy).ravel()]), k=2, workers=8)
CELL = idx[:, 0].reshape(H, W); TORN = np.exp(-((dd[:, 1] - dd[:, 0]).reshape(H, W) / 1.8) ** 2).astype(np.float32)
WHEN = np.hypot(*(pts - TOUCH).T) / 1550 + rng.uniform(-.035, .035, len(pts))
ON, OFF = 5, 22

# ---- the far sky: Henri-Edmond Cross's pink cloud
sat = art.max(-1) - art.min(-1)
far = st(lum, .50, .62) * st(1 - (art[..., 0] - art[..., 2]), .62, .74) * MK([(0,0),(1000,0),(960,190),(880,300),(880,480),(720,600),(700,740),(690,960),(0,960)]) * (1 - st(YY, 800, 815) * st(520 - XX, 0, 10) * (1 - st(lum, .74, .82) * st(.30 - (art.max(-1) - art.min(-1)), 0, .05))) * (1 - MK([(372,868),(400,850),(425,868),(440,1010),(400,1010)]))
hill = G(MK([(395,650),(402,605),(420,565),(440,530),(472,503),(508,480),(545,452),(580,425),(606,395),(625,365),(650,325),(662,280),(668,225),(690,185),(730,150),(860,110),(1000,110),(1000,720),(600,720),(560,745),(470,715),(400,690)]), 3.5)
far = G(far * (1 - .96 * hill), .7)
pk = cv2.resize(w.src("pinkcloud"), (1130, round(1130 * 3023 / 3400)), interpolation=cv2.INTER_AREA)
CLOUD = np.ones_like(art) * .8; y, x = pk.shape[:2]; X0 = 60
CLOUD[:y, X0:X0 + x] = pk; CLOUD[:y, :X0] = pk[:, 1:X0 + 1][:, ::-1]; CLOUD[y:1200, :] = CLOUD[y - 1:y - 1 - (1200 - y):-1, :]


def on(i, reach=1.0):
    """How papered each scrap is: 1 after the touch arrives, 0 again after the letting-go."""
    a = (i - ON) / 14.; b = (i - OFF) / 14.
    return ((WHEN < a) & (WHEN >= b)).astype(np.float32)


def frame(i):
    q = i % N; t = TAU * q / N
    f = on(q); fresh = f - on(q - 1); lay = f[CELL]
    edge = TORN * np.clip(fresh, 0, 1)[CELL]                               # a scrap shows its torn white edge the moment it lands
    held = bump(q, 2, 5, 21, 23)
    c = art.copy()
    # sky
    a = (far * lay)[..., None]; drift = np.float32([[1, 0, 10 * np.sin(t)], [0, 1, 0]])
    cl = cv2.warpAffine(CLOUD, drift, (W, H), borderMode=cv2.BORDER_REFLECT); c = c * (1 - a) + cl * a
    nud = [(1230,1322,60,40, 9 * held, -2 * held, 0), (1290,1330,90,80, -5 * held, 0, -3 * held), (150,300,260,300, 4 * np.sin(t), 0, 1.0 * np.sin(t + 1)), (700,170,190,150, 0, 3 * np.sin(t * 2), 1.4 * np.sin(t * 2))]
    for s in WARD:
        y0, y1, x0, x1 = s.b; al = (s.m * lay[y0:y1, x0:x1])[..., None]; hit = np.hypot(*(np.array(s.mid) - TOUCH)) / 1550 * 14
        if al.max() > 0:
            L = s.lay(q); L = L * (1 - edge[y0:y1, x0:x1, None]) + np.float32([.93, .90, .82]) * edge[y0:y1, x0:x1, None] * np.clip(s.shade, .3, 1)
            c[y0:y1, x0:x1] = c[y0:y1, x0:x1] * (1 - al) + L * al
        gasp = bump(q, ON + hit - 1, ON + hit + 1, ON + hit + 3, ON + hit + 7) + .8 * bump(q, OFF + hit - 1, OFF + hit + 1, OFF + hit + 3, OFF + hit + 7)
        rx, ry = (x1 - x0) / 2.6, (y1 - y0) / 2.6
        nud.append((*s.mid, rx, ry, 0, -5 * gasp, 0, .045 * gasp + .008 * np.sin(t * 2), .05 * gasp + .010 * np.sin(t * 2)))
        s_ = s
    look = bump(q, 7, 10, 24, 28)
    nud += [(1195,690,110,130, 5 * look, 5 * look, -5 * look), (890,790,130,150, 8 * look, 3 * look, -4 * look), (1475,480,65,70, -3 * look, 5 * look, 5 * look), (1605,760,60,80, -5 * look, 4 * look, 6 * look),
            (1660,1430,90,90, 0, 4 * np.sin(t * 4), 2 * np.sin(t * 4)), (1800,1400,100,110, 0, -4 * np.sin(t * 4), 2 * np.sin(t * 4 + 1)), (1490,1130,62,62, 0, -4 * look, 5 * np.sin(t * 2) * .6)]
    X, Y, ox, oy = r.field(sh, nud)
    return r.lamp(i, r.bend(c.astype(np.float32), X, Y, ox, oy))[8:-8, 8:-8]


if __name__ == "__main__":
    r.go(frame, face=20)
