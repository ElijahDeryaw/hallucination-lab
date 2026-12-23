"""THE ROOF PLAYS WITH THE CAT.
World: Panini, Interior of the Pantheon, c.1734 (NGA, CC0). Cat: the lion from Hicks's Peaceable Kingdom (NGA, CC0).
The oculus is an eye; where it looks, its light goes. He wants the light. When it blinks it is night and the coffers are lamps."""
import cv2, numpy as np
from scipy.interpolate import LinearNDInterpolator
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease, jit, span
from lab.world import disc

K = 1.4; W = 1400
room = w.world("w_pantheon", W); sh = room.shape
MK = lambda *p: w.mask(sh, *[np.float32(q) * K for q in p])
YY, XX = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float32); PX, PY = XX / K, YY / K

# ---------------------------------------------------------------- the dome, unrolled
RINGS = {5: (-8, [(68,289),(105,365),(163,428),(225,476),(296,510),(373,542),(454,555),(527,566),(599,568),(677,560),(753,544),(827,528),(901,499),(968,455)]),
         4: (-8, [(126,231),(155,292),(203,349),(252,397),(310,436),(383,465),(459,486),(526,493),(596,494),(666,486),(739,477),(809,455),(882,431),(945,399)]),
         3: (-8, [(184,192),(206,244),(243,292),(285,334),(339,371),(398,399),(465,418),(528,424),(591,426),(654,422),(720,410),(784,392),(847,365),(904,326),(958,281)]),
         2: (-8, [(239,173),(261,210),(288,248),(322,284),(367,318),(423,347),(477,365),(528,374),(588,373),(641,371),(696,360),(756,340),(811,315),(862,281),(903,236)]),
         1: (-8, [(297,149),(313,186),(336,219),(362,248),(398,275),(442,297),(489,313),(537,321),(583,321),(629,319),(679,307),(731,292),(776,268),(817,234),(842,201)])}
pts = np.array([(c0 + j + .5, s, x, y) for s, (c0, L) in RINGS.items() for j, (x, y) in enumerate(L)], float)
def basis(p, s):
    p = np.asarray(p, float) / 8; s = (np.asarray(s, float) - 3) / 2
    return np.stack([p ** a * s ** b for a in range(6) for b in range(3)], -1)
CX = np.linalg.lstsq(basis(pts[:, 0], pts[:, 1]), pts[:, 2], rcond=None)[0]
CY = np.linalg.lstsq(basis(pts[:, 0], pts[:, 1]), pts[:, 3], rcond=None)[0]
FW = lambda p, s: (basis(p, s) @ CX, basis(p, s) @ CY)
ex, ey = FW(pts[:, 0], pts[:, 1]); print("dome fit, mean miss %.1f units" % np.hypot(ex - pts[:, 2], ey - pts[:, 3]).mean())
gp, gs = np.meshgrid(np.arange(-8.6, 6.85, .1), np.arange(.42, 5.6, .06)); fx, fy = FW(gp, gs)
step = 2
qx, qy = PX[::step, ::step], PY[::step, ::step]; lim = qy < 640
inv = LinearNDInterpolator(np.column_stack([fx.ravel(), fy.ravel()]), np.column_stack([gp.ravel(), gs.ravel()]))
ps = np.full((*qx.shape, 2), np.nan); ps[lim] = inv(qx[lim], qy[lim])
ok = np.isfinite(ps[..., 0]).astype(np.float32)
PS = cv2.resize(np.nan_to_num(ps).astype(np.float32), sh[1::-1], interpolation=cv2.INTER_LINEAR); okm = cv2.resize(ok, sh[1::-1])
dome = (okm > .99).astype(np.float32) * MK([(150,40),(60,190),(30,300),(22,335),(60,390),(130,465),(200,515),(300,565),(420,600),(520,612),(620,612),(740,598),(850,560),(930,515),(985,465),(996,440),(985,380),(975,300),(950,210),(910,130),(850,60),(700,60),(560,205),(420,60)])
psi, ess = PS[..., 0], PS[..., 1]
dome *= (ess > .52) * (ess < 5.52) * (psi > -8.45) * (psi < 6.7)
dome = cv2.GaussianBlur(cv2.erode(dome, np.ones((5, 5))), (0, 0), 1.5); ring = np.clip(np.round(ess), 1, 5)
big = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
dm = cv2.erode((okm > .99).astype(np.float32), np.ones((3, 3)))[..., None]
base = big(room * dm, 26) / np.maximum(big(np.repeat(dm, 3, 2), 26), 1e-3)        # the light Panini gave the dome
detail = np.clip(room / np.maximum(base, .02), .25, 2.6)
VAL = np.stack([FW(np.full(5, 0), np.arange(1, 6))[0]], 0)


def coffers(turn):
    """Every ring turned by its own amount, in coffers; carving moves, daylight stays."""
    d = np.take(np.array([0, *turn]), ring.astype(int)).astype(np.float32)
    q = psi - d
    q = (q + 4.0) % 6.0 - 4.0            # borrow only from the six best-lit columns; six steps is one loop
    x, y = np.zeros_like(q), np.zeros_like(q)
    m = dome > 0
    a, b = FW(q[m], ess[m]); x[m], y[m] = a * K, b * K
    s = cv2.remap(detail, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(s * base, 0, 1), q


# ---------------------------------------------------------------- the eye
OC = np.array([564., 132.])
sky_m = MK(np.c_[OC[0] + 92.5 * np.cos(np.linspace(0, TAU, 48, endpoint=False)), OC[1] + 41.8 * np.sin(np.linspace(0, TAU, 48, endpoint=False))])
sky_m = cv2.GaussianBlur(cv2.dilate(sky_m, np.ones((9, 9))), (0, 0), .7)
eye = kit.load(kit.CUT / "eyeface.png"); EY = w.tone(eye[..., :3], (1.0, .95, .86), black=.02)
iris = Piece(EY, 1467, [disc(672, 935, 91, 5, .008, 30)], scale=.62)
skyw = w.lay(w.src("w_pantheon"), 1000, w.matrix((564, 130), (564 * K, 132 * K), K * 1.55), sh)       # his own clouds, larger
lidtex = np.clip(cv2.warpAffine(room, np.float32([[1, 0, 0], [0, 1, -122 * K]]), sh[1::-1], borderMode=cv2.BORDER_REFLECT) * np.float32([1.25, 1.1, .95]), 0, 1)
rim = Piece(room, 1000, [[(462,135),(470,150),(490,166),(520,178),(560,183),(600,180),(630,170),(650,152),(657,140),(658,150),(648,172),(625,188),(590,196),(560,198),(520,194),(490,184),(470,168),(462,150)]], scale=K)

# ---------------------------------------------------------------- the cat
PEACE = w.tone(w.src("w_peace"), (1.04, 1.02, .98), black=.03, white=1.08)
BODY = [(1118,760),(1135,715),(1200,690),(1290,680),(1335,700),(1361,732),(1390,745),(1420,765),(1445,790),(1470,830),(1490,870),(1505,910),(1516,950),(1519,990),(1512,1030),(1497,1060),(1470,1083),(1440,1096),(1420,1099),(1400,1108),(1375,1110),(1340,1114),(1310,1127),(1290,1131),(1275,1125),(1262,1108),(1258,1085),(1265,1065),(1285,1060),(1310,1063),(1340,1066),(1345,1050),(1330,1025),(1318,1005),(1312,985),(1311,972),(1290,979),(1268,984),(1256,968),(1240,950),(1180,950),(1160,935),(1150,915),(1135,900),(1125,880),(1120,860),(1112,840),(1105,820),(1104,800)]
LEG = [(1160,935),(1168,905),(1200,890),(1235,900),(1256,945),(1258,985),(1250,1005),(1245,1020),(1238,1050),(1232,1080),(1228,1095),(1222,1112),(1200,1122),(1180,1127),(1160,1133),(1145,1138),(1130,1132),(1122,1118),(1118,1105),(1120,1090),(1125,1078),(1140,1070),(1155,1067),(1168,1070),(1176,1060),(1176,1040),(1172,1000),(1168,960)]
HEAD = [(1128,590),(1138,566),(1150,576),(1165,558),(1195,541),(1220,537),(1245,541),(1268,552),(1287,572),(1310,585),(1325,610),(1338,640),(1355,700),(1361,765),(1352,790),(1335,805),(1300,814),(1270,806),(1250,825),(1228,840),(1200,850),(1165,845),(1140,835),(1115,815),(1098,790),(1092,760),(1087,725),(1090,690),(1100,655),(1103,635),(1110,615)]
TAIL = [(1445,1090),(1410,1088),(1385,1080),(1360,1065),(1340,1045),(1318,1028),(1290,1020),(1265,1024),(1245,1040),(1236,1060),(1232,1085),(1228,1100),(1224,1118),(1232,1137),(1243,1141),(1251,1125),(1251,1110),(1246,1095),(1246,1070),(1255,1050),(1272,1036),(1295,1031),(1315,1040),(1335,1062),(1360,1085),(1385,1098),(1415,1106),(1445,1104)]
LS = .60
body, leg, headp, tail = (Piece(PEACE, 1920, [q], scale=LS * K * 1.05) for q in (BODY, LEG, HEAD, TAIL))
CHIN = Piece(PEACE, 1920, [[(1105,790),(1130,775),(1165,770),(1230,775),(1270,800),(1300,812),(1270,860),(1240,900),(1200,905),(1160,935),(1135,900),(1118,850)]], scale=LS * K * 1.05)
iriL = Piece(PEACE, 1920, [disc(1163, 668, 9, 1, .02, 16)], scale=LS * K * 1.6); iriR = Piece(PEACE, 1920, [disc(1225, 671, 9, 2, .02, 16)], scale=LS * K * 1.6)
SOCK = [[(1149,669),(1156,659),(1165,656),(1174,660),(1179,670),(1170,679),(1158,679)], [(1211,672),(1217,662),(1226,658),(1235,662),(1240,671),(1232,680),(1220,681)]]
SOCKET = [Piece(np.ones_like(PEACE) * np.float32([.70, .61, .42]), 1920, [q], scale=LS * K * 1.6) for q in SOCK]
FOOT = (1172, 1132); PAGE = np.array([398., 1232.]) * K                                  # where he sits
front = MK([(538,1170),(546,1150),(556,1138),(566,1138),(575,1146),(575,1158),(590,1160),(610,1155),(628,1140),(660,1150),(690,1150),(790,1150),(790,1275),(552,1284),(550,1250),(556,1215),(545,1200)],
           [(264,1160),(262,1135),(275,1124),(288,1130),(294,1142),(310,1145),(316,1175),(345,1205),(366,1225),(355,1240),(320,1252),(300,1250),(200,1290),(180,1290),(180,1200),(230,1150)])
groundshade = MK([(400,1236),(470,1240),(560,1244),(640,1240),(600,1252),(470,1254),(392,1246)])


def look(i):
    """Where the light is. It holds, trembles, and darts."""
    A, B, C, D = np.array([452., 1268.]), np.array([735., 1112.]), np.array([255., 1108.]), None
    q = i % N; wob = lambda a: np.array([a * np.sin(q * 2.4), a * .4 * np.cos(q * 1.7)])
    if q < 6: return A + wob(9), "floor"
    if q < 8: return A + (B - A) * (q - 5) / 3, "floor"
    if q < 15: return B + wob(10), "floor"
    if q < 18: return B + (C - B) * (q - 14) / 4, "floor"
    if q < 25: return C + wob(9), "floor"
    if q < 27: return C + (np.array([398., 1010.]) - C) * (q - 24) / 3, "floor"
    if q < 33: return None, "nose"
    return A + wob(7) + np.array([0, 0.]), "floor"


def frame(i):
    q = i % N; t = TAU * i / N
    tick = lambda n, d: d * (np.floor(i / N * n + 1e-6) + float(ease(((i / N * n + 1e-6) % 1) * 1.6)))      # the gears catch, turn, catch
    turn = [tick(6, 1), tick(6, -1), tick(6, 1), tick(6, -1), tick(6, 1)]
    turn = [a * 15 / 15 for a in turn]
    d, qpsi = coffers([a if (abs(a) < 1e9) else 0 for a in turn])
    c = room * (1 - dome[..., None]) + d * dome[..., None]
    shut = bump(q, 32, 34, 37, 39)
    # the people have noticed something
    n2 = [(x * K, y * K, a * K, b * K, 0, 0, dg * np.sin(2 * t + x)) for x, y, a, b, dg in [(350,1130,30,60,2.4),(400,1130,30,60,-2.4),(845,1080,25,45,3),(735,1080,18,40,4),(765,1080,18,40,-4),(655,1080,30,40,2.5),(690,1080,20,40,-3),(820,1190,35,55,2.5),(872,1180,30,55,-2.5),(250,1190,50,60,2.0),(290,1160,28,40,-3),(300,960,24,50,2.0),(905,1190,35,55,2.5)]]
    c = r.bend(c, *r.field(sh, n2))
    # the big sleeping shaft of light on the wall leans with the eye
    P, kind = look(i)
    nose = kind == "nose"
    L = np.array([430., 1090.]) if nose else P

    # ---- eye
    o = skyw.copy(); dx = int(round(26 * np.sin(t)))
    o = np.roll(o, dx, 1)
    g = np.clip(np.array([(L[0] - 560) / 300 * 46, 6 + (L[1] - 1110) / 160 * 6]), [-50, -8], [50, 12])
    if nose: g = np.array([-22, 8]) + np.random.default_rng(i).normal(0, 1.2, 2)
    wide = 1.0 + (.12 if q in (6, 7, 15, 16, 25, 26) else 0)
    if r.DUMP: g = np.array([10 * np.sin(t), 4.])
    r.POS[q] = [float((OC + g)[0] * K - 8), float((OC + g)[1] * K - 8), .36 * K]
    iris.put(o, w.matrix((672, 935), (OC + g) * K, .36 * K * wide, angle=8 * np.sin(t)))
    close = shut if shut > 0 else (.45 if q in (12, 22) else 0)
    if close > 0 and not r.DUMP:
        th = np.linspace(np.pi, TAU, 25); up = [(OC[0] + 101 * np.cos(a), OC[1] + 52 * np.sin(a)) for a in th]
        low = [(OC[0] + 101 * np.cos(a), OC[1] - 50 * np.sin(a) * (2 * close - .86)) for a in th[::-1]]
        w.over(o, lidtex, MK(up + low))
        if close > .9:
            for a in np.linspace(.12, .88, 15):                # lashes: the timbers of the rim itself
                x = OC[0] - 92 + 184 * a; y = OC[1] + 42 * np.sqrt(max(0, 1 - ((x - OC[0]) / 92) ** 2)) - 3
                w.over(o, np.ones_like(o) * np.float32([.10, .07, .05]), MK([(x - 1.5, y - 5), (x + 1.5, y - 5), (x + (x - OC[0]) * .05 + .8, y + 9), (x + (x - OC[0]) * .05 - .8, y + 9)]))
    w.over(c, o, sky_m); rim.put(c, np.float64([[K, 0, 0], [0, K, 0]]), tint=(1 - .6 * shut,) * 3)

    # ---- light
    amt = 1 - shut
    if not nose:
        spot = MK(disc(0, 0, 1, 9, .03, 22) * [40, 15] + P)
        c += (np.clip(c * np.float32([1.32, 1.27, 1.10]) + .04, 0, 1) - c) * (spot * amt)[..., None]

    # ---- night, for as long as a blink
    if shut > 0:
        dk = c * np.float32([.30, .38, .56])
        fr = (qpsi % 1) - .5; fs = ess - ring
        lampm = ((np.abs(fr) < .20) & (np.abs(fs) < .19)).astype(np.float32) * (dome > .9)
        lampm = cv2.GaussianBlur(lampm, (0, 0), .7)
        gold = np.clip(np.float32([1.0, .80, .36]) * (.80 + .30 * detail.mean(-1, keepdims=True)), 0, 1)
        flick = .75 + .25 * np.sin(np.floor(qpsi) * 9.1 + ring * 5 + i * 2.2)
        dk = dk * (1 - (lampm * flick)[..., None]) + gold * (lampm * flick)[..., None]
        c = c * (1 - shut) + dk * shut; c = c.astype(np.float32)

    # ---- the cat
    people = c.copy()
    amb = tuple(np.float32([.97, .98, 1.0]) * (1 - shut) + np.float32([.36, .42, .58]) * shut)
    breath = .012 * np.sin(t * 2)
    BM = w.matrix(FOOT, PAGE, LS * K); BM[:, 1] *= 1; Z = np.diag([1, 1 + breath]); BM = np.column_stack([Z @ BM[:, :2], PAGE - Z @ BM[:, :2] @ np.array(FOOT, float)])
    tailM = lambda a: _rot(BM, (1432, 1098), a)
    tail.put(c, tailM(9 * np.sin(t * 3)), tint=amb)
    body.put(c, BM, tint=amb)
    tail.put(c, tailM(9 * np.sin(t * 3)), tint=amb)
    # the paw: raised as the dark comes, down on the light as it goes
    lift = bump(q, 29, 33, 37, 38); slap = bump(q, 37.4, 38, 41, 42.5)
    leg.put(c, _rot(BM, (1215, 930), -26 * lift + 4 * slap), tint=amb)
    CHIN.put(c, BM, tint=amb)
    hd = np.clip((L[0] - 440) / 300, -1, 1); dy = np.clip((L[1] - 1150) / 130, -1, 1)
    prev = look(i - 1)[0]; prev = np.array([430., 1090.]) if prev is None else prev
    hl = np.clip((prev[0] - 440) / 300, -1, 1); hd = .5 * hd + .5 * hl
    H = _rot(BM, (1215, 800), -11 * hd + (5 * np.sin(q * 2.0) if nose else 0)); H = H.copy(); H[:, 2] += np.array([15 * hd, 9 * dy + 4 * abs(np.sin(t * 4))]) * K
    headp.put(c, H, tint=amb)
    e = np.array([hd * 5.5, dy * 3.5])
    glow = tuple(np.float32(amb) * (1 - shut) + np.float32([1.3, 1.15, .7]) * shut)
    for n_, (S, I, cen) in enumerate(zip(SOCKET, (iriL, iriR), ((1163, 668), (1225, 671)))):
        S.put(c, H, tint=glow)
        off = np.array([6.5, 5.0]) * (1, -1)[n_] * np.array([1, 0]) + [0, 4.5] if nose else e
        clip = MK(w.send(H, SOCK[n_]) / K)
        I.put(c, w.matrix(cen, w.send(H, [np.array(cen) + off])[0], LS * K * 1.08), clip, tint=amb if shut < .5 else (.35, .35, .35))
    if nose:
        ns = w.send(H, [(1180, 728)])[0] / K; wb = np.random.default_rng(i + 50).normal(0, 1.5, 2)
        sp = MK(disc(ns[0] + wb[0], ns[1] + wb[1], 17, 9, .03, 20)); c += (np.clip(c * np.float32([1.6, 1.5, 1.3]) + .07, 0, 1) - c) * (sp * amt)[..., None]
    if slap > .4:                       # caught, for one pose
        pass
    w.over(c, people, front)
    return r.lamp(i, c)[8:-8, 8:-8]


def _rot(M, about, deg):
    """Turn a piece about one of its own points (a brad through the paper)."""
    p = M[:, :2] @ np.array(about, float) + M[:, 2]; t = np.deg2rad(-deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = R @ M[:, :2]; return np.column_stack([A, p - A @ np.array(about, float)])


if __name__ == "__main__":
    r.go(frame, face=8)
