"""SOMEBODY PULLS THE NIGHT OVER, moving.
She tugs; the star runs outward patch by patch; the houses under it breathe in their sleep, smoke quilt flowers,
and something very large swims past behind all their windows."""
import cv2, numpy as np
from lab import kit, world as w, reel as r, star
from lab.reel import N, TAU, Piece, at, bump, ease, jit, span
import still as S
from lab.world import disc

R = 1920
town = w.world("w_village", R); sh = town.shape
MK = lambda *p: w.mask(sh, *p)
YY, XX = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float32)
land = MK(S.SKYLINE + [(1920, 1540), (0, 1540)])
box = S.box
WIN = dict(S.WIN, m1=box(1107,871,1137,914), m2=box(1163,873,1193,914), m3=box(1106,938,1137,1000), m4=box(1163,938,1192,999), m5=box(1146,829,1174,854),
           n1=box(1122,1198,1152,1262), n2=box(1169,1198,1199,1262), n3=box(1240,1200,1270,1258), n4=box(1298,1200,1329,1258), n5=box(1154,1146,1178,1179))
DARK = {"a5", "g3", "h2", "i2", "c3", "door", "d3"}

# ---- cloth
qs = cv2.resize(w.tone(w.src("starquilt"), (1.0, 0.98, 0.95), black=0.02, white=1.06), (1400, 1400), interpolation=cv2.INTER_AREA)
quilts = [star.shifted(qs, s) for s in range(12)]
M0 = w.matrix((500, 500), (548, 356), 1.26, angle=-3)
lining = w.lay(qs, 1000, w.matrix((864, 112), (1224, 250), 2.4, angle=-3), sh)

# ---- the country at night, whole
fibre = w.lay(kit.load(kit.SURF / "paper001.jpg")[..., :3], R, w.matrix((0, 0), (0, 0), 1.0), sh, cv2.BORDER_REFLECT).mean(-1, keepdims=True)
fibre = 1 + (fibre - fibre.mean()) * 1.2
night = np.clip(town * np.float32([.40, .53, .76]) * fibre + .015, 0, 1).astype(np.float32)
lum = w.lay(w.src("orange"), R, w.matrix((0, 0), (0, 0), 1.0), sh, cv2.BORDER_REFLECT).mean(-1, keepdims=True)
lamp = np.clip(np.float32([1.0, .80, .36]) * (.86 + .28 * lum), 0, 1).astype(np.float32)
g = np.random.default_rng(4)
panes = {k: MK(np.float32(p) + g.normal(0, .8, (len(p), 2))) for k, p in WIN.items() if k not in DARK}
midx = {k: float(np.mean([q[0] for q in WIN[k]])) for k in panes}; midy = {k: float(np.mean([q[1] for q in WIN[k]])) for k in panes}
phase = {k: g.uniform() for k in panes}

warm = dict(mult=(1.0, 0.90, 0.74), black=0.06, white=1.0)
def head(name, win, height, dy, tone=warm):
    im = kit.load(kit.CUT / f"{name}.png"); P = r.cutout(name, height * im.shape[1] / im.shape[0], tone)
    q = np.float32(WIN[win]); return P, win, np.array([(q[:, 0].min() + q[:, 0].max()) / 2, q[:, 1].max() + dy]), height
heads = [head("h_startled", "a2", 66, -26), head("h_eyeroll", "a3", 58, -22), head("h_grump", "b3", 46, -20), head("h_doze", "b5", 36, -14), head("h_tongue", "c2", 42, -17),
         head("h_snoot", "f1", 46, -20), head("h_fang", "h4", 40, -16), head("h_grump", "h6", 46, -20), head("h_shout", "m3", 48, -22), head("h_startled", "n2", 48, -21), head("h_scream", "f3", 46, -20)]
man = r.cutout("profile", 62 * .93); pot = r.cutout("teapot", 30)
eye = kit.load(kit.CUT / "eyeface.png"); EY = w.tone(eye[..., :3], (1.0, .92, .80)); IR = (672, 935)
LIDS = [(425,950),(500,895),(580,860),(672,848),(760,862),(850,905),(928,950),(850,990),(760,1010),(672,1015),(580,1005),(500,980)]
face = Piece(EY, 1467, [[(120,60),(1300,60),(1300,1300),(700,1300),(120,1000)]], scale=.09)
white = Piece(np.ones_like(EY) * np.float32([.86, .85, .78]), 1467, [LIDS], scale=.12)
iris = Piece(EY, 1467, [disc(672, 935, 90, 5, .01, 26)], scale=.12)
lid = Piece(EY, 1467, [[(430,770),(560,720),(700,705),(840,740),(930,830),(850,850),(672,842),(500,850)]], scale=.2)
whale = r.cutout("carp", 620, dict(mult=(1.0, .86, .55), black=.02)); minnow = r.cutout("tang", 210, dict(mult=(1.0, .88, .6)))


def bloom(cx, cy, rad):
    k = 2.6; im = w.src("starquilt"); f = im.shape[1] / 1000
    a = im[int((cy - rad) * f):int((cy + rad) * f), int((cx - rad) * f):int((cx + rad) * f)]
    u = cv2.GaussianBlur(((cv2.GaussianBlur(a, (0, 0), 1.5)[..., 0] > .43).astype(np.float32)), (0, 0), 1.6)
    n, lab, st, _ = cv2.connectedComponentsWithStats((u > .5).astype(np.uint8)); keep = lab == 1 + st[1:, 4].argmax()
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))).astype(np.float32)
    return Piece(a, rad * 2, [], alpha=cv2.GaussianBlur(keep, (0, 0), 1), scale=k)
blooms = [bloom(248.5, 256.5, 23), bloom(494, 259, 22), bloom(495.5, 190, 23)]
stacks = [(347, 676), (422, 676), (233, 872), (692, 852), (935, 730), (1075, 729), (800, 1062), (727, 1058), (150, 630), (525, 630)]

# ---- whoever it is
lady = w.tone(w.src("ruff_lady"), (1.03, 1.0, 0.95), black=0.03, white=1.04)
arm = Piece(lady, 1000, [S.SLEEVE, S.HAND], scale=1.22)
fam = w.tone(w.src("fam_chair"), (1.0, 0.95, 0.85), black=0.05, white=0.98)
MF = w.matrix((180, 466), (1268, 1428), 0.50)
who = np.clip(MK(w.send(MF, S.TRIO)) - MK(w.send(MF, S.ELBOW_L)) - MK(w.send(MF, S.ELBOW_R)), 0, 1)
who *= 1 - MK([(1150,1434),(1250,1433),(1272,1430),(1297,1426),(1340,1427),(1400,1420),(1400,1500),(1150,1500)])
who *= 1 - np.clip((.30 - town.mean(-1)) / .07, 0, 1) * MK(box(1150, 1392, 1400, 1450))
people = w.lay(fam, 400, MF, sh)
negative = np.clip((1.02 - people.mean(-1, keepdims=True)) ** 1.25 * np.float32([.78, .92, 1.08]), 0, 1).astype(np.float32)

EDGE = [(1118,440),(1132,560),(1112,690),(1120,790),(1093,900),(1096,1010),(1062,1130),(1066,1250),(1030,1370),(1036,1470),(1015,1540)]
HOUSE = [(332,1200,190,150), (780,1190,160,120), (270,980,150,95), (655,960,120,100), (1000,900,190,160), (400,780,125,95), (190,665,85,42), (525,665,80,48), (775,655,85,45), (945,590,55,40), (240,570,45,35), (355,580,48,38)]


def pull(i):
    q = i % N
    if q < 5: return -.10 * np.sin(np.pi * q / 5)            # takes a better grip
    if q < 11: return float(ease((q - 5) / 6)) * 1.04
    if q < 21: return 1.0 + .035 * np.sin((q - 11) * 1.9)
    return 1 - float(ease((q - 21) / 19)) ** .9


def frame(i):
    p = i / N; t = TAU * p; P = pull(i)
    late = pull(i - 1) * .5 + pull(i - 2) * .5
    c = town.copy()
    # cloth: held at the left, dragged at the right
    st = 1 + 165 * P / 1118
    A = np.vstack([M0, [0, 0, 1]]); A = (np.diag([st, 1, 1]) @ A)[:2]
    q = w.lay(quilts[(i * 12 // N) % 12], 1000, A, sh)
    qm = MK(w.send(A, S.QUILT))
    amp = 3 + 9 * abs(pull(i + 1) - pull(i - 1)) * 2
    rp = np.sin(XX / 74 + YY / 210 - 2 * t * 2)
    ox, oy = amp * .5 * rp * (XX / 1100), amp * np.sin(XX / 58 - 2 * t * 2) * np.clip(1.1 - XX / 1500, 0, 1)
    q = cv2.remap(q, (XX - ox).astype(np.float32), (YY - oy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    qm = cv2.remap(qm, (XX - ox).astype(np.float32), YY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = q * (1 + .10 * rp[..., None] * min(1, amp / 9))
    w.over(c, q, qm * (1 - land))
    # its darkness, a torn sheet that follows a moment late
    g = np.random.default_rng(90 + i // 2)
    E = [(x + (150 + 190 * (k / 10) ** 1.2) * (P * (1 - k / 10) + late * k / 10) + g.normal(0, 2.0), y) for k, (x, y) in enumerate(EDGE)]
    shade = MK([(0, 440)] + E + [(0, 1540)]) 
    w.over(c, night, shade * land)
    # lamps
    lit = np.zeros(sh[:2], np.float32)
    for k, m in panes.items():
        x, y = midx[k], midy[k]
        if x > np.interp(y, [e[1] for e in E], [e[0] for e in E]) - 14: continue
        if phase[k] > .74 and (i / N + phase[k] * 7) % 1 < .30: continue       # somebody forgot something and went back
        lit = np.maximum(lit, m)
    w.over(c, lamp, lit)
    # the large thing, seen only through the windows
    not_portrait = lit
    s = (i / N * 2150) - 330
    fishes = c.copy()
    whale.put(fishes, at(whale, (s, 985 + 16 * np.sin(t * 2)), 1, 3 * np.sin(t * 2), sx=1 + .03 * np.sin(t * 5)))
    minnow.put(fishes, at(minnow, ((1500 - i / N * 1900) % 1900 - 250, 1212 + 10 * np.sin(t * 3)), 1, 0, sx=-1))
    minnow.put(fishes, at(minnow, ((i / N * 1700 + 700) % 1700 - 150, 690 + 8 * np.sin(t * 3)), .8, 0, sx=1))
    w.over(c, fishes, lit)
    # residents
    for n, (H, k, pos, hgt) in enumerate(heads):
        on = bump((i + n * 7) % N, 2, 5, 25 + (n % 4) * 2, 29 + (n % 4) * 2) if n not in (0,) else 1
        if P > .8 and i % N < 20: on = 1                          # the tug wakes everybody
        j = jit(i, n, .6); look = np.sign(np.sin(t * 2 + n * 1.3))
        H.put(c, at(H, pos + [4 * np.sin(t + n) + j[0], hgt * (1 - on) * 1.1 - 2 * abs(np.sin(t * 2 + n)) + j[1]], 1, 7 * np.sin(t * 2 + n) + j[2], sx=look if n % 3 else 1), lit * (np.abs(XX - pos[0]) < 60))
    x0, y0 = 293, 1241; turn = np.cos(t + .4)
    man.put(c, at(man, (x0 - 4 + 5 * np.sin(t), y0 + 4), 1, 3 * np.sin(t * 3), sx=np.sign(turn) * max(.35, min(1, abs(turn) * 2.2))), panes["a4"])
    pot.put(c, at(pot, (735, 1246 - 7 * abs(np.sin(t * 4))), 1, 12 * np.sin(t * 4)), panes["g5"] * (lit > 0))
    k = .088; o = np.array([297., 1153.]); mm = panes["a1"]
    face.put(c, w.matrix(IR, o, k), mm); white.put(c, w.matrix(IR, o, k), mm)
    lk = np.array([95 * np.sin(t * 2 + .5), 10 * np.sin(t * 3)]) * k if not (4 < i % N < 20) else np.array([100, -22]) * k     # it watches the hand
    iris.put(c, w.matrix(IR, o + lk, k * (1.0 if not 9 < i % N < 14 else 1.12)), mm * MK(w.send(w.matrix(IR, o, k), LIDS)))
    if i % N in (22, 23, 24, 34):
        z = k * (2.2 if i % N in (23, 34) else 1.35); Z = np.diag([k * 1.03, z]); lid.put(c, np.column_stack([Z, o - Z @ np.array([672., 706.]) - [0, 215 * k]]), mm)

    # asleep: every house breathes in its own time
    nud = [(cx, cy, rx * 1.05, ry * 1.1, 0, -3.0 * np.sin(t * 2 + n * .9), .8 * np.sin(t + n), .030 * np.sin(t * 2 + n * .9), .055 * np.sin(t * 2 + n * .9)) for n, (cx, cy, rx, ry) in enumerate(HOUSE) if not (r.DUMP and n in (0, 2))]
    nud += [(1365, 700, 95, 300, 5 * np.sin(t), 0, 1.6 * np.sin(t * 2), .02 * np.sin(t * 2), .03 * np.sin(t * 2)), (1630, 780, 170, 150, 0, 0, 0, .008 * np.sin(t), .012 * np.sin(t)),
            (120, 830, 60, 70, 0, 0, 5 * np.sin(t * 2)), (785, 860, 50, 70, 0, 0, 5 * np.sin(t * 2 + 1)), (1700, 1240, 60, 90, 0, 0, 4 * np.sin(t * 2)), (1785, 1240, 60, 90, 0, 0, -4 * np.sin(t * 2))]
    c = r.bend(c, *r.field(sh, nud))

    # smoke
    for n, (x, y) in enumerate(stacks):
        for m in range(3):
            a = ((i + n * 5.3 + m * N / 3) % N) / N
            pos = (x + 16 * np.sin(a * 7 + n) * a + 34 * a * a, y - 8 - 205 * a)
            z = (.18 + .95 * a ** .8) * min(1, (1 - a) / .16)
            if z > .06: blooms[(n + m) % 3].put(c, at(blooms[(n + m) % 3], pos, z * (1.0 if y > 700 else .72), 200 * a * (-1) ** n + n * 40), tint=(.93, .95, 1.0))

    # those who wait outside for it; what the dark touches turns over, like a photograph
    w.over(c, people, who); w.over(c, negative, who * shade)

    # the hand
    j = jit(i, 99, .7)
    M = w.matrix((150, 1130), (1090 + 165 * P + j[0], 292 - 14 * P + j[1]), 1.22, angle=13 - 3 * P + 1.0 * np.sin(t * 3))
    arm.put(c, M)
    lin = cv2.warpAffine(lining, np.float32([[1, 0, 165 * P], [0, 1, -14 * P]]), (sh[1], sh[0]), borderMode=cv2.BORDER_REFLECT)
    cloth = lin.copy()
    T = lambda pts: [(x - (0 if x > 175 else (175 - x) * .35 * max(P, 0)), y) for x, y in pts]
    for cr in S.CREASES: cloth *= 1 - (.30 + .2 * max(P, 0)) * MK(w.send(M, cr))[..., None]
    w.over(c, cloth, MK(w.send(M, T(S.TUFT))))
    w.over(c, np.float32([.80, .72, .36]) * (.8 + .5 * lin.mean(-1, keepdims=True)), MK(w.send(M, T(S.HEM))))
    return r.lamp(i, c)


if __name__ == "__main__":
    r.go(frame, face=20)
