"""EVERYTHING IS INSIDE SOMETHING ELSE.
One fall, twenty seconds, no bottom: through the hole where the moon was cut out, into the village; through the eye in the window
into the temple; through the eye in the roof into the jungle; through the moon on the line, home, where he has just come in."""
import json
import lab
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import TAU, Piece, ease, span
from lab.world import disc

# father's top hat, traced in w_parlor at 1920 wide
HAT = [(228,228),(240,222),(260,212),(272,208),(290,205.5),(320,206),(340,208),(352,214),(360,221),(364.5,228),(364,250),(363,270),
       (362,284),(368,277),(376,270),(384,269),(391,273),(394,280),(392,290),(386,299),(378,304),(366,312),(358,315),(357,309),
       (345,306),(320,306),(290,305),(268,301),(250,294),(238,289),(234,276),(227,262),(225,245)]

S_ = 1440; NN = 160
F = lab.POSES
NAMES = ["1-moon-comes-home", "2-pulls-the-night-over", "3-the-roof-plays-with-the-cat", "4-something-big-on-the-line"]
PIC = [[cv2.imread(str(F / n / f"{j:02d}.jpg"))[..., ::-1] for j in range(40)] for n in NAMES]
POS = [json.loads((F / n / "pos.json").read_text()) for n in NAMES]
HW = [p[0].shape[:2] for p in PIC]
OFF = [32, -33, -95 + 22, -135]                       # what each world is doing when we fall through it
pyr = {}


def picture(x, q, k):
    """The pose at about the size it is needed."""
    lv = 0
    while k < .5 and lv < 7: k *= 2; lv += 1
    key = (x, q, lv)
    if key not in pyr:
        im = PIC[x][q]
        for _ in range(lv): im = cv2.resize(im, (max(4, im.shape[1] // 2), max(4, im.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        pyr[key] = im
    return pyr[key]


def place(c, x, q, M, clip=None):
    k = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    im = picture(x, q, k); h, wd = HW[x]
    Q = np.array([[0, 0], [wd, 0], [wd, h], [0, h]], float) @ M[:, :2].T + M[:, 2]
    x0, y0 = np.maximum(np.floor(Q.min(0)), 0).astype(int); x1, y1 = np.minimum(np.ceil(Q.max(0)), S_).astype(int)
    if x1 - x0 < 1 or y1 - y0 < 1: return
    A = M.copy(); A[:, 0] *= wd / im.shape[1]; A[:, 1] *= h / im.shape[0]; A[:, 2] -= [x0, y0]
    L = cv2.warpAffine(im, A, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255
    if k > 2.2: soft = min(1, (k - 2.2) / 5); L = L * (1 + soft * (PAPER[y0:y1, x0:x1] - 1) * 1.6 + soft * .07 * TOOTH[y0:y1, x0:x1])    # past its own grain, a print shows the paper's
    if clip is None: c[y0:y1, x0:x1] = L
    else: w.over(c[y0:y1, x0:x1], L, clip[y0:y1, x0:x1])


# ---- doorways, kept sharp at any size: cut fresh from the scans
eye = kit.load(kit.CUT / "eyeface.png"); EY = w.tone(eye[..., :3], (1.0, .92, .80)); EYR = w.tone(eye[..., :3], (1.0, .95, .86), black=.02); IR = np.array([672., 935.])
LIDS = [(425,950),(500,895),(580,860),(672,848),(760,862),(850,905),(928,950),(850,990),(760,1010),(672,1015),(580,1005),(500,980)]
CORNEA = disc(672, 935, 91, 5, .008, 40)
MOON = w.tone(w.src("moonprint"), (1.05 * 1.12, .97 * 1.12, .72 * 1.1), black=.30, white=1.15)
HATS = w.tone(w.src("w_parlor"), (1, 1, 1.05), black=.02)
FACEB = [(120,60),(1300,60),(1300,1300),(700,1300),(120,1000)]


def scan(c, rgb, ref, polys, M, clip=None):
    """A trace laid straight from the scan, with its edge cut at the size of the page."""
    Q = np.vstack([w.send(M, p) for p in polys]); x0, y0 = np.maximum(np.floor(Q.min(0)) - 1, 0).astype(int); x1, y1 = np.minimum(np.ceil(Q.max(0)) + 2, S_).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2: return
    A = M.copy(); A[:, 2] -= [x0, y0]
    L = w.lay(rgb, ref, A, (int(y1 - y0), int(x1 - x0)))
    m = w.mask((int(y1 - y0), int(x1 - x0)), *[w.send(A, p) for p in polys])
    if clip is not None: m = m * clip[y0:y1, x0:x1]
    z = float(np.sqrt(abs(np.linalg.det(M[:, :2])))) * ref / rgb.shape[1]
    if z > 1.8: soft = min(1, (z - 1.8) / 4); L = L * (1 + soft * (PAPER[y0:y1, x0:x1] - 1) * 1.6 + soft * .07 * TOOTH[y0:y1, x0:x1])
    w.over(c[y0:y1, x0:x1], np.clip(L, 0, 1).astype(np.float32), m)


_p = kit.load(kit.SURF / 'paper001.jpg')[..., :3].mean(-1); _p = cv2.resize(_p, (S_, S_), interpolation=cv2.INTER_AREA); _p = _p - cv2.GaussianBlur(_p, (0, 0), 12)
PAPER = (1 + np.clip(_p / (_p.std() * 3), -1, 1) * .10)[..., None].astype(np.float32)
TOOTH = np.random.default_rng(2).normal(0, 1, (S_ // 2, S_ // 2)).astype(np.float32); TOOTH = cv2.GaussianBlur(cv2.resize(TOOTH, (S_, S_), interpolation=cv2.INTER_CUBIC), (0, 0), .8)[..., None]

# how much of each world shows through its doorway: a circle that also holds the NEXT doorway
SEEN = [(np.array([960., 716.]), 712.), (np.array([800., 766.]), 762.), (np.array([700., 698.]), 688.), (np.array([954., 761.]), 756.)]
# doorway: (centre in the world's own pixels, radius, child scale)
def door(x, q):
    if x == 0: return np.array([987., 366.]), 54.5, 54.5 / SEEN[1][1]
    if x == 1: return np.array([297., 1153.]), .088 * 82, .088 * 82 / SEEN[2][1]
    if x == 2: px, py, k = POS[2][str(q)]; return np.array([px, py]), k * 82, k * 82 / SEEN[3][1]
    px, py, a = POS[3][str(q)]; return np.array([px - 6, py - 6]), 104., 104. / SEEN[0][1]


FRAME0 = [a for a, _ in SEEN]
K0 = [S_ / 2 / b for _, b in SEEN]
Z = [np.log(K0[(x + 1) % 4] / (door(x, 20)[2] * K0[x])) for x in range(4)]      # how much falling each world takes
CUM = np.concatenate([[0], np.cumsum(Z)]) / sum(Z) * NN
print("poses per world", np.round(np.diff(CUM), 1), " fall per pose x%.3f" % np.exp(sum(Z) / NN))


def lq(x, g): return int((g + OFF[x]) % 40)


def child(x, g):
    """world x+1 -> world x"""
    P, _, s = door(x, lq(x, g)); y = (x + 1) % 4; tw = np.deg2rad([0, 0, 0, 0][x])
    A = s * np.eye(2); return np.column_stack([A, P - A @ FRAME0[y]])


def mul(A, B): return np.column_stack([A[:, :2] @ B[:, :2], A[:, :2] @ B[:, 2] + A[:, 2]])
def inverse(A): I = np.linalg.inv(A[:, :2]); return np.column_stack([I, -I @ A[:, 2]])


def view(g):
    x = int(np.searchsorted(CUM, g, side="right") - 1); x = min(x, 3); u = (g - CUM[x]) / (CUM[x + 1] - CUM[x])
    k = K0[x] * np.exp(Z[x] * u); P = door(x, lq(x, g))[0]
    if x == 3:                                                  # wait where the moon will be; let him bring it to us
        rest = np.mean([POS[3][str(j)][:2] for j in range(19, 27)], 0) - 6; P = rest + (P - rest) * ease((u - .50) / .35)
    e = ease(min(1, u * 1.25)); d = K0[x] * (P - FRAME0[x]) * (1 - e)
    M = np.column_stack([k * np.eye(2), np.array([S_ / 2, S_ / 2]) + d - k * P])
    return x, u, M


def paint(c, x, g, M, depth):
    q = lq(x, g); k = np.sqrt(abs(np.linalg.det(M[:, :2]))); P, rad, s = door(x, q); y = (x + 1) % 4
    place(c, x, q, M)
    R = rad * k                                                  # doorway radius on the page
    if R < 1.2 or depth > 3: return
    C = M[:, :2] @ P + M[:, 2]; sub = mul(M, child(x, g)); grow = lambda a, b: float(ease((np.log(R) - np.log(a)) / (np.log(b) - np.log(a))))
    hole = np.zeros((S_, S_), np.float32)
    big = R > S_ * 1.1
    at_ = lambda poly: w.mask((S_, S_), np.clip(np.float32(poly), -20000, 20000))
    if x == 0:
        ang = disc(0, 0, 1, 3)
        if not big: w.over(c, np.ones_like(c) * np.float32([.86, .80, .64]), at_(ang * R * 1.045 + C + [-.035 * R, -.035 * R]))
        hole = at_(ang * R + C)
        inside(c, y, g, sub, depth, hole)
    elif x in (1, 2):
        kk = R / 82; E = w.matrix(IR, C, kk)
        if x == 1:
            win = at_(np.float64([(265,1124),(328,1126),(326,1182),(264,1181)]) @ M[:, :2].T + M[:, 2])
            if R > 3 and not big:
                scan(c, EY, 1467, [FACEB], E, win); lids = at_(w.send(E, LIDS)) * win
                w.over(c, np.ones_like(c) * np.float32([.86, .85, .78]) * PAPER, lids)
            else: lids = np.ones((S_, S_), np.float32)
        else: lids = np.ones((S_, S_), np.float32)
        wide = (.36 + .64 * grow(16, 230))                       # the pupil opens for us
        if R > 3: scan(c, EY if x == 1 else EYR, 1467, [CORNEA], E, lids)
        ang = disc(0, 0, 1, 8, .02, 34)
        hole = at_(ang * R * wide + C) * np.maximum(lids, grow(60, 300))
        w.over(c, np.zeros_like(c) + np.float32([.03, .03, .04]), at_(ang * R * min(1, wide * 1.06) + C) * np.maximum(lids, grow(60, 300)))
        if R > 500: c *= 1 - (1 - np.float32([.03, .03, .04])) * grow(500, 1050)              # and closes round us
        inside(c, y, g, sub, depth, hole, dim=grow(8, 60))
    else:
        a = POS[3][str(q)][2]; B = w.matrix((803, 968), C, R / 652, angle=a)
        full = at_(w.send(B, disc(803, 968, 652, 7)))
        if not big: scan(c, MOON, 1625, [disc(803, 968, 652, 7)], B)
        v = grow(R0[0], R0[1])                                   # he wanes, and it is not dark behind him
        if v > 0:
            yy = np.linspace(-1, 1, 21); xt = np.cos(np.pi * v) * np.sqrt(1 - yy ** 2) * 1.03
            poly = [(C[0] + R * a_, C[1] + R * 1.03 * b_) for a_, b_ in zip(xt, yy)] + [(C[0] + 2 * R, C[1] + 1.2 * R), (C[0] + 2 * R, C[1] - 1.2 * R)]
            inside(c, y, g, sub, depth, full * at_(poly))
        if R < S_ * 1.6: scan(c, HATS, 1920, [HAT], w.matrix((303, 357), C, R / 86, angle=a))


R0 = (125, 420)


def inside(c, y, g, M, depth, hole, dim=1.0):
    if hole.max() <= 0: return
    ys, xs = np.nonzero(hole > .002)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    t = np.zeros_like(c); paint(t, y, g, M, depth + 1)
    if dim < 1: t *= dim
    w.over(c[y0:y1, x0:x1], t[y0:y1, x0:x1], hole[y0:y1, x0:x1])


def frame(g):
    x, u, M = view(g)
    c = np.zeros((S_, S_, 3), np.float32)
    if u < .66:                                                 # the world we came through is still a ring around us
        z = (x - 1) % 4; gg = g
        paint_ring = mul(M, inverse(child(z, gg)))
        paint(c, z, gg, paint_ring, 2)
    else: paint(c, x, g, M, 0)
    return r.lamp(g, c, n=NN)


if __name__ == "__main__":
    r.go(frame, face=84, n=NN, threads=6)
