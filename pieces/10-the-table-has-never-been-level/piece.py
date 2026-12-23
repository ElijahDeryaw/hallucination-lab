"""THE TABLE HAS NEVER BEEN LEVEL.
World: Paul Cezanne, Still Life with Milk Jug and Fruit, c. 1900 (NGA, CC0), whole.
What happens: the far orange rolls off the end. A moment later it comes in at the other side and knocks everyone along one place."""
import cv2, numpy as np
from lab import world as w, reel as r
from lab.reel import N

R = 1700
art = w.world("w_cezanne", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
MK = lambda *p: w.mask(sh, *p)
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
st = lambda x, a, b: r.ease((x - a) / (b - a))
take = lambda x, y: cv2.remap(art, np.broadcast_to(x, (H, W)).astype(np.float32), np.broadcast_to(y, (H, W)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# ---- traced on the grid, with his blue outlines, because the outline is half the orange
A = [(143,750),(150,715),(170,690),(200,664),(240,650),(280,652),(320,668),(350,695),(370,730),(378,765),(374,805),(350,845),(310,868),(258,875),(205,862),(165,835),(148,800)]
O = [(345,812),(352,770),(375,735),(410,712),(450,700),(500,697),(545,712),(572,745),(583,790),(586,830),(578,870),(558,905),(520,930),(470,938),(430,930),(390,905),(360,870),(347,840)]
F = [(1351,570),(1356,530),(1375,500),(1405,473),(1440,460),(1475,463),(1515,480),(1550,505),(1575,535),(1588,570),(1588,610),(1575,650),(1545,680),(1500,692),(1450,690),(1410,678),(1385,655),(1368,620)]
LEMON = [(115,905),(122,890),(145,880),(155,850),(175,825),(210,805),(255,797),(295,805),(325,830),(342,870),(346,905),(338,940),(315,970),(280,990),(235,995),(195,985),(165,960),(150,937),(130,925)]

# ---- the table with three places empty, made of its own neighbours
fold = lambda x, n: np.abs((x + n) % (2 * n) - n)
bare = art.copy(); GONE = []
def lay(poly, *parts, grow=25, soft=4, keep=0):
    global bare
    im = bare.copy()
    for src, m in parts: im = im * (1 - m[..., None]) + src * m[..., None]
    k = np.clip(G(cv2.dilate(MK(poly), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))), soft), 0, 1)[..., None]; k = k * st(XX, keep, keep + 12)[..., None]; GONE.append(k); bare = bare * (1 - k) + im * k
one = np.ones((H, W), np.float32)
lay(A, (take(fold(XX - 143, 138), YY), one))
lay(O, (take(XX, YY - 100), one), (take(XX, YY + 145), st(YY, 792 + 14 * np.sin((XX - 400) / 60), 806 + 14 * np.sin((XX - 400) / 60))), (take(fold(XX - 143, 138), YY), 1 - st(XX, 384, 392)))
lay(F, (take(XX, YY - 222), one), (take(fold(XX - 1345, 235) + 3, YY + 4), st(YY, 545, 550)), (take(XX, YY + 118), st(YY, 612, 665)), grow=41, soft=9, keep=1338)


# ---- an orange is a ball with somebody painted on each side
class Fruit:
    def __init__(self, poly, patch=None):
        p = np.float32(poly); self.c = p.mean(0) if poly is not A else np.float32([260, 762]); d = p - self.c
        a = np.arctan2(d[:, 1], d[:, 0]); o = np.argsort(a); a, q = a[o], np.hypot(*d.T)[o]
        g = np.linspace(-np.pi, np.pi, 361); rr = np.interp(g, np.r_[a - 2 * np.pi, a, a + 2 * np.pi], np.r_[q, q, q]); self.r = np.convolve(np.r_[rr[-9:-1], rr, rr[1:9]], np.ones(17) / 17, "valid").astype(np.float32)
        S = 180; y, x = (np.mgrid[0:2 * S + 1, 0:2 * S + 1].astype(np.float32) - S) / S; ph = np.arctan2(y, x); k = self.reach(ph)
        self.t = cv2.remap(art, self.c[0] + x * k, self.c[1] + y * k, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if patch is not None:                                             # the part the lemon was hiding comes from the orange next door
            m = G(cv2.remap(cv2.dilate(MK(LEMON), np.ones((9, 9))), self.c[0] + x * k, self.c[1] + y * k, cv2.INTER_LINEAR), 4)[..., None]; self.t = self.t * (1 - m) + patch.t * m
        inside = (np.hypot(x, y) < .93).astype(np.float32); l = self.t.mean(-1); self.l = G(l * inside, 34) / np.maximum(G(inside, 34), .05)
    def reach(self, ph): return np.interp(ph, np.linspace(-np.pi, np.pi, 361), self.r).astype(np.float32)


o_ = Fruit(O); a_ = Fruit(A, o_); f_ = Fruit(F); mean = {}
SEAT = [a_.c, o_.c, f_.c]


def ball(c, p, turn, front, back, k, scale=1.0):
    """front at turn 0, back at an odd number of half turns. k: how far it has become the next one along."""
    px, py = float(p[0]), float(p[1]); m = int(140 * scale) + 4
    x0, x1, y0, y1 = max(0, int(px) - m), min(W, int(px) + m), max(0, int(py) - m), min(H, int(py) + m)
    if x1 - x0 < 2 or y1 - y0 < 2: return
    dx, dy = XX[y0:y1, x0:x1] - px, YY[y0:y1, x0:x1] - py; ph = np.arctan2(dy, dx); q = np.hypot(dx, dy) / ((front.reach(ph) * (1 - k) + back.reach(ph) * k) * scale)
    x, y = q * np.cos(ph), q * np.sin(ph); S = 180; get = lambda t, u, v: cv2.remap(t, (u * S + S).astype(np.float32), (v * S + S).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    z = np.sqrt(np.clip(1 - q * q, 0, 1)); co, si = np.cos(turn), np.sin(turn); u, d = x * co - z * si, x * si + z * co          # it turns under the light, the way a ball does seen from above
    e = st(d, -.42, .42); rot = get(front.t, u * .9, y * .9) * e[..., None] + get(back.t, -u * .9, y * .9) * (1 - e[..., None]); was = get(front.l, u * .9, y * .9) * e + get(back.l, -u * .9, y * .9) * (1 - e)
    light = get(front.l, x, y) * (1 - k) + get(back.l, x, y) * k; rot = rot * np.clip(light / np.maximum(was, .05), .6, 1.6)[..., None]
    fix = get(front.t, x, y) * (1 - k) + get(back.t, x, y) * k; moving = min(1.0, 6 * min(k, 1 - k)) if 0 < k < 1 else 0.0
    rim = st(q, .82, .94)[..., None]; im = fix * (1 - moving) + (rot * (1 - rim) + fix * rim) * moving
    al = np.clip((1 - q) * 60 * scale + .5, 0, 1)[..., None]; v = c[y0:y1, x0:x1]; v[:] = v * (1 - al) + im * al


# ---- who is where, pose by pose
GO = {7: (3, 0), 8: (-3, 0), 9: (5, 0), 10: (16, 0), 11: (44, 3), 12: (92, 14), 13: (160, 48), 14: (216, 180), 15: (246, 430), 16: (262, 760)}
IN = {20: (-95, 744), 21: (-20, 748), 22: (38, 752), 23: (98, 755), 24: (152, 758), 25: (202, 760), 26: (240, 762), 27: (266, 763), 28: (258, 762)}
A2 = {23: (312, 772), 24: (362, 786), 25: (405, 797), 26: (440, 806), 27: (464, 813), 28: (476, 816), 29: (469, 814)}
O2 = {23: (504, 842), 24: (566, 905), 25: (655, 975), 26: (772, 1026), 27: (905, 1046), 28: (1040, 1026), 29: (1160, 965), 30: (1262, 882), 31: (1338, 792), 32: (1394, 712), 33: (1434, 650), 34: (1457, 608), 35: (1470, 584), 36: (1473, 572), 37: (1466, 577)}
NOD = {22: -5, 23: -7, 24: -3, 25: 4, 26: 3, 27: -2, 28: 1}                 # the lemon, who was only standing there
TOP = {26: (2, 1), 27: (6, 1), 28: (5, 0), 29: (-3, 0), 30: (2, 0)}          # the one on top of the pile leans out to see
lemon = r.Piece(art, R, [LEMON])


def road(way, i, a, b):
    """where, and how much of the road is behind it"""
    ks = sorted(way)
    if i < ks[0]: return a, 0.0
    if i > ks[-1]: return b, 1.0
    P = np.array([a] + [way[k] for k in ks] + [b], float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; j = ks.index(i) + 1
    return P[j], float(min(s[j] / s[-1], .995))


def frame(i):
    i %= N; c = art.copy()
    gone = [23 <= i <= 26, 23 <= i <= 26, 10 <= i <= 34]                      # a place is only empty while nobody is sitting in it
    for g, k in zip(gone, GONE):
        if g: c = c * (1 - k) + bare * k
    if i in TOP:
        dx, dy = TOP[i]; X, Y, ox, oy = r.field(sh, [(835, 575, 125, 125, dx, dy, dx * .5)]); c = r.bend(c, X, Y, ox, oy).clip(0, 1)
    if 7 <= i <= 16:                                                    # it rocks, and thinks better of staying
        g = np.array(GO[i], float); ball(c, SEAT[2] + g, np.hypot(*g) / 118 if i > 9 else g[0] / 118, f_, f_, .5)
    if 20 <= i <= 37:
        if i <= 28: p, s = road(IN, i, IN[20], SEAT[0]); ball(c, p, np.pi - (SEAT[0][0] - p[0]) / 115, f_, a_, min(.97, max(.03, s)))
        p, s = road(A2, i, SEAT[0], SEAT[1])
        if i <= 29: ball(c, p, np.pi * s, a_, o_, s)
        lemon.put(c, r.at(lemon, (235, 985), 1.0, NOD.get(i, 0), anchor=(235, 985)))
        p, s = road(O2, i, SEAT[1], SEAT[2])
        if i >= 23: ball(c, p, 3 * np.pi * s, o_, f_, s, 1 + .10 * np.sin(np.pi * s))
        elif i == 22: ball(c, p, 0, o_, o_, 0)
    return c


if __name__ == "__main__":
    r.go(frame, face=27)
