"""THE TOWN ON THE FISHBOWL.
World: Hendrick Avercamp, A Scene on the Ice, c. 1625 (NGA, CC0), whole. The fish: a carp and an orfe, M. E. Bloch, Ichthyologie, plates 17 and 96 (public domain).
What happens: two fish, one as long as eleven people, pass under the ice, one each way. Wherever they pass, everybody is lifted a little. Nobody mentions it but the dog."""
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import N, TAU, Piece

R = 1920
art = w.world("w_ice", R).astype(np.float32); sh = art.shape; H, W = sh[:2]
MK = lambda *p: w.mask(sh, *p)
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
box = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---- the town comes off the ice, because everyone in it is darker than winter
sm = cv2.resize((art * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
ice = cv2.resize(cv2.medianBlur(sm, 121), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
dark = (ice - art).max(-1); hue = (art.max(-1) - art.min(-1)) - (ice.max(-1) - ice.min(-1))
sure = ((dark > .24) | (hue > .17)).astype(np.uint8); sure[:505] = 0
near = cv2.dilate(sure, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
bare = 1 - cv2.dilate(sure, np.ones((15, 15), np.uint8)).astype(np.float32); bw = G(bare, 14)[..., None]                       # winter, measured only where nobody is standing
here = np.where(bw > .02, cv2.GaussianBlur(art * bare[..., None], (0, 0), 14) / np.maximum(bw, .02), ice); dark = (here - art).max(-1); hue = (art.max(-1) - art.min(-1)) - (here.max(-1) - here.min(-1))
fine = cv2.GaussianBlur(np.abs(art - here).max(-1), (0, 0), .8)            # collars, caps and faces are paler than winter
who = (sure | (near & ((dark > .12) | (hue > .085) | (fine > .13)).astype(np.uint8)))
TUB = [(16,700),(18,682),(45,682),(62,690),(95,676),(145,684),(145,706),(120,713),(85,716),(62,712),(55,722),(28,722)]
BOAT = [(-5,500),(330,500),(300,574),(312,582),(320,612),(324,634),(312,637),(280,633),(215,627),(165,612),(140,592),(125,612),(60,619),(-5,626)]
who |= (MK([(1601,716),(1604,709),(1613,706),(1622,709),(1626,718),(1625,732),(1600,732)]) > .5).astype(np.uint8)      # her cap is exactly the colour of winter
who = cv2.morphologyEx(who, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
cs, _ = cv2.findContours(who, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); solid = np.zeros((H, W), np.uint8); cv2.drawContours(solid, [c for c in cs if cv2.contourArea(c) > 60], -1, 1, -1)
SHORE = (MK(BOAT, box(14, 618, 150, 724), [(-5,560),(60,735),(98,740),(128,760),(125,935),(-5,950)], [(128,650),(170,650),(155,840),(128,840)], [(222,830),(268,735),(312,735),(306,880),(222,880)], box(505, 500, 560, 545)) > .5)
LITTER = (MK(box(640, 920, 690, 974), box(285, 910, 345, 960), box(1590, 935, 1690, 974), box(270, 885, 312, 910)) > .5)       # reflections and scraps stay where they lie
move = solid * (~SHORE) * (~LITTER); move[:560] = 0
grp = cv2.dilate(move, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
n, lab_, stats, _ = cv2.connectedComponentsWithStats(grp)
FOLK, DOG = [], None
for j in range(1, n):
    m = ((lab_ == j) & (move > 0)); 
    if m.sum() < 60: continue
    ys, xs = np.nonzero(m); foot = ys.max(); a = np.clip(G(m, .8) * 1.9 - .85, 0, 1)
    P = Piece(art, R, [], alpha=a); f = (float(np.median(xs[ys > foot - 10])), float(foot) - 2)
    if 1200 < xs.mean() < 1310 and 855 < ys.mean() < 915: DOG = (P, f)
    else: FOLK.append((f[1], f, P))
FOLK.sort(key=lambda q: q[0]); print(len(FOLK), "parties on the ice; the dog", "found" if DOG else "MISSING")

# ---- the ice with nobody on it
hole = cv2.dilate(move, np.ones((7, 7))); fill = cv2.inpaint((art[..., ::-1] * 255).astype(np.uint8), cv2.resize(hole, (W, H)), 5, cv2.INPAINT_TELEA)[..., ::-1].astype(np.float32) / 255
clean = art[655:700, 860:1085]; grain = clean - cv2.GaussianBlur(clean, (0, 0), 5); grain = np.tile(np.vstack([np.hstack([grain, grain[:, ::-1]]), np.hstack([grain[::-1], grain[::-1, ::-1]])]), (H // 90 + 1, W // 450 + 1, 1))[:H, :W]
h_ = G(hole, 1.6)[..., None]; EMPTY = art * (1 - h_) + np.clip(cv2.GaussianBlur(fill, (0, 0), 6) + grain, 0, 1) * h_
BANK = MK([(-5,800),(50,800),(110,835),(130,815),(190,810),(225,835),(205,868),(100,885),(-5,892)])
straw = MK([(-5,745),(50,745),(125,790),(235,795),(245,880),(100,893),(-5,900)]) * np.clip(G(hue, .8) * 9 - .25, 0, 1)          # single reeds stand up out of the bank
fence = MK([(205,735),(312,735),(306,882),(205,882)], [(130,650),(170,650),(155,830),(130,830)], [(4,570),(20,570),(62,785),(48,785)]) * np.clip(G(dark, .6) * 8 - .5, 0, 1)
still = cv2.GaussianBlur((solid * SHORE).astype(np.float32), (0, 0), .8)
OPEN = (1 - still) * (1 - MK(BOAT, TUB)) * (1 - G(BANK, 1.5)) * (1 - straw) * (1 - fence) * st(YY, 548, 575)

# ---- two roads under the ice. They do their turning outside the picture, where the rest of the bowl is
def cut(name):
    f = kit.load(kit.CUT / name); a = f[..., 3:4]; f = np.dstack([w.tone(f[..., :3], (1.0, .98, .95), black=.02, white=1.0) * a, a]).astype(np.float32)
    k = 1300 / f.shape[1]; return cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


#        fish             long  flat  road  every  way  starts
ROADS = [(cut("carp.png"), 470, .46, 655, 1100, 1, 300), (cut("orf.png"), 1080, .54, 846, 2060, -1, 690)]
s_ = np.maximum((YY - 505) / (H - 505), .02)


def head(j, i, k=0):
    _, L, _, _, every, way, x0 = ROADS[j]; return x0 + way * every * (i / N + k)


def swim(i):
    """The fish as they lie under the ice: colour (already multiplied by its own shape) and shape."""
    out = np.zeros((H, W, 4), np.float32)
    for j, (img, L, flat, road, every, way, _) in enumerate(ROADS):
        fh, fw = img.shape[:2]
        for k in (-2, -1, 0, 1, 2):
            hx = head(j, i, k); 
            if hx + L < -50 and hx - L < -50 or hx - L > W + 50 and hx + L > W + 50: continue
            u = (hx - XX) * way / L                                     # 0 at the nose, 1 at the tail
            sway = L * .055 * np.clip(u, 0, 1) ** 1.4 * np.sin(TAU * (.95 * u - 3 * i / N))
            x = (1 - u) * fw; y = (YY - road - sway) / (flat * L) * fw + fh / 2; x = np.where((u > 0) & (u < 1), x, -50)
            out = np.maximum(out, cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
    return cv2.GaussianBlur(out, (0, 0), 1.0) * OPEN[..., None]


def frame(i):
    f = swim(i); a = f[..., 3:4]; seen = f[..., :3] / np.maximum(a, .02)
    small = cv2.resize(f[..., 3], (W // 4, H // 4), interpolation=cv2.INTER_AREA); up = cv2.resize(cv2.GaussianBlur(small, (0, 0), 16, sigmaY=7), (W, H), interpolation=cv2.INTER_CUBIC)
    lift = up * 34 * st(s_, .1, 1.0)                                   # the ice gives, more of it the nearer it is
    seen = .22 + .80 * seen; c = EMPTY * (1 - a * .86) + EMPTY * seen * a * .86     # under the ice, so his brushwork stays on top
    c = cv2.remap(c.astype(np.float32), XX, (YY + lift * OPEN * st(H - YY, 0, 70)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    things = []
    for y, (fx, fy), P in FOLK:
        yy, xx = int(min(fy, H - 1)), int(np.clip(fx, 12, W - 13)); l = lift[yy, xx] * OPEN[yy, xx]; tilt = np.degrees(np.arctan((lift[yy, min(xx + 40, W - 1)] - lift[yy, max(xx - 40, 0)]) / 80))
        things.append((fy, P, r.at(P, (fx, fy - l), 1.0, tilt * .8, anchor=(fx, fy))))
    P, (dx, dy) = DOG
    for k in (-1, 0, 1):                                               # he has been after it all day
        x = head(1, i, k) + ROADS[1][1] + 70; y = 893.0; hop = abs(np.sin(np.pi * i * 10 / N)) * 13
        if -90 < x < W + 90: things.append((y, P, r.at(P, (x, y - hop), 1.0, 8 * np.cos(TAU * i * 10 / N), anchor=(dx, dy))))
    for _, P, M in sorted(things, key=lambda q: q[0]): P.put(c, M)
    return np.clip(c, 0, 1)


if __name__ == "__main__":
    r.go(frame, face=0)
