"""THE GOOD PART.
World: Honore Daumier, French Theater, c. 1857-60 (NGA, CC0), whole. At the good part everybody's head comes gently off.
What is in there takes the chance to have a look round."""
import cv2, numpy as np
from lab import world as w, reel as r
from lab.reel import N, TAU, Piece, at, bump, ease

R = 1920; V = .95
art = w.world("w_theater", R); sh = art.shape; H, W = sh[:2]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
T = lambda p: [(x / V, y / V) for x, y in p]
HEADS = {
 "beard": [(890,60),(910,25),(960,18),(1010,28),(1032,60),(1046,120),(1032,160),(1012,200),(980,236),(940,226),(915,170),(895,120)],
 "old": [(318,100),(322,60),(350,22),(420,6),(490,30),(516,70),(521,130),(532,160),(549,190),(546,222),(500,233),(440,226),(400,215),(370,180),(330,150)],
 "nose": [(1230,170),(1270,130),(1320,128),(1366,165),(1361,200),(1402,250),(1401,280),(1372,290),(1402,310),(1396,331),(1350,325),(1300,270),(1250,230)],
 "right": [(1466,250),(1500,210),(1560,189),(1620,189),(1667,220),(1682,270),(1732,325),(1716,341),(1722,380),(1747,442),(1700,432),(1650,440),(1590,420),(1570,390),(1540,350),(1490,330),(1463,290)],
 "dark": [(40,280),(70,235),(130,207),(200,211),(246,245),(271,300),(286,350),(313,390),(319,420),(301,440),(313,482),(270,496),(215,480),(160,490),(110,470),(80,420),(43,360)],
 "bonnet": [(658,250),(680,210),(730,170),(734,130),(772,120),(782,150),(830,163),(882,195),(912,240),(926,290),(932,330),(949,360),(926,395),(923,430),(880,433),(830,400),(790,360),(780,300),(740,276),(690,278)],
 "lady": [(350,412),(338,370),(358,330),(410,306),(470,303),(540,328),(600,358),(626,400),(633,450),(657,512),(642,530),(646,560),(638,602),(600,626),(585,640),(545,632),(500,612),(462,590),(440,545),(400,520),(375,470)],
 "girl": [(1290,440),(1300,390),(1340,343),(1400,316),(1460,320),(1520,358),(1556,400),(1560,460),(1601,520),(1586,545),(1593,590),(1571,608),(1530,612),(1505,628),(1450,622),(1420,600),(1420,562),(1390,562),(1340,572),(1315,552),(1298,500)],
 "bald": [(935,380),(960,340),(1010,307),(1080,299),(1150,314),(1191,350),(1196,390),(1216,420),(1236,460),(1216,480),(1221,510),(1239,545),(1216,571),(1160,579),(1135,600),(1118,618),(1070,600),(1020,570),(1000,530),(990,480),(940,430)],
 "boy": [(36,640),(60,590),(110,560),(170,557),(230,579),(263,620),(269,680),(271,710),(283,735),(271,760),(276,790),(246,816),(200,830),(180,842),(140,838),(112,822),(95,795),(80,760),(50,700)],
}
#        when it goes, how high, drift, neck, what is inside
WHO = {"beard": (8, 0, 0, None), "old": (12, 0, 0, None), "nose": (10, 0, 0, None), "right": (11, -150, 40, (1610, 432)), "dark": (9, -120, 30, (175, 492)),
       "bonnet": (7, -105, -30, (850, 425)), "lady": (5, -190, 25, (545, 640)), "girl": (6, -205, -35, (1480, 632)), "bald": (4, -215, 15, (1065, 612)), "boy": (3, -330, 60, (145, 846))}
for k in ("beard", "old", "nose"): WHO.pop(k)
INSIDE = {"boy": ("h_tongue", 100), "bald": ("h_startled", 150), "lady": ("h_doze", 118), "girl": ("h_eyeroll", 130), "bonnet": ("h_snoot", 92), "dark": ("h_shout", 90)}

hole = np.clip(sum(w.mask(sh, T(p)) for p in HEADS.values()), 0, 1)
hole = cv2.dilate(hole, np.ones((13, 13)))
# behind a head there is only more theatre: his own dark brushwork, carried over
dress = art[960:1130, 400:860]; tile_ = np.vstack([dress, dress[::-1]]); tile_ = np.hstack([tile_, tile_[:, ::-1]]); tile_ = np.tile(tile_, (H // tile_.shape[0] + 1, W // tile_.shape[1] + 1, 1))[:H, :W]
small = cv2.resize(art, (W // 4, H // 4), interpolation=cv2.INTER_AREA); hs = (cv2.resize(hole, (W // 4, H // 4)) > .1).astype(np.uint8)
near = cv2.inpaint((np.clip(small, 0, 1) * 255).astype(np.uint8), hs, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
near = np.minimum(G(cv2.resize(near, (W, H), interpolation=cv2.INTER_CUBIC), 16), np.float32([.085, .066, .058]))
grain = tile_ / np.maximum(G(tile_, 14), .02)
dark = np.clip(near * .75 * np.clip(grain, .7, 1.5) + .004, 0, 1)
HM = {k: G(cv2.dilate(w.mask(sh, T(p)), np.ones((9, 9))), 2.2)[..., None] for k, p in HEADS.items()}
hi = np.clip(w.src("w_theater"), 0, 1)
P = {k: Piece(hi, R, [T(p)], scale=1.0) for k, p in HEADS.items()}
IN = {k: r.cutout(n, wd, dict(mult=(.80, .66, .47), black=.12)) for k, (n, wd) in INSIDE.items()}
# the front of each collar, so that whoever looks out looks out of it
COLLAR = {"boy": [(70,850),(110,838),(150,862),(200,842),(250,836),(330,900),(330,1100),(40,1100)], "bald": [(985,575),(1040,612),(1100,640),(1160,690),(1200,640),(1260,650),(1300,900),(930,900),(940,640)],
          "lady": [(430,650),(480,660),(530,690),(590,680),(650,672),(700,800),(700,980),(380,980)], "girl": [(1360,720),(1400,680),(1450,660),(1520,672),(1580,690),(1650,660),(1700,800),(1650,950),(1380,950)],
          "bonnet": [(700,470),(780,450),(850,452),(920,470),(980,560),(980,650),(680,650)], "right": [(1540,450),(1600,452),(1680,458),(1780,470),(1800,600),(1560,600)], "dark": [(60,515),(130,512),(240,512),(330,520),(340,640),(60,640)]}
CM = {k: G(w.mask(sh, T(p)), 2.0) for k, p in COLLAR.items()}
BACK = [("dark", "right", "bonnet"), ("boy", "lady", "girl", "bald")]


def rope(c, a, b, slack, tint):
    m = np.zeros(sh[:2], np.uint8); s = np.linspace(0, 1, 26)
    mid = (a + b) / 2 + [slack, 0]; pts = np.outer((1 - s) ** 2, a) + np.outer(2 * s * (1 - s), mid) + np.outer(s ** 2, b); pts[:, 0] += 5 * np.sin(s * 9) * np.sin(np.pi * s)
    cv2.polylines(m, [np.int32(pts * 16)], False, 255, 4, cv2.LINE_AA, 4)
    y0, y1 = max(0, int(pts[:, 1].min()) - 6), int(pts[:, 1].max()) + 6; x0, x1 = max(0, int(pts[:, 0].min()) - 6), int(pts[:, 0].max()) + 6
    tw = (.75 + .35 * (np.sin((YY[y0:y1, x0:x1] + XX[y0:y1, x0:x1] * .6) * 1.1) > 0))[..., None]
    w.over(c[y0:y1, x0:x1], np.ones_like(c[y0:y1, x0:x1]) * np.float32(tint) * tw, m[y0:y1, x0:x1].astype(np.float32) / 255)


def frame(i):
    q = i % N; t = TAU * q / N
    c = art.copy(); up = {k: bump(q, t0, t0 + 9, 25 + t0 * .35, 33 + t0 * .4) for k, (t0, *_) in WHO.items()}
    for k, u in up.items():
        if u > .002: h = HM[k]; c = c * (1 - h) + dark * h
    c = c.astype(np.float32); good = bump(q, 3, 12, 26, 36)
    for row in BACK:
        for k in row:
            t0, dy, dx, neck = WHO[k]; u = up[k]
            if u <= .002: continue
            p = P[k]; phase = hash_[k]
            if neck is not None:
                n = np.array(neck, float) / V; mid = p.mid
                bob = np.array([7 * np.sin(t * 2 + phase), 6 * np.cos(t * 2 + phase)]) * u
                pos = mid + np.array([dx, dy]) / V * u + bob; a = (9 * np.sin(t * 2 + phase) + dx * .12) * u
                o = bump(q, t0 + 6, t0 + 9, 23 + t0 * .3, 26 + t0 * .3)
                base = n + (0, 2)
                if u > .01:
                    before = c.copy(); foot = pos + (n - mid) + [0, -6]
                    if np.hypot(*(foot - n)) > 10 and k != "right": rope(c, n + [0, 30], foot, 16 * np.sin(t * 2 + phase + 1), RIB[k])
                    if o > 0 and k in IN:
                        I = IN[k]; hgt = I.im.shape[0] / I.k * INSIDE_K; look = 10 * np.sin(q * .8 + phase)
                        I.put(c, at(I, n + [6 * np.sin(q * .5 + phase), hgt * .55 - hgt * .82 * o], INSIDE_K, look))
                    cm = CM[k][..., None]; c = (c * (1 - cm) + before * cm).astype(np.float32)
                p.put(c, at(p, pos, 1, a))
            else:
                p.put(c, at(p, p.mid + np.array([dx * .25, dy * .35]) * u + [0, 4 * np.sin(t * 2 + phase) * u], 1, 7 * u * np.sin(t * 2 + phase)))
    # the limelight, which is the reason
    fall = np.clip(1.10 - ((XX - 1900) ** 2 + (YY - 500) ** 2) ** .5 / 2300, 0, 1)[..., None]
    hue = np.float32([.34 + .06 * np.sin(t), .24 + .05 * np.sin(t + 2), .08 + .12 * max(0, np.sin(t * 2))]) * 1.7
    c = c * (1 + fall * hue * good)
    X, Y, ox, oy = r.field(sh, [(455,120,125,125, 0, -10 * good, 7 * good * np.sin(t * 2)), (1020,130,95,120, 0, -8 * good, -7 * good * np.sin(t * 2 + 1)), (1390,240,95,110, 6 * good, -10 * good, 7 * good * np.sin(t * 2 + 2)), (780,1340,260,120, 0, -8 * good * abs(np.sin(q * 1.57)), 4 * good * np.sin(q * 1.57)), (1400,1330,120,130, 0, -9 * good * abs(np.sin(q * 1.57 + .8)), 5 * good * np.sin(q * 1.57))])
    return r.lamp(i, r.bend(np.clip(c, 0, 1).astype(np.float32), X, Y, ox, oy), .010)[6:-6, 6:-6]

INSIDE_K = 1.12
RIB = dict(boy=(.78, .62, .30), bald=(.80, .74, .58), lady=(.50, .60, .62), girl=(.78, .52, .44), bonnet=(.74, .66, .46), right=(.52, .56, .40), dark=(.70, .50, .26))
hash_ = {k: j * 1.9 for j, k in enumerate(HEADS)}

if __name__ == "__main__":
    r.go(frame, face=20)
