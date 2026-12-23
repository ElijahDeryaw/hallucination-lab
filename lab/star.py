"""The Star of Bethlehem quilt as a machine: 8 rhombs of 13x13 patches, colours repeating every 12 rings.
Fit the lattice, then every patch can borrow the cloth of the patch s rings nearer the centre."""
import json
import cv2, numpy as np
from scipy.optimize import minimize
import lab
from lab import kit, world as w
NC = 13
CEN = (500, 502)
AX = {"N": (494, 298), "E": (697, 503), "S": (496, 704), "W": (296, 502)}
DG = {"NE": (648, 354), "SE": (650, 658), "SW": (350, 655), "NW": (349, 355)}
TIP = {"N NE": (643, 165), "E NE": (842, 351), "E SE": (841, 649), "S SE": (651, 845), "S SW": (348, 842), "W SW": (157, 645), "W NW": (160, 349), "N NW": (345, 165)}
FILE = lab.CABINET / "star-lattice.json"


def fit():
    im = w.world("starquilt", 1000)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB); lab = cv2.GaussianBlur(lab, (0, 0), 1.0)
    g = (np.arange(NC)[:, None] + np.array([.3, .5, .7])).ravel()
    U, V = np.meshgrid(g, g); cell = np.floor(U) + np.floor(V)
    pts = np.stack([U, V], -1).reshape(-1, 1, 2).astype(np.float32); ring = (cell.ravel() % 12).astype(int)
    out = {}
    for k, t in TIP.items():
        a, d = k.split()
        x0 = np.array([*CEN, *AX[a], *t, *DG[d]], float)
        sq = np.float32([[0, 0], [NC, 0], [NC, NC], [0, NC]])
        def cost(x):
            H = cv2.getPerspectiveTransform(sq, x.reshape(4, 2).astype(np.float32))
            q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
            s = cv2.remap(lab, q[:, 0].astype(np.float32)[None], q[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
            c = 0
            for r in range(12):
                v = s[ring == r]; c += np.abs(v - np.median(v, 0)).sum()
            return c / len(s) + 0.02 * np.abs(x - x0).mean()
        best = min((minimize(cost, x0 + dx, method="Nelder-Mead", options=dict(maxiter=1500, initial_simplex=np.vstack([x0 + dx] + [x0 + dx + 5 * np.eye(8)[i] for i in range(8)])))
                    for dx in (np.zeros(8), np.array([0, 0, 6, 0, 0, 0, 0, 0]), np.array([0, 0, -6, 0, 0, 0, 0, 0]))), key=lambda r: r.fun)
        print(k, round(cost(x0), 1), "->", round(best.fun, 1), np.round(best.x, 1).tolist())
        out[k] = best.x.tolist()
    FILE.write_text(json.dumps(out))


def shifted(img, steps):
    """The quilt (any width, square-ish scan) with its colours moved `steps` rings outward."""
    k = img.shape[1] / 1000
    h, wd = img.shape[:2]
    out = img.copy(); claimed = np.zeros(img.shape[:2], bool)
    sq = np.float32([[0, 0], [NC, 0], [NC, NC], [0, NC]])
    s = steps % 12
    if s == 0:
        return out
    for x in json.loads(FILE.read_text()).values():
        q = np.float32(x).reshape(4, 2) * k
        H = cv2.getPerspectiveTransform(sq, q)
        x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        uv = cv2.perspectiveTransform(np.stack([X, Y], -1).reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(H)).reshape(*X.shape, 2)
        u, v = uv[..., 0], uv[..., 1]
        m = (u >= -.45) & (v >= -.45) & (u < NC) & (v < NC) & ((u >= 0) & (v >= 0) | ~claimed[y0:y1, x0:x1])   # reach a little over the shared seams
        claimed[y0:y1, x0:x1] |= m; u, v = np.maximum(u, 0), np.maximum(v, 0)
        i, j = np.floor(u), np.floor(v)
        r = i + j; d = np.where(r - s >= 0, s, s - 12)          # rings to step back
        a = np.floor(d / 2); b = d - a
        i2, j2 = i - a, j - b
        for _ in range(2):
            e = np.minimum(i2, 0) + np.maximum(i2 - NC + 1, 0); i2 -= e; j2 += e
            e = np.minimum(j2, 0) + np.maximum(j2 - NC + 1, 0); j2 -= e; i2 += e
        p = cv2.perspectiveTransform(np.stack([i2 + u - i, j2 + v - j], -1).reshape(-1, 1, 2).astype(np.float32), H).reshape(*X.shape, 2)
        s2 = cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[y0:y1, x0:x1][m] = s2[m]
    return out


if __name__ == "__main__":
    fit()
    im = w.world("starquilt", 1000)
    kit.save(np.hstack([shifted(im, s)[130:880, 130:880] for s in (0, 1, 6)]), lab.SCRATCH / "star.jpg")
