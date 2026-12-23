"""The animation bench. Paper moved by hand: 8 poses a second, 40 poses, last pose hands back to the first.
Cut pieces keep their edges; the painting itself is only ever nudged, never smeared."""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
import lab
from lab import kit, world as w

cv2.setNumThreads(2)
N, FPS, TAU = 40, 8, 2 * np.pi
DUMP = "--dump" in sys.argv          # every pose saved as a picture in scratch/frames, with whatever the piece put in POS
POS = {}


def ease(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def span(i, a, b):
    """0..1 as pose i goes from a to b (either may lie outside the loop)."""
    return ease((i - a) / (b - a))


def bump(i, a, b, c, d, n=N):
    """Rises a..b, holds, falls c..d; understands wrap-around."""
    return max(float(span(j, a, b) * (1 - span(j, c, d))) for j in (i - n, i, i + n))


def jit(i, k, amp=1.0, hold=2, n=N):
    """The tremor of a hand that has put the piece back almost where it was."""
    return np.random.default_rng(7919 * k + (i % n) // hold).normal(0, amp, 3)


class Piece:
    """A traced cut-out in its source's own `ref` coordinates, kept at about the size it will be seen."""
    def __init__(self, rgb, ref, polys, holes=(), scale=1.0, alpha=None):
        want = max(8, round(ref * scale)); f = want / rgb.shape[1]
        im = cv2.resize(rgb, (want, max(1, round(rgb.shape[0] * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        self.k = want / ref
        if alpha is not None:
            a = cv2.resize(alpha, im.shape[1::-1], interpolation=cv2.INTER_AREA)
        else:
            a = w.mask(im.shape, *[np.float32(p) * self.k for p in polys])
        for h in holes:
            a = a * (1 - w.mask(im.shape, np.float32(h) * self.k))
        ys, xs = np.nonzero(a > 0.003)
        x0, y0, x1, y1 = max(xs.min() - 2, 0), max(ys.min() - 2, 0), xs.max() + 3, ys.max() + 3
        self.o = np.array([x0, y0], float); a = a[y0:y1, x0:x1]
        self.im = np.dstack([np.clip(im[y0:y1, x0:x1], 0, 1) * a[..., None], a]).astype(np.float32)
        self.mid = (self.o + np.array(self.im.shape[1::-1]) / 2) / self.k

    def put(self, c, M, clip=None, tint=None, alpha=1.0):
        A = M[:, :2] / self.k
        t = M[:, 2] + A @ self.o
        h, wd = self.im.shape[:2]
        q = np.array([[0, 0], [wd, 0], [wd, h], [0, h]]) @ A.T + t
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, [c.shape[1], c.shape[0]])
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        L = cv2.warpAffine(self.im, np.column_stack([A, t - [x0, y0]]), (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if clip is not None:
            L = L * clip[y0:y1, x0:x1, None]
        if alpha != 1:
            L = L * alpha
        rgb = L[..., :3] if tint is None else L[..., :3] * np.float32(tint)
        d = c[y0:y1, x0:x1]
        d[:] = d * (1 - L[..., 3:4]) + rgb


def at(piece, pos, scale=1.0, angle=0.0, sx=1.0, sy=1.0, anchor=None):
    """Matrix placing the piece's anchor (default its middle) on the page; sx folds it like paper."""
    a = piece.mid if anchor is None else np.array(anchor, float)
    t = np.deg2rad(-angle); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = R @ np.diag([scale * sx, scale * sy])
    return np.column_stack([A, np.array(pos, float) - A @ a])


def cutout(name, width, tone=None, scale=1.0):
    im = kit.load(kit.CUT / f"{name}.png"); rgb = im[..., :3]
    if tone: rgb = w.tone(rgb, **tone)
    return Piece(rgb, width, [], alpha=im[..., 3], scale=scale)


class Moth:
    """Two wings hinged on one body. Mirrored from the whole side of the specimen."""
    def __init__(self, width=64, tone=None):
        im = kit.load(kit.CUT / "moth.png"); h, wd = im.shape[:2]
        tail, head = np.array([955., 380.]), np.array([680., 730.])
        ax = (head - tail) / np.linalg.norm(head - tail)
        # page frame: head up (0,-1), whole wings on the left
        ang = np.arctan2(ax[1], ax[0]); r = -np.pi / 2 - ang
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); c = (tail + head) / 2
        S = 1500; M = np.column_stack([R, np.array([S / 2, S / 2]) - R @ c])
        pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3]])
        F = cv2.warpAffine(pre, M, (S, S), flags=cv2.INTER_AREA)
        L = F[:, :S // 2]
        if L[..., 3].sum() < F[:, S // 2:, 3].sum(): L = F[:, S // 2:][:, ::-1]
        rgb = L[..., :3] / np.maximum(L[..., 3:4], 1e-3)
        if tone: rgb = w.tone(rgb, **tone)
        full = np.zeros((S, S, 4), np.float32); full[:, :S // 2, :3] = rgb; full[:, :S // 2, 3] = np.clip(L[..., 3] * 1.3 - .15, 0, 1)
        self.wing = Piece(full[..., :3], 100, [], alpha=full[..., 3], scale=width / 100 * 1.6)
        self.w = width

    def put(self, c, pos, angle=0, fold=1.0, scale=1.0, clip=None, tint=None):
        k = self.w / 100 * scale * 1.25
        for s in (1, -1):
            self.wing.put(c, at(self.wing, pos, k, angle, sx=s * max(fold, .12), anchor=(50, 50)), clip, tint)


def field(shape, nudges):
    """Sum of soft hand-pushes. (cx, cy, rx, ry, dx, dy, degrees)"""
    Y, X = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    ox, oy = np.zeros_like(X), np.zeros_like(X)
    for cx, cy, rx, ry, dx, dy, deg, *puff in nudges:
        px, py = (list(puff) + [0, 0])[:2]
        x0, x1 = max(0, int(cx - 1.7 * rx)), min(shape[1], int(cx + 1.7 * rx)); y0, y1 = max(0, int(cy - 1.7 * ry)), min(shape[0], int(cy + 1.7 * ry))
        a, b = X[y0:y1, x0:x1] - cx, Y[y0:y1, x0:x1] - cy
        g = np.exp(-((a / rx) ** 2 + (b / ry) ** 2) ** 2); t = np.deg2rad(deg)
        ox[y0:y1, x0:x1] += g * (dx + t * b + px * a); oy[y0:y1, x0:x1] += g * (dy - t * a + py * b)
    return X, Y, ox, oy


def bend(img, X, Y, ox, oy):
    return cv2.remap(img, (X - ox).astype(np.float32), (Y - oy).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def lamp(i, c, amp=0.006, n=N):
    """The bulb over the table is never quite steady."""
    return c * (1 + np.random.default_rng(31 * (i % n) + 5).normal(0, amp))


def preview(fs, fps, path, width=440):
    """A small moving picture that plays by itself in a README."""
    from PIL import Image
    h = round(width * fs[0].shape[0] / fs[0].shape[1])
    ims = [Image.fromarray(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)) for f in fs]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0, quality=72, method=4)


def go(frame, face=0, n=N, fps=FPS, threads=5):
    """Render the loop beside the piece and measure its seam. `face` is the pose that hangs on the wall.
    `--study a,b,c` only lays those poses on a sheet in scratch/. `--dump` saves every pose as a picture."""
    name = lab.HOME.name
    if "--study" in sys.argv:
        ids = [int(x) for x in sys.argv[sys.argv.index("--study") + 1].split(",")]
        with ThreadPoolExecutor(threads) as ex: fs = list(ex.map(frame, ids))
        wd = 960 if len(ids) > 1 else fs[0].shape[1]
        ts = [cv2.resize(np.clip(f, 0, 1), (wd, round(wd * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA) for f in fs]
        while len(ts) % 2 and len(ts) > 1: ts.append(np.zeros_like(ts[0]))
        rows = [np.hstack(ts[j:j + 2]) for j in range(0, len(ts), 2)] if len(ts) > 1 else ts
        p = lab.SCRATCH / f"{name}-study.jpg"; kit.save(np.vstack(rows), p); print(p); return
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        fs = list(ex.map(lambda i: (np.clip(frame(i), 0, 1) * 255 + .5).astype(np.uint8), range(n)))
    if DUMP:
        import json
        d = lab.POSES / name; d.mkdir(parents=True, exist_ok=True)
        for j, f in enumerate(fs): cv2.imwrite(str(d / f"{j:02d}.jpg"), f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 96])
        (d / "pos.json").write_text(json.dumps({int(k): v for k, v in POS.items()})); print(d, len(fs), f"{time.time() - t0:.0f}s"); return
    h, wd = fs[0].shape[0] // 2 * 2, fs[0].shape[1] // 2 * 2
    path = lab.HOME / "loop.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wd}x{h}", "-r", str(fps), "-i", "-", "-r", "24",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in fs: p.stdin.write(np.ascontiguousarray(f[:h, :wd]).tobytes())
    p.stdin.close()
    if p.wait(): raise RuntimeError("ffmpeg failed")
    sm = [cv2.resize(f, (wd // 6, h // 6), interpolation=cv2.INTER_AREA).astype(np.float32) for f in fs]
    d = [float(np.abs(sm[j] - sm[j - 1]).mean()) for j in range(n)]
    kit.save(fs[face].astype(np.float32) / 255, lab.HOME / "face.jpg"); preview(fs, fps, lab.HOME / "preview.webp")
    print(f"{path}  seam {d[0]:.2f}; steps mean {np.mean(d[1:]):.2f} max {max(d[1:]):.2f}; {time.time() - t0:.0f}s")
