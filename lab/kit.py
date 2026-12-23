"""The workbench: matting, loops, warps, light, finishing, encoding.
All images are float32 arrays in 0..1 (H, W, C)."""
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

import lab

ART, CUT, SURF = lab.SCANS, lab.CUTS, lab.SURFACES
FPS, SECONDS = 24, 5
N = FPS * SECONDS
TAU = 2 * np.pi
Image.MAX_IMAGE_PIXELS = 200_000_000


def load(path, width=None):
    im = Image.open(path)
    im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    if width and im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


def save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, quality=93)


def matte(rgb, tol=0.10, band=4, pick_largest=True, box=None, seed_mask=None):
    """Lift a painted specimen off its paper: hard mask, then closed-form alpha in a
    narrow band, then remove the paper colour bleeding into the edge pixels."""
    from pymatting import estimate_alpha_cf, estimate_foreground_ml
    if box:
        h, w = rgb.shape[:2]
        rgb = rgb[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]
    edge = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3)])
    paper = np.median(edge, axis=0)
    smooth = cv2.GaussianBlur(rgb, (0, 0), 1.0)
    near = np.sqrt(((smooth - paper) ** 2).sum(-1)) < tol
    lab, _ = ndimage.label(near)
    outside = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fg = ~np.isin(lab, outside[outside > 0])
    fg = ndimage.binary_opening(fg, iterations=2)
    lab, k = ndimage.label(fg)
    if pick_largest and k > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        fg = lab == sizes.argmax()
    fg = ndimage.binary_fill_holes(fg)
    ys, xs = np.nonzero(fg)
    pad = band * 4
    y0, y1 = max(0, ys.min() - pad), min(fg.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(fg.shape[1], xs.max() + pad)
    rgb, fg = rgb[y0:y1, x0:x1], fg[y0:y1, x0:x1]
    tri = np.full(fg.shape, 0.5)
    tri[ndimage.binary_erosion(fg, iterations=band)] = 1.0
    tri[~ndimage.binary_dilation(fg, iterations=band)] = 0.0
    img = rgb.astype(np.float64)
    alpha = np.clip(estimate_alpha_cf(img, tri), 0, 1)
    colour = estimate_foreground_ml(img, alpha)
    return np.dstack([colour, alpha]).astype(np.float32)


def over(dst, src, x=0, y=0):
    """Composite RGBA src onto RGB dst at integer offset, in place."""
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    l, t = max(0, -x), max(0, -y)
    r, b = min(w, W - x), min(h, H - y)
    if r <= l or b <= t:
        return dst
    s = src[t:b, l:r]
    a = s[..., 3:4]
    d = dst[y + t:y + b, x + l:x + r]
    d[:] = d * (1 - a) + s[..., :3] * a
    return dst


def cycle(i, harmonics=1, phase=0.0):
    """Sine that closes exactly on the loop."""
    return float(np.sin(TAU * (harmonics * i / N + phase)))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (x * 6 - 15) + 10)


def grain(shape, seed, scale=1.0, amp=0.018):
    rng = np.random.default_rng(seed)
    h, w = shape[:2]
    g = rng.standard_normal((int(h / scale), int(w / scale))).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * amp


def finish(img, i, vignette=0.14, grain_amp=0.010, lift=0.012):
    """The single varnish over everything: gentle vignette, lifted blacks, living grain."""
    h, w = img.shape[:2]
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    v = 1 - vignette * np.clip((x * x + y * y) - 0.35, 0, 1.4)
    img = img * v[..., None].astype(np.float32)
    img = lift + img * (1 - lift)
    return np.clip(img + grain(img.shape, 1000 + i % N, 1.6, grain_amp), 0, 1)


def render(name, frame, size, crf=16, stills=None):
    """frame(i) -> RGB float array of size (w, h). Smooth 24 fps, for the oldest pieces; `reel` is the bench now.
    Writes loop.mp4 and still.jpg beside the piece."""
    w, h = size
    if stills is not None:   # study mode: just a few frames side by side
        tiles = [frame(i) for i in stills]
        k = 900 / h
        row = np.hstack([cv2.resize(t, (int(w * k), 900), interpolation=cv2.INTER_AREA) for t in tiles])
        p = lab.SCRATCH / f"{name}-study.jpg"
        save(row, p)
        print(p)
        return
    path = lab.HOME / "loop.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    first = last = prev = None
    steps = []
    for i in range(N):
        f = (np.clip(frame(i), 0, 1) * 255 + 0.5).astype(np.uint8)
        p.stdin.write(f.tobytes())
        small = cv2.resize(f, (w // 6, h // 6), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is None:
            first = small
            save(f.astype(np.float32) / 255, lab.HOME / "still.jpg")
        else:
            steps.append(float(np.abs(small - prev).mean()))
        prev = last = small
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    seam = float(np.abs(first - last).mean())
    print(f"{path}  loop seam {seam:.2f} vs largest step {max(steps):.2f} (mean {np.mean(steps):.2f})")


def study_frames():
    """--study 0,30,60 renders only those frames."""
    if "--study" in sys.argv:
        return [int(x) for x in sys.argv[sys.argv.index("--study") + 1].split(",")]
    return None
