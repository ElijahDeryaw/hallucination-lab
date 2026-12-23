"""Storyboard JSON -> video. See docs/STORYBOARD.md for the format."""
import json
import math
import random
import shutil
import subprocess
import zlib
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from . import FONTS, ROOT, textures, words as W

SERIF = FONTS / "EBGaramond.ttf"
SANS = Path("C:/Windows/Fonts/seguisb.ttf")


def font(path, size):
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size)


@lru_cache(maxsize=256)
def load(src):
    p = Path(src)
    p = p if p.is_absolute() else ROOT / p
    return Image.open(p).convert("RGBA")


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


class VideoFrames:
    """Pre-extracts a clip to JPEG frames so any time can be sampled."""

    def __init__(self, src, start, dur, size, fps, cache):
        key = zlib.crc32(f"{src}{start}{dur}{size}{fps}".encode())
        self.dir = cache / f"v{key:08x}"
        self.fps = fps
        if not self.dir.exists():
            self.dir.mkdir(parents=True)
            w, h = size
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur + 0.5), "-i", str(ROOT / src),
                            "-vf", f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                            "-q:v", "3", str(self.dir / "%05d.jpg")], check=True)
        self.n = len(list(self.dir.glob("*.jpg")))
        if not self.n:
            raise RuntimeError(f"no frames extracted from {src} at {start}s")

    def key(self, t):
        return min(self.n, int(t * self.fps) + 1)

    def frame(self, t):
        return Image.open(self.dir / f"{self.key(t):05d}.jpg").convert("RGBA")


class Film:
    def __init__(self, board_path, scale=1.0):
        self.board = json.loads(Path(board_path).read_text(encoding="utf-8"))
        b = self.board
        W0, H0 = b.get("size", [1080, 1920])
        self.W, self.H = int(W0 * scale) // 2 * 2, int(H0 * scale) // 2 * 2
        self.fps = b.get("fps", 30)
        self.step = b.get("step_fps", 8)          # animation "drawings per second"
        self.cache = ROOT / "work" / "frames"
        self.words, dur = [], None
        if b.get("transcript"):
            t = json.loads((ROOT / b["transcript"]).read_text(encoding="utf-8"))
            self.words, dur = t["words"], t["duration"]
        self.captions = W.captions(self.words) if b.get("captions", True) else []
        self.scenes = self._timeline(b["scenes"], b.get("duration") or dur)
        self.duration = self.scenes[-1]["_end"]
        self._videos = {}

    # ------------------------------------------------------------ timing
    def _timeline(self, scenes, total):
        t = 0.0
        for i, s in enumerate(scenes):
            st = s.get("start", t if i else 0.0)
            s["_start"] = W.find(self.words, st, t) if isinstance(st, str) else float(st)
            if i == 0:
                s["_start"] = 0.0
            t = s["_start"] + 0.05
        for i, s in enumerate(scenes):
            if i + 1 < len(scenes):
                s["_end"] = scenes[i + 1]["_start"]
            else:
                s["_end"] = float(s.get("end") or (total + 0.5 if total else s["_start"] + 4))
            if s["_end"] <= s["_start"]:
                raise ValueError(f"scene {i} has no length ({s['_start']:.2f} -> {s['_end']:.2f})")
        return scenes

    def when(self, value, scene, default=0.0):
        """Seconds relative to the scene. Strings are spoken phrases."""
        if value is None:
            return default
        if isinstance(value, str):
            return max(0.0, W.find(self.words, value, scene["_start"]) - scene["_start"])
        return float(value)

    # ------------------------------------------------------------ layers
    def background(self, scene, t):
        bg = scene.get("background", {"color": "#000000"})
        size = (self.W, self.H)
        if "video" in bg:
            key = id(bg)
            if key not in self._videos:
                self._videos[key] = VideoFrames(bg["video"], bg.get("from", 0), scene["_end"] - scene["_start"],
                                                size, min(self.fps, 24), self.cache)
            v = self._videos[key]
            return ("vid", key, v.key(t)), lambda: self._dim(v.frame(t), bg)
        if "image" in bg:
            def make():
                im = load(bg["image"])
                k = max(self.W / im.width, self.H / im.height)
                im = im.resize((math.ceil(im.width * k), math.ceil(im.height * k)), Image.LANCZOS)
                l, tp = (im.width - self.W) // 2, (im.height - self.H) // 2
                return self._dim(im.crop((l, tp, l + self.W, tp + self.H)), bg)
            return ("img", bg["image"], bg.get("dim", 0)), make
        return (("paper", bg.get("color"), bg.get("texture")),
                lambda: textures.paper(bg.get("color", "#000000"), *size, bg.get("texture", "flat"),
                                       bg.get("seed", 0)).copy())

    def _dim(self, im, bg):
        if bg.get("blur"):
            im = im.filter(ImageFilter.GaussianBlur(bg["blur"] * self.W / 1080))
        if bg.get("dim"):
            black = Image.new("RGBA", im.size, (0, 0, 0, 255))
            im = Image.blend(im, black, bg["dim"])
        return im

    def sprite(self, el, t, scene):
        """Return (cache_key, factory) for the element's artwork at its final pixel size."""
        kind = el.get("type", "image")
        if kind == "image":
            src = el.get("src")
            if "frames" in el:
                i = int(t / el.get("hold", 0.25))
                i = i % len(el["frames"]) if el.get("loop", True) else min(i, len(el["frames"]) - 1)
                src = el["frames"][i]
            im = load(src)
            if "h" in el:
                h = el["h"] * self.H
                w = im.width * h / im.height
            else:
                w = el.get("w", 0.5) * self.W
                h = im.height * w / im.width
            size = (max(1, round(w)), max(1, round(h)))
            flip = el.get("flip", False)

            def make():
                out = im.resize(size, Image.LANCZOS)
                if flip:
                    out = out.transpose(Image.FLIP_LEFT_RIGHT)
                if el.get("border"):
                    out = sticker(out, max(2, round(el["border"] * self.W / 1080)))
                return out
            return ("image", src, size, flip, el.get("border")), make
        if kind == "paper":
            size = (round(el.get("w", 0.5) * self.W), round(el.get("h", 0.2) * self.H))
            args = (el.get("shape", "rect"), el.get("color", "#eee6d2"), *size)
            kw = dict(texture=el.get("texture", "card"), seed=el.get("seed", 1), points=el.get("points"),
                      tail=tuple(el.get("tail", (0.25, 1.0))))
            return ("paper", json.dumps([args, kw])), lambda: textures.shape(*args, **kw)
        if kind == "text":
            text = el["text"]
            if el.get("reveal") == "type":
                n = max(0, int((t - self.when(el.get("at_time"), scene)) * el.get("cps", 18)))
            else:
                n = len(text)
            return ("text", id(el), min(n, len(text))), lambda: self.text_block(el, text, n)
        raise ValueError(f"unknown element type {kind}")

    def text_block(self, el, text, n):
        size = max(8, round(el.get("size", 0.045) * self.W))
        f = font(SERIF, size)
        maxw = el.get("w", 0.8) * self.W
        lines = []
        for raw in text.split("\n"):
            cur = ""
            for word in raw.split():
                trial = (cur + " " + word).strip()
                if cur and f.getlength(trial) > maxw:
                    lines.append(cur)
                    cur = word
                else:
                    cur = trial
            lines.append(cur)
        lh = round(size * 1.25)
        img = Image.new("RGBA", (round(maxw) + size, lh * len(lines) + size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        left = n
        for i, line in enumerate(lines):
            x = (img.width - f.getlength(line)) / 2     # positions fixed by the full line, so typing doesn't shift
            d.text((x, i * lh), line[:max(0, left)], font=f, fill=el.get("color", "#2b1a14"))
            left -= len(line) + 1
        return img

    def orbit_text(self, canvas, el, t):
        """Lettering that travels around a rounded rectangle."""
        cx, cy = el.get("pos", [0.5, 0.45])
        w, h = el.get("w", 0.8) * self.W, el.get("h", 0.6) * self.H
        a, b = w / 2, h / 2
        pts = []
        for i in range(721):        # superellipse ~ rounded rectangle
            th = 2 * math.pi * i / 720
            c, s = math.cos(th), math.sin(th)
            pts.append((cx * self.W + a * math.copysign(abs(c) ** 0.4, c), cy * self.H + b * math.copysign(abs(s) ** 0.4, s)))
        cum = [0.0]
        for p, q in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.dist(p, q))
        total = cum[-1]
        f = font(SERIF, round(el.get("size", 0.042) * self.W))
        s = el.get("speed", 0.06) * total * t
        j_text = el["text"] + "    "
        used = 0.0
        for ch in j_text:
            adv = f.getlength(ch)
            if used + adv > total:
                break
            pos = (s + used + adv / 2) % total
            used += adv
            if ch == " ":
                continue
            lo, hi = 0, len(cum) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if cum[mid] <= pos else (lo, mid)
            (x0, y0), (x1, y1) = pts[lo], pts[hi]
            k = (pos - cum[lo]) / max(1e-6, cum[hi] - cum[lo])
            x, y = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            box = f.size * 2
            g = Image.new("RGBA", (box, box), (0, 0, 0, 0))
            ImageDraw.Draw(g).text((box / 2, box / 2), ch, font=f, fill=el.get("color", "#ffffff"), anchor="mm")
            g = g.rotate(-ang, resample=Image.BICUBIC)
            canvas.alpha_composite(g, (round(x - box / 2), round(y - box / 2)))

    def place(self, el, t, scene, index):
        """Position, angle, scale and opacity of an element at scene time t (or None if off)."""
        x, y = el.get("pos", [0.5, 0.45])
        angle, scale, alpha = el.get("rotate", 0.0), 1.0, el.get("opacity", 1.0)
        length = scene["_end"] - scene["_start"]
        enter = el.get("enter", {})
        t0 = self.when(enter.get("t", el.get("at_time")), scene)
        if t < t0:
            return None
        k = ease((t - t0) / max(0.01, enter.get("dur", 0.5)))
        kind = enter.get("kind", "cut")
        if kind == "fade":
            alpha *= k
        elif kind == "pop":
            scale *= 0.6 + 0.4 * k + 0.12 * math.sin(k * math.pi)
        elif kind == "slide":
            dx, dy = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}[enter.get("from", "left")]
            dist = enter.get("dist", 1.1)
            x += dx * dist * (1 - k)
            y += dy * dist * (1 - k)
        leave = el.get("exit")
        if leave:
            t1 = self.when(leave.get("t"), scene, length - leave.get("dur", 0.5))
            if t >= t1:
                j = (t - t1) / max(0.01, leave.get("dur", 0.5))
                if j >= 1:
                    return None
                if leave.get("kind", "slide") == "fade":
                    alpha *= 1 - j
                else:
                    dx, dy = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}[leave.get("to", "right")]
                    x += dx * 1.1 * j * j
                    y += dy * 1.1 * j * j
        seed = el.get("seed", index)
        for m in el.get("motion", []):
            mk, per, ph = m["kind"], m.get("period", 1.6), m.get("phase", 0.0)
            start = self.when(m.get("t"), scene, t0)
            u = max(0.0, t - start)
            wave = math.sin(2 * math.pi * (u / per + ph))
            if mk == "bob":
                y += m.get("amp", 0.008) * wave
            elif mk == "sway":
                angle += m.get("deg", 4) * wave
            elif mk == "boil":
                r = random.Random(seed * 1000 + int(t * m.get("fps", 6)))
                x += r.uniform(-1, 1) * m.get("amp", 0.002)
                y += r.uniform(-1, 1) * m.get("amp", 0.002)
                angle += r.uniform(-1, 1) * m.get("deg", 0.5)
            elif mk in ("drift", "walk"):
                p = min(1.0, u / max(0.01, m.get("dur", length - start)))
                tx, ty = m.get("to", [x, y])
                x, y = x + (tx - x) * p, y + (ty - y) * p
                if mk == "walk" and p < 1:
                    y -= m.get("hop", 0.012) * abs(math.sin(math.pi * u / m.get("stride", 0.3)))
                    angle += m.get("deg", 3) * math.sin(math.pi * u / m.get("stride", 0.3))
            elif mk == "spin":
                angle += m.get("speed", 30) * u
            elif mk == "grow":
                p = min(1.0, u / max(0.01, m.get("dur", length - start)))
                scale *= 1 + (m.get("to", 1.3) - 1) * p
            else:
                raise ValueError(f"unknown motion {mk}")
        return x, y, angle, scale, alpha

    # ------------------------------------------------------------ frame
    def plan(self, t):
        """Everything that determines the picture at time t: (signature, paint function)."""
        scene = next((s for s in self.scenes if s["_start"] <= t < s["_end"]), self.scenes[-1])
        rel = t - scene["_start"]
        step = scene.get("step_fps", self.step)
        q = math.floor(rel * step + 1e-6) / step        # quantised time -> stop-motion feel
        bgkey, bgmake = self.background(scene, rel)
        ops, sig = [], [bgkey]
        for i, el in enumerate(scene.get("elements", [])):
            pl = self.place(el, q, scene, i)
            if pl is None:
                continue
            if el.get("type") == "orbit_text":
                ops.append(("orbit", el, q))
                sig.append(("orbit", i, q))
                continue
            key, make = self.sprite(el, q, scene)
            vals = tuple(round(v, 4) for v in pl)
            ops.append(("sprite", el, make, vals))
            sig.append((i, key, vals))
        cap = next((c for a, b, c in self.captions if a <= t < b), None)
        sig.append(cap)

        def paint():
            canvas = bgmake()
            for op in ops:
                if op[0] == "orbit":
                    self.orbit_text(canvas, op[1], op[2])
                    continue
                _, el, make, (x, y, angle, scale, alpha) = op
                self.stamp(canvas, el, make(), x, y, angle, scale, alpha)
            if cap:
                self.caption(canvas, cap)
            return canvas.convert("RGB")

        return repr(sig), paint

    def stamp(self, canvas, el, art, x, y, angle, scale, alpha):
        px, py = el.get("pivot", [0.5, 0.5])         # rotation / scaling centre within the artwork
        cx, cy = x * self.W, y * self.H
        if scale != 1.0:
            art = art.resize((max(1, round(art.width * scale)), max(1, round(art.height * scale))), Image.BILINEAR)
        ox, oy = (px - 0.5) * art.width, (py - 0.5) * art.height
        if angle:
            r = math.radians(angle)
            # keep the pivot fixed while rotating about the image centre
            cx += ox - (ox * math.cos(r) - oy * math.sin(r))
            cy += oy - (ox * math.sin(r) + oy * math.cos(r))
            art = art.rotate(-angle, resample=Image.BICUBIC, expand=True)
        if alpha < 1:
            art = art.copy()
            art.putalpha(art.getchannel("A").point(lambda v: int(v * max(0, alpha))))
        left, top = round(cx - art.width / 2), round(cy - art.height / 2)
        if el.get("silhouette"):                      # flat cast-shadow figure
            sil = Image.new("RGBA", art.size, el["silhouette"])
            sil.putalpha(art.getchannel("A").point(lambda v: int(v * el.get("shadow_strength", 0.45) * alpha)))
            art = sil
        sh = el.get("shadow", 0)
        if sh:
            off = round(sh * self.W / 1080)
            a = art.getchannel("A").point(lambda v: int(v * 0.35))
            pad = off * 2
            blur = Image.new("L", (art.width + pad * 2, art.height + pad * 2), 0)
            blur.paste(a, (pad, pad))
            blur = blur.filter(ImageFilter.GaussianBlur(off * 0.6))
            dark = Image.new("RGBA", blur.size, (20, 10, 10, 0))
            dark.putalpha(blur)
            paste(canvas, dark, left - pad + off, top - pad + off)
        paste(canvas, art, left, top)

    def caption(self, canvas, text):
        f = font(SANS, round(self.W * 0.042))
        d = ImageDraw.Draw(canvas)
        d.text((self.W / 2, self.H * self.board.get("caption_y", 0.76)), text, font=f, anchor="mm",
               fill="#ffe36e", stroke_width=max(1, round(self.W * 0.0055)), stroke_fill="#241a08")

    # ------------------------------------------------------------ output
    def still(self, t):
        return self.plan(t)[1]()

    def render(self, out, audio=None):
        audio = audio or self.board.get("audio")
        n = int(math.ceil(self.duration * self.fps))
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.W}x{self.H}", "-r", str(self.fps), "-i", "-"]
        if audio:
            cmd += ["-i", str(ROOT / audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                "-t", f"{self.duration:.3f}", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        last_sig, raw, painted = None, b"", 0
        for i in range(n):
            sig, paint = self.plan(i / self.fps)
            if sig != last_sig:                       # held drawings are painted once
                raw, last_sig = paint().tobytes(), sig
                painted += 1
            proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
        return n, painted


def paste(canvas, art, left, top):
    """alpha_composite that tolerates off-canvas positions."""
    l, t = max(0, -left), max(0, -top)
    r, b = min(art.width, canvas.width - left), min(art.height, canvas.height - top)
    if r > l and b > t:
        canvas.alpha_composite(art, (left + l, top + t), (l, t, r, b))


def sticker(im, width):
    """White hand-cut border around a cut-out."""
    pad = width + 2
    big = Image.new("RGBA", (im.width + pad * 2, im.height + pad * 2), (0, 0, 0, 0))
    big.alpha_composite(im, (pad, pad))
    a = big.getchannel("A").filter(ImageFilter.MaxFilter(width * 2 + 1))
    out = Image.new("RGBA", big.size, (246, 241, 228, 0))
    out.putalpha(a)
    out.alpha_composite(big)
    return out
