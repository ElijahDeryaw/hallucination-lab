"""The lab grows its own heavy things back.

Git holds the thinking: code, traces, notes, small pictures. The scans come from the museums, the cut-outs
are cut from the scans, the loops are rendered from both. Nothing already on disk is touched.

  python -m lab build                  everything that is missing
  python -m lab build scans|cuts|loops only that layer
  python -m lab build 6                just what one work needs, then the work

Every scan's .json carries `got` (the exact address), `size` and `sha` (of the decoded pixels). Traces are in
pixels, so size matters most: a scan that comes back another size is fitted to the old one, and said aloud.
"""
import concurrent.futures as cf
import hashlib
import io
import json
import re
import runpy
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image

import lab
from lab import archives

Image.MAX_IMAGE_PIXELS = 250_000_000
_slow = threading.Lock()                       # Wikimedia asks to be visited one at a time


def sha(im):
    return hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()[:20]


def address(m):
    """The exact picture we use, not the thumbnail."""
    if m.get("got"):
        return m["got"]
    if m["source"] == "commons":
        q = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&prop=imageinfo&iiprop=url"
             f"&iiurlwidth={m.get('width', 3200)}&titles={archives.quote('File:' + m['title'])}")
        ii = next(iter(archives.get_json(q)["query"]["pages"].values())).get("imageinfo")
        if ii:
            return ii[0].get("thumburl") or ii[0]["url"]
    return m["full"]


def download(m):
    if m["source"] == "commons":
        with _slow:
            time.sleep(1.5); u = address(m); b = archives.get(u, timeout=300)
    else:
        u = address(m); b = archives.get(u, timeout=300)
    return u, Image.open(io.BytesIO(b)).convert("RGB")


def stamp(name, m, url, im):
    """Write down exactly what was fetched, so it can be fetched again."""
    m = {**m, "got": url, "size": list(im.size), "sha": sha(im)}
    (lab.SCANS / f"{name}.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def scan(name):
    m = json.loads((lab.SCANS / f"{name}.json").read_text(encoding="utf-8"))
    try:
        _, im = download(m)
    except Exception as e:
        return f"  {name}: FAILED, {type(e).__name__} {e}. See {m.get('page')}"
    said = ""
    if list(im.size) != m["size"]:
        said = f" (came back {im.size}, fitted to {tuple(m['size'])})"; im = im.resize(m["size"], Image.LANCZOS)
    elif sha(im) != m["sha"]:
        said = " (same size, re-encoded by the museum)"
    tmp = lab.SCANS / f"{name}.part"; im.save(tmp, "PNG"); tmp.replace(lab.SCANS / f"{name}.png")
    return f"  {name}{said}"


def scans(only=None):
    want = [j.stem for j in sorted(lab.SCANS.glob("*.json")) if not j.with_suffix(".png").exists() and (only is None or j.stem in only)]
    print(f"scans: {len(want)} to fetch", flush=True); bad = 0
    with cf.ThreadPoolExecutor(4) as ex:
        for line in ex.map(scan, want):
            print(line, flush=True); bad += "FAILED" in line
    return bad


def recipes():
    """Which cut-outs each recipe makes, and from which scans, read off its first lines."""
    out = {}
    for f in sorted((lab.CABINET / "recipes").glob("*.py")):
        t = f.read_text(encoding="utf-8")
        out[f] = [re.search(rf"^# {k}: (.*)$", t, re.M).group(1).split() for k in ("makes", "from")]
    return out


def cuts(only=None):
    for f, (makes, froms) in recipes().items():
        need = [n for n in makes if (only is None or n in only) and not (lab.CUTS / f"{n}.png").exists()]
        if not need:
            continue
        print(f"cuts: {f.stem} for {', '.join(need)}", flush=True); scans(set(froms)); runpy.run_path(str(f), run_name="__main__")


def materials(folder):
    """Every scan and cut-out a work names in its scripts."""
    words = set(re.findall(r"""["']([A-Za-z]\w+)(?:\.png)?["']""", "\n".join(p.read_text(encoding="utf-8") for p in folder.glob("*.py"))))
    words |= {"moth"} if any("Moth(" in p.read_text(encoding="utf-8") for p in folder.glob("*.py")) else set()
    words |= {"starquilt"} if any("star." in p.read_text(encoding="utf-8") for p in folder.glob("*.py")) else set()
    have_cuts = {p.stem for p in lab.CUTS.glob("*.png")} | {n for m, _ in recipes().values() for n in m}
    return words & {j.stem for j in lab.SCANS.glob("*.json")}, words & have_cuts


def loop(folder):
    s, c = materials(folder)
    if scans(s): raise SystemExit(f"{folder.name} is missing scans")
    cuts(c)
    print("render:", folder.name, flush=True)
    return subprocess.run([sys.executable, "-m", "lab", "make", folder.name], cwd=lab.ROOT).returncode


def main(*argv):
    what = argv[0] if argv else "all"
    if what not in ("all", "scans", "cuts", "loops"):
        raise SystemExit(loop(lab.find(what)))
    bad = 0
    if what in ("all", "scans"): bad += scans()
    if what in ("all", "cuts"): cuts()
    if what in ("all", "loops"):                 # one at a time: each wants a few GB of memory
        for p in lab.works():
            if p.parent == lab.PIECES and not (p / "loop.mp4").exists(): bad += loop(p) != 0
    print("done" if not bad else f"done, with {bad} failures above")
    raise SystemExit(bool(bad))
