"""Command line: python -m collage <command> ...   (run with -h for help)"""
import argparse
import concurrent.futures as cf
import io
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import LIBRARY, OUT, ROOT, WORK, cutout, sources, words
from .render import Film


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:50] or "x"


def checker(size, c=16):
    im = Image.new("RGBA", size, "#8a8a8a")
    d = ImageDraw.Draw(im)
    for y in range(0, size[1], c):
        for x in range(0, size[0], c):
            if (x // c + y // c) % 2:
                d.rectangle((x, y, x + c - 1, y + c - 1), fill="#b5b5b5")
    return im


def sheet(entries, out, cell=300, cols=5):
    """entries: [(label, PIL image or None)] -> numbered contact sheet."""
    rows = max(1, (len(entries) + cols - 1) // cols)
    page = Image.new("RGB", (cols * cell, rows * (cell + 34)), "#1b1b1b")
    d = ImageDraw.Draw(page)
    f = ImageFont.load_default(15)
    for i, (label, im) in enumerate(entries):
        x, y = (i % cols) * cell, (i // cols) * (cell + 34)
        if im is not None:
            t = im.convert("RGBA")
            t.thumbnail((cell - 8, cell - 8))
            bg = checker(t.size)
            bg.alpha_composite(t)
            page.paste(bg.convert("RGB"), (x + (cell - t.width) // 2, y + (cell - t.height) // 2))
        d.text((x + 6, y + cell + 6), label[:40], font=f, fill="#eeeeee")
    page.save(out, quality=88)
    return out


def fetch_images(urls):
    def one(u):
        try:
            return Image.open(io.BytesIO(sources.get(u, timeout=45, tries=2)))
        except Exception:
            return None
    with cf.ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, urls))


def cmd_search(a):
    names = a.sources.split(",") if a.sources else list(sources.IMAGE_SOURCES)
    hits = []
    with cf.ThreadPoolExecutor(len(names)) as ex:
        futs = {ex.submit(sources.IMAGE_SOURCES[n], a.query, a.n): n for n in names}
        for f in cf.as_completed(futs):
            try:
                hits += f.result()
            except Exception as e:
                print(f"  ({futs[f]} unavailable: {str(e)[:80]})")
    hits.sort(key=lambda h: h["source"])
    d = WORK / "search"
    d.mkdir(exist_ok=True)
    name = slug(a.query)
    (d / f"{name}.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
    thumbs = fetch_images([h["thumb"] for h in hits])
    sheet([(f"{i} {h['source']}: {h['title']}", t) for i, (h, t) in enumerate(zip(hits, thumbs))], d / f"{name}.jpg")
    for i, h in enumerate(hits):
        print(f"{name}:{i:<3} [{h['source']}] {h['license']:<14} {h['title'][:70]}")
    print("sheet:", d / f"{name}.jpg")


def save_raw(name, data, meta):
    d = WORK / "raw"
    d.mkdir(exist_ok=True)
    im = Image.open(io.BytesIO(data))
    ext = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "TIFF": "tif", "WEBP": "webp"}.get(im.format, "img")
    p = d / f"{name}.{ext}"
    p.write_bytes(data)
    (d / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved {p.relative_to(ROOT).as_posix()}  {im.width}x{im.height}")


def cmd_fetch(a):
    key, i = a.ref.rsplit(":", 1)
    h = json.loads((WORK / "search" / f"{key}.json").read_text(encoding="utf-8"))[int(i)]
    save_raw(a.name or slug(h["title"]), sources.get(h["full"], timeout=180), h)


def cmd_books(a):
    for d in sources.books(a.query, a.n):
        print(f"{d['identifier']:<45} {str(d.get('date', ''))[:4]}  {str(d.get('title'))[:70]}")


def cmd_pages(a):
    nums = list(range(a.start, a.start + a.count))
    ims = fetch_images([sources.page_url(a.book, n, 400) for n in nums])
    d = WORK / "pages"
    d.mkdir(exist_ok=True)
    print("sheet:", sheet([(f"page {n}", im) for n, im in zip(nums, ims)], d / f"{slug(a.book)}-{a.start}.jpg"))


def cmd_page(a):
    meta = dict(source="internet-archive", title=a.book, page=f"https://archive.org/details/{a.book}",
                license="published 1930 or earlier (US public domain); check elsewhere", leaf=a.num)
    save_raw(a.name or f"{slug(a.book)}-p{a.num}", sources.get(sources.page_url(a.book, a.num, 2000), timeout=180), meta)


def cmd_films(a):
    for d in sources.films(a.query, a.n):
        print(f"{d['identifier']:<45} {str(d.get('title'))[:80]}")


def cmd_film(a):
    url, size = sources.film_file(a.identifier)
    d = WORK / "film"
    d.mkdir(exist_ok=True)
    p = d / f"{slug(a.identifier)}.mp4"
    print(f"downloading {size / 1e6:.0f} MB ...")
    p.write_bytes(sources.get(url, timeout=900))
    p.with_suffix(".json").write_text(json.dumps(dict(source="prelinger", title=a.identifier,
                                                      page=f"https://archive.org/details/{a.identifier}")))
    print("saved", p.relative_to(ROOT).as_posix())
    import subprocess
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vf",
                    f"fps={30 / dur:.6f},scale=300:-2,tile=5x6", "-frames:v", "1", str(p.with_suffix(".jpg"))], check=True)
    print(f"sheet: {p.with_suffix('.jpg')}  (one tile every {dur / 30:.1f}s, duration {dur:.0f}s)")


def cmd_textures(a):
    print("\n".join(sources.textures(a.query, a.n)))


def cmd_texture(a):
    p = LIBRARY / f"{slug(a.asset)}.jpg"
    p.write_bytes(sources.texture_color(a.asset))
    p.with_suffix(".json").write_text(json.dumps(dict(source="ambientCG", title=a.asset, license="CC0",
                                                      page=f"https://ambientcg.com/view?id={a.asset}")))
    print("saved", p.relative_to(ROOT).as_posix())


def cmd_cut(a):
    src = Path(a.image)
    crop = [float(v) for v in a.crop.split(",")] if a.crop else None
    poly = [tuple(map(float, p.split(":"))) for p in a.polygon.split(",")] if a.polygon else None
    out = cutout.cut(Image.open(src), a.method, crop, a.tol, a.model, poly)
    p = LIBRARY / f"{a.name}.png"
    out.save(p)
    meta = src.with_suffix(".json")
    if meta.exists():
        shutil.copy(meta, p.with_suffix(".json"))
    prev = checker(out.size, 24)
    prev.alpha_composite(out)
    d = WORK / "preview"
    d.mkdir(exist_ok=True)
    prev.thumbnail((900, 900))
    prev.convert("RGB").save(d / f"{a.name}.jpg")
    print(f"saved {p.relative_to(ROOT).as_posix()} {out.size}\npreview: {d / (a.name + '.jpg')}")


def cmd_transcribe(a):
    d = WORK / "transcripts"
    d.mkdir(exist_ok=True)
    out = d / f"{slug(Path(a.audio).stem)}.json"
    data, lines = words.transcribe(a.audio, out, a.model)
    print("\n".join(lines))
    print(f"{data['duration']:.1f}s, {len(data['words'])} words -> {out.relative_to(ROOT).as_posix()}")


def cmd_still(a):
    film = Film(a.board, a.scale)
    d = WORK / "stills"
    d.mkdir(exist_ok=True)
    if a.t:
        times = [float(x) for x in a.t.split(",")]
    else:   # two moments per scene: mid-build and just before the cut
        times = [s["_start"] + (s["_end"] - s["_start"]) * f for s in film.scenes for f in (0.45, 0.93)]
    ims = [(f"t={t:.2f}", film.still(t)) for t in times]
    print("sheet:", sheet(ims, d / f"{Path(a.board).stem}.jpg", cell=520, cols=min(4, len(ims))))


def used_assets(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from used_assets(v)
    elif isinstance(node, list):
        for v in node:
            yield from used_assets(v)
    elif isinstance(node, str) and node.startswith(("library/", "work/")):
        yield node


def cmd_render(a):
    film = Film(a.board, a.scale)
    out = Path(a.out) if a.out else OUT / f"{Path(a.board).stem}.mp4"
    n, painted = film.render(out)
    lines = []
    for src in sorted(set(used_assets(film.board["scenes"]))):
        meta = (ROOT / src).with_suffix(".json")
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            lines.append(f"{m.get('title')} | {m.get('credit') or m.get('source')} | {m.get('license', 'check')} | {m.get('page')}")
    out.with_suffix(".credits.txt").write_text("\n".join(dict.fromkeys(lines)) + "\n", encoding="utf-8")
    print(f"{out}  ({n} frames, {painted} unique drawings, {film.duration:.1f}s)")


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="collage")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args):
        s = sub.add_parser(name)
        for flags, kw in args:
            s.add_argument(*flags, **kw)
        s.set_defaults(fn=fn)

    def A(*flags, **kw):
        return flags, kw

    add("transcribe", cmd_transcribe, A("audio"), A("--model", default="small.en"))
    add("search", cmd_search, A("query"), A("--sources"), A("-n", type=int, default=5))
    add("fetch", cmd_fetch, A("ref"), A("--name"))
    add("books", cmd_books, A("query"), A("-n", type=int, default=12))
    add("pages", cmd_pages, A("book"), A("--start", type=int, default=0), A("--count", type=int, default=20))
    add("page", cmd_page, A("book"), A("num", type=int), A("--name"))
    add("films", cmd_films, A("query"), A("-n", type=int, default=10))
    add("film", cmd_film, A("identifier"))
    add("textures", cmd_textures, A("query"), A("-n", type=int, default=10))
    add("texture", cmd_texture, A("asset"))
    add("cut", cmd_cut, A("image"), A("name"), A("--method", default="paper", choices=["paper", "ai", "ink", "oval", "none"]),
        A("--crop", help="l,t,r,b fractions"), A("--polygon", help="x:y,x:y,..."), A("--tol", type=float, default=38),
        A("--model", default="isnet-general-use"))
    add("still", cmd_still, A("board"), A("--t"), A("--scale", type=float, default=0.5))
    add("render", cmd_render, A("board"), A("--out"), A("--scale", type=float, default=1.0))
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
