"""Gather candidate art in bulk and lay it out as numbered contact sheets.

  python -m lab hunt wants.json
wants.json = {"sheet-name": [["source", "query", count, "type?"], ...]}
"""
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import lab
from lab import archives as sources
from lab.sheets import fetch_images, sheet

HUNT = lab.HUNT


def cleveland_typed(q, n, kind=None):
    url = (f"https://openaccess-api.clevelandart.org/api/artworks/?q={sources.quote(q)}&cc0=1&has_image=1&limit={n}"
           + (f"&type={sources.quote(kind)}" if kind else ""))
    out = []
    for a in sources.get_json(url)["data"]:
        im = a.get("images") or {}
        if "web" in im:
            out.append(sources.item("cleveland", a["title"], im["web"]["url"], (im.get("print") or im["web"])["url"],
                                    "CC0", a.get("url"), "Cleveland Museum of Art"))
    return out


def one(want):
    src, q, n, *kind = want
    try:
        if src == "cleveland":
            return cleveland_typed(q, n, kind[0] if kind else None)
        return sources.IMAGE_SOURCES[src](q, n)
    except Exception as e:
        print(f"  ({src} '{q}': {str(e)[:80]})")
        return []


def main():
    wants = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for name, rows in wants.items():
        with cf.ThreadPoolExecutor(3) as ex:
            hits = [h for group in ex.map(one, rows) for h in group]
        (HUNT / f"{name}.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        thumbs = fetch_images([h["thumb"] for h in hits])
        keep = [(i, h, t) for i, (h, t) in enumerate(zip(hits, thumbs))]
        sheet([(f"{i} {h['title']}", t) for i, h, t in keep], HUNT / f"{name}.jpg", cell=300, cols=6)
        print(name, len(hits), "->", HUNT / f"{name}.jpg")


if __name__ == "__main__":
    main()
