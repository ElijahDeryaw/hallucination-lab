"""National Gallery of Art open data (CC0), searched locally by title and by what is in the picture.

  python -m lab nga sheet-name Painting 48 "staircase|balcony" [must-also-match]
"""
import csv, json, re, sys
from pathlib import Path
import lab
from lab import archives as sources
from lab.sheets import fetch_images, sheet
csv.field_size_limit(10**9)
DATA = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/"
SLIM = lab.NGA / "slim.json"


def table():
    lab.NGA.mkdir(exist_ok=True)
    for f in ("objects.csv", "published_images.csv"):
        if not SLIM.exists() and not (lab.NGA / f).exists():
            print("first time here: fetching", f); (lab.NGA / f).write_bytes(sources.get(DATA + f, timeout=600))
    if SLIM.exists():
        return json.loads(SLIM.read_text(encoding="utf-8"))
    objs = {}
    with open(lab.NGA / "objects.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            objs[r["objectid"]] = (r["title"], r["attribution"], r["displaydate"], r["classification"], r["medium"], r["creditline"])
    rows = []
    with open(lab.NGA / "published_images.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["openaccess"] == "1" and r["viewtype"] == "primary" and r["depictstmsobjectid"] in objs:
                rows.append([r["iiifurl"], int(r["width"] or 0), int(r["height"] or 0), r["assistivetext"], *objs[r["depictstmsobjectid"]]])
    SLIM.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main():
    name, kind, n, *pats = sys.argv[1:]
    res = [re.compile(p, re.I) for p in pats]
    hits = []
    for url, w, h, text, title, who, date, cls, medium, credit in table():
        if kind != "any" and not re.search(kind, cls, re.I):
            continue
        blob = f"{title} {text} {credit} {medium}"
        if min(w, h) < 1000 or not all(r.search(blob) for r in res):
            continue
        score = sum(3 * len(r.findall(title)) + len(r.findall(text)) for r in res)
        hits.append((score, dict(source="nga", title=title, creator=who, date=date, license="CC0",
                    thumb=f"{url}/full/!600,600/0/default.jpg", full=f"{url}/full/!3600,3600/0/default.jpg", page=url)))
    hits.sort(key=lambda x: -x[0])
    print(name, "matches:", len(hits))
    hits = [h for _, h in hits[:int(n)]]
    (lab.HUNT / f"{name}.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
    thumbs = fetch_images([h["thumb"] for h in hits])
    sheet([(f"{i} {h['creator'][:16]}: {h['title'][:24]}", t) for i, (h, t) in enumerate(zip(hits, thumbs))],
          lab.HUNT / f"{name}.jpg", cell=330, cols=6)


if __name__ == "__main__":
    main()
