"""Keeps the lab honest: what exists, what it leans on, what is missing. Everything here is read off the
folders and their notes, so nothing has to be written down twice."""
import datetime
import json
import re
import shutil
from collections import Counter

import lab
from lab import build

NEW_NOTE = """---
title: {title}
status: on the table
date: {date}
world:
moves:
feeling:
---

**What is in this painting that nobody has noticed?**

**What happens, in one sentence a child would repeat?**

**Why is it not a joke, and not a trick?**

**Which habit does it break?** (`python -m lab habits`)

## What happened

"""

NEW_PIECE = '''"""{TITLE}
World:
What happens: """
import cv2, numpy as np
from lab import kit, world as w, reel as r
from lab.reel import N, TAU


def frame(i):
    """Pose i of N, as float32 RGB 0..1. Pose N must be pose 0."""
    raise NotImplementedError("look at the painting for a while first")


if __name__ == "__main__":
    r.go(frame, face=0)
'''


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _set(folder, **kv):
    f = folder / "note.md"; t = f.read_text(encoding="utf-8")
    for k, v in kv.items():
        t, n = re.subn(rf"^{k}:.*$", lambda _: f"{k}: {v}", t, count=1, flags=re.M)
        if not n: raise SystemExit(f"{f} has no '{k}:' line")
    f.write_text(t, encoding="utf-8", newline="\n")


def walls():
    for p in lab.works():
        n, _ = lab.note(p)
        print(f"{p.parent.name:7} {p.name:32} {n.get('status', 'no note'):18} {n.get('world', '')}")


def habits():
    """Sameness is hard to see from inside. This counts it."""
    works = [p for p in lab.works() if lab.note(p)[0]]
    uses, moves = Counter(), Counter()
    for p in works:
        s, c = build.materials(p); uses.update(s | c)
        moves.update(m.strip() for m in lab.note(p)[0].get("moves", "").split(",") if m.strip())
    print("moves the lab has made, most worn first:"); print("  " + "\n  ".join(f"{n} x {m}" for m, n in moves.most_common()))
    print("\nmaterials it keeps reaching for:"); print("  " + ", ".join(f"{m} ({n})" for m, n in uses.most_common(12)))
    never = sorted({j.stem for j in lab.SCANS.glob("*.json")} - set(uses))
    print("\nin the cabinet, never used in a work:"); print("  " + ", ".join(never))
    print("\nIf the next piece uses the top of these lists, it should have a very good reason.")


def new(*words):
    title = " ".join(words) or "untitled"; d = lab.TABLE / _slug(title)
    if d.exists(): raise SystemExit(f"{d} is already there")
    d.mkdir(parents=True)
    (d / "note.md").write_text(NEW_NOTE.format(title=title, date=datetime.date.today()), encoding="utf-8", newline="\n")
    (d / "piece.py").write_text(NEW_PIECE.format(TITLE=title.upper()), encoding="utf-8", newline="\n")
    print(d); print("Before you start:\n"); habits()


def hang(key):
    p = lab.find(key)
    if p.parent != lab.TABLE: raise SystemExit(f"{p.name} is not on the table")
    for f in ("note.md", "loop.mp4", "face.jpg", "preview.webp"):
        if not (p / f).exists(): raise SystemExit(f"{p.name} has no {f} yet")
    n = 1 + max([int(m.group(1)) for q in lab.PIECES.iterdir() if (m := re.match(r"(\d+)-", q.name))] or [0])
    _set(p, status="hung"); q = lab.PIECES / f"{n}-{p.name}"; shutil.move(str(p), str(q)); print(q); catalogue()


def shelve(key, *why):
    p = lab.find(key)
    if not why: raise SystemExit("say why. The reason is the useful part.")
    _set(p, status="shelved"); q = lab.SHELF / re.sub(r"^\d+-", "", p.name)
    if q.exists(): raise SystemExit(f"{q} is already there")
    shutil.move(str(p), str(q))
    with open(q / "note.md", "a", encoding="utf-8", newline="\n") as f: f.write(f"\n**Shelved {datetime.date.today()}:** {' '.join(why)}\n")
    print(q); catalogue()


def _between(path, tag, text):
    t = path.read_text(encoding="utf-8"); a, b = f"<!-- {tag} -->", f"<!-- /{tag} -->"
    i, j = t.index(a) + len(a), t.index(b)
    path.write_text(t[:i] + "\n" + text + "\n" + t[j:], encoding="utf-8", newline="\n")


def catalogue():
    cells = []
    for p in (p for p in lab.works() if p.parent == lab.PIECES):
        n, _ = lab.note(p); r = f"pieces/{p.name}"
        cells.append(f'<td width="50%" valign="top"><a href="{r}/note.md"><img src="{r}/preview.webp" width="100%" alt="{n["title"]}"></a><br><b>{n["title"]}</b><br><sub>{n["world"]}</sub></td>')
    _between(lab.ROOT / "README.md", "wall", "<table>\n" + "\n".join("<tr>" + "".join(cells[i:i + 2]) + "</tr>" for i in range(0, len(cells), 2)) + "\n</table>")
    used = {}
    for p in lab.works():
        s, _ = build.materials(p)
        for k in s: used.setdefault(k, []).append(p.name)
    good = json.loads((lab.CABINET / "good-for.json").read_text(encoding="utf-8"))
    rows = ["| name | what it is | licence | good for | used in |", "|---|---|---|---|---|"]
    for j in sorted(lab.SCANS.glob("*.json")):
        m = json.loads(j.read_text(encoding="utf-8")); who = ", ".join(x for x in (m.get("creator"), m.get("date")) if x)
        title = re.sub(r"\s+", " ", m["title"]).replace("|", "/"); title = title if len(title) < 90 else title[:87] + "..."
        rows.append(f"| `{j.stem}` | [{title}]({m['page']}){' · ' + who if who else ''} | {m['license']} | {good.get(j.stem, '')} | {', '.join(used.get(j.stem, [])) or '**never**'} |")
    _between(lab.CABINET / "README.md", "scans", "\n".join(rows))
    print("README.md and cabinet/README.md are up to date")


def check():
    bad = []
    for p in lab.works():
        n, _ = lab.note(p)
        for k in ("title", "status", "date", "world", "moves"):
            if not n.get(k) and p.parent != lab.TABLE: bad.append(f"{p.name}: note.md has no {k}")
        if p.parent == lab.PIECES: bad += [f"{p.name}: no {f}" for f in ("piece.py", "face.jpg", "preview.webp") if not (p / f).exists()]
    for f in lab.SCANS.glob("*.png"):
        if not f.with_suffix(".json").exists(): bad.append(f"cabinet: {f.name} has no papers")
    for j in lab.SCANS.glob("*.json"):
        m = json.loads(j.read_text(encoding="utf-8"))
        bad += [f"cabinet: {j.name} has no {k}" for k in ("license", "page", "got", "size", "sha") if not m.get(k)]
        if not re.match(r"CC0|PDM|Public domain", m.get("license", "")): bad.append(f"cabinet: {j.stem} is {m.get('license')}, not public domain")
    for m, _ in build.recipes().values():
        bad += [f"cabinet: cut {n} is missing (python -m lab build cuts)" for n in m if not (lab.CUTS / f"{n}.png").exists()]
    for d in [*lab.ROOT.glob("*.md"), *lab.ROOT.glob("docs/*.md"), *lab.ROOT.glob("cabinet/*.md"), *lab.ROOT.glob("pieces/*/*.md"), *lab.ROOT.glob("shelf/*/*.md")]:
        for u in re.findall(r"\]\(([^)#\s]+)\)|src=\"([^\"]+)\"|href=\"([^\"]+)\"", d.read_text(encoding="utf-8")):
            u = next(x for x in u if x)
            if not u.startswith("http") and not (d.parent / u).exists(): bad.append(f"{d.relative_to(lab.ROOT)}: broken link {u}")
    print("\n".join(bad) or "all here, credited and linked"); raise SystemExit(bool(bad))
