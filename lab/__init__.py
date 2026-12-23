"""The bench. Every path in the lab is decided here and nowhere else.

    cabinet/   what the world gave us (scans, cut-outs, papers)
    pieces/    finished work, one folder each
    table/     work in progress, one folder each
    shelf/     work that was put down, one folder each, with the reason
    scratch/   studies, grids, contact sheets; never committed, always safe to empty
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CABINET = ROOT / "cabinet"
SCANS, CUTS, SURFACES, NGA = CABINET / "scans", CABINET / "cuts", CABINET / "surfaces", CABINET / "nga"
PIECES, TABLE, SHELF, SCRATCH = ROOT / "pieces", ROOT / "table", ROOT / "shelf", ROOT / "scratch"
HUNT, GRIDS, POSES = SCRATCH / "hunt", SCRATCH / "grids", SCRATCH / "frames"
for _d in (SCANS, CUTS, SURFACES, PIECES, TABLE, SHELF, HUNT, GRIDS, POSES):
    _d.mkdir(parents=True, exist_ok=True)

HOME = SCRATCH / "loose"          # where a render lands; `python -m lab make` points it at the piece


def works():
    """Every folder that holds a work: finished first, then the table, then the shelf."""
    def order(p):
        n = re.match(r"(\d+)", p.name)
        return (int(n.group(1)) if n else 999, p.name)
    return [p for d in (PIECES, TABLE, SHELF) for p in sorted(d.iterdir(), key=order) if p.is_dir()]


def find(key):
    """A work by its number ('6') or by any part of its name ('afraid')."""
    all_ = works()
    hit = [p for p in all_ if p.name.split("-")[0] == key] or [p for p in all_ if p.name == key] or [p for p in all_ if key.lower() in p.name]
    if len(hit) != 1:
        raise SystemExit(f"'{key}' matches {[p.name for p in hit] or 'nothing'}. There are: {', '.join(p.name for p in all_)}")
    return hit[0]


def note(folder):
    """The front matter of a work's note.md as a dict, and the prose under it."""
    f = folder / "note.md"
    if not f.exists():
        return {}, ""
    _, head, body = f.read_text(encoding="utf-8").split("---", 2)
    return {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in head.strip().splitlines() if ":" in l)}, body.strip()
