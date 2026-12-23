"""python -m lab <command>

  look for things
    walls                             every work, and where it stands
    habits                            what the lab keeps reaching for, and what it has never touched
    nga sheet kind n "regex" ["and"]  search the National Gallery's open collection; kind is any, Painting, ...
    hunt wants.json                   search several archives at once, one numbered sheet per theme
    fetch sheet:number=name ...       bring something from a sheet into the cabinet, with its papers
    grid scan sheet width x0 y0 x1 y1 step zoom     a ruled view of a scan, for tracing

  make things
    new "a name"                      an empty table, with questions
    make work [script] [--study 0,10,20] [--dump]   render a work beside itself (study: only a sheet in scratch/)
    build [scans|cuts|loops|work]     fetch, cut and render whatever is missing on this machine
    peek work poses x0 y0 x1 y1 [zoom]              full-size details of chosen poses, side by side
    strip work [every] [cell] [columns]             a finished loop laid out pose by pose

  keep things
    hang work                         table -> pieces, with the next number
    shelve work "why"                 anywhere -> shelf, with the reason
    catalogue                         rewrite README's wall and the cabinet's catalogue from the notes
    check                             is everything here, credited and linked
"""
import re
import runpy
import sys

import lab


def make(argv):
    folder = lab.find(argv[0]); rest = argv[1:]
    script = rest.pop(0) if rest and not rest[0].startswith("--") else ("piece" if (folder / "piece.py").exists() else None)
    if not script:
        raise SystemExit(f"which one? {', '.join(p.stem for p in folder.glob('*.py'))}")
    if not (folder / f"{script}.py").exists():
        raise SystemExit(f"{folder.name} has no {script}.py")
    lab.HOME = folder
    sys.path.insert(0, str(folder)); sys.argv = [str(folder / f"{script}.py"), *rest]
    runpy.run_path(sys.argv[0], run_name="__main__")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(__doc__); return
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "make" and rest:
        make(rest)
    elif cmd in ("grid", "strip", "peek", "hunt", "fetch", "nga") and rest:
        sys.argv = [cmd, *rest]
        if cmd in ("grid", "strip", "peek"):
            __import__(f"lab.{cmd}", fromlist=["main"]).main()
        else:
            runpy.run_module(f"lab.{cmd}", run_name="__main__")
    elif cmd == "build":
        from lab import build
        build.main(*rest)
    elif cmd in ("walls", "habits", "new", "hang", "shelve", "catalogue", "check"):
        from lab import keeper
        getattr(keeper, cmd)(*rest)
    else:
        print(__doc__); raise SystemExit(1)


if __name__ == "__main__":
    main()
