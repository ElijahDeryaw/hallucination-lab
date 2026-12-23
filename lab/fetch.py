"""Download chosen hunt results at the highest useful resolution.

  python -m lab fetch interiors:0=drawing_room fish:19=fish_a
"""
import json
import sys

import lab
from lab import build

ART = lab.SCANS


def main():
    for arg in sys.argv[1:]:
        ref, name = arg.split("=")
        sheet, i = ref.split(":")
        h = json.loads((lab.HUNT / f"{sheet}.json").read_text(encoding="utf-8"))[int(i)]
        try:
            url, im = build.download(h)
        except Exception as e:
            print(name, "FAILED", e)
            continue
        im.save(ART / f"{name}.png")
        build.stamp(name, h, url, im)
        print(f"{name}: {im.width}x{im.height}  {h['title'][:60]}")


if __name__ == "__main__":
    main()
