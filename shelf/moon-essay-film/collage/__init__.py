"""Paper-collage video toolkit: transcribe -> gather -> cut -> render."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "library"   # cut-outs and textures you keep (with .json credit sidecars)
WORK = ROOT / "work"         # downloads, search sheets, transcripts (safe to delete)
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
for _d in (LIBRARY, WORK, OUT, FONTS):
    _d.mkdir(exist_ok=True)
