# makes: moth
# from: saturnia
from lab import kit
kit.save(kit.matte(kit.load(kit.ART / "saturnia.png"), tol=0.13, band=3, box=(0.11, 0.30, 0.95, 0.77))[:1022], kit.CUT / "moth.png")
