# makes: family teapot cabbage eyeface profile chalkhand drawnhand pointhand
# from: fam_warm teapot cabbage eyeface profile chalkhand drawnhand pointer
import numpy as np, cv2, lab
from lab import kit, scrap as s
def keep(name, rgba):
    kit.save(rgba, kit.CUT/f"{name}.png"); return rgba
# the family: lifted off the studio card
card = s.crop(s.art("fam_warm"), 0.10, 0.025, 0.93, 0.985)
fam = keep("family", s.ai_cut(card, threshold=0.45))
pieces = [fam]
pieces.append(keep("teapot", s.ai_cut(s.art("teapot"))))
cab = s.crop(s.art("cabbage"), 0.02, 0.05, 0.98, 0.80)
pieces.append(keep("cabbage", s.trim(kit.matte(cab, tol=0.22, band=2))))
pieces.append(keep("eyeface", s.trim(kit.matte(s.crop(s.art("eyeface"),0.04,0.05,0.96,0.985), tol=0.07, band=3))))
pieces.append(keep("profile", s.trim(kit.matte(s.crop(s.art("profile"),0.06,0.09,0.90,0.985), tol=0.07, band=3))))
pieces.append(keep("chalkhand", s.ai_cut(s.crop(s.art("chalkhand"),0.02,0.35,0.55,0.97))))
pieces.append(keep("drawnhand", s.ai_cut(s.crop(s.art("drawnhand"),0.64,0.04,0.93,0.88))))
pieces.append(keep("pointhand", s.ai_cut(s.crop(s.art("pointer"),0.63,0.06,1.0,0.48))))
bg = np.zeros((520,520,3),np.float32); bg[:] = (0.15,0.45,0.45)
tiles=[]
for p in pieces:
    t = bg.copy(); k = 500/max(p.shape[:2]); q = s.size(p, height=int(p.shape[0]*k))
    kit.over(t,q,10,10); tiles.append(t)
kit.save(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]), lab.GRIDS/"cut-cuts.jpg")
