# makes: angel tang carp orf
# from: fish_angel fish_tang fish_carp fish_orf
import numpy as np, cv2, lab
from lab import kit
specs = {"angel": ("fish_angel", (0.36,0.04,0.90,0.96)), "tang": ("fish_tang",(0.05,0.05,0.93,0.95)),
         "carp": ("fish_carp",(0.03,0.08,0.97,0.95)), "orf": ("fish_orf",(0.03,0.08,0.95,0.95))}
tiles=[]
for name,(src,box) in specs.items():
    m = kit.matte(kit.load(kit.ART/f"{src}.png"), tol=0.085, band=3, box=box)
    kit.save(m, kit.CUT/f"{name}.png")
    bg = np.zeros((900,1500,3),np.float32); bg[:] = (0.1,0.3,0.33)
    k = min(1400/m.shape[1], 850/m.shape[0]); s = cv2.resize(m,(int(m.shape[1]*k),int(m.shape[0]*k)))
    kit.over(bg,s,20,20); tiles.append(bg)
kit.save(np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])[::2,::2], lab.GRIDS/"cut-fish.jpg")
