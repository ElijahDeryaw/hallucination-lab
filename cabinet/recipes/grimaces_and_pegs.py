# makes: h_scream h_fang h_tongue h_startled h_shout h_grump h_eyeroll h_doze h_snoot peg_wood peg_blue peg_dolly teacup
# from: grimaces doctors antiquaries snuffers peg1 peg3 peg4 teacup
import numpy as np, lab
from lab import kit, scrap as s
# (name, print, box it occupied on the viewing sheet, outline traced on that view)
BOX = {"grimaces": (70,4,830,896), "doctors": (992,4,1707,896), "antiquaries": (60,938,839,1830), "snuffers": (1034,938,1666,1830)}
HEADS = {
 "h_scream": ("grimaces",[(410,345),(430,325),(470,318),(520,330),(550,360),(558,420),(540,470),(500,505),(460,515),(425,495),(405,450),(400,390)]),
 "h_fang": ("grimaces",[(310,90),(360,62),(420,68),(465,100),(490,160),(488,240),(470,290),(430,275),(400,300),(360,290),(330,250),(305,190),(300,130)]),
 "h_tongue": ("grimaces",[(215,300),(240,265),(300,255),(355,280),(390,330),(398,390),(385,440),(360,470),(320,482),(285,470),(250,430),(215,390)]),
 "h_startled": ("doctors",[(1380,380),(1420,342),(1480,335),(1540,355),(1560,410),(1562,470),(1530,510),(1520,548),(1475,560),(1430,552),(1395,505),(1378,460),(1370,420)]),
 "h_shout": ("doctors",[(1115,480),(1130,420),(1175,395),(1235,398),(1275,420),(1295,465),(1290,520),(1265,535),(1245,560),(1205,568),(1150,590),(1120,560)]),
 "h_grump": ("doctors",[(1165,180),(1190,120),(1240,95),(1300,105),(1330,150),(1325,230),(1305,275),(1255,285),(1215,262),(1195,232),(1168,228)]),
 "h_eyeroll": ("snuffers",[(1215,1290),(1225,1245),(1265,1210),(1320,1208),(1360,1240),(1372,1290),(1358,1350),(1320,1385),(1275,1380),(1240,1355)]),
 "h_doze": ("snuffers",[(1345,1300),(1370,1250),(1420,1235),(1470,1255),(1490,1300),(1485,1350),(1470,1395),(1430,1420),(1390,1405),(1362,1370)]),
 "h_snoot": ("antiquaries",[(398,1030),(430,985),(490,972),(550,995),(575,1050),(570,1110),(545,1130),(520,1165),(470,1175),(430,1150),(405,1110)]),
}
out = {}
for n,(src,pts) in HEADS.items():
    x0,y0,x1,y1 = BOX[src]
    out[n] = s.poly_cut(s.art(src), [((x-x0)/(x1-x0),(y-y0)/(y1-y0)) for x,y in pts])
out["peg_wood"] = s.largest(s.ai_cut(s.crop(s.art("peg1"),0.08,0.07,0.76,0.87), threshold=0.5))
out["peg_blue"] = s.largest(s.ai_cut(s.crop(s.art("peg3"),0.45,0.37,0.97,0.76), threshold=0.5))
out["peg_dolly"] = s.largest(s.trim(kit.matte(s.art("peg4"), tol=0.08, band=2)))
out["teacup"] = s.ai_cut(s.art("teacup"))
tiles=[]
bg = np.zeros((420,420,3),np.float32); bg[:] = (0.15,0.45,0.45)
for n,p in out.items():
    kit.save(p, kit.CUT/f"{n}.png")
    q = s.size(p, height=400) if p.shape[0]>p.shape[1] else s.size(p, width=400)
    t = bg.copy(); kit.over(t,q,10,10); tiles.append(t)
while len(tiles)%5: tiles.append(bg.copy())
kit.save(np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]), lab.GRIDS/"cut-cuts2.jpg")
