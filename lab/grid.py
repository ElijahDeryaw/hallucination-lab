"""Magnified, gridded views for tracing by hand. Labels are coordinates on the image scaled to `width`.
  python -m lab grid scan sheet-name width x0 y0 x1 y1 step zoom"""
import sys
from PIL import Image, ImageDraw, ImageFont
import lab
Image.MAX_IMAGE_PIXELS=None
def grid(name,width,x0,y0,x1,y1,step,zoom):
    im=Image.open(lab.SCANS/f'{name}.png').convert('RGB'); k=im.width/width
    c=im.crop([int(v*k) for v in (x0,y0,x1,y1)]).resize((int((x1-x0)*zoom),int((y1-y0)*zoom)),Image.LANCZOS)
    d=ImageDraw.Draw(c,'RGBA'); f=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',15)
    for x in range((x0//step+1)*step,x1,step):
        X=(x-x0)*zoom; d.line([(X,0),(X,c.height)],fill=(255,0,255,90)); 
        for Y in (0,c.height//2): d.text((X+2,Y+2),str(x),font=f,fill=(255,255,0),stroke_width=2,stroke_fill=(0,0,0))
    for y in range((y0//step+1)*step,y1,step):
        Y=(y-y0)*zoom; d.line([(0,Y),(c.width,Y)],fill=(255,0,255,90))
        for X in (0,c.width//2): d.text((X+2,Y+2),str(y),font=f,fill=(0,255,255),stroke_width=2,stroke_fill=(0,0,0))
    return c
def main():
    n,o,*v=sys.argv[1:]; p=lab.GRIDS/f'{o}.jpg'; grid(n,*map(lambda q: int(q) if q.isdigit() else float(q),v)).save(p,quality=88); print(p)
if __name__=='__main__': main()
