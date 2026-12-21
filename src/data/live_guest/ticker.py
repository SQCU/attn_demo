"""One text plane of the performed scene. Its actual bytes are a source too."""
from functools import cache

import torch
from PIL import Image, ImageDraw, ImageFont


def message(rules):
    a = ("LUNAR","PARALLAX","POLAR","NIGHT","GOLD","TIDAL","ULTRA","ION")
    b = ("FLUX","GARDEN","TRANSIT","ECHO","HORIZON","RADIØ","SHELL","CHORUS")
    w,lag,width,depth = rules.shape
    g = rules.guest
    return (f"PRISM    /    {a[(g.seed+depth)%8]} {b[(width+g.add+lag+g.op)%8]}    "
            f"//    GREETINGS FROM SECTOR {g.seed:02}    /    {w:02} VOICES").encode()


@cache
def font():
    return ImageFont.load_default(size=28)


class Ticker:
    def __init__(self, data):
        text = data.decode("utf-8",errors="replace").replace("\0"," ")
        self.width = max(1,int(font().getlength(text))+6)
        glyphs = Image.new("L",(self.width,38))
        ImageDraw.Draw(glyphs).text((3,0),text,fill=255,font=font())
        self.alpha = torch.frombuffer(bytearray(glyphs.tobytes()),dtype=torch.uint8)
        self.alpha = self.alpha.view(38,self.width,1).float()/255
        self.ink = torch.tensor([235.,255.,251.])

    def draw(self, canvas, tick):
        h,w,_ = canvas.shape
        surface = torch.frombuffer(canvas,dtype=torch.uint8).view(h,w,4)
        start = (w-self.width)//2+160-(2*tick)%320
        lo,hi = max(0,start),min(w,start+self.width)
        if lo < hi:
            region = surface[39:77,lo:hi,:3]
            ink = self.alpha[:,lo-start:hi-start].flip(0)
            region.copy_(torch.lerp(region.float()*0.52,self.ink,ink).round_().byte())
