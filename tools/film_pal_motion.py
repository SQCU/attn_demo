"""Play a sampled packet as a changing wavelet field using the codec inverse."""
from argparse import ArgumentParser
from array import array
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from codec.repository_paths import repository_revision
from src.artifact_publication import write_json_atomic
from src.data.header import VolumeReader, motion_at, synthesize_visual
from src.data.live_guest.pal import CLOCK, PERIOD
from src.data.pal_render import image, movie


@cache
def face(size,bold=True):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(str(Path("/System/Library/Fonts/Supplemental")/name),size)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("episode","out","ffmpeg"):
        parser.add_argument(arg,type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    out = a.out
    out.mkdir(exist_ok=True,parents=True)
    truth = VolumeReader().read((a.episode/"target.wire").read_bytes())
    prefix,sample = [array("H",(a.episode/(k+".u16le")).read_bytes()) for k in ("prefix","sample")]
    given = VolumeReader().consume(prefix)
    held = VolumeReader().consume(prefix).consume(truth.tokens[len(prefix)+1:len(prefix)+1+len(sample)])
    model = VolumeReader().consume(prefix).consume(sample)
    section = next(reversed(given.fields))
    depth = int(section[1:])
    shape = given.shape._replace(base=depth,depth=depth)
    n = shape.samples
    per_tick = 45
    times = torch.arange((n-1)*per_tick+1,dtype=torch.float64)/per_tick
    panels = [given,held,model]
    site = next(iter(model.fields[section]))[:2]
    waves,frames = zip(*(motion_at(shape,r.fields,times) for r in panels))
    series = [w[:,*site,0].tolist() for w in waves]
    bound = max(abs(v) for row in series for v in row)
    residuals = []
    for src,w in zip(panels,waves):
        _,exact = motion_at(shape,src.fields,torch.arange(n,dtype=torch.float64))
        residuals.append(max(float((x-y).abs().max())
                             for x,y in zip(exact,synthesize_visual(src.shape,src.fields),strict=True)))
    ts = 1000*PERIOD/CLOCK
    write_json_atomic(out/"curves.json",dict(code=repository_revision(),cut=section,
        ids=sample.tolist(),tick_ms=ts,sample_ticks=times.tolist(),site=site,component="Y",
        given=series[0],held=series[1],gpt=series[2],max_native_inverse_error=residuals,
        actions=len(sample),committed=[[*key,v] for key,v in model.fields[section].items()],
        quantum=shape.quantum(section)))
    print("native RGB discrepancy",residuals,"motion site",site,"range",bound,flush=True)
    ink,paper,muted = "#f1f6fa","#0c1726","#a1b2c5"
    colors = ("#b7bfce","#53e1bf","#ffad62")
    labels = ("Inherited prefix",f"Withheld  /  {len(sample)} true IDs",f"KV draw  /  {len(sample)} GPT IDs")
    base = Image.new("RGB",(1280,720),paper)
    pen = ImageDraw.Draw(base)
    pen.text((36,24),"MOTION CHIRPLETS     /     "+section+"      +      PAL     /     "+a.episode.name,
             font=face(16),fill=colors[1])
    pen.text((34,54),"A sampled motion packet changes a Haar coefficient",font=face(35),fill=ink)
    for i,label in enumerate(labels):
        pen.text((36+i*409,121),label,fill=colors[i],font=face(22))
    pen.text((36,430),f"Luminance   /   Haar (y, x) = {site}",fill=ink,font=face(22))
    pen.text((36,467),"Vertical rules mark actual PAL samples. The curves evaluate the chirplets between them.",
             font=face(17,False),fill=muted)
    def point(i,v):
        return 112+1110*i/(len(times)-1),586-78*v/bound
    for j in range(n):
        x,_ = point(j*per_tick,0)
        pen.line((x,506,x,669),fill="#324258",width=1)
        pen.text((x,686),f"{j*ts:.2f} ms",font=face(15,False),anchor="mm",fill=muted)
    pen.line((112,586,1222,586),fill="#324258")
    for y,v in ((508,bound),(586,0),(664,-bound)):
        pen.text((93,y),f"{v:+,.0f}",font=face(14),anchor="rm",fill=muted)
    for values,col in zip(series,colors):
        pen.line([point(i,v) for i,v in enumerate(values)],fill=col,width=3)
    def video():
        for j,views in enumerate(zip(*frames,strict=True)):
            canvas = base.copy()
            for i,field in enumerate(views):
                canvas.paste(image(field).resize((392,245),Image.Resampling.NEAREST),(36+i*409,160))
            d = ImageDraw.Draw(canvas)
            x,_ = point(j,0)
            d.line((x,502,x,670),fill=ink,width=2)
            for row,col in zip(series,colors):
                _,y = point(j,row[j])
                d.ellipse((x-6,y-6,x+6,y+6),fill=col,outline=paper)
            d.text((1245,33),f"{float(times[j])*ts:06.2f} ms   /   {per_tick*CLOCK/(30*PERIOD):.1f}× slower",
                   font=face(18),fill=ink,anchor="rm")
            d.text((1245,445),f"Generated Y     {series[-1][j]:+,.2f}",fill=colors[2],font=face(22),anchor="rm")
            if j==per_tick:
                canvas.save(out/"motion.jpg",quality=96)
            yield canvas
    movie(a.ffmpeg,out/"motion.mp4",video(),30,base.size)
    movie(a.ffmpeg,out/"samples.mp4",map(image,synthesize_visual(model.shape,model.fields)),
          f"{CLOCK}/{PERIOD}",(shape.width,shape.height))


if __name__=="__main__":
    main()
