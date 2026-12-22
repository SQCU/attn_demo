"""Measure single-coefficient support on the open CL3 movie prefix.

The only movie input is the archived level-five prefix. For each of the
first two detail levels, take the actual cut, omit one typed scalar, write
the new sparse record and recover both operands through the native inverse.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from PIL import Image
import torch

from src.data.header import (
    Transfer, Video, analyze_file, decode_tokens, file_prefix, file_reader, serialize, sparse_rows,
)
from .equivalence import PAIR, pairs, table
from .subjects import STILL


def arrays(doc):
    info = Video.read(doc.layout)
    x = bytearray(info.synthesize(Transfer(doc.plan,doc.payload)))
    size = info.pixels//info.frames
    image = bytes(x[STILL*size:(STILL+1)*size])
    return torch.frombuffer(x,dtype=torch.uint8).view(info.frames,info.height,info.width,info.lanes),image


def remove(doc,event):
    rows = list(doc.payload)
    j = event.section
    retained = ((site,value) for site,value in PAIR.iter_unpack(rows[j].packed()) if site!=event.site)
    rows[j] = sparse_rows(pairs(retained))
    return doc._replace(payload=tuple(rows))


def intervals(frame):
    """Observed changes between adjacent rows and columns of a scalar field."""
    for axis in (0,1):
        plane = frame.transpose(0,axis)
        yield [0,*((plane[1:]!=plane[:-1]).any(1).nonzero().flatten()+1).tolist(),len(plane)]


def spatial_bounds(point,section):
    coords = dict(point.coordinates)
    y,x = section.product.axes[-2:]
    return (*y.support(coords["y"]),*x.support(coords["x"]))


def parent_rows(doc,events,ledger):
    """The joint predecessor is calculated by the actual declaration.
    Only appearance has an ordinary image root. The real motion pivot
    is carried by appearance rather than occupying a second site.
    """
    for e in events:
        sec = doc.sections[e.section]
        if sec.family!="I":
            continue
        pt = sec.point(e.site)
        if pt.channel!=2:
            continue
        y,x = (i for _,i in pt.coordinates)
        y0,y1,x0,x1 = spatial_bounds(pt,sec)
        j,site = doc.plan.locate(pt)
        if not sec.depth:
            ledger.writerow((0,y,x,y0,y1,x0,x1,"-","-","-","-","root",int((j,site)==(e.section,e.site))))
            continue
        parent,_ = sec.context(e.site)
        coords = tuple((name,i) for name,_,i in parent[3])
        p = pt._replace(coordinates=coords)
        k,_ = doc.plan.locate(p)
        q = doc.sections[k]
        a,b,c,d = spatial_bounds(p,q)
        relation = ("equal" if (a,b,c,d)==(y0,y1,x0,x1) else
                    "inside" if a<=y0 and b>=y1 and c<=x0 and d>=x1 else "outside")
        ledger.writerow((sec.depth,y,x,y0,y1,x0,x1,*[i for _,i in coords],q.depth,
                         int(q.depth<sec.depth),relation,int((j,site)==(e.section,e.site))))


def choose(doc,events,level):
    """Every new blue appearance scalar, then the largest-magnitude
    new blue motion quadrature with a nonzero signed frequency.
    """
    motion = []
    for e in events:
        s = doc.sections[e.section]
        if s.depth!=level or s.family not in ("I","M"):
            continue
        pt = s.point(e.site)
        if pt.channel!=2:
            continue
        if s.family=="I":
            yield e
        elif dict(pt.coordinates)["bin"]:
            motion.append(e)
    if motion:
        yield max(motion,key=lambda e:abs(e.value))


def witness(out,tape,doc,e,original,ledger,cells,trajectory):
    sec = doc.sections[e.section]
    p = sec.point(e.site)
    coords = dict(p.coordinates)
    y0,y1,x0,x1 = spatial_bounds(p,sec)
    code = f"{p.family}-{sec.depth}-{coords['y']}-{coords['x']}"
    edited = remove(doc,e)
    wire = serialize(edited)
    recovered = decode_tokens(wire)
    (out/f"{code}.cl").write_bytes(wire)
    after,image = arrays(recovered)
    changed = original[...,2]!=after[...,2]
    total = int(changed.sum())
    elsewhere = total-int(changed[:,y0:y1,x0:x1].sum())
    other = int((original[...,:2]!=after[...,:2]).sum())
    area = (y1-y0)*(x1-x0)
    delta = original[STILL,:,:,2].short()-after[STILL,:,:,2]
    ys,xs = intervals(delta)
    for a,b in zip(ys,ys[1:]):
        for c,d in zip(xs,xs[1:]):
            cells.writerow((code,a,b,c,d,int(delta[a,c])))
    # One point in the first lobe, traced at every original camera time.
    trajectory.writerow((code,y0,x0,*(original[:,y0,x0,2].short()-after[:,y0,x0,2]).tolist()))
    Image.frombytes("RGB",(after.size(2),after.size(1)),image).save(out/f"{code}.png")
    ledger.writerow((code,sec.depth,coords["y"],coords["x"],coords.get("time","-"),
                     coords.get("bin","-"),p.component,e.value,e.start,e.stop,tape[e.start:e.stop].hex(),
                     y0,y1,x0,x1,area,int((delta>0).sum()),int((delta<0).sum()),int(delta.min()),int(delta.max()),
                     total,elsewhere,other,int(edited==recovered),int(serialize(recovered)==wire),sha256(wire).hexdigest()))
    print(code,e.value,area,int((delta!=0).sum()),int(delta.min()),int(delta.max()),elsewhere,flush=True)


def examples(out,info,log):
    """Two exact monochrome observations at the same geometry as the movie.
    A uniform field and a single contrast with no occupied parent.
    """
    w,h = info.width,info.height
    neutral = bytes([128])*w
    rows = [bytes([128])*(w//2)+bytes([128+s])*(w//4)+bytes([128-s])*(w//4) for s in (16,-16)]
    block = b"".join(r*(w//4) for r in rows)+neutral*(h-w//2)
    for name,raw in (("constant",bytes([160])*(w*h)),("one-term",block)):
        doc = analyze_file(raw,"image",height=h,width=w,lanes=1)
        tx = doc.encode(trace=None)
        (out/(name+".cl")).write_bytes(tx.wire)
        decoded = decode_tokens(tx.wire)
        for depth,stage in enumerate(tx.stages[:3]):
            view = file_prefix(file_reader(retain=False).read(tx.wire[:stage.end])).baseline()
            field = view.render()
            readings = []
            for event in tx.events:
                sec = doc.sections[event.section]
                if sec.depth<=depth:
                    (y,x) = (i for _,i in sec.point(event.site).coordinates)
                    readings.append(f"({y},{x})={event.value}")
            Image.frombytes("L",(w,h),field).save(out/f"{name}-{depth}.png")
            log.writerow((name,depth,stage.end," ".join(readings) or "-",field[0],field[-1],
                          min(field),max(field),int(field==raw),int(decoded.render()==raw),int(serialize(decoded)==tx.wire)))


def observe(path,out):
    out.mkdir(parents=True,exist_ok=True)
    tape = path.read_bytes()
    frame = file_reader(retain=False).read(tape)
    with ExitStack() as stack:
        def t(name,titles):
            return table(stack.enter_context((out/f"{name}.tsv").open("w")),titles)
        info = Video.read(frame.header.layout)
        geom = t("geometry","level y x y0 y1 x0 x1 parentY parentX parentLevel earlier relation located")
        rows = t("response","id level y x window bin part q start stop hex y0 y1 x0 x1 support positive negative "
                            "min max changedAll outsideAll otherChannelsAll recovered replay sha256")
        cells = t("cells","id y0 y1 x0 x1 delta")
        history = t("traces","id y x "+" ".join(f"f{i}" for i in range(info.frames)))
        examples(out,info,t("fields","input level stop coefficients topLeft bottomRight min max exact fullInverse replay"))
        for level,stage in enumerate(frame.stages[:3]):
            rx = file_reader(trace=None,retain=False).read(tape[:stage.end])
            doc = file_prefix(rx).baseline()
            if level==2:
                parent_rows(doc,rx.events,geom)
            original,_ = arrays(doc)
            for e in choose(doc,rx.events,level):
                witness(out,tape,doc,e,original,rows,cells,history)
            del original


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("prefix",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    observe(args.prefix,args.out)
