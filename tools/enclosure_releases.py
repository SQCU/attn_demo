"""Compare one complete buffer to ragged calls on the same RGB and PCM sources."""
from argparse import ArgumentParser
from hashlib import sha256
from random import Random
from resource import RUSAGE_SELF, getrusage

from src.data.header import analyze_file, ReleaseReader, ReleaseWriter, video_fields


def groups(n,seed,availability="high"):
    """Only the acquisition driver can introduce a new availability key."""
    match availability:
        case "aot":
            yield n
            return
        case "low":
            lo,hi = 63,128
        case "high":
            lo,hi = 3,7
        case _:
            raise ValueError("unknown release schedule")
    rng = Random(seed)
    while n > hi:
        k = rng.randint(lo,min(hi,n-lo))
        yield k
        n -= k
    yield n


def receive(receiver,publication):
    """Switch transport in the middle of the release, including a partial digit."""
    split = len(publication.wire)//3
    first = not receiver.started
    yield from receiver.read(publication.wire[:split])
    used = receiver.current.position[0] - int(not first) if split else 0
    yield from receiver.consume(memoryview(publication.tokens)[used:])


def visit(images,sound,count,options,writer,reader,replay):
    w,h = options.width,options.height
    x = images.read(count*w*h*3)
    y = sound.read(count*options.samples*4)
    if len(x) != count*w*h*3 or len(y) != count*options.samples*4:
        raise EOFError("partial input observation")
    description = analyze_file(x+y,"video",width=w,height=h,frames=count,
                               fps=options.fps,channels=2,rate=options.rate)
    published = writer.publish(description)
    sites = sum(map(len,description.payload))
    del description
    restored, = receive(reader,published)
    again = replay.publish(restored)
    canonical = published == again
    del again
    a,b = video_fields(restored)
    return a,b,(a==x and b==y and canonical),sites,published


def present(lengths,options):
    writer,reader,replay = ReleaseWriter(),ReleaseReader(),ReleaseWriter()
    visual,acoustic = sha256(),sha256()
    sites = passed = 0
    digits = -1  # skip the single input-only start
    octets = 0
    headers = []
    with open(options.rgb,"rb") as images,open(options.pcm,"rb") as sound:
        for count in lengths:
            x,y,exact,n,p = visit(images,sound,count,options,writer,reader,replay)
            visual.update(x)
            acoustic.update(y)
            passed += exact
            sites += n
            digits += len(p.tokens)
            octets += len(p.wire)
            headers.append(p.header_digits)
            del p,x,y
        if images.read(1) or sound.read(1):
            raise ValueError("input extends past the declared release")
    final = writer.finish()
    list(reader.read(final.wire))
    print(f"releases={lengths} exact_and_canonical={passed}/{len(lengths)} "
          f"closed={reader.closed and replay.finish()==final}")
    print(f"header_digits={headers} sites={sites} digits={digits+len(final.tokens)} "
          f"wire={octets+len(final.wire)}")
    print("RGB",visual.hexdigest(),"PCM",acoustic.hexdigest(),flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("rgb")
    p.add_argument("pcm")
    p.add_argument("--frames",type=int,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--width",type=int,default=384)
    p.add_argument("--height",type=int,default=240)
    p.add_argument("--fps",type=int,default=50)
    p.add_argument("--rate",type=int,default=48000)
    args = p.parse_args()
    args.samples,rem = divmod(args.rate,args.fps)
    if rem:
        raise ValueError("use explicit per-release PCM lengths for fractional boundaries")
    for availability in ("aot","low","high"):
        present(list(groups(args.frames,args.seed,availability)),args)
    print("maximum RSS (platform units)",getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
