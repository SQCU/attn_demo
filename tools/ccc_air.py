"""Build CCC's integer GPU kernels with Mesh's direct binary AIR emitter.

Run once at build time. All counts, words and tables are runtime buffers.
The host dispatches a multiple of 32 lanes in the two kernels.
"""
from argparse import ArgumentParser
from pathlib import Path

from binary_emit import Access, Const, Op, Scalar, SSAModule, _SSABuilder
from binary_emit import emit_air_metallib, load_air_caps


R, W = Access.READ, Access.WRITE
bit, byte, half, word = Scalar.I1, Scalar.I8, Scalar.I16, Scalar.I32


def u(n):
    return Const(word,n)


def shuffle(b,x,delta):
    return b.emit(Op.SHFL_XOR,word,x,Const(half,delta))


def choices():
    """Take every piece from each state, pack 32 predicates with XOR shuffles."""
    b = _SSABuilder("ccc_choices",[
        ("transitions",word,R),("words",byte,R),("stride",word,R),
        ("next",half,W),("legal",word,W)],1,256)
    edges,words,pitch,target,bits = (p.value for p in b.params)
    stride = b.ptr_load(pitch,u(0))
    state = b.emit(Op.UDIV,word,b.tid,stride)
    key = b.emit(Op.UREM,word,b.tid,stride)
    count = b.emit(Op.ZEXT,word,b.ptr_load(words,key))

    def step(j,acc):
        # High half is the next state, low half is the final winning ID.
        row = b.emit(Op.LSHR,word,acc[0],u(16))
        index = b.iadd(key,b.imul(j,stride))
        octet = b.emit(Op.ZEXT,word,b.ptr_load(words,index))
        return b.iadd(j,u(1)),(b.ptr_load(edges,b.iadd(b.imul(row,u(256)),octet)),)

    initial = b.emit(Op.SHL,word,state,u(16))
    edge, = b.for_loop(u(1),(initial,),step,lambda j:b.emit(Op.ICMP_ULE,bit,j,count))
    keep = b.emit(Op.ICMP_EQ,bit,b.emit(Op.AND,word,edge,u(65535)),key)
    dest = b.emit(Op.SELECT,word,keep,b.emit(Op.LSHR,word,edge,u(16)),u(65535))
    b.ptr_store(target,b.tid,b.emit(Op.TRUNC,half,dest))
    lane = b.emit(Op.AND,word,b.tid,u(31))
    mask = b.emit(Op.SHL,word,b.emit(Op.ZEXT,word,keep),lane)
    for delta in (1,2,4,8,16):
        mask = b.emit(Op.OR,word,mask,shuffle(b,mask,delta))
    b.if_then(b.emit(Op.ICMP_EQ,bit,lane,u(0)),
              lambda:b.ptr_store(bits,b.emit(Op.LSHR,word,b.tid,u(5)),mask))
    return b.build()


def expand():
    """One half of a SIMD group owns a mixed block of sixteen IDs."""
    b = _SSABuilder("ccc_expand",[
        ("ids",word,R),("words",byte,R),("stride",word,R),
        ("origins",word,R),("data",byte,W)],1,256)
    ids,words,pitch,origins,data = (p.value for p in b.params)
    stride = b.ptr_load(pitch,u(0))
    key = b.ptr_load(ids,b.tid)
    width = b.emit(Op.ZEXT,word,b.ptr_load(words,key))
    offset = b.ptr_load(origins,b.emit(Op.LSHR,word,b.tid,u(4)))
    offset,_ = scan(b,width,offset,(1,2,4,8))

    def copy(j,_):
        index = b.iadd(key,b.imul(b.iadd(j,u(1)),stride))
        b.ptr_store(data,b.iadd(offset,j),b.ptr_load(words,index))
        return b.iadd(j,u(1)),()

    b.for_loop(u(0),(),copy,lambda j:b.emit(Op.ICMP_ULT,bit,j,width))
    return b.build()


def scan(b,count,offset,steps):
    """Exclusive prefix and total within a power-of-two group."""
    for delta in steps:
        other = shuffle(b,count,delta)
        hi = b.emit(Op.ICMP_NE,bit,b.emit(Op.AND,word,b.tid,u(delta)),u(0))
        offset = b.iadd(offset,b.emit(Op.SELECT,word,hi,other,u(0)))
        count = b.iadd(count,other)
    return offset,count


def pack():
    """A 32-lane group takes one certified 497..512-byte interval.

    The host checks both outer cuts. Interior cuts move at most 15 bytes
    right. A failed certificate marks the whole group for exact host work.
    All lanes own nonempty intervals, including the last, even on failure.
    """
    b = _SSABuilder("ccc_pack",[
        ("data",byte,R),("edges",word,R),("interior",word,R),("length",word,R),
        ("widths",byte,R),("counts",word,W),("tokens",half,W)],1,128,need_tg=True)
    data,edges,pairs,length,widths,counts,tokens = (p.value for p in b.params)
    cuts = b.alloc_shared("cuts",word,128)
    trace = b.alloc_shared("trace",half,128*16)
    sub = lambda x,y:b.emit(Op.SUB,word,x,y)
    mask = lambda x,k:b.emit(Op.AND,word,x,u(k))
    select = lambda c,x,y:b.emit(Op.SELECT,word,c,x,y)
    eq = lambda x,k:b.emit(Op.ICMP_EQ,bit,x,u(k))
    lt = lambda x,y:b.emit(Op.ICMP_ULT,bit,x,y)
    z = lambda x:b.emit(Op.ZEXT,word,x)
    row = b.emit(Op.LSHR,word,b.tid,u(5))
    lane = mask(b.tid,31)
    base = b.imul(row,u(512))
    scratch = b.imul(sub(b.lid,lane),u(16))
    n = b.ptr_load(length,row)
    nominal = b.imul(lane,u(16))

    def probe(j,acc):
        addr = b.iadd(base,j)
        left = z(b.ptr_load(data,sub(addr,u(1))))
        right = z(b.ptr_load(data,addr))
        pair = b.iadd(b.imul(left,u(256)),right)
        plane = b.ptr_load(pairs,b.emit(Op.LSHR,word,pair,u(5)))
        hit = mask(b.emit(Op.LSHR,word,plane,mask(pair,31)),1)
        nxt = b.iadd(j,u(1))
        more = b.emit(Op.AND,bit,lt(nxt,n),lt(nxt,b.iadd(nominal,u(16))))
        more = b.emit(Op.AND,bit,more,eq(hit,1))
        return select(more,nxt,u(0)),(j,hit)

    # Lane zero needs no probe. Its harmless read at 1 is discarded.
    probe_at = select(eq(lane,0),u(1),nominal)
    at,uncertain = b.for_loop(probe_at,(u(0),u(0)),probe,lambda j:lt(u(0),j))
    start = select(eq(lane,0),u(0),at)
    failure = select(eq(lane,0),u(0),b.imul(uncertain,u(65536)))
    b.ptr_store(cuts,b.lid,start)
    b.emit(Op.BARRIER,None)
    neighbor = select(eq(lane,31),b.lid,b.iadd(b.lid,u(1)))
    stop = select(eq(lane,31),n,b.ptr_load(cuts,neighbor))

    def forward(j,acc):
        x = z(b.ptr_load(data,b.iadd(base,j)))
        edge = b.ptr_load(edges,b.iadd(b.imul(acc[0],u(256)),x))
        b.ptr_store(trace,b.iadd(scratch,j),b.emit(Op.TRUNC,half,edge))
        return b.iadd(j,u(1)),(b.emit(Op.LSHR,word,edge,u(16)),)

    b.for_loop(start,(u(0),),forward,lambda j:lt(j,stop))

    def reverse(j,acc):
        key = b.ptr_load(trace,b.iadd(scratch,sub(j,u(1))))
        dest = sub(acc[0],u(1))
        b.ptr_store(trace,b.iadd(scratch,dest),key)
        return sub(j,z(b.ptr_load(widths,z(key)))),(dest,)

    first, = b.for_loop(stop,(stop,),reverse,lambda j:lt(start,j))
    include = b.iadd(sub(stop,first),failure)
    prefix,total = scan(b,include,u(0),(1,2,4,8,16))
    b.if_then(eq(lane,0),lambda:b.ptr_store(counts,row,total))
    output = b.iadd(base,mask(prefix,65535))

    def write(j,acc):
        key = b.ptr_load(trace,b.iadd(scratch,j))
        b.ptr_store(tokens,b.iadd(output,sub(j,first)),key)
        return b.iadd(j,u(1)),()

    b.for_loop(first,(),write,lambda j:lt(j,stop))
    return b.build()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("silicon",help="Mesh capability key, e.g. apple_m6")
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    caps = load_air_caps(silicon_key=args.silicon)
    if caps["apple_silicon_capability"]!=args.silicon:
        raise ValueError(f"Mesh has no AIR capability for {args.silicon}")
    program = SSAModule((choices(),expand(),pack()))
    args.output.write_bytes(emit_air_metallib(program,caps,cache_dir=None))


if __name__ == "__main__":
    main()
