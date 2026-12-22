"""Build CCC's two integer GPU kernels with Mesh's direct binary AIR emitter.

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
    total = width
    for delta in (1,2,4,8):
        other = shuffle(b,total,delta)
        hi = b.emit(Op.ICMP_NE,bit,b.emit(Op.AND,word,b.tid,u(delta)),u(0))
        offset = b.iadd(offset,b.emit(Op.SELECT,word,hi,other,u(0)))
        total = b.iadd(total,other)

    def copy(j,_):
        index = b.iadd(key,b.imul(b.iadd(j,u(1)),stride))
        b.ptr_store(data,b.iadd(offset,j),b.ptr_load(words,index))
        return b.iadd(j,u(1)),()

    b.for_loop(u(0),(),copy,lambda j:b.emit(Op.ICMP_ULT,bit,j,width))
    return b.build()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("silicon",help="Mesh capability key, e.g. apple_m6")
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    caps = load_air_caps(silicon_key=args.silicon)
    if caps["apple_silicon_capability"]!=args.silicon:
        raise ValueError(f"Mesh has no AIR capability for {args.silicon}")
    program = SSAModule((choices(),expand()))
    args.output.write_bytes(emit_air_metallib(program,caps,cache_dir=None))


if __name__ == "__main__":
    main()
