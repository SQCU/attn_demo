"""Build CCC's integer GPU kernels with Mesh's direct binary AIR emitter.

Run once at build time. All counts, words and tables are runtime buffers.
The host dispatches all operations in multiples of 32 lanes.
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


def pack(inline_width=False):
    """A 32-lane group takes one certified outer interval of up to 512 bytes.

    A lane may certify an interior cut anywhere in its sixteen-byte cell.
    A failed proof contributes no boundary. A suffix minimum transfers
    its interval to the preceding owner before any trace is written.
    """
    name = "ccc_pack_step" if inline_width else "ccc_pack_spans"
    b = _SSABuilder(name,[
        ("data",byte,R),("edges",word,R),("interior",word,R),("length",word,R),
        ("widths",byte,R),("counts",word,W),("tokens",half,W)],1,128,need_tg=True)
    data,edges,pairs,length,widths,counts,tokens = (p.value for p in b.params)
    trace = b.alloc_shared("trace",half,128*16)
    sub = lambda x,y:b.emit(Op.SUB,word,x,y)
    mask = lambda x,k:b.emit(Op.AND,word,x,u(k))
    select = lambda c,x,y:b.emit(Op.SELECT,word,c,x,y)
    eq = lambda x,k:b.emit(Op.ICMP_EQ,bit,x,u(k))
    lt = lambda x,y:b.emit(Op.ICMP_ULT,bit,x,y)
    z = lambda x:b.emit(Op.ZEXT,word,x)
    row = b.emit(Op.LSHR,word,b.tid,u(5))
    lane = mask(b.tid,31)
    descriptor = b.ptr_load(length,row)
    base = b.emit(Op.LSHR,word,descriptor,u(9))
    scratch = b.imul(sub(b.lid,lane),u(16))
    n = b.iadd(mask(descriptor,511),u(1))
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

    # for_loop is a post-tested loop. Discard the harmless probe at 1
    # in lane zero and in cells beyond the end of this interval.
    inside = lt(nominal,n)
    probe_at = select(inside,select(eq(lane,0),u(1),nominal),u(1))
    at,uncertain = b.for_loop(probe_at,(n,u(1)),probe,lambda j:lt(u(0),j))
    minimum = lambda x,y:select(lt(x,y),x,y)
    cut = select(eq(lane,0),u(0),select(b.emit(Op.AND,bit,inside,eq(uncertain,0)),at,n))
    stop,least = n,cut
    for delta in (1,2,4,8,16):
        other = shuffle(b,least,delta)
        stop = select(eq(mask(lane,delta),0),minimum(stop,other),stop)
        least = minimum(least,other)
    start = minimum(cut,stop)

    def forward(j,acc):
        x = z(b.ptr_load(data,b.iadd(base,j)))
        edge = b.ptr_load(edges,b.iadd(b.imul(acc[0],u(256)),x))
        b.ptr_store(trace,b.iadd(scratch,j),b.emit(Op.TRUNC,half,edge))
        return b.iadd(j,u(1)),(b.emit(Op.LSHR,word,edge,u(16)),)

    def reverse(j,acc):
        key = b.ptr_load(trace,b.iadd(scratch,sub(j,u(1))))
        dest = sub(acc[0],u(1))
        b.ptr_store(trace,b.iadd(scratch,dest),key)
        if inline_width:
            # Widths 1..16 take four bits. The transition table provides
            # these with the winner, removing a dependent device load.
            width = b.iadd(b.emit(Op.LSHR,word,z(key),u(12)),u(1))
        else:
            width = z(b.ptr_load(widths,z(key)))
        return sub(j,width),(dest,)

    # An empty lane contributes the identity at the group scan and
    # never enters a post-tested loop over the trace.
    active = lt(start,stop)
    empty = b.cur
    visit,join = b.new_block("visit"),b.new_block("join")
    b.emit(Op.COND_BR,None,active,visit,join)
    b.cur = visit
    b.for_loop(start,(u(0),),forward,lambda j:lt(j,stop))
    head, = b.for_loop(stop,(stop,),reverse,lambda j:lt(start,j))
    finish = b.cur
    b.emit(Op.BR,None,join)
    b.cur = join
    first = b.emit(Op.PHI,word,(stop,empty),(head,finish))
    include = sub(stop,first)
    prefix,total = scan(b,include,u(0),(1,2,4,8,16))
    b.if_then(eq(lane,0),lambda:b.ptr_store(counts,row,total))
    output = b.iadd(b.imul(row,u(512)),prefix)

    def write(j,acc):
        key = b.ptr_load(trace,b.iadd(scratch,j))
        if inline_width:
            key = b.emit(Op.TRUNC,half,mask(z(key),4095))
        b.ptr_store(tokens,b.iadd(output,sub(j,first)),key)
        return b.iadd(j,u(1)),()

    b.if_then(active,lambda:b.for_loop(first,(),write,lambda j:lt(j,stop)))
    return b.build()


def project():
    """Lower a declared sparse relation. Work is indexed by occupied rank.

    A SIMD group emits the two compact strings for 32 entries. The tag
    combines their lengths and the need for an exceptional run boundary.
    Source offsets and shape come from the existing CL3 writer.
    """
    b = _SSABuilder("ccc_project",[
        ("entries",word,R),("shape",word,R),("tags",word,W),
        ("support",byte,W),("values",byte,W)],1,256)
    pairs,info,tags,support,values = (p.value for p in b.params)
    add = b.iadd
    sub = lambda x,y:b.emit(Op.SUB,word,x,y)
    mul = b.imul
    lt = lambda x,y:b.emit(Op.ICMP_ULT,bit,x,y)
    eq = lambda x,y:b.emit(Op.ICMP_EQ,bit,x,y)
    choose = lambda c,x,y:b.emit(Op.SELECT,word,c,x,y)
    both = lambda c,d:b.emit(Op.AND,bit,c,d)
    either = lambda c,d:b.emit(Op.OR,bit,c,d)
    flag = lambda c:b.emit(Op.ZEXT,word,c)
    mask = lambda x,k:b.emit(Op.AND,word,x,u(k))
    shr = lambda x,k:b.emit(Op.LSHR,word,x,u(k))
    low = lambda x:b.emit(Op.TRUNC,byte,x)
    minimum = lambda a,c:choose(lt(a,c),a,c)
    row = shr(b.tid,5)
    lane = mask(b.tid,31)
    # One shape descriptor for eight consecutive SIMD groups.
    desc = mul(shr(b.tid,8),u(8))
    first,k,extent,positive,negative,kind,hi = (
        b.ptr_load(info,add(desc,u(j))) for j in range(7))
    local = sub(b.tid,first)
    live = lt(local,k)
    last = sub(k,u(1))
    i = minimum(local,last)
    at = lambda x:mul(add(first,x),u(2))
    site = lambda x:b.ptr_load(pairs,at(x))
    s = site(i)
    v = b.ptr_load(pairs,add(at(i),u(1)))
    zero = eq(i,u(0))
    prev = site(choose(zero,u(0),sub(i,u(1))))
    ordered = either(zero,lt(prev,s))
    enough = lt(s,add(sub(extent,k),add(i,u(1))))
    base = choose(zero,u(0),add(prev,u(2)))
    gap = sub(s,base)
    left = sub(k,i)
    free = sub(sub(extent,base),left)
    head = either(zero,lt(add(prev,u(1)),s))
    give_gap = both(both(live,head),lt(u(0),free))
    give_len = both(give_gap,both(lt(gap,free),lt(u(1),left)))
    # Contiguous until the displacement changes. The first 128 following
    # positions decide every one-digit length. All probes stay in the
    # source relation, even for inactive lanes in the last group.
    def same(d):
        j = add(i,d)
        return both(lt(j,k),eq(site(minimum(j,last)),add(s,d)))
    long_run = both(give_len,same(u(128)))
    extra = u(0)
    for step in (64,32,16,8,4,2,1):
        trial = add(extra,u(step))
        extra = choose(same(trial),trial,extra)
    # A large displacement does not force a whole group back to the
    # host. A high bit entails continuation only if at least two
    # quotients are still available at the declared upper bound.
    def digits(x,limit,enabled,shifts):
        more = enabled
        out = []
        length = u(1)
        for shift in shifts:
            bound = (1<<shift)-1
            more = both(both(more,lt(u(bound),x)),
                        lt(add(mask(x,bound),u(2*bound+1)),limit))
            out.append(more)
            length = add(length,flag(more))
        return out,length
    def digit(x):
        return low(add(mask(x,127),choose(lt(u(127),x),u(128),u(0))))
    displacements,gap_width = digits(gap,free,give_gap,(7,14))
    retry = either(long_run,both(give_gap,lt(u(0x1fffff),gap)))

    # Alternatives::index and the continued quotient stop law. Rank
    # zero is real in the observed alphabet. Octets are literal.
    neg = lt(u(0x7fffffff),v)
    magnitude = choose(neg,sub(u(0),v),v)
    raw = eq(kind,u(2))
    observed = eq(kind,u(1))
    nonzero = lt(u(0),magnitude)
    below = lt(magnitude,add(choose(neg,negative,positive),u(1)))
    admissible = both(below,either(nonzero,observed))
    valid = both(both(ordered,enough),admissible)
    error = both(live,eq(flag(valid),u(0)))
    a = sub(magnitude,u(1))
    rank = add(a,choose(neg,minimum(magnitude,positive),minimum(a,negative)))
    rank = choose(nonzero,add(rank,flag(observed)),u(0))
    rank = choose(raw,v,rank)
    cont = both(eq(flag(raw),u(0)),lt(u(127),rank))
    # The next digit exists only when the quotient is not forced.
    # A compact row can require all five digits even if the declared
    # radius is much larger than the largest actual magnitude.
    tails,length = digits(rank,hi,cont,(7,14,21,28))
    width = choose(live,length,u(0))
    lengths = add(add(choose(give_gap,gap_width,u(0)),flag(give_len)),mul(width,u(256)))
    meta = add(mul(flag(retry),u(65536)),mul(flag(error),u(1<<22)))
    prefix,total = scan(b,add(lengths,meta),u(0),(1,2,4,8,16))
    # Keep the existing 64-byte staging area per group. If it is too
    # small the normal sparse writer replays its heads from the entries.
    fits = lt(mask(total,255),u(65))
    tag = add(total,choose(fits,u(0),u(65536)))
    b.if_then(eq(lane,u(0)),lambda:b.ptr_store(tags,row,tag))
    p = add(mul(row,u(64)),mask(prefix,255))
    q = add(mul(row,u(160)),mask(shr(prefix,8),255))
    b.if_then(both(fits,give_gap),lambda:b.ptr_store(support,p,digit(gap)))
    for j,needed in enumerate(displacements,1):
        b.if_then(both(fits,needed),
                  lambda:b.ptr_store(support,add(p,u(j)),digit(shr(gap,7*j))))
    b.if_then(both(fits,give_len),lambda:b.ptr_store(support,add(p,gap_width),low(extra)))
    def first_byte():
        b.ptr_store(values,q,low(choose(cont,add(mask(rank,127),u(128)),rank)))
    b.if_then(live,first_byte)
    for j,needed in enumerate(tails,1):
        def continuation(j=j):
            b.ptr_store(values,add(q,u(j)),digit(shr(rank,j*7)))
        b.if_then(both(live,needed),continuation)
    return b.build()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("silicon",help="Mesh capability key, e.g. apple_m6")
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    caps = load_air_caps(silicon_key=args.silicon)
    if caps["apple_silicon_capability"]!=args.silicon:
        raise ValueError(f"Mesh has no AIR capability for {args.silicon}")
    program = SSAModule((choices(),expand(),pack(),pack(True),project()))
    args.output.write_bytes(emit_air_metallib(program,caps,cache_dir=None))


if __name__ == "__main__":
    main()
