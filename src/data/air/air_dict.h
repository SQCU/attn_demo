#pragma once
#include "air_field.h"

namespace cca::air {
// One disclosed interval. Physical pages have no influence on the trie
// or the direction of the tie rule. All offsets are relative to a slab.
// The width of one decoded atom is at most 128 bytes. A 32-ID row
// therefore has width <=4096. Sixteen radix-32 high digits sum to at
// most 2048, sixteen low digits to at most 496. Every partial and final
// result of the triangular contraction is an exact binary16 integer.
inline void store_f16(V plane,V at,V x) {plane.store(at,x.u16().convert(TY_F16));}
inline V load_f16(V plane,V at) {return plane.load(at).convert(TY_I16).u32();}
template<unsigned Bits> inline void store_f16_pair(V plane,V at,V x) {
    store_f16(plane,at,x&((1u<<Bits)-1));
    store_f16(plane,at+1,x>>Bits);
}
template<unsigned Bits> inline V load_f16_pair(V plane,V at) {
    return load_f16(plane,at)+(load_f16(plane,at+1)<<Bits);
}
inline auto lengths(Region& r,V src,V off,V pos,V size,V entries) {
    V id=src.load(min(pos,size-1)).u32(),valid=id<entries;
    V j=choose(valid,id,0),first=off.load(j);
    V n=choose(pos<size,choose(valid,off.load(j+1)-first,2),0);
    return std::array{first,n,id,valid};
}
// Direct and fragmented intervals share one rank lookup. The relation,
// overlap transfer and final spelling read exactly the same bytes.
struct Spelling {
    Region& r;
    V src,parts,index,pairs,arcs,children,off,size,reverse,fragmented;
    explicit Spelling(Region& k):r(k) {}
    V byte(V logical) {
        const V i=choose(reverse,size-1-logical,logical);
        V at=r.where(fragmented,i,[&]{
            return i+parts.load(span_rank(r,index,i)*2);
        });
        return src.load(at).u32();
    }
    V root(V a,V b) {return pairs.load((a<<8)|b).u32();}
    V child(V j,V c) {
        V hi=1<<(c>>5),lo=1<<(c&31);
        V g=arcs.load(j*2+1)>>16;
        V p=arcs.load(j*2);
        auto bits=[](V v){return pop(v);};
        V k=choose((g&hi)!=0,p+tiles::rank_before(g,hi,bits),0);
        V b=children.load(k*2);
        return choose((b&lo)!=0,children.load(k*2+1)+tiles::rank_before(b,lo,bits),0);
    }
    V terminal(V node) {return arcs.load(node*2+1)&65535;}
};
// Select a disclosure by population rank. Hardware coordinates of a
// grouped dispatch are rebased to that disclosure before any byte load.
// A singleton has no directory. A byte, its lookahead and its terminal
// always resolve against one shape, even in a fragmented source.
struct Dictionary : Spelling {
    V shape,selection,offsets,pool,dst,blocks;
    V count,leaf_shift,entries,pos,gid,column,pitch;
    explicit Dictionary(Region& k,bool group=false):Spelling(k) {
        V table=k.arg(0),row=k.gid()>>5;
        V rank=k.where(table.as(TY_GI32).load(17)>1,k.u64(0),[&] {
            V map=k.arg(group?3:2);
            return span_rank(k,map,row);
        });
        shape=table.addr(rank*tiles::Stripe::fields);
        auto meta=shape.as(TY_GI32);
        gid=k.gid()-meta.load(group?15:14);
        column=meta.load(16);pitch=meta.load(13);
        size=shape.load(0);count=shape.load(1);leaf_shift=meta.load(4);
        reverse=meta.load(5)!=0;entries=meta.load(6);fragmented=meta.load(7)!=0;
        pos=shape.load(4)+gid.u64();
        pairs=k.arg(4);arcs=k.arg(5);children=k.arg(6);off=k.arg(9);pool=k.arg(10);
        V slab=k.arg(7);
        src=k.arg(1).addr(shape.load(9));parts=slab.addr(shape.load(10));
        index=slab.addr(shape.load(11));selection=slab.addr(shape.load(12));
        offsets=k.arg(8).addr(shape.load(13));dst=k.arg(11).addr(shape.load(14));
        blocks=k.arg(12).addr(choose(pitch!=0,k.u64(0),shape.load(15)));
    }
    static void init(Region& r) {
        r.init({TY_GI64,TY_GI8,TY_GI64,TY_GI64,TY_GI16,TY_GI32,
                TY_GI32,TY_GI64,TY_GI64,TY_GI32,TY_GI8,TY_GI8,TY_GI64},7);
    }
    void gather() {
        auto [start,n,id,present]=lengths(r,src.as(TY_GI16),off,pos,size,entries);
        V total=simd_sum(n);
        V bad=unite(choose((pos<size)&(id>=entries),1<<r.lane(),0));
        r.when(r.lane()==0,[&]{
            V j=gid>>5,at=column+(j&15)*pitch+2*(j>>4);
            store_f16_pair<5>(blocks.as(TY_GF16),at,total);
            r.when(pos<size,[&]{dst.as(TY_GI32).store(pos>>5,bad);});
        });
    }
    void scatter() {
        V j=gid,i=(shape.load(4)>>5)+j.u64();
        V at=column+(j&15)*pitch+2*(j>>4);
        V total=load_f16_pair<5>(blocks.as(TY_GF16),at);
        V lane=r.lane(),left=shuffle(total,r.u32(15));
        V prev=shuffle(total,(lane-1)&31);
        V prefix=choose((lane&15)==0,0,prev)+choose(lane>=16,left,0);
        r.when((i<<5)<size,[&]{offsets.store(i,prefix.u64());});
        r.when(lane==31,[&]{r.arg(7).addr(shape.load(15)).store(i>>5,(total+left).u64());});
    }
    V longest(V a,V b) {
        V start=choose((pos+1<size)&(shape.as(TY_GI32).load(12)>1),root(a,b),0);
        V extended=shape.as(TY_GI32).load(11);
        V direct=choose(start==0,r.u32(1),2);
        return r.where((start!=0)&(start<=extended),direct,[&]{
            V prefix=choose(terminal(start)==0,r.u32(1),2);
            return r.where(pos+2<size,prefix,[&]{
                V c=byte(pos+2);
                // The eight words immediately after each pair's base
                // in the third-byte table use the same codes as the CPU.
                V k=(start-1)*8+(c>>5)+tiles::pair_entries/4;
                V word=pairs.as(TY_GI64).load(k);
                V code=(word>>((c&31)*2).u64()).u32()&3;
                return r.where(code==3,code+1,[&]{
                    V at=child(start,c);
                    auto hits=r.loop(std::array{at,r.u32(3),prefix},
                        [](auto x){return x[0]!=0;},[&](auto x){
                            auto [node,n,found]=x;
                            V arc=arcs.load(node*2+1);
                            V next=r.where(((arc>>16)!=0)&(pos+n.u64()<size),r.u32(0),
                                           [&]{return child(node,byte(pos+n.u64()));});
                            return std::array{next,n+1,choose((arc&65535)!=0,n,found)};
                        });
                    return hits[2];
                });
            });
        });
    }

    // For each lane, form the two uncrossed cuts surrounding it. A cut
    // within the left halo is provisional, as is an overhanging right
    // endpoint. Else all complete covers must agree on both boundaries.
    // Resolve full words, even chains of pairs, and competing dimers in
    // parallel. The remaining starts retain every admissible port.
    V close(V a,V b,V m,V cuts,V over) {
        V lane=r.lane(),bit=1<<lane;
        V before=cuts&(bit|(bit-1));
        for(unsigned d=1;d<32;d*=2) before=before|(before>>d);
        V l=pop(before)-1;
        V after=cuts&(0-(bit<<1)),upper=(after&(0-after))-1;
        V h=pop(upper),n=h-l;
        V cap=shape.as(TY_GI32).load(12)-1;
        V closed=((l>=cap)|(pos==lane.u64()))&((after!=0)|(over==0));
        V word=shuffle(m,l);
        V longer=unite(choose(m>2,bit,0));
        V pairs_only=(longer&upper&(0-(1<<l)))==0;
        V even=pairs_only&((n&1)==0);
        V first=lane==l,odd=((lane-l)&1)!=0;
        V pair=r.where((m==2)&closed&(n==3),r.u32(0),[&]{
            return off.load(entries+1+terminal(root(a,b)));
        });
        V left=tiles::prefer_first(shuffle(pair,l),shuffle(pair,(l+1)&31));
        V lose=((word==n)&(first==0))|(even&odd)|
            (pairs_only&(n==3)&(first!=left));
        return choose(closed&lose,r.u32(1),m);
    }

    // Emit one stack of bitvectors for 32 adjacent start positions.
    // A trie path depends on the dictionary depth, never on another start.
    V prefix() {
        return tiles::predecessor_rows(shape.as(TY_GI32).load(12),(shape.load(4)!=0).u32());
    }
    V suffix() {return ((shape.load(4)+count)<size).u32()*2;}
    void relation() {
        using namespace tiles;
        pos=pos-(prefix()<<5).u64();
        V lane=r.lane(),bit=1<<lane;
        V a=byte(min(pos,size-1));
        V adjacent=intrinsic("air.simd_shuffle_down.u.i8",TY_I8,a.u8(),r.u32(1).u16()).u32();
        V b=r.where((lane==31)&(pos+1<size),adjacent,[&]{return byte(pos+1);});
        V m=longest(a,b);
        V end=lane+m;
        V interior=choose(end>=32,r.u32(~0u),below(end&31))&((0-bit)<<1);
        V crossed=unite(interior);
        V changes=unite(choose((pos+1<size)&(a!=b),bit,0));
        V over=simd_max(max(end,r.u32(32)))-32;
        V resolved=close(a,b,m,crossed^0xffffffffu,over);
        V removed=unite(choose(resolved!=m,bit,0));
        crossed=unite(choose(resolved==m,interior,0));
        m=resolved;
        V hits=unite(choose(m>1,bit,0));
        V planes=shape.as(TY_GI32).load(10);
        auto k=(gid>>5)*planes;
        auto out=dst.as(TY_GI32);
        r.when(lane==0,[&]{
            out.store(k+Candidates,hits);
            out.store(k+Crossed,crossed);
            out.store(k+Changes,changes);
            out.store(k+Overhang,over|(pop(removed)<<8));
        });
        V extra=max(m,r.u32(2))-2;
        r.loop(std::array{r.u32(Extent)},[&](auto p){return p[0]<planes;},[&](auto p){
            V value=unite(choose(((extra>>(p[0]-Extent))&1)!=0,bit,0));
            r.when(lane==0,[&]{out.store(k+p[0],value);});
            return std::array{p[0]+1};
        });
    }

    V element() const {return column+(gid>>4)+(gid&15)*pitch;}
    V inclusive() const {
        return load_f16(blocks.as(TY_GF16),element());
    }
    // Each column is one exact 16-symbol prefix, on the same plane as
    // rank blocks and coverage. A start column inherits the popcount of
    // earlier quarters of its 64-bit selection word in channel zero.
    template<bool Starts> void positions() {
        V n;
        if constexpr(Starts) {
            V word=selection.load((pos>>6)*2);
            V j=pos&63,prior=(r.u64(1)<<(j&48))-1;
            n=((word>>j)&1).u32()+choose((j&15)==0,pop(word&prior).u32(),0);
        } else n=lengths(r,src.as(TY_GI16),off,pos,size,entries)[1];
        store_f16(blocks.as(TY_GF16),element(),n);
    }
    template<bool Project> void select() {
        V j=pos>>6,k=pos&63;
        V starts=selection.load(j*2);
        V bit=r.u64(1)<<k;
        r.when((starts&bit)!=0,[&]{
            V tail=starts&((0-bit)<<1);
            V info=selection.load(j*2+1);
            V last=min(r.u64(64),size-(j<<6))+((info>>32)&tiles::reach_mask);
            V next=ctz64(tail);
            V width=(choose(tail==0,last,next)-k).u32();
            V rank;
            if constexpr(Project) rank=(inclusive()-1).u64();
            else rank=pop(starts&(bit-1));
            V base=offsets.load(pos>>leaf_shift.u64())+(info&0xffffffffu)+rank;
            V target=choose(reverse,count-1-base,base);
            V a=byte(pos);
            V id=r.where(width>1,a,[&]{
                V first=root(a,byte(pos+1));
                auto x=r.loop(std::array{first,r.u32(2)},[&](auto x){return x[1]<width;},
                     [&](auto x){return std::array{child(x[0],byte(pos+x[1].u64())),x[1]+1};});
                return terminal(x[0]);
            });
            dst.as(TY_GI16).store(target,id.u16());
        });
    }

    // Every 32 x 32 block contracts to one count. Read and replace
    // the same row on the same lane, with no threadgroup scratch.
    void rank() {
        V row=(shape.load(4)>>5)+gid.u64();
        V occupied=(row<<5)<size;
        V width=r.where(occupied,r.u32(0),[&]{return offsets.load(row).u32();});
        V local=exclusive(width);
        r.when(occupied,[&]{offsets.store(row,local.u64());});
        r.when(r.lane()==31,[&]{blocks.store(row>>5,(local+width).u64());});
    }

    // The inverse reduces widths by 32. A missing dictionary entry
    // contributes exactly its two literal octets and one provenance bit.
    template<bool Measure,bool Project=false> void expand() {
        auto [start,n,id,present]=lengths(r,src.as(TY_GI16),off,pos,size,entries);
        V row=pos>>5;
        if constexpr(Measure) {
            V total=simd_sum(n);
            V bad=unite(choose((pos<size)&(id>=entries),1<<r.lane(),0));
            r.when(r.lane()==0,[&]{
                dst.as(TY_GI32).store(row,bad);
                offsets.store(row,total.u64());
            });
        } else {
            // Only the owning lane reads and updates the row, including
            // a partial last row. The local sum cannot exceed 1024*128.
            V first=r.lane()==0;
            V local=r.where(first,r.u32(0),[&]{return offsets.load(row).u32();});
            V totals=blocks,rank;
            if constexpr(Project) {
                totals=r.arg(7).addr(shape.load(15));
                V width=inclusive();
                V left=shuffle(width,r.u32(15));
                rank=width-n+choose(r.lane()>=16,left,0);
            } else rank=exclusive(n);
            V origin=totals.load(row>>5)+shuffle(local,r.u32(0)).u64();
            V where=origin+rank.u64();
            r.when(first,[&]{offsets.store(row,origin);});
            r.loop(std::array{r.u32(0)},[&](auto x){return x[0]<n;},[&](auto x){
                V k=x[0];
                V b=r.where(present,(id>>((8*k)&31)).u8(),[&]{return pool.load(start+k);});
                dst.store(where+k.u64(),b);
                return std::array{k+1};
            });
        }
    }
};
template<auto F,bool Group=false> void dictionary(Region& r) {
    Dictionary::init(r);
    (Dictionary{r,Group}.*F)();
}

// Each lane owns one vertex of a byte-boundary DAG. Frontier k contains
// precisely those vertices whose shortest suffix has k entries. All
// vertices in the frontier read the previous frontier simultaneously.
// No edge crosses a cut. Incomplete components keep their full relation
// for the same overhang contraction that handles inter-strip products.
struct Cover {
    Dictionary& d;
    Region& r;
    V table,correction,stride,before,origin,rows,zero,none;
    Cover(Dictionary& book):d(book),r(d.r),table(d.dst.as(TY_GI32)),
        correction(d.dst.as(TY_GI64)),stride(d.shape.as(TY_GI32).load(10)),
        before(d.prefix()),origin(d.shape.load(4)-(before<<5).u64()),
        rows(((d.count.u32()+63)>>6)*2+before+d.suffix()),zero(r.u32(0)),none(r.u32(UINT32_MAX)) {
        correction=correction.addr((rows>>1)*stride);
    }
    V field(V j,unsigned kind) {
        return r.where(j<rows,zero,[&]{return table.load(j*stride+kind);});
    }
    V incoming(V j) {
        // Propagate the greatest endpoint from the immutable left halo.
        // Even the first owned row has the full preceding relation.
        V bound=d.shape.as(TY_GI32).load(12)-1;
        V initial=choose(origin!=0,bound,0);
        V past=choose(j<4,max(initial,j*32)-j*32,zero);
        V first=field(j-1,tiles::Overhang)&tiles::reach_mask;
        return r.loop(std::array{r.u32(32),max(first,past)},
            [&](auto x){return x[0]<bound;},[&](auto x){
                V n=field(j-1-(x[0]>>5),tiles::Overhang)&tiles::reach_mask;
                return std::array{x[0]+32,max(x[1]+x[0],n)-x[0]};
            })[1];
    }
    V crossed(V j,V cap) {
        return field(j,tiles::Crossed)|choose(cap>=32,none,below(cap&31));
    }
    V crossed(V j) {return crossed(j,incoming(j));}
    V tz(V v) {return pop((v&(0-v))-1);}
    static V join(V a,V b) {return a.u64()|(b.u64()<<32);}

    // A transfer record is (selected starts, low limb, signed high
    // limb). An empty bitmap denotes a vertex outside this frontier.
    using Record=std::array<V,3>;
    Record follow(const Record& old,V endpoint,V stop) {
        V j=endpoint&31,end=endpoint==stop;
        return {choose(end,zero,shuffle(old[0],j)),
                choose(end,r.u64(0),Paths::move(old[1],j)),
                choose(end,r.u64(0),Paths::move(old[2],j))};
    }
    V settle(V stop,V active,V length,V a,V first) {
        const V bit=1<<r.lane(),i=r.lane();
        // The score of spelling the interval literally is common to
        // every cover. The immutable book stores exact differences.
        V score=d.off.as(TY_GI64).addr((d.entries+2)&~1u);
        V sign=r.u64(1)<<63;
        auto result=r.loop(std::array{zero,r.u64(0),r.u64(0)},
            [&](auto x){return unite(choose(active&(x[0]==0),bit,0))!=0;},
            [&](auto x) {
                V pending=active&(x[0]==0);
                auto [suffix,lo,hi]=follow(x,i+1,stop);
                V literal=choose((i+1==stop)|(suffix!=0),bit|suffix,0);
                auto y=r.loop(std::array{r.u32(2),choose(pending,first,0),literal,lo,hi},
                    [&](auto y){return unite(y[1])!=0;},[&](auto y){
                        auto [k,node,best,bl,bh]=y;
                        V id=d.terminal(node),end=i+k;
                        auto [mask,l,h]=follow(x,end,stop);
                        V valid=(id!=0)&((end==stop)|(mask!=0));
                        V gain=choose(d.reverse,r.u64(0),score.load(id*2));
                        V carry=choose(d.reverse,r.u64(0),score.load(id*2+1));
                        V low=gain+l,high=carry+h+(low<l).u64();
                        V more=(high^sign)>(bh^sign),equal=high==bh;
                        V preferred=(d.off.load(d.entries+1+id)&1)!=0;
                        // Lengths are visited in increasing order. On
                        // a credit tie a longer numeric piece loses.
                        V replace=valid&((best==0)|more|(equal&((low>bl)|((low==bl)&preferred))));
                        V c=shuffle(a,end&31);
                        V next=r.where((k<length)&(node!=0),zero,[&]{return d.child(node,c);});
                        return std::array{k+1,next,choose(replace,mask|bit,best),
                                           choose(replace,low,bl),choose(replace,high,bh)};
                    });
                return Record{choose(pending,y[2],x[0]),choose(pending,y[3],x[1]),
                              choose(pending,y[4],x[2])};
            });
        return result[0];
    }
    // Transpose one selected start out of the stored extent planes.
    // No second trie walk is needed to prove the single-entry case.
    V lengths(V j,V shift,V starts) {
        V i=r.lane();
        auto extent=r.loop(std::array{r.u32(tiles::Extent),zero},
            [&](auto x){return x[0]<stride;},[&](auto x) {
                V k=x[0],plane=table.load(j*stride+k);
                V next=r.where(j+1<rows,zero,[&]{return table.load((j+1)*stride+k);});
                V digit=((join(plane,next)>>(shift+i).u64()).u32()&1);
                return std::array{k+1,x[1]|(digit<<(k-tiles::Extent))};
            })[1];
        return choose(((starts>>i)&1)!=0,extent+2,1);
    }
    // Disjoint components share the same ballots. A full-length edge
    // has cost one. In a pair-only component of even size the minimum
    // forces every other edge. Size three compares the two possible
    // first edges by their exact ordinal, including the numeric tie.
    V resolve(V j,V shift,V l,V h,V live,V starts,V upper) {
        V lane=r.lane(),bit=1<<lane,span=upper&(0-(1<<l));
        V m=lengths(j,shift,starts),n=h-l;
        V whole=shuffle(m,l)==n;
        V pairs=(unite(choose(m>2,bit,0))&span)==0;
        V even=pairs&((n&1)==0);
        V three=pairs&(n==3),ready=whole|even|three;
        V answer=choose(even,span&(0x55555555u<<(l&1)),zero);
        V pending=live&(ready==0);
        V need=unite(choose(pending|(live&three),bit,0));
        return r.where(need!=0,answer,[&]{
            V base=origin+(j*32+shift).u64();
            V a=d.byte(min(base+lane.u64(),d.size-1)),b=shuffle(a,(lane+1)&31);
            V node=choose((m>1)&live,d.root(a,b),0);
            V rank=r.where(live&three,zero,[&]{return d.off.load(d.entries+1+d.terminal(node));});
            V left=tiles::prefer_first(shuffle(rank,l),shuffle(rank,(l+1)&31));
            V direct=choose(three,1<<((l+1+left.u32())&31),answer);
            V path=r.where(unite(choose(pending,bit,0))!=0,zero,[&]{
                return settle(h,pending,m,a,node);
            });
            return choose(pending,path,direct);
        });
    }
    // Each contest has one owner, the row containing its first byte.
    // Shift the window to the first true cut. A component may finish in
    // the next physical row without an inter-workgroup write or atomic.
    void contracts() {
        V j=d.gid>>5,lane=r.lane(),bit=1<<lane;
        V c=crossed(j),n=crossed(j+1);
        V cuts=c^none,reach=cuts;
        for(unsigned d=1;d<32;d*=2) reach=reach|(reach>>d);
        V last=pop(reach)-1;
        // At most one component crosses the right edge. Recenter on
        // its left cut only when the first projection left it open.
        auto output=r.loop(std::array{tz(cuts),r.u64(0),r.u64(0)},
            [&](auto x){return x[0]<32;},[&](auto x) {
            V shift=x[0];
            V blocked=(join(c,n)>>shift.u64()).u32();
            V starts=(join(field(j,tiles::Candidates),field(j+1,tiles::Candidates))>>shift.u64()).u32();
            V overlap=blocked&starts&((x[2]>>shift.u64()).u32()^none);
            auto answer=r.where(overlap!=0,std::array{zero,zero},[&]{
                V cuts=blocked^none;
                V before=cuts&(bit|(bit-1));
                for(unsigned d=1;d<32;d*=2) before=before|(before>>d);
                V l=pop(before)-1;
                V tail=cuts&(0-(bit<<1)),h=tz(tail);
                V contiguous=(tail&(0-tail))-1;
                V valid=(tail!=0)|(((n>>(shift&31))&1)==0);
                V contest=(overlap&contiguous&(0-(1<<l)))!=0;
                V live=valid&(l+shift<32)&contest;
                V path=resolve(j,shift,l,h,live,starts,contiguous);
                V extra=unite(choose(live&(lane==l),path&blocked,0));
                V consumed=unite(choose(live,bit,0))&overlap;
                return std::array{extra,consumed};
            });
            V more=x[1]|(answer[0].u64()<<shift.u64());
            V complete=x[2]|(answer[1].u64()<<shift.u64());
            V next=choose(((n&1)!=0)&(last>shift),last,32);
            return std::array{next,more,complete};
        });
        r.when(lane==0,[&]{
            correction.store(j*2,output[1]);
            correction.store(j*2+1,output[2]);
        });
    }
    V correction_at(V j,unsigned i) {
        V low=r.where(j<rows,zero,[&]{return correction.load(j*2+i).u32();});
        V prev=r.where((j-1)<rows,zero,[&]{return (correction.load((j-1)*2+i)>>32).u32();});
        return low|prev;
    }
    // A boundary in an already solved component has a single reachable
    // state even if the original relation has several ports. The low byte
    // records the original range, the high byte the unique chosen port.
    // Only the two rows straddling the cut participate in this proof.
    V boundary(V j) {
        V width=incoming(j);
        return r.where(width!=0,zero,[&]{
            V left=crossed(j-1),right=crossed(j),u=left^none;
            for(unsigned d=1;d<32;d*=2) u=u|(u>>d);
            V start=pop(u)-1,end=tz(right^none);
            V hits=field(j-1,tiles::Candidates)&left&(0-(1<<(start&31)));
            V tail=field(j,tiles::Candidates)&right&(((right^none)&(0-(right^none)))-1);
            V conflict=(hits&(correction_at(j-1,1)^none))|(tail&(correction_at(j,1)^none));
            V exact=(j>0)&(j<rows)&(u!=0)&(end<=start)&(conflict==0);
            V chosen=tz((right^none)|correction_at(j,0));
            return choose(exact,width|(chosen<<8),65535);
        });
    }
    // A warp contracts an entire physical leaf. A closed component can
    // cross a physical leaf boundary without giving that boundary any
    // additional meaning in the dictionary's order.
    V column(V leaf,V i) {
        V step=max(r.u32(1),(1<<d.leaf_shift)>>10);
        return (d.column+(i&15)*d.pitch+leaf*step+(i>>4)).u64();
    }
    template<bool Project> void ranks() {
        V lane=r.lane(),leaf=d.gid>>5;
        V bytes=1<<d.leaf_shift;
        V first=leaf*bytes,count=min(bytes,d.count.u32()-first);
        V words=(count+63)>>6;
        V index=(d.shape.load(4)+first.u64())>>6;
        auto summary=r.loop(std::array{zero,zero,zero},[&](auto x){return x[0]<words;},
            [&](auto x) {
                V i=x[0]+lane,j=before+(first>>5)+i*2;
                V live=i<words;
                V entry=incoming(j),exit=incoming(j+2);
                V c=crossed(j,entry),n=crossed(j+1);
                V a=(c^none)|correction_at(j,0),b=(n^none)|correction_at(j+1,0);
                V left=c&field(j,tiles::Candidates)&(correction_at(j,1)^none);
                V right=n&field(j+1,tiles::Candidates)&(correction_at(j+1,1)^none);
                V ends=tz((crossed(j+2,exit)^none)|correction_at(j+2,0));
                V extent=min(r.u32(64),count-i*64);
                V mask=choose(extent==64,r.u64(UINT64_MAX),(r.u64(1)<<(extent&63).u64())-1);
                V start=join(a,b)&mask;
                V total=choose(live,pop(start).u32(),0);
                V offset=Project?zero:exclusive(total)+x[1];
                V contested=(left!=0)|(right!=0)|(ends==32);
                V fail=unite(choose(live&contested,1<<lane,0));
                V sum=Project?r.u32(1):simd_sum(total);
                r.when(live,[&]{
                    V at=(index+i.u64())*2;
                    if constexpr(Project)
                        store_f16(d.blocks.as(TY_GF16),column(leaf,i),total);
                    d.selection.store(at,start);
                    V reach=ends|(entry<<8)|(exit<<16)|(contested.u32()<<31);
                    d.selection.store(at+1,join(offset,reach));
                });
                return std::array{x[0]+32,x[1]+sum,x[2]|fail};
            });
        r.when(lane==0,[&]{
            V left=boundary(before+(first>>5)),right=boundary(before+(first>>5)+words*2);
            V valid=(summary[2]==0)&(left!=65535)&(right!=65535);
            d.offsets.store((d.shape.load(4)>>d.leaf_shift.u64())+leaf.u64(),
                            choose(valid,join(summary[1],left|(right<<16)),0));
        });
    }
    // The tensor program supplies inclusive population ranks of
    // sixteen 64-bit words each. A single shuffle combines two halves.
    void placement() {
        V lane=r.lane(),leaf=d.gid>>5;
        V bytes=1<<d.leaf_shift,first=leaf*bytes;
        V words=(min(bytes,d.count.u32()-first)+63)>>6;
        V index=(d.shape.load(4)+first.u64())>>6;
        auto state=r.loop(std::array{zero,zero},[&](auto x){return x[0]<words;},[&](auto x) {
            V i=x[0]+lane,live=i<words;
            V total=r.where(live,zero,[&]{
                return load_f16(d.blocks.as(TY_GF16),column(leaf,i));
            });
            V left=shuffle(total,r.u32(15)),prev=shuffle(total,(lane-1)&31);
            V begin=x[1]+choose(lane>=16,left,0);
            V rank=begin+choose((lane&15)!=0,prev,0);
            r.when(live,[&]{d.selection.as(TY_GI32).store((index+i.u64())*4+2,rank);});
            V end=shuffle(begin+total,min(words-x[0],r.u32(32))-1);
            return std::array{x[0]+32,end};
        });
        r.when(lane==0,[&]{
            V j=(d.shape.load(4)>>d.leaf_shift.u64())+leaf.u64(),header=d.offsets.load(j);
            d.offsets.store(j,choose(header!=0,(header&0xffffffff00000000ULL)|state[1].u64(),0));
        });
    }

    // Fused single-dispatch Match: 1 warp owns an entire leaf (e.g. 16 KB).
    // Rolling 32-byte SSA windows hold (hits, crossed, over, m, byte) in
    // registers with zero bitplane or correction DRAM traffic and zero
    // inter-dispatch barriers. Exact same Selection + offsets output.
    using FusedRow=std::array<V,5>; // hits, crossed, over, m, a
    FusedRow eval_row(V row_abs,V row_ok) {
        V lane=r.lane(),bit=1<<lane,pos=row_abs+lane.u64();
        V z=zero;
        return r.where(row_ok,std::array{z,z,z,r.u32(1),z},[&]{
            d.pos=pos;
            V a=d.byte(min(pos,d.size-1));
            V adj=intrinsic("air.simd_shuffle_down.u.i8",TY_I8,a.u8(),r.u32(1).u16()).u32();
            V b=r.where((lane==31)&(pos+1<d.size),adj,[&]{return d.byte(pos+1);});
            V m=r.where(pos<d.size,r.u32(1),[&]{return d.longest(a,b);});
            V end=lane+m;
            V interior=choose(end>=32,none,below(end&31))&((0-bit)<<1);
            V cr=unite(interior);
            V over=simd_max(max(end,r.u32(32)))-32;
            V res=d.close(a,b,m,cr^none,over);
            V hits=unite(choose(res>1,bit,0));
            V cr_out=unite(choose(res==m,interior,0));
            return std::array{hits,cr_out,over,res,a};
        });
    }
    static V step_in(V in_prev,V over_prev) {
        return max(over_prev,choose(in_prev>32,in_prev-32,zero_lit(in_prev)));
    }
    static V zero_lit(V v){return v.literal(0);}
    static V mask_in(V cr,V cap) {return cr|choose(cap>=32,cr.literal(UINT32_MAX),below(cap&31));}
    V reg_resolve(V base0,const FusedRow& r0,const FusedRow& r1,
                  V shift,V l,V h,V live,V starts,V upper) {
        V lane=r.lane(),bit=1<<lane,span=upper&(0-(1<<l));
        V idx=(lane+shift)&31,lo_sel=lane+shift<32;
        V m_win=choose(lo_sel,shuffle(r0[3],idx),shuffle(r1[3],idx));
        V m=choose(((starts>>lane)&1)!=0,m_win,r.u32(1)),n=h-l;
        V whole=shuffle(m,l)==n;
        V pairs=(unite(choose(m>2,bit,0))&span)==0;
        V even=pairs&((n&1)==0);
        V three=pairs&(n==3),ready=whole|even|three;
        V answer=choose(even,span&(0x55555555u<<(l&1)),zero);
        V pending=live&(ready==0);
        V need=unite(choose(pending|(live&three),bit,0));
        return r.where(need!=0,answer,[&]{
            V a=choose(lo_sel,shuffle(r0[4],idx),shuffle(r1[4],idx));
            V b=shuffle(a,(lane+1)&31);
            V node=choose((m>1)&live,d.root(a,b),0);
            V rank=r.where(live&three,zero,[&]{return d.off.load(d.entries+1+d.terminal(node));});
            V left=tiles::prefer_first(shuffle(rank,l),shuffle(rank,(l+1)&31));
            V direct=choose(three,1<<((l+1+left.u32())&31),answer);
            (void)base0;
            V path=r.where(unite(choose(pending,bit,0))!=0,zero,[&]{
                return settle(h,pending,m,a,node);
            });
            return choose(pending,path,direct);
        });
    }
    std::array<V,2> solve_pair(V row_abs,const FusedRow& r0,const FusedRow& r1,V in0,V in1) {
        V lane=r.lane(),bit=1<<lane;
        V c=mask_in(r0[1],in0),n=mask_in(r1[1],in1);
        V cuts=c^none,reach=cuts;
        for(unsigned k=1;k<32;k*=2) reach=reach|(reach>>k);
        V last=pop(reach)-1;
        auto out=r.loop(std::array{tz(cuts),r.u64(0),r.u64(0)},
            [&](auto x){return x[0]<32;},[&](auto x){
                V shift=x[0];
                V blocked=(join(c,n)>>shift.u64()).u32();
                V starts=(join(r0[0],r1[0])>>shift.u64()).u32();
                V overlap=blocked&starts&((x[2]>>shift.u64()).u32()^none);
                auto ans=r.where(overlap!=0,std::array{zero,zero},[&]{
                    V ct=blocked^none,bf=ct&(bit|(bit-1));
                    for(unsigned k=1;k<32;k*=2) bf=bf|(bf>>k);
                    V l=pop(bf)-1,tail=ct&(0-(bit<<1)),h=tz(tail);
                    V contiguous=(tail&(0-tail))-1;
                    V valid=(tail!=0)|(((n>>(shift&31))&1)==0);
                    V contest=(overlap&contiguous&(0-(1<<l)))!=0;
                    V live=valid&(l+shift<32)&contest;
                    V path=reg_resolve(row_abs+shift.u64(),r0,r1,shift,l,h,live,starts,contiguous);
                    V extra=unite(choose(live&(lane==l),path&blocked,0));
                    V consumed=unite(choose(live,bit,0))&overlap;
                    return std::array{extra,consumed};
                });
                V more=x[1]|(ans[0].u64()<<shift.u64());
                V done=x[2]|(ans[1].u64()<<shift.u64());
                V next=choose(((n&1)!=0)&(last>shift),last,32);
                return std::array{next,more,done};
            });
        return {out[1],out[2]};
    }
    V boundary_reg(V has_l,V has_r,V in_r,const FusedRow& rl,const FusedRow& rr,
                   V c_l,V c_r,V dl_hi,V dr_lo,V ml_hi,V mr_lo) {
        return r.where(in_r!=0,zero,[&]{
            V u=c_l^none;
            for(unsigned k=1;k<32;k*=2) u=u|(u>>k);
            V start=pop(u)-1,end=tz(c_r^none);
            V hits=rl[0]&c_l&(0-(1<<(start&31)));
            V tail=rr[0]&c_r&(((c_r^none)&(0-(c_r^none)))-1);
            V conflict=(hits&(dl_hi^none))|(tail&(dr_lo^none));
            V exact=has_l&has_r&(u!=0)&(end<=start)&(conflict==0);
            V chosen=tz((c_r^none)|mr_lo);
            (void)ml_hi;
            return choose(exact,in_r|(chosen<<8),65535);
        });
    }
    void fused_leaf() {
        V lane=r.lane(),leaf=d.gid>>5;
        V bytes=1<<d.leaf_shift,first=leaf*bytes;
        V count=min(bytes,d.count.u32()-first);
        V words=(count+63)>>6;
        V leaf_abs=d.shape.load(4)+first.u64();
        V end_abs=d.shape.load(4)+d.count;
        V index=leaf_abs>>6;
        V bound=d.shape.as(TY_GI32).load(12)-1;
        V has_prev=leaf_abs!=0;
        V row_limit=end_abs+choose(end_abs<d.size,r.u64(64),r.u64(0));
        V init_base=max(leaf_abs,bound.u64())-bound.u64();
        // Propagate incoming reach across any predecessor rows before row -1.
        V prev_in=r.loop(std::array{choose(has_prev,init_base&r.u64(~uint64_t(31)),leaf_abs),zero},
            [&](auto x){return x[0]+32<leaf_abs;},[&](auto x){
                auto pr=eval_row(x[0],r.u32(1)!=0);
                return std::array{x[0]+32,step_in(x[1],pr[2])};
            })[1];
        // Initialize row -1 (if leaf_abs > 0) and row 0, row 1.
        V z=zero;
        FusedRow rp=eval_row(choose(has_prev,leaf_abs-32,r.u64(0)),has_prev);
        FusedRow r0=eval_row(leaf_abs,leaf_abs<row_limit);
        V in0=choose(has_prev,step_in(prev_in,rp[2]),z);
        V in1=step_in(in0,r0[2]);
        FusedRow r1=eval_row(leaf_abs+32,leaf_abs+32<row_limit);
        V in2=step_in(in1,r1[2]);
        auto cp=r.where(has_prev,std::array{r.u64(0),r.u64(0)},
                        [&]{return solve_pair(leaf_abs-32,rp,r0,prev_in,in0);});
        auto c0p=solve_pair(leaf_abs,r0,r1,in0,in1);
        V ml_prev=(cp[0]>>32).u32(),dl_prev=(cp[1]>>32).u32();
        V left_b=boundary_reg(has_prev,leaf_abs<row_limit,in0,rp,r0,
                              mask_in(rp[1],prev_in),mask_in(r0[1],in0),
                              dl_prev,c0p[1].u32(),ml_prev,c0p[0].u32());
        // State: i, rank, fail, in0, in1, in2, r0(5), r1(5), cp_hi(2), c0p(2), prev_in1
        auto st=r.loop(std::array{
            zero,zero,zero,in0,in1,in2,
            r0[0],r0[1],r0[2],r0[3],r0[4],
            r1[0],r1[1],r1[2],r1[3],r1[4],
            ml_prev,dl_prev,c0p[0],c0p[1],zero},
            [&](auto x){return x[0]<words;},[&](auto x){
                V i=x[0],base=leaf_abs+i.u64()*64;
                FusedRow a0{x[6],x[7],x[8],x[9],x[10]};
                FusedRow a1{x[11],x[12],x[13],x[14],x[15]};
                V ci0=x[3],ci1=x[4],ci2=x[5];
                FusedRow a2=eval_row(base+64,base+64<row_limit);
                V ci3=step_in(ci2,a2[2]);
                FusedRow a3=eval_row(base+96,base+96<row_limit);
                V ci4=step_in(ci3,a3[2]);
                auto s1=solve_pair(base+32,a1,a2,ci1,ci2);
                auto s2=solve_pair(base+64,a2,a3,ci2,ci3);
                V more0=x[18].u32()|x[16],done0=x[19].u32()|x[17];
                V more1=s1[0].u32()|(x[18]>>32).u32(),done1=s1[1].u32()|(x[19]>>32).u32();
                V more2=s2[0].u32()|(s1[0]>>32).u32();
                V cr0=mask_in(a0[1],ci0),cr1=mask_in(a1[1],ci1),cr2=mask_in(a2[1],ci2);
                V sa=(cr0^none)|more0,sb=(cr1^none)|more1;
                V left_c=cr0&a0[0]&(done0^none),right_c=cr1&a1[0]&(done1^none);
                V ends=tz((cr2^none)|more2);
                V extent=min(r.u32(64),count-i*64);
                V mask=choose(extent==64,r.u64(UINT64_MAX),(r.u64(1)<<(extent&63).u64())-1);
                V start=join(sa,sb)&mask;
                V total=pop(start).u32();
                V contested=(left_c!=0)|(right_c!=0)|(ends==32);
                r.when(lane==0,[&]{
                    V at=(index+i.u64())*2;
                    d.selection.store(at,start);
                    V reach=ends|(ci0<<8)|(ci2<<16)|(contested.u32()<<31);
                    d.selection.store(at+1,join(x[1],reach));
                });
                return std::array{
                    i+1,x[1]+total,x[2]|contested.u32(),ci2,ci3,ci4,
                    a2[0],a2[1],a2[2],a2[3],a2[4],
                    a3[0],a3[1],a3[2],a3[3],a3[4],
                    (s1[0]>>32).u32(),(s1[1]>>32).u32(),s2[0],s2[1],ci1};
            });
        // Right boundary uses last row (rl) and row words*2 (rr).
        V end_row=leaf_abs+words.u64()*64;
        FusedRow rl=eval_row(end_row-32,end_row-32<row_limit);
        FusedRow rr{st[6],st[7],st[8],st[9],st[10]};
        V right_b=boundary_reg(words!=0,end_row<row_limit,st[3],rl,rr,
                               mask_in(rl[1],st[20]),mask_in(rr[1],st[3]),
                               st[17],st[19].u32(),st[16],st[18].u32());
        r.when(lane==0,[&]{
            V valid=(st[2]==0)&(left_b!=65535)&(right_b!=65535);
            d.offsets.store((d.shape.load(4)>>d.leaf_shift.u64())+leaf.u64(),
                            choose(valid,join(st[1],left_b|(right_b<<16)),0));
        });
    }
};
template<auto F,bool Group=false> void cover(Region& r) {
    Dictionary::init(r);
    Dictionary d{r,Group};
    (Cover{d}.*F)();
}

// A change at action i controls [i,next). Search the compressed
// predecessor relation directly, even if the destination aliases IDs.
template<int Phase> void scope_runs(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI16},2);
    V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),changes=r.arg(1);
    V start=(i&~uint64_t(31))+cfg.load(1),n=cfg.load(0);
    // One predecessor per 32-byte interval. There can be at most
    // one change per address after the zero-extent rules have run.
    V first=r.loop(std::array{r.u64(0),n},
        [&](auto p){return p[0]+1<p[1];},[&](auto p){
            V mid=(p[0]+p[1])>>1,admitted=changes.load(mid*2)<=start;
            return std::array{choose(admitted,mid,p[0]),choose(admitted,p[1],mid)};
        })[0];
    V lane=r.lane(),j=first+lane.u64();
    V at=changes.load(min(n-1,j)*2)-start;
    V mask=unite(choose((j<n)&(at<32)&(lane!=0),1<<(at.u32()&31),0));
    V k;
    if constexpr(!Phase) k=pop(mask&((1<<lane)|((1<<lane)-1)));
    else {
        k=Rank32<Phase>(r).sum((mask>>lane)&1);
        if constexpr(Phase==1) return;
    }
    r.when(i<cfg.load(2),[&]{r.arg(2).store(i,changes.load((first+k.u64())*2+1).u16());});
}
// Five binary unions per dispatch. The leaf level reads the compact
// tags, all later levels operate on one word per complete predecessor set.
template<int Phase> void scope_presence(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI64},2);
    Rank32<Phase> scan(r);
    V shape=r.arg(0),tags=r.arg(1),tree=r.arg(2);
    V n=shape.load(0),base=shape.load(1),i=r.gid().u64()+shape.load(4),lane=r.lane();
    V one=r.u64(1),zero=r.u64(0);
    V column=(r.gid()>>5).u64()*64;
    // A pair of scope bits forms a radix-32 digit. Sixteen such
    // digits sum to at most 528. Interval sums recover every subset
    // union, even for repeated entries in the same scope slot.
    if constexpr(Phase==2) {
        V depth=r.u32(5);
        for(unsigned d=1;d<=4;++d) depth=choose(lane>=(1u<<d),depth.literal(5-d),depth);
        V lo=(lane<<depth)-32,hi=lo+(1<<depth)-1;
        V start=i-lane.u64();
        r.when((lane!=0)&(start+hi.u64()<base),[&]{
            V mask=r.loop(std::array{zero,zero},[&](auto x){return x[0]<32;},[&](auto x){
                V pos=column+x[0]*2;
                V last=scan.read(pos+(hi>>4).u64(),hi&15);
                V prev=r.where((lo&15)!=0,r.u32(0),[&]{return scan.read(pos+(lo>>4).u64(),(lo-1)&15);});
                // The 32-entry root takes the union of the two halves.
                V value=last-prev;
                V bits=((value&31)!=0).u64()|(((value>>5)!=0).u64()<<1);
                V found=r.where(depth==5,bits,[&]{
                    V left=scan.read(pos,r.u32(15));
                    return bits|((left&31)!=0).u64()|(((left>>5)!=0).u64()<<1);
                });
                return std::array{x[0]+1,x[1]|(found<<(x[0]*2))};
            })[1];
            tree.store((base+start+lo.u64())>>depth.u64(),mask);
        });
        return;
    }
    V mask=r.where(i<base,zero,[&]{
        return r.either(shape.load(2)!=0,[&]{
            auto word=r.loop(std::array{i<<5,zero},[&](auto x){
                return (x[0]<n)&(x[0]<((i+1)<<5));
            },[&](auto x){
                V slot=tags.load(x[0]).u64()&63;
                return std::array{x[0]+1,x[1]|(one<<slot)};
            })[1];
            tree.store(base+i,word);
            return std::array{word};
        },[&]{return std::array{tree.load(base+i)};})[0];
    });
    if constexpr(Phase==1) {
        r.loop(std::array{zero},[&](auto x){return x[0]<32;},[&](auto x) {
            V bits=mask>>(x[0]*2),digit=(bits&1)|((bits&2)<<4);
            scan.send(column+x[0]*2+(lane>>4).u64(),lane&15,digit);
            return std::array{x[0]+1};
        });
        return;
    }
    for(unsigned d=1;d<=16;d*=2) {
        V other=shuffle64(mask,lane^d);
        mask=mask|other;
        r.when((base>d)&(i<base)&((lane&(2*d-1))==0),[&]{
            tree.store((base+i)>>std::bit_width(2*d-1),mask);
        });
    }
}

inline V earlier_slot(Region& r,V tree,V leaves,V p,V bit) {
    V zero=r.u64(0);
    auto found=r.loop(std::array{leaves+(p>>5),zero},[&](auto x){
        return (x[0]>1)&(x[1]==0);
    },[&](auto x){
        V prev=x[0]-1;
        V match=r.where((x[0]&1)!=0,zero,[&]{return tree.load(prev)&bit;});
        return std::array{x[0]>>1,choose(match!=0,prev,0)};
    })[1];
    return r.where(found!=0,zero,[&]{
        auto leaf=r.loop(std::array{found},[&](auto x){return x[0]<leaves;},[&](auto x){
            V child=x[0]<<1;
            return std::array{child+((tree.load(child+1)&bit)!=0).u64()};
        })[0];
        return (leaf-leaves+1)<<5;
    });
}

template<int Phase> void engram_keys(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI16,TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI32},4);
    Rank32<Phase> rank(r);
    V cfg=r.arg(0),ids=r.arg(1),scopes=r.arg(2),tree=r.arg(3);
    V column=r.gid().u64(),t=column+cfg.load(4);
    V tag=scopes.load(t).u64(),slot=tag&63,bit=r.u64(1)<<slot;
    V leaves=cfg.load(1),divisor=max(cfg.load(2),r.u64(1));
    // Project the nearest sixteen candidate edges into two bytes.
    // An older incarnation in the same slot is a boundary. It must
    // remain visible in the ballot even though its full tag differs.
    if constexpr(Phase==1) {
        r.loop(std::array{r.u64(0)},[&](auto x){return x[0]<16;},[&](auto x) {
            V delta=x[0]+1,p=choose(t>=delta,t-delta,0);
            V same=(t>=delta)&((scopes.load(p).u64()&63)==slot);
            rank.send(column,x[0],choose(same,1<<(x[0]&7),0));
            return std::array{delta};
        });
        return;
    }
    std::array initial{t,r.u32(0),r.u64(0x30001),r.u64(0x30002)};
    if constexpr(Phase==2) {
        V lo=rank.read(column,r.u32(7));
        V near=lo|((rank.read(column,r.u32(15))-lo)<<8);
        auto recent=r.loop(std::array{near,initial[1],initial[2],initial[3],max(t,r.u64(16))-16},
            [&](auto x){return (x[0]!=0)&(x[1]<2);},[&](auto x) {
                V p=t-pop((x[0]&(0-x[0]))-1).u64()-1;
                V hit=scopes.load(p).u64()==tag,id=ids.load(p).u64();
                return std::array{choose(hit,x[0]&(x[0]-1),0),x[1]+hit.u32(),
                    choose(hit&(x[1]==0),id,x[2]),choose(hit&(x[1]==1),id,x[3]),
                    choose(hit,x[4],0)};
            });
        initial={recent[4],recent[1],recent[2],recent[3]};
    }
    auto state=r.loop(initial,
        [&](auto x){return (x[0]!=0)&(x[1]<2);},[&](auto x){
            V edge=r.where((x[0]&31)==0,x[0],[&]{return earlier_slot(r,tree,leaves,x[0],bit);});
            V p=choose(edge!=0,edge-1,0),key=scopes.load(p).u64();
            V same=(key&63)==slot,hit=(edge!=0)&(key==tag),id=ids.load(p).u64();
            return std::array{choose(same&(hit==0),0,p),x[1]+hit.u32(),
                choose(hit&(x[1]==0),id,x[2]),choose(hit&(x[1]==1),id,x[3])};
        });
    auto prior=[&](V a,unsigned k,unsigned sentinel) {
        return choose(t>=k,a.load(choose(t>=k,t-k,0)).u64(),sentinel+k);
    };
    std::array<V,9> h{ids.load(t).u64(),prior(ids,1,0x10000),prior(ids,2,0x10000),
        prior(ids,3,0x10000),tag,prior(scopes,1,0x20000),prior(scopes,2,0x20000),state[2],state[3]};
    std::array<V,24> keys;
    tiles::engram::keys(h,[&](unsigned i,V v){
        keys[i]=v;
        if(i<12) r.arg(4).store(t*12+i,v);
        else if(i<20) r.arg(5).store(t*8+(i-12),v);
        else r.arg(6).store(t*4+(i-20),v);
    });
    V mask=divisor-1;
    r.when((divisor&mask)==0,[&]{
        for(unsigned i=0;i<24;++i) r.arg(7).store(t*24+i,(keys[i]&mask).u32());
    });
    r.when((divisor&mask)!=0,[&]{
        for(unsigned i=0;i<24;++i) r.arg(7).store(t*24+i,(keys[i]%divisor).u32());
    });
}

// A row is one key of the temporal order. Each lane addresses a present
// spatial record. A pair of populations fits one 32-bit shuffle for a
// 32-record tile (32*16 digits and at most 32*160 excess octets).
// Tensor projection uses three exact counts per channel. Each record
// contains up to 16 significant digits. A carry length is split into
// low seven bits and its remaining bit. No sum exceeds 16*127.
template<bool Place,int Phase=0> void channels(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
    V slab=r.arg(2),bytes=slab.as(TY_GI8),u=slab.as(TY_GI32);
    V row,column,pitch,plane;
    constexpr auto stride=sizeof(tiles::ChannelRow)/8;
    if constexpr(Phase==0) row=packed_row(r,r.gid()>>5,stride);
    else {
        V i=r.gid()>>5,part=span_rank(r,i)*2;
        row=r.arg(1).load(part)+i.u64()*stride;
        column=r.arg(1).load(part+1)+slab.load(row+7);
        pitch=r.arg(3).load(0).u64();plane=r.arg(4);
    }
    V items=slab.load(row)>>3,count=slab.load(row+1);
    V lane=r.lane(),zero=r.u32(0);
    std::array<V,8> origins;
    auto at=[&](unsigned c){return row*2+6+c;};
    if constexpr(Place) {
        V base=slab.load(row+2);
        for(unsigned c=0;c<4;++c) {
            origins[c]=base;
            origins[c+4]=base+u.load(at(c)).u64();
            base=origins[c+4]+u.load(at(c+4)).u64();
        }
    }
    auto result=r.loop(std::array{r.u64(0),zero,zero,zero,zero,zero,zero,zero,zero,r.u64(0)},
        [&](auto x){return x[0]<count;},[&](auto x) {
            V j=x[0]+lane.u64();
            if constexpr(!Place && Phase!=1) {
                V width=r.where(j<count,zero,[&]{return (slab.load(items+3*j)>>32).u32();});
                x[9]=x[9]+simd_sum(width).u64();
            }
            V index;
            if constexpr(Phase!=0) index=column+12*(j>>4)+(j&15)*pitch;
            std::array head{r.u64(0),r.u64(0),r.u64(0)};
            if constexpr(Place || Phase!=2) head=r.where(j<count,head,[&]{
                V a=slab.load(items+3*j+2);
                V mask=bytes.addr(a).as(TY_GI64).load(0);
                V widths=bytes.addr(a+8).as(TY_GI32).load(0).u64();
                return std::array{a+sizeof(tiles::RankHeader),mask,widths};
            });
            auto [p,m,lengths]=head;
            for(unsigned c=0;c<4;++c) {
                V digit=pop((m>>(16*c)).u32()&65535);
                V high=(lengths.u32()>>(8*c))&255;
                V pair=digit|(high<<16),sum,rank;
                if constexpr(Phase==1) {
                    r.when(j<count,[&]{
                        V at=index+3*c;
                        store_f16(plane,at,digit);
                        store_f16_pair<7>(plane,at+1,high);
                    });
                    continue;
                }
                if constexpr(Phase==2) {
                    V prefix=r.where(j<count,zero,[&]{
                        V at=index+3*c;
                        return load_f16(plane,at)|(load_f16_pair<7>(plane,at+1)<<16);
                    });
                    V both=prefix+choose(lane>=16,shuffle(prefix,r.u32(15)),0);
                    sum=shuffle(both,min(r.u32(31),(count-x[0]-1).u32()));
                    rank=both-pair;
                } else if constexpr(Place) {
                    rank=exclusive(pair);
                    sum=shuffle(rank+pair,r.u32(31));
                } else sum=simd_sum(pair);
                if constexpr(Place) {
                    V lo=origins[c]+(x[c+1]+(rank&65535)).u64();
                    V hi=origins[c+4]+(x[c+5]+(rank>>16)).u64();
                    r.loop(std::array{zero},[&](auto b){return b[0]<digit+high;},[&](auto b) {
                        V i=b[0],target=choose(i<digit,lo+i.u64(),hi+(i-digit).u64());
                        bytes.store(target,bytes.load(p+i.u64()));
                        return std::array{i+1};
                    });
                    p=p+(digit+high).u64();
                }
                x[c+1]=x[c+1]+(sum&65535);
                x[c+5]=x[c+5]+(sum>>16);
            }
            x[0]=x[0]+32;
            return x;
        });
    if constexpr(!Place && Phase!=1) r.when(lane==0,[&]{
        for(unsigned c=0;c<8;++c) u.store(at(c),result[1+c]);
        slab.store(row+2,result[9]);
    });
}

// One bit-sliced query per lane. Intersection with five planes yields
// the ballot for any radix digit. Query the lane number for a histogram
// and the lane's key for stable peer rank. There is no atomic cursor.
template<bool Place,int Phase> void stable(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::DigitRun)/8);
    V slab=rank.slab,u=slab.as(TY_GI32),a=rank.row;
    V src=slab.load(a)>>2,dst=slab.load(a+1)>>2;
    V base=slab.load(a+2)>>3,rows=slab.load(a+3),ordinal=slab.load(a+4);
    V shape=slab.load(a+5),words=shape.u32(),n=(shape>>32).u32(),shift=slab.load(a+6).u32();
    V wide=slab.load(a+6)>>32;
    V lane=r.lane(),flag=1<<lane,zero=r.u32(0);
    auto index=base+rows*lane.u64()+ordinal;
    auto get=[&](V i) {
        V pos=i+lane,live=pos<n;
        V id=r.where(live,zero,[&]{
            V base=src+pos.u64()*words.u64();
            V key=u.load(base).u64();
            V high=r.where((wide!=0)&(shift>=28),r.u64(0),[&]{return u.load(base+1).u64()<<32;});
            return ((key|high)>>shift.u64()).u32()&31;
        });
        return std::array{unite(choose(live,flag,0)),id};
    };
    auto same=[&](V live,V id,V want) {
        for(unsigned j=0;j<tiles::DigitRun::depth;++j) {
            V ones=unite(choose(((id>>j)&1)!=0,flag,0));
            live=live&choose(((want>>j)&1)!=0,ones,ones^UINT32_MAX);
        }
        return live;
    };
    // Each digit owns the column of its populations in successive
    // 32-record ballots. Sixteen inclusive sums (at most 512) give
    // both the block count and every stable destination within it.
    V column=slab.load(a+7)+lane.u64();
    if constexpr(Phase==1) {
        r.loop(std::array{zero},[&](auto x){return x[0]<n;},[&](auto x){
            auto [live,id]=get(x[0]);
            rank.template ballot<32>(column,x[0],pop(same(live,id,lane)));
            return std::array{x[0]+32};
        });
        return;
    }
    auto count=[&] {
        if constexpr(Phase==2) {
            return r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x){
                return std::array{x[0]+512,x[1]+rank.template included<32>(column,min(n-1,x[0]+511))};
            })[1];
        }
        return r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x) {
            auto [live,id]=get(x[0]);
            return std::array{x[0]+32,x[1]+pop(same(live,id,lane))};
        })[1];
    };
    if constexpr(!Place) slab.store(index,count().u64());
    else {
        V offset=r.either(rows==1,[&]{return std::array{exclusive(count()).u64()};},
                                  [&]{return std::array{slab.load(index)};})[0];
        r.loop(std::array{r.u64(0),offset},[&](auto x){return x[0]<n.u64();},[&](auto x) {
            auto [live,id]=get(x[0].u32());
            V peers=same(live,id,id);
            V subtotal=x[1],advance;
            if constexpr(Phase==2) {
                subtotal=subtotal+rank.template before<32>(column,x[0]).u64();
                advance=rank.template advance<32>(column,x[0]);
            } else advance=pop(same(live,id,lane));
            V start=shuffle64(subtotal,id);
            V item=x[0]+lane.u64(),target=start+pop(peers&(flag-1)).u64();
            r.when(item<n.u64(),[&]{
                V from=src+item*words.u64(),to=dst+target*words.u64();
                r.loop(std::array{zero},[&](auto y){return y[0]<words;},[&](auto y) {
                    u.store(to+y[0].u64(),u.load(from+y[0].u64()));
                    return std::array{y[0]+1};
                });
            });
            return std::array{x[0]+32,x[1]+advance.u64()};
        });
    }
}
} // namespace cca::air
