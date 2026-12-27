#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// One disclosed interval. Physical pages have no influence on the trie
// or the direction of the tie rule. All offsets are relative to a slab.
// The width of one decoded atom is at most 128 bytes. A 32-ID row
// therefore has width <=4096. Sixteen radix-32 high digits sum to at
// most 2048, sixteen low digits to at most 496. Every partial and final
// result of the triangular contraction is an exact binary16 integer.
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
            V j=(i>>6)*2;
            V base=index.load(j),ends=index.load(j+1);
            V rank=pop(ends&((r.u64(1)<<(i&63))-1));
            return i+parts.load((base+rank)*2);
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
            V map=k.arg(group?3:2),word=(row>>6)*2;
            return map.load(word)+pop(map.load(word+1)&((k.u64(1)<<(row&63).u64())-1));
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
        V total=intrinsic("air.simd_sum.u.i32",TY_I32,n);
        V bad=unite(choose((pos<size)&(id>=entries),1<<r.lane(),0));
        r.when(r.lane()==0,[&]{
            V j=gid>>5,at=column+(j&15)*pitch+2*(j>>4);
            blocks.as(TY_GF16).store(at,(total&31).u16().convert(TY_F16));
            blocks.as(TY_GF16).store(at+1,(total>>5).u16().convert(TY_F16));
            r.when(pos<size,[&]{dst.as(TY_GI32).store(pos>>5,bad);});
        });
    }
    void scatter() {
        V j=gid,i=(shape.load(4)>>5)+j.u64();
        V at=column+(j&15)*pitch+2*(j>>4),x=blocks.as(TY_GF16);
        V total=x.load(at).convert(TY_I16).u32()+(x.load(at+1).convert(TY_I16).u32()<<5);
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
        V over=intrinsic("air.simd_max.u.i32",TY_I32,max(end,r.u32(32)))-32;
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
        return blocks.as(TY_GF16).load(element()).convert(TY_I16).u32();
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
        blocks.as(TY_GF16).store(element(),n.u16().convert(TY_F16));
    }
    template<bool Project> void select() {
        V j=pos>>6,k=pos&63;
        V starts=selection.load(j*2);
        V bit=r.u64(1)<<k;
        r.when((starts&bit)!=0,[&]{
            V tail=starts&((0-bit)<<1);
            V info=selection.load(j*2+1);
            V last=min(r.u64(64),size-(j<<6))+((info>>32)&tiles::reach_mask);
            V next=intrinsic("air.ctz.i64",TY_I64,tail,V{&r.f,fn_i1(&r.f,0)});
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
            V total=intrinsic("air.simd_sum.u.i32",TY_I32,n);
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
} // namespace cca::air
