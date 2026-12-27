#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// One disclosed interval. Physical pages have no influence on the trie
// or the direction of the tie rule. All offsets are relative to a slab.
struct Dictionary {
    Region& r;
    V shape,src,parts,index,pairs,arcs,children,selection,offsets,off,pool,dst,blocks;
    V size,count,leaf_shift,reverse,entries,fragmented,pos;
    explicit Dictionary(Region& k):r(k),
        shape(k.arg(0)),src(k.arg(1)),parts(k.arg(2)),index(k.arg(3)),
        pairs(k.arg(4)),arcs(k.arg(5)),children(k.arg(6)),selection(k.arg(7)),
        offsets(k.arg(8)),off(k.arg(9)),pool(k.arg(10)),dst(k.arg(11)),blocks(k.arg(12)),
        size(shape.load(0)),count(shape.load(1)),leaf_shift(shape.as(TY_GI32).load(4)),
        reverse(shape.as(TY_GI32).load(5)!=0),entries(shape.as(TY_GI32).load(6)),
        fragmented(shape.as(TY_GI32).load(7)!=0),pos(shape.load(4)+r.gid().u64()) {}

    static void init(Region& r) {
        r.init({TY_GI64,TY_GI8,TY_GI64,TY_GI64,TY_GI16,TY_GI32,
                TY_GI32,TY_GI64,TY_GI64,TY_GI32,TY_GI8,TY_GI8,TY_GI64},8);
    }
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
    V longest(V a,V b) {
        V start=choose(pos+1<size,root(a,b),0);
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

    // Emit one stack of bitvectors for 32 adjacent start positions.
    // A trie path depends on the dictionary depth, never on another start.
    void relation() {
        using namespace tiles;
        V lane=r.lane(),bit=1<<lane;
        V a=byte(min(pos,size-1));
        V adjacent=intrinsic("air.simd_shuffle_down.u.i8",TY_I8,a.u8(),r.u32(1).u16()).u32();
        V b=r.where((lane==31)&(pos+1<size),adjacent,[&]{return byte(pos+1);});
        V m=longest(a,b);
        V hits=unite(choose(m>1,bit,0));
        V end=lane+m;
        V interior=choose(end>=32,r.u32(~0u),below(end&31))&((0-bit)<<1);
        V crossed=unite(interior);
        V changes=unite(choose((pos+1<size)&(a!=b),bit,0));
        V over=intrinsic("air.simd_max.u.i32",TY_I32,max(end,r.u32(32)))-32;
        V planes=shape.as(TY_GI32).load(10);
        auto k=(r.gid()>>5)*planes;
        auto out=dst.as(TY_GI32);
        r.when(lane==0,[&]{
            out.store(k+Candidates,hits);
            out.store(k+Crossed,crossed);
            out.store(k+Changes,changes);
            out.store(k+Overhang,over);
        });
        V extra=max(m,r.u32(2))-2;
        r.loop(std::array{r.u32(Extent)},[&](auto p){return p[0]<planes;},[&](auto p){
            V value=unite(choose(((extra>>(p[0]-Extent))&1)!=0,bit,0));
            r.when(lane==0,[&]{out.store(k+p[0],value);});
            return std::array{p[0]+1};
        });
    }

    void select() {
        V j=pos>>6,k=pos&63;
        V starts=selection.load(j*2);
        V bit=r.u64(1)<<k;
        r.when((starts&bit)!=0,[&]{
            V tail=starts&((0-bit)<<1);
            V info=selection.load(j*2+1);
            V last=min(r.u64(64),size-(j<<6))+(info>>32);
            V next=intrinsic("air.ctz.i64",TY_I64,tail,V{&r.f,fn_i1(&r.f,0)});
            V width=(choose(tail==0,last,next)-k).u32();
            V base=offsets.load(pos>>leaf_shift.u64())+(info&0xffffffffu)+pop(starts&(bit-1));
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
        V row=(shape.load(4)>>5)+r.gid().u64();
        V occupied=(row<<5)<size;
        V width=r.where(occupied,r.u32(0),[&]{return offsets.load(row).u32();});
        V local=exclusive(width);
        r.when(occupied,[&]{offsets.store(row,local.u64());});
        r.when(r.lane()==31,[&]{blocks.store(row>>5,(local+width).u64());});
    }

    // The inverse reduces widths by 32. A missing dictionary entry
    // contributes exactly its two literal octets and one provenance bit.
    template<bool Measure> void expand() {
        V id=src.as(TY_GI16).load(min(pos,size-1)).u32();
        V present=id<entries;
        V j=choose(present,id,0);
        V start=off.load(j);
        V n=choose(pos<size,choose(present,off.load(j+1)-start,2),0);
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
            V origin=blocks.load(row>>5)+shuffle(local,r.u32(0)).u64();
            V where=origin+exclusive(n).u64();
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
template<auto F> void dictionary(Region& r) {
    Dictionary::init(r);
    (Dictionary{r}.*F)();
}
} // namespace cca::air
