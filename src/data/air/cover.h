#pragma once
#include "product.h"
#include "dictionary.h"

namespace cca::air {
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
                V sum=Project?r.u32(1):intrinsic("air.simd_sum.u.i32",TY_I32,total);
                r.when(live,[&]{
                    V at=(index+i.u64())*2;
                    if constexpr(Project)
                        d.blocks.as(TY_GF16).store(column(leaf,i),total.u16().convert(TY_F16));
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
                return d.blocks.as(TY_GF16).load(column(leaf,i)).convert(TY_I16).u32();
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
};
template<auto F,bool Group=false> void cover(Region& r) {
    Dictionary::init(r);
    Dictionary d{r,Group};
    (Cover{d}.*F)();
}
} // namespace cca::air
