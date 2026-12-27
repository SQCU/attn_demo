#pragma once
#include "digits.h"

namespace cca::air {
// One warp owns a source square. An exclusive sum of nonempty row
// capacities locates each claim. At most 35 words per lane and 560
// per half-column, including the row status and two membership masks.
template<int Phase> void indexed_shape(Region& r) {
    Rank32<Phase> a(r,0);
    V p=a.slab.as(TY_GI32),s=a.slab,row=a.row,lane=a.lane;
    auto get=[&](unsigned i){return s.load(row+i);};
    V words=get(0)>>3,hints=get(1)>>2,starts=get(2)>>2,hits=get(3)>>2,counts=get(4)>>2;
    V sums=get(5)>>3;
    V extent=get(6),width=extent.u32(),height=(extent>>32).u32();
    V corner=get(7),x=corner.u32(),y=(corner>>32).u32();
    V limit=get(8),right=limit.u32(),bottom=(limit>>32).u32();
    V layout=get(9),columns=layout.u32();
    V k=(r.gid()>>5)-a.origin.u32(),dx=k%columns,dy=k/columns;
    V col=((x>>5)+dx)<<5,top=((y>>5)+dy)<<5,left=max(x,col),n=min(right,col+32)-left;
    V i=top+lane,live=(i>=y)&(i<bottom),line=choose(live,i-y,0);
    V weave=choose((line&1)!=0,((height+1)>>1)+(line>>1),
              choose((line&2)!=0,((height+3)>>2)+(line>>2),
              choose((line&4)!=0,((height+7)>>3)+(line>>3),line>>3)));
    V begin=choose((layout>>32)!=0,weave,line)*width+(left-x);
    auto owner=[&](V at) {
        V j=hints+(at>>tiles::IndexedShape::shift).u64();
        return r.loop(std::array{p.load(j),p.load(j+1)},
            [](auto b){return b[0]<b[1];},[&](auto b){
                V mid=b[0]+((b[1]-b[0])>>1);
                V move=s.load(words+mid.u64()*2).u32()<=at;
                return std::array{choose(move,mid+1,b[0]),choose(move,b[1],mid)};
            })[0];
    };
    V first=owner(begin),end=owner(begin+n-1)+1;
    auto head=[&](V i) {
        V j=(max(i,r.u32(1))-1)>>5;
        return p.load(starts+i.u64())+s.load(sums+j.u64()).u32();
    };
    V total=head(end)-head(first);
    V keep=live&(total!=0),slots=choose(keep,min(n,total)+3,0);
    V sum=a.sum(slots);
    if constexpr(Phase==1) return;
    V mask=unite(choose(keep,1<<lane,0)),size=shuffle(sum,r.u32(31));
    r.when(lane==0,[&]{p.store(counts+k.u64(),pop(mask)|(size<<6));});
    r.when(keep,[&]{
        V rank=pop(mask&below(lane));
        V j=hits+3*(dx*(bottom-y)+(max(y,top)-y)+rank).u64();
        V shape=(left&31)|((n-1)<<5)|((end-first-1)<<10)|(lane<<15)|
                ((sum-slots)<<20)|((left==x).u32()<<31);
        p.store(j,first);p.store(j+1,begin);p.store(j+2,shape);
    });
}

// One warp consumes a horizontal interval of at most 32 indexed
// positions. The ballot of phrase ends identifies the owner of every
// position. Prefix links and dyadic jumps never require an index plane.
template<int Phase> void indexed_runs(Region& r) {
    Rank32<Phase> rank(r,0,true);
    V slab=rank.slab,p=slab.as(TY_GI32),lane=rank.lane,bit=1<<lane,row=rank.row;
    V words=slab.load(row)>>3;
    V k=(r.gid()>>5).u64()-rank.origin;
    V addr=(slab.load(row+3)>>3)+2*(k>>6);
    V block=slab.load(addr)+pop(slab.load(addr+1)&below(k&63));
    V group=(slab.load(row+2)>>3)+4*block,local=k-slab.load(group+3);
    V j=(slab.load(group)>>2)+3*local;
    V first=p.load(j),begin=p.load(j+1),shape=p.load(j+2);
    V out=(slab.load(group+1)>>2)+((shape>>20)&2047).u64();
    V count=((shape>>10)&31)+1,x=shape&31,n=((shape>>5)&31)+1;
    V palette=slab.load(row+4),alpha=palette.u32(),colours=(palette>>32).u32();
    V before=r.where(lane<count,r.u32(0),[&]{
        V end=slab.load(words+2*(first+lane).u64()).u32()-begin;
        return choose(end<n,1<<((end-1)&31),0);
    });
    V ends=unite(before),live=lane<n;
    V offset=choose(live,lane,0);
    V ordinal;
    if constexpr(Phase==0) ordinal=first+pop(ends&((1<<offset)-1));
    else {
        V endpoint=(ends>>lane)&1;
        V included=rank.sum(endpoint);
        if constexpr(Phase==1) return;
        ordinal=first+choose(live,included-endpoint,0);
    }
    auto link=[&](V index){return words+2*index.u64();};
    V a=link(ordinal),end=slab.load(a).u32(),term=slab.load(a+1).u32();
    auto left=[](V t){return ((t>>12)&4095)-(t&4095);};
    V at=begin+offset+((term>>12)&4095)-end;
    auto hit=r.loop(std::array{a,term},[&](auto b){return at<left(b[1]);},[&](auto b){
        V j=link((slab.load(b[0]+1)>>32).u32()),prefix=slab.load(j+1).u32();
        V size=(prefix>>12)&4095;
        V parent=link((slab.load(b[0])>>32).u32());
        V next=choose((at<size)&(size<left(b[1])),j,parent);
        return std::array{next,slab.load(next+1).u32()};
    });
    V index=hit[1]>>24,opaque=live&(index!=alpha);
    V prior=shuffle(index,(lane-1)&31);
    V start=opaque&((lane==0)|(index!=prior));
    V boundary=(at==left(hit[1]))|((lane==0)&((shape>>31)!=0));
    V starts=unite(choose(start,bit,0));
    V draw=unite(choose(opaque,bit,0));
    V runs=pop(unite(choose(opaque&boundary,bit,0)));
    V bad=unite(choose(opaque&(index>=colours),r.u32(1u<<31),0));
    r.when(lane==0,[&]{
        slab.store((slab.load(group+2)>>3)+local,out<<2);
        p.store(out,((shape>>15)&31)|(runs<<8)|bad);
        p.store(out+1,draw<<x);
        p.store(out+2,starts<<x);
    });
    r.when(start&(bad==0),[&]{
        V src=r.arg(Phase?5:3).addr(slab.load(row+1)+(index*3).u64());
        V colour=r.u32(0xff000000u)|(src.load(0).u32()<<16)|(src.load(1).u32()<<8)|src.load(2).u32();
        p.store(out+3+pop(starts&(bit-1)).u64(),colour);
    });
}

// Index one partial spatial square. A row key or a promoted site is
// unique in this domain. The ballot is both the membership proof and
// the directory for the same output representation in either case.
template<bool Low,int Phase> void row_projection(Region& r) {
    Rank32<Phase> a(r,sizeof(tiles::RowProjection)/8);
    V slab=a.slab,p=slab.as(TY_GI32),lane=a.lane,row=a.row;
    V source=slab.load(row),dest=slab.load(row+1)>>2;
    V inside=lane<slab.load(row+2).u32();
    V i=choose(inside,lane,0).u64();
    if constexpr(Low) {
        V cell=(source>>2)+3*i;
        V site=p.load(cell+1)&31,bit=1<<site;
        V mask=unite(choose(inside,bit,0)),rank;
        if constexpr(Phase!=0) {
            V sum=a.sum((mask>>lane)&1);
            if constexpr(Phase==1) return;
            rank=shuffle(sum,site)-1;
        } else rank=pop(mask&(bit-1));
        r.when(lane==0,[&]{p.store(dest,mask);p.store(dest+1,mask);});
        r.when(inside,[&]{p.store(dest+2+rank.u64(),p.load(cell+2));});
    } else {
        V slot=source>>3,record=slab.load(slot+i);
        V status=p.load(record>>2),draw=p.load((record>>2)+1);
        V bit=1<<(status&31),live=inside&(draw!=0);
        V mask=unite(choose(live,bit,0));
        V invalid=unite(choose(inside,status>>31,0));
        auto total=[&](V v,unsigned i) {return shuffle(a.sum(choose(inside,v,0),i,2),r.u32(31));};
        V sites=total(pop(draw),0),runs=total((status>>8)&127,1);
        if constexpr(Phase==1) return;
        r.when(lane==0,[&]{
            p.store(dest,mask);p.store(dest+1,sites);p.store(dest+2,runs);p.store(dest+3,invalid);
        });
        // mask is the warp-wide reduction of every source value.
        r.when(live,[&]{slab.store(slot+pop(mask&(bit-1)).u64(),record+4);});
    }
}

// One lane binds a time step of one occupied strip. All rank queries
// are relative to the time step's own directory, including interlace.
template<int Phase> void bind_strip(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::StripMap)/8);
    V slab=rank.slab,p=slab.as(TY_GI32),lane=rank.lane,row=rank.row;
    V epochs=slab.load(row)>>3,steps=slab.load(row+1)>>3;
    V runs=slab.load(row+2)>>3,summary=slab.load(row+3)>>3;
    V shape=slab.load(row+4),bit=shape.u32(),count=(shape>>32).u32()&65535;
    // Only one warp per panel projects the epoch row masks. Every
    // occupied strip consumes the same pair of columns per epoch.
    if constexpr(Phase==1) {
        r.when((shape>>48)==0,[&]{
            r.loop(std::array{r.u32(0)},[&](auto t){return t[0]<count;},[&](auto t){
                V rows=slab.load(epochs+t[0].u64()*(sizeof(tiles::Epoch)/8)+1).u32();
                rank.send(2*t[0]+(lane>>4),lane&15,(rows>>lane)&1);
                return std::array{t[0]+1};
            });
        });
        return;
    }
    auto a=r.loop(std::array{lane,r.u32(0),r.u32(0)},[&](auto t){return t[0]<count;},[&](auto t){
        V j=t[0].u64(),event=epochs+j*(sizeof(tiles::Epoch)/8);
        V flags=slab.load(event+1),rows=flags.u32();
        V clear=choose(((flags>>32).u32()&bit)!=0,slab.load(event+2).u32(),0);
        V record=r.where((rows&bit)!=0,r.u64(0),[&]{
            V k;
            if constexpr(Phase==0) k=pop(rows&(bit-1));
            else {
                V y=pop(bit-1);
                V left=rank.read(2*j,r.u32(15));
                k=rank.read(2*j+(y>>4).u64(),y&15)+choose(y>=16,left,0)-1;
            }
            k=(slab.load(event)>>3)+k.u64();
            V pos=slab.load(k);
            slab.store(runs+j,pos+4);
            return p.load(pos>>2).u64()|(p.load((pos>>2)+1).u64()<<32);
        });
        V draw=record.u32(),starts=(record>>32).u32();
        slab.store(steps+j,draw.u64()|(clear.u64()<<32));
        V cuts=starts|((draw<<1)&(draw^UINT32_MAX))|(clear^(clear<<1));
        return std::array{t[0]+32,t[1]|draw|clear,t[2]|cuts};
    });
    V occupied=unite(a[1]),boundary=unite(a[2]);
    r.when(lane==0,[&]{slab.store(summary,occupied.u64()|(boundary.u64()<<32));});
}

// A warp transposes two bit matrices of at most 64 rows. The two
// 32-bit halves of each ballot are already in temporal order. No lane
// reads a clock outside its interval. Emit complete columns by rank.
inline void incidence(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V tasks=r.arg(2),slab=r.arg(2),k=packed_row(r,r.gid()>>5,3);
    V first=tasks.load(k)>>3,out=tasks.load(k+1)>>3,shape=tasks.load(k+2);
    V n=(shape>>32).u32()&65535,starts=shape.u32(),lane=r.lane(),bit=1<<lane;
    V a=r.where(lane<n,r.u64(0),[&]{return slab.load(first+lane.u64());});
    V b=r.where(lane+32<n,r.u64(0),[&]{return slab.load(first+lane.u64()+32);});
    // Every lane supplies one time. Transpose 32x32 by five exchanges.
    std::array<V,4> p{a.u32(),(a>>32).u32(),b.u32(),(b>>32).u32()};
    for(unsigned d=1;d<32;d*=2) {
        const auto low=~0u/((1u<<d)+1u);
        auto pick=(lane&d)!=0;
        for(auto& v:p) {
            V other=shuffle(v,lane^d);
            V lo=(v&low)|((other&low)<<d);
            V hi=(v&~low)|((other&~low)>>d);
            v=choose(pick,hi,lo);
        }
    }
    r.when((starts&bit)!=0,[&]{
        V j=out+2*pop(starts&(bit-1)).u64();
        slab.store(j,p[0].u64()|(p[2].u64()<<32));
        slab.store(j+1,p[1].u64()|(p[3].u64()<<32));
    });
}

// One occupied representative and eight time bits fit a single
// prefix column. The two output bytes are sum[7] and sum[15]-sum[7].
// The largest intermediate is 2*255. The input has neither a dense
// display plane nor rows for unoccupied representatives.
template<bool Gather> void bit_columns(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Gather?4:2);
    V i=r.gid()>>5,part=span_rank(r,i)*2;
    V slab=r.arg(2),pitch=r.arg(3).load(0).u64(),plane=r.arg(4);
    V k=r.arg(1).load(part)+i.u64()*3,shape=slab.load(k+2);
    V first=slab.load(k)>>3,dst=slab.load(k+1)>>3;
    V starts=shape.u32(),n=(shape>>32).u32()&65535;
    V base=r.arg(1).load(part+1)+(shape>>48);
    V lane=r.lane(),bit=1<<lane,rank=pop(starts&(bit-1)).u64(),width=(n+7)>>3;
    r.when((starts&bit)!=0,[&]{
        V column=base+rank*width.u64();
        auto pair=r.loop(std::array{r.u64(0),r.u64(0),r.u64(0)},
            [&](auto x){return x[0]<width.u64();},[&](auto x) {
                auto [block,draw,clear]=x;
                V site=column+block,t=block*8;
                if constexpr(Gather) {
                    for(unsigned j=0;j<8;++j) {
                        V v=r.where(t+j<n.u64(),r.u64(0),[&]{return slab.load(first+t+j);});
                        auto value=[&](V word){
                            return (((word>>lane)&1)<<j).u16().convert(TY_F16);
                        };
                        plane.store(site+pitch*j,value(v.u32()));
                        plane.store(site+pitch*(8+j),value((v>>32).u32()));
                    }
                } else {
                    V a=plane.load(site+7*pitch).convert(TY_I16).u64();
                    V b=plane.load(site+15*pitch).convert(TY_I16).u64()-a;
                    draw=draw|(a<<t);clear=clear|(b<<t);
                }
                return std::array{block+1,draw,clear};
            });
        if constexpr(!Gather) {
            slab.store(dst+2*rank,pair[1]);
            slab.store(dst+2*rank+1,pair[2]);
        }
    });
}

template<int Phase> void overlay(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::BlendMap)/8);
    V slab=rank.slab,pixels=slab.as(TY_GI32),lane=rank.lane,bit=1<<lane;
    V row=rank.row;
    V left=slab.load(row)>>3,right=slab.load(row+1)>>3,out=slab.load(row+2)>>3;
    V l=slab.load(left),a=l.u32(),b=(l>>32).u32();
    V t=slab.load(right),c=t.u32(),d=(t>>32).u32();
    V mask=a|c,heads=d|((b|(c<<1))&a&(c^UINT32_MAX));
    V before;
    if constexpr(Phase==0) before=pop(heads&(bit-1));
    else {
        before=rank.sum((heads>>lane)&1)-1;
        if constexpr(Phase==1) return;
    }
    r.when((bit&heads)!=0,[&]{
        V newer=(bit&c)!=0,source=choose(newer,right,left);
        V i=(slab.load(source+1)>>2)+(pop(choose(newer,d,b)&((bit<<1)-1))-1).u64();
        V j=(slab.load(out+1)>>2)+before.u64();
        pixels.store(j,pixels.load(i));
    });
    r.when(lane==0,[&]{slab.store(out,mask.u64()|(heads.u64()<<32));});
}

inline V latest(V events) {
    for(unsigned d=1;d<64;d*=2) events=events|(events>>d);
    return events^(events>>1);
}

// One warp owns one interval map. Each lane addresses its own predecessor
// set. Allocate the value slice by exclusive rank, then compact only the
// run heads selected by the output ballot.
template<bool Endpoint,int Phase> void display(Region& r) {
    Rank32<Phase> rank(r,(Endpoint?sizeof(tiles::EndpointMap):sizeof(tiles::TimelineMap))/8);
    V slab=rank.slab,pixels=slab.as(TY_GI32);
    V row=rank.row;
    auto at=[&](unsigned j){return slab.load(row+j);};
    V lane=r.lane(),bit=1<<lane,through=(bit<<1)-1;
    V columns=at(0),split=at(1),shape=at(7);
    V start=columns.u32(),boundary=(columns>>32).u32();
    V present=(split.u32()&bit)!=0,cuts=(split>>32).u32();
    V seed=shape.u32(),n=shape>>32,valid=r.u64(UINT64_MAX)>>(64-n);
    V keep=at(5),restore=at(6),runs=at(3)>>3,bg=at(4)>>2;
    auto read=[&](unsigned j){
        V map=at(j);
        return r.where(present&((map.u32()&bit)!=0),seed,[&]{
            return pixels.load((at(j+1)>>2)+(pop((map>>32).u32()&through)-1).u64());
        });
    };
    auto masks=r.where(present&((bit&start)!=0),std::array{r.u64(0),r.u64(0)},[&]{
        V col=at(2)>>3;
        return r.either(n>1,[&]{
            V i=col+2*(pop(boundary&through)-1).u64();
            return std::array{slab.load(i),slab.load(i+1)};
        },[&]{
            V step=slab.load(col)>>lane.u64();
            return std::array{step&1,(step>>32)&1};
        });
    });
    V draw=masks[0],clear=masks[1];
    V assigned=(draw&keep)|clear;
    auto assignment=[&](V source,V shown,V carry) {
        return r.where(source!=0,carry,[&]{
            V tick=pop(source-1);
            return r.either((shown==0)&((clear&source)!=0),[&]{
                return std::array{pixels.load(bg+tick)};
            },[&]{
                V p=slab.load(runs+tick)>>2;
                return std::array{pixels.load(p+pop(pixels.load(p)&through).u64())};
            })[0];
        });
    };
    if constexpr(Endpoint) {
        V final=(valid>>1)+1;
        V next=cuts&(0-(bit<<1)),span=(next&(0-next))-bit;
        V shown=(draw&final)!=0,carry=latest(assigned);
        V visible=choose(shown,final,latest(assigned&(final-1)));
        // Two populations fit in radix 64. Each 16-element projected
        // sum is at most 16*65, including the last partial column.
        V combined;
        if constexpr(Phase!=0) {
            combined=rank.sum((carry!=0).u32()|((visible!=0).u32()<<6));
            if constexpr(Phase==1) return;
        }
        auto emit=[&](V dest,V source,V visible,unsigned shift) {
            V retain=source!=0;
            V active=unite(choose(retain,span,0)),starts=unite(choose(retain,bit,0));
            V x=assignment(source,visible,r.u32(0));
            r.when(retain,[&]{
                V position;
                if constexpr(Phase==0) position=pop(starts&(bit-1));
                else position=((combined>>shift)&63)-1;
                V pixels_out=(slab.load(dest+1)>>2)+position.u64();
                pixels.store(pixels_out,x);
            });
            r.when(lane==0,[&]{slab.store(dest,active.u64()|(starts.u64()<<32));});
        };
        emit(at(8)>>3,carry,r.u32(0),0);
        V show=at(9)>>3;
        r.when(show!=0,[&]{emit(show,visible,shown,6);});
        return;
    }
    V initial=read(8),carry=read(10);
    V live=tiles::change_times(draw,clear,restore,(initial!=carry).u64(),valid);
    V size=choose(present,pop(live).u32()+1,0);
    V offset=(at(13)>>2)+(rank.sum(size)-size).u64();
    if constexpr(Phase==1) return;
    r.when(present,[&]{pixels.store(offset,initial);});
    auto x=r.loop(std::array{live,r.u64(0),initial},[&](auto x){return x[0]!=0;},[&](auto x){
        V rem=x[0],t=rem&(0-rem),prior=assigned&(t-1);
        V shown=(draw&t)!=0,source=choose(shown,t,latest(prior));
        V value=assignment(source,shown,carry);
        V changed=value!=x[2],mask=choose(changed,x[1]|t,x[1]);
        r.when(changed,[&]{pixels.store(offset+pop(mask),value);});
        return std::array{rem&(rem-1),mask,value};
    });
    V retain=present&((x[1]!=0)|(initial!=seed));
    V next=cuts&(0-(bit<<1)),span=(next&(0-next))-bit;
    V active=unite(choose(retain,span,0)),starts=unite(choose(retain,bit,0));
    r.when(retain,[&]{
        V j=(at(12)>>3)+2*pop(starts&(bit-1)).u64();
        slab.store(j,x[1]);
        slab.store(j+1,offset<<2);
    });
    V clocks=unite(x[1].u32()).u64()|(unite((x[1]>>32).u32()).u64()<<32);
    V cost=pop(x[1]).u32()*pop(span);
    V footprint=shuffle(exclusive(cost)+cost,r.u32(31));
    r.when(lane==0,[&]{
        V dest=at(14)>>3;
        slab.store(dest,active.u64()|(starts.u64()<<32));
        slab.store(dest+1,clocks);
        slab.store(dest+2,footprint.u64());
    });
}

// The two half warps own two complete pairs of lines. Carry endpoint
// masks and addresses in SSA across their live instants. Each half warp
// publishes its run, sites, next low and the bounds for the next scale.
template<int Phase> void support(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
    V slab=r.arg(2),pixels=slab.as(TY_GI32);
    V row,pitch,column,plane;
    constexpr unsigned words=sizeof(tiles::Support)/8;
    if constexpr(Phase==0) row=packed_row(r,r.gid()>>4,words);
    else {
        V i=r.gid()>>4,p=span_rank(r,i)*2;
        row=r.arg(1).load(p)+i.u64()*words;
        column=2*i.u64();
        pitch=r.arg(3).load(0).u64();plane=r.arg(4);
    }
    auto at=[&](unsigned j){return slab.load(row+j);};
    V lane=r.lane()&15,half=r.lane()&16,bit=1<<lane,pos=1<<(2*lane);
    V parts=at(4),shape=at(5),width=shape.u32(),stride=shape>>32;
    V empty=at(6)>>2,instants=at(7);
    V ticks=at(8),runs=at(9)>>3,sites=at(10)>>3;
    V present=(parts.u32()&pos)!=0,tail=(parts>>32).u32()&(0-(pos<<1));
    V end=pop((tail&(0-tail))-1)>>1;
    V span=choose(present,(1<<end)-bit,0);
    auto ballot=[&](V mask){return (unite(mask<<half)>>half)&65535;};
    auto before=[&](V cost){
        V rank=exclusive(cost);
        return rank-shuffle(rank,half);
    };
    auto sum=[&](V cost){return shuffle(before(cost)+cost,half+15);};
    V zero=r.u64(0),history=zero;
    std::array<V,4> mask,src;
    for(unsigned z=0;z<4;++z) {
        V pair=at(z/2);
        V b=z&1?choose(2*lane+1<width,pos<<1,pos):pos;
        auto line=r.where(present&((pair.u32()&b)!=0),std::array{zero,empty},[&]{
            V prev=pop((pair>>32).u32()&((b<<1)-1))-1;
            V j=(at(2+z/2)>>3)+2*prev.u64();
            return std::array{slab.load(j),slab.load(j+1)>>2};
        });
        mask[z]=line[0];src[z]=line[1];
        history=history|mask[z];
    }
    auto pair=[&](V t){
        std::array<V,4> p;
        for(unsigned z=0;z<4;++z) {
            V off=src[z]+pop(mask[z]&(t-1));
            V a=pixels.load(off),b=pixels.load(off+((mask[z]&t)!=0).u64());
            p[z]=a.u64()|(b.u64()<<32);
        }
        return p;
    };
    V count=pop(history).u32();
    V cost=choose(present,count+1,0),impact=count*pop(span),prefix,lifted;
    if constexpr(Phase==0) {
        prefix=before(cost);
        lifted=sum(impact);
    } else if constexpr(Phase==1) {
        V off=column+lane.u64()*pitch;
        plane.store(off,cost.u16().convert(TY_F16));
        plane.store(off+1,impact.u16().convert(TY_F16));
        return;
    } else {
        prefix=plane.load(column+lane.u64()*pitch).convert(TY_I16).u32()-cost;
        lifted=plane.load(column+1+15*pitch).convert(TY_I16).u32();
    }
    V low=(at(12)>>2)+prefix.u64(),independent=at(14);
    V seed=pixels.load(empty);
    V initial=r.where(present,seed,[&]{
        V a=tiles::mean_pair(pixels.load(src[0]),pixels.load(src[2]));
        V b=tiles::mean_pair(pixels.load(src[1]),pixels.load(src[3]));
        V v=tiles::mean_pair(a,b);
        pixels.store(low,v);
        return v;
    });
    auto result=r.loop(std::array{instants,zero,sites,runs,zero,zero},[&](auto x){
        return unite((x[0]!=0).u32())!=0;
    },[&](auto x){
        V bits=x[0],t=bits&(0-bits);
        auto cell=r.where((history&t)!=0,std::array{zero,zero,zero,zero,zero,zero},[&]{
            auto p=pair(t);
            auto [level,diff]=tiles::square(p,tiles::mean_pair<V>);
            return std::array{p[0],p[1],p[2],p[3],level,diff};
        });
        V v=cell[4],next=(v>>32).u32(),changed=v.u32()!=next;
        V current=choose(changed,x[1]|t,x[1]);
        r.when(changed,[&]{pixels.store(low+pop(current),next);});
        V detail=cell[5]!=0;
        V starts=ballot(choose(detail,bit,0)),columns=ballot(choose(detail,span,0));
        V take=(bits!=0)&(starts!=0),solo=(independent&t)!=0;
        r.when(take&(lane==0),[&]{
            V tick=pixels.load((ticks+stride*pop(t-1))>>2);
            slab.store(x[3],x[2]<<3);
            slab.store(x[3]+1,tick.u64()|(starts.u64()<<32)|(columns.u64()<<48));
        });
        r.when(detail,[&]{
            V dest=x[2]+4*pop(starts&(bit-1)).u64();
            for(unsigned i=0;i<4;++i) slab.store(dest+i,cell[i]);
        });
        V live=pop(starts).u64();
        V slots=live<<16,values=live<<32,digits=(1+pop(columns).u64())<<48;
        V keep=choose(take&solo,r.u64(1)<<(x[5]&63),0);
        V size=choose(take,1+slots+choose(solo,digits,values),0);
        return std::array{bits&(bits-1),current,x[2]+4*live,x[3]+2*take.u64(),
                          x[4]|keep,x[5]+size};
    });
    V changed=result[1],retain=present&((changed!=0)|(initial!=seed));
    V active=ballot(choose(retain,span,0)),starts=ballot(choose(retain,bit,0));
    r.when(retain,[&]{
        V dest=(at(11)>>3)+2*pop(starts&(bit-1)).u64();
        slab.store(dest,changed);
        slab.store(dest+1,low<<2);
    });
    V times=zero;
    for(unsigned j=0;j<4;++j)
        times=times|(ballot((changed>>(16*j)).u32()&65535).u64()<<(16*j));
    V footprint=sum(pop(changed).u32()*pop(span));
    r.when((lane==0)&(instants!=0),[&]{
        slab.store(runs-2,result[4]);
        slab.store(runs-1,result[5]);
    });
    r.when(lane==0,[&]{
        V dest=at(13)>>3;
        slab.store(dest,active.u64()|(starts.u64()<<32));
        slab.store(dest+1,times);
        slab.store(dest+2,footprint.u64()|(lifted.u64()<<32));
    });
}

// Both an isolated spatial row and a temporal contraction end in this
// rank map. No global offset, spare value lane or branch on modality.
// Place complete live runs in two disjoint subranges. Three independent
// prefix sums give the spatial and temporal tensor offsets and byte origins.
// Two 16-lane columns fit one 32-site ballot. No per-site index vector.
template<int Phase> void lift_layout(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
    V slab=r.arg(2),row,column,plane,pitch;
    constexpr unsigned words=sizeof(tiles::LiftLayout)/8;
    if constexpr(Phase==0) row=packed_row(r,r.gid()>>5,words);
    else {
        V i=r.gid()>>5,part=span_rank(r,i)*2;
        row=r.arg(1).load(part)+i.u64()*words;
        column=r.arg(1).load(part+1)+(slab.load(row+7)>>32);
        pitch=r.arg(3).load(0).u64();plane=r.arg(4);
    }
    auto get=[&](unsigned k){return slab.load(row+k);};
    V runs=get(0)>>3,labels=get(1)>>3,digits=get(2);
    V front=get(3)>>3,back=get(4)>>3,direct=get(5);
    V left=get(6).u32(),right=(get(6)>>32).u32(),n=get(7).u32();
    V lane=r.lane(),nil=r.u32(0);
    r.loop(std::array{nil,nil,nil,nil},[&](auto x){return x[0]<n;},[&](auto x){
        V j=x[0]+lane,valid=j<n,t=j.u64();
        V solo=((direct>>t)&1)!=0;
        V h=r.where(valid,r.u64(0),[&]{return slab.load(runs+2*t+1);});
        V width=pop((h>>32).u32()&65535);
        std::array counts{choose(solo,width,0),choose(solo,0,width),
                          choose(valid&solo,1+pop((h>>48).u32()),0)};
        std::array<V,3> rank;
        for(unsigned c=0;c<3;++c) {
            V index;
            if constexpr(Phase!=0) index=column+3*(t>>4)+(t&15)*pitch+c;
            if constexpr(Phase==1) {
                r.when(valid,[&]{plane.store(index,counts[c].u16().convert(TY_F16));});
            } else {
                V scan;
                if constexpr(Phase==2) {
                    V part=r.where(valid,nil,[&]{return plane.load(index).convert(TY_I16).u32();});
                    scan=part+choose(lane>=16,shuffle(part,r.u32(15)),0);
                } else scan=exclusive(counts[c])+counts[c];
                rank[c]=x[1+c]+scan-counts[c];
                x[1+c]=x[1+c]+shuffle(scan,min(n-x[0]-1,r.u32(31)));
            }
        }
        if constexpr(Phase!=1) r.when(valid,[&]{
            V k=pop(direct&below(t));
            V idx=choose(solo,front+4*k,back-4*(1+t-k));
            V site=choose(solo,left+rank[0],right-rank[1]-width);
            V target=labels+2*t;
            V values=choose(solo,0,2*(3*n-j)+3*rank[1]);
            r.when(solo,[&]{slab.store(target+1,digits+tiles::digit_unit*rank[2].u64());});
            slab.store(idx,slab.load(runs+2*t));
            slab.store(idx+1,(h&0xffffffff00000000ull)|site.u64());
            slab.store(idx+2,target<<3);
            slab.store(idx+3,h.u32().u64()|(n.u64()<<32)|(values.u64()<<48));
        });
        x[0]=x[0]+32;return x;
    });
}

template<unsigned MaxShift=28>
inline V emit_digits(Region& r,V bytes,const std::array<V,4>& values) {
    V lane=r.gid()&15,bit=1<<lane,first=r.lane()&16;
    std::array<V,4> mask,digit,carry,extra,prefix,position;
    V size=r.u32(sizeof(tiles::RankHeader));
    for(unsigned c=0;c<4;++c) {
        V v=values[c];
        V zz=(v<<1)^v.ashr(v.v.ty==TY_I64?63:31);
        V y=zz-1;
        digit[c]=min(y,y.literal(255)).u32();
        carry[c]=zz-256;
        V n=spill_count<MaxShift>(zz);
        V ballot=unite(choose(zz!=0,1<<r.lane(),0));
        mask[c]=(ballot>>first)&65535;
        V rank=exclusive(n);
        position[c]=rank-shuffle(rank,first);
        extra[c]=shuffle(position[c]+n,first+15);
        prefix[c]=size;
        size=size+pop(mask[c])+extra[c];
    }
    r.when((lane==0)&(size>sizeof(tiles::RankHeader)),[&]{
        for(unsigned c=0;c<4;++c) {
            bytes.as(TY_GI16).store(r.u32(c),mask[c].u16());
            bytes.store(r.u32(8+c),extra[c].u8());
        }
    });
    for(unsigned c=0;c<4;++c) {
        r.when((mask[c]&bit)!=0,[&]{
            V j=pop(mask[c]&(bit-1));
            bytes.store(prefix[c]+j,digit[c].u8());
            r.when(digit[c]==255,[&]{
                V at=prefix[c]+pop(mask[c])+position[c];
                if constexpr(MaxShift==7) {
                    bytes.store(at,choose(carry[c]<128,carry[c],carry[c]|128).u8());
                    r.when(carry[c]>=128,[&]{bytes.store(at+1,(carry[c]>>7).u8());});
                } else {
                    spill(r,bytes,at,carry[c]);
                }
            });
        });
    }
    return size;
}

// Map occupied run slices directly to the input of the spatial
// contraction. Its two columns per site are the two display endpoints.
enum class Band {Input,Isolated,Temporal};
template<Band B> void lift(Region& r) {
    constexpr bool Gather=B==Band::Input;
    r.init({TY_GI64,TY_GI32,TY_GF16,TY_GI64},Gather?2:3);
    auto rows=r.arg(0),field=r.arg(3),plane=r.arg(2),limit=r.arg(1).load(0);
    V row=r.gid()>>4,lane=r.gid()&15,half=r.lane()&16,bit=1<<lane;
    if constexpr(B==Band::Temporal) row=row+r.arg(1).load(1);
    V span=rows.load(row*4+1),starts=(span>>32).u32()&65535;
    V rank=pop(starts&(bit-1)),pos=r.arg(1).load(2)+span.u32()+rank;
    V src=(rows.load(row*4)>>3)+(rank.u64()<<2);
    V active=(starts&bit)!=0;
    auto corner=[&]{
        auto read=[&]{
            std::array<V,4> p;
            for(unsigned i=0;i<4;++i) p[i]=field.load(src+i);
            return p;
        };
        auto endpoint=[](const auto& p,unsigned t) {
            std::array<V,16> input;
            for(unsigned i=0;i<16;++i)
                input[i]=((p[i/4]>>(32*t+8*(i%4)))&255).u16();
            return input;
        };
        auto index=[&](unsigned i,unsigned t){return (limit*i+pos)*2+t;};
        if constexpr(Gather) {
            auto data=read();
            for(unsigned t=0;t<2;++t) {
                auto input=endpoint(data,t);
                for(unsigned i=0;i<16;++i)
                    plane.store(index(i,t),input[i].convert(TY_F16));
            }
        } else {
            auto delta=[](auto get) {
                auto floor=[](V v,unsigned s){return v.ashr(s);};
                auto a=tiles::lift_round(get(0),floor);
                auto b=tiles::lift_round(get(1),floor);
                std::array<V,3> out;
                for(unsigned i=0;i<3;++i) {
                    auto v=(b[4*i]-a[4*i]).u64();
                    for(unsigned c=1;c<4;++c)
                        v=v|((b[4*i+c]-a[4*i+c]).u64()<<(16*c));
                    out[i]=v;
                }
                return out;
            };
            return r.either(pos<limit,[&]{
                return delta([&](unsigned t){
                    std::array<V,16> h;
                    for(unsigned i=0;i<16;++i) h[i]=plane.load(index(i,t)).convert(TY_I16);
                    return h;
                });
            },[&]{
                auto data=read();
                return delta([&](unsigned t){return tiles::lift_linear(endpoint(data,t));});
            });
        }
    };
    if constexpr(Gather) {
        r.when(active&(pos<limit),corner);
    } else {
        // A pair of rows fits in a single warp. One lane per run start
        // evaluates the change. The ballot expands only *bits* over the
        // columns covered by that run. Each live quad is stored once.
        auto z=r.u64(0);
        auto value=r.where(active,std::array{z,z,z},corner);
        V columns=(span>>48).u32();
        V tail=starts&(0-(bit<<1));
        V cover=columns&((tail&(0-tail))-bit);
        V target=rows.load(row*4+2),layout=rows.load(row*4+3);
        V stride=(layout>>32)&65535,base=(target>>3)+(layout>>48);
        V from,output;
        if constexpr(B==Band::Isolated) {
            output=field.load((target>>3)+1);
            V prior=(starts&((bit<<1)-1))|1;
            for(unsigned d=1;d<16;d*=2) prior=prior|(prior>>d);
            from=half+pop(prior)-1;
        }
        for(unsigned index=0;index<3;++index) {
            V b=r.u32(index);
            V quad=value[index];
            V extent=choose(quad!=0,cover,0);
            V mask=(unite(extent<<half)>>half)&65535;
            V live=mask&starts;
            V address=base+(pop(starts)*b).u64();
            V header=(target>>3)+(stride*(2*b.u64()));
            V n=r.u32(0);
            for(unsigned c=0;c<4;++c) n=n+(((quad>>(16*c))&65535)!=0).u32();
            V count=pop(extent)*n;
            V scan=exclusive(count);
            V channels=shuffle(scan+count,half+15)-shuffle(scan,half);
            if constexpr(B==Band::Isolated) {
                V dest=output+(tiles::spatial_stride(pop(columns))*b).u64();
                r.when(lane==0,[&]{
                    field.store(header,layout.u32().u64()|(channels.u64()<<48));
                    field.store(header+1,(dest<<16)|mask.u64());
                });
                r.when(mask!=0,[&]{
                    V q=shuffle(quad.u32(),from).u64()|(shuffle((quad>>32).u32(),from).u64()<<32);
                    std::array<V,4> components;
                    for(unsigned c=0;c<4;++c)
                        components[c]=choose((mask&bit)!=0,(q>>(16*c)).u16().i32(),0);
                    emit_digits<7>(r,field.as(TY_GI8).addr(dest),components);
                });
            } else {
                r.when(lane==0,[&]{
                    V metadata=layout.u32().u64()|(live.u64()<<32)|(channels.u64()<<48);
                    field.store(header,metadata);
                    field.store(header+1,(address<<19)|mask.u64());
                });
                r.when(quad!=0,[&]{field.store(address+pop(live&(bit-1)).u64(),quad);});
            }
        }
    }
}

// The packed signed product is shared by arbitrary sparse rows and by
// the periodic rows used to calibrate the device at known reuse.
inline auto mac4(const std::array<V,5>& x,V weight,V quad) {
    std::array<V,4> result;
    for(unsigned c=0;c<4;++c)
        result[c]=x[c+1]+weight*(quad>>(16*c)).u16().i64();
    return result;
}

// A circular row has no incidence lookup. Every coefficient contributes
// to every output in its support. Keep all four sums observable.
inline void periodic(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI32,TY_GI64},3);
    V input=r.arg(0),filter=r.arg(1),shape=r.arg(2),out=r.arg(3);
    V mask=shape.load(0),taps=shape.load(1),i=r.gid();
    V initial=r.u64(1ULL<<31);
    auto sum=r.loop(std::array{r.u32(0),initial,initial,initial,initial},
        [&](auto x){return x[0]<taps;},[&](auto x){
            V q=input.load((i+x[0])&mask);
            auto y=mac4(x,filter.load(x[0]),q);
            return std::array{x[0]+1,y[0],y[1],y[2],y[3]};
        });
    for(unsigned c=0;c<4;++c) out.store(i+((mask+1)*c),sum[c+1]);
}

// One projected column per distinct source, reused by all containing
// temporal filters. At a present lane its exact prefix is the 1-based
// rank of the run holding the packed quad. The input is the start mask,
// including any runs that cover more than one spatial column.
inline void point_supports(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},4);
    V clocks=r.arg(0),points=r.arg(1),pitch=r.arg(3).load(0).u64(),plane=r.arg(4);
    V i=(r.gid()>>4).u64()*(sizeof(tiles::ClockRow)/8),lane=r.gid()&15;
    V first=clocks.load(i+5),n=clocks.load(i+6);
    V column=clocks.load(i+17)+first+lane.u64()*pitch-r.arg(3).load(1).u64();
    r.loop(std::array{r.u64(0)},[&](auto x){return x[0]<n;},[&](auto x) {
        V bit=(points.load(2*(first+x[0]))>>(32+lane.u64()))&1;
        plane.store(column+x[0],bit.u16().convert(TY_F16));
        return std::array{x[0]+1};
    });
}

// Contraction of a sparse incidence row with four signed channels.
// Address rank, channel presence, digit and carry ranks remain in SSA.
// No scratch output for absent lanes and no append counter.
template<bool Wide,bool Ranked=false> void project(Region& r) {
    if constexpr(Ranked) r.init({TY_GI64,TY_GI64,TY_GI8,TY_GI32,TY_GF16},2);
    else r.init({TY_GI64,TY_GI64,TY_GI8},2);
    V tasks=r.arg(0),points=r.arg(1),slab=r.arg(2);
    V row=r.gid()>>4,lane=r.gid()&15,bit=1<<lane;
    V span=tasks.load(row*4),weights=tasks.load(row*4+1),output=tasks.load(row*4+2);
    V start=span.u32(),stop=start+(span>>32).u32();
    V initial=r.u64(1ULL<<31),origin;
    if constexpr(Ranked)
        origin=slab.as(TY_GI64).load((output>>19)+2)+lane.u64()*r.arg(3).load(0).u64()
               -r.arg(3).load(1).u64();
    constexpr unsigned width=Wide?8:4;
    std::array<V,width+1> seed;
    seed[0]=start;
    for(unsigned i=1;i<=width;++i) seed[i]=i>4?r.u64(0):initial;
    auto sum=r.loop(seed,[&](auto x){return x[0]<stop;},[&](auto x){
        V j=x[0]*2;
        V src=points.load(j+1);
        V label=points.load(j);
        V weight=slab.as(TY_GI64).load(weights+label.u32().u64());
        x[0]=x[0]+1;
        return r.where(((src.u32()&bit)!=0)&(weight!=0),x,[&]{
            V rank;
            if constexpr(Ranked) rank=r.arg(4).load(origin+(j>>1).u64()).convert(TY_I16).u32()-1;
            else rank=pop((label>>32).u32()&((bit<<1)-1))-1;
            V quad=slab.as(TY_GI64).load((src>>19)+rank.u64());
            auto next=x;
            if constexpr(Wide) {
                // Split w into a signed integer part and 32 fractional
                // bits. Fraction + unsigned-low(w) * signed16 fits i64.
                // Its arithmetic high bits are the signed carry. Only
                // bits 32..95 of the final sum enter a signed i64 digit.
                for(unsigned c=0;c<4;++c) {
                    V v=(quad>>(16*c)).u16().i64();
                    V fraction=x[c+1]+(weight&0xffffffffu)*v;
                    next[c+1]=fraction&0xffffffffu;
                    next[c+5]=x[c+5]+weight.ashr(32)*v+fraction.ashr(32);
                }
            } else {
                auto v=mac4(x,weight,quad);
                for(unsigned c=0;c<4;++c) next[c+1]=v[c];
            }
            return next;
        });
    });
    std::array<V,4> values;
    for(unsigned c=0;c<4;++c) {
        if constexpr(Wide) values[c]=sum[c+5];
        else values[c]=(sum[c+1]>>32).u32();
    }
    V cell=tasks.load(row*4+3),words=slab.as(TY_GI64);
    V address=words.load(output>>19)+words.load(cell>>3);
    auto size=emit_digits<Wide?63:28>(r,slab.addr(address),values);
    r.when(lane==0,[&]{
        words.store(cell>>3,choose(size==sizeof(tiles::RankHeader),0,address));
        slab.as(TY_GI32).store((cell>>2)+3,choose(size==sizeof(tiles::RankHeader),0,size));
    });
}
// Select live changes by rank. A non-root view writes the parent's
// order operand directly, with no per-child array of promoted points.
// A root view owns the reference colour followed by nonzero-tick deltas.
template<int Phase> void low_band(Region& r) {
    Rank32<Phase> a(r,sizeof(tiles::LowBand)/8);
    V s=a.slab,v=s.as(TY_GI32),row=a.row,mask=s.load(row);
    V offset=a.pair_begin(mask);
    if constexpr(Phase==1) return;
    V data=s.load(row+1)>>2,ticks=s.load(row+2)>>2,target=s.load(row+3);
    V quads=s.load(row+4),receipt=s.load(row+5)>>3,shape=s.load(row+6),mode=s.load(row+7);
    V stride=shape>>34,root=(mode>>32)!=0,initial=mode.u32()!=0;
    V skip=(v.load(ticks)==0)&((mask&1)!=0),first=v.load(data+skip.u64());
    V prefix=(initial&(first!=tiles::neutral_bgra)).u64();
    auto emit=[&](V j,V tick,V before,V after) {
        V change[4],quad=r.u64(0),live=r.u64(0);
        for(unsigned c=0;c<4;++c)
            change[c]=((after>>(8*c))&255)-((before>>(8*c))&255);
        for(unsigned c=0;c<4;++c) {
            V x=tiles::opponent_product(change,c);
            live=live+(x!=0).u64();
            quad=quad|(x.u16().u64()<<(16*c));
        }
        V out=(target>>3)+2*j;
        s.store((quads>>3)+j,quad);
        s.store(out,tick.u64()|(r.u64(1)<<32)|(live<<48));
        s.store(out+1,((quads+j*8)<<16)|1);
    };
    r.when(root&(a.lane==0),[&]{
        s.store(receipt,prefix+pop(mask)-skip.u64());
        r.when(prefix!=0,[&]{emit(r.u64(0),r.u32(0),r.u32(tiles::neutral_bgra),first);});
    });
    V shift=a.lane.u64()*2,valid=mask&(r.u64(3)<<shift);
    r.loop(std::array{valid,offset},[&](auto b){return b[0]!=0;},[&](auto b){
        V k=b[1],time=pop((b[0]&(0-b[0]))-1);
        V tick=v.load(ticks+stride*time),after=v.load(data+k+1);
        r.when(root==0,[&]{
            V out=(target>>2)+k*3;
            v.store(out,tick);v.store(out+1,shape.u32());v.store(out+2,after);
        });
        r.when(root&(tick!=0),[&]{emit(k+prefix-skip.u64(),tick,v.load(data+k),after);});
        return std::array{b[0]&(b[0]-1),k+1};
    });
}

// Inverse triangular Q32 contraction. Each set bit has one packed
// destination at its rank. Inputs are published descendant values.
// No unoccupied tick or column has either a value or a summand.
template<int Phase> void recover(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::UndoRow)/8,true);
    V page=rank.slab,row=rank.row,live=page.load(row);
    V w=r.arg(Phase?5:3).addr(page.load(row+4));
    auto input=read_digits(r,rank,w,page.load(row+1));
    if constexpr(Phase==1) return;
    V active=r.u32(0),extra=active,overflow=active;
    for(unsigned j=0;j<2;++j) {
        V bit=r.u64(1)<<(rank.lane.u64()*2+j);
        V value=r.where((live&bit)!=0,r.u64(0),[&]{
            auto x=r.loop(std::array{page.load(row+3),r.u64(1ULL<<31),r.u64(0)},
                [&](auto a){return a[0]!=0;},[&](auto a){
                    V e=a[0],mask=page.load(e);
                    V value=r.where((mask&bit)!=0,r.u64(0),[&]{
                        return page.load(page.load(e+1)+pop(mask&(bit-1)));
                    });
                    V weight=page.load(e+2);
                    V fraction=a[1]+(weight&0xffffffffu)*value;
                    V integer=a[2]+weight.ashr(32)*value+fraction.ashr(32);
                    return std::array{page.load(e+3),fraction&0xffffffffu,integer};
                });
            V result=input[j].i64()-x[2];
            page.store(page.load(row+2)+pop(live&(bit-1)),result);
            return result;
        });
        active=active|choose(value!=0,r.u32(1u<<j),0);
        extra=extra+spill_count(tiles::unsigned_zigzag(value));
        overflow=overflow|(value!=value.u32().i64()).u32();
    }
    auto mask=live_bits(r,active);
    V count=intrinsic("air.simd_sum.u.i32",TY_I32,extra);
    V size=count.u64()|(unite(overflow).u64()<<32);
    r.when(rank.lane==0,[&]{
        page.store(row+1,mask);
        page.store(row+4,size);
    });
}

// Only rows surviving cancellation have an output. The spill count
// is bounded by ten per lane even for int32_min, exact in fp16.
template<int Phase> void redigit(Region& r) {
    Rank32<Phase> a(r,sizeof(tiles::UndoRow)/8,true);
    V s=a.slab,k=a.row,live=s.load(k+1),support=s.load(k);
    std::array<V,2> zz,length,bit;
    for(unsigned j=0;j<2;++j) {
        bit[j]=r.u64(1)<<(a.lane.u64()*2+j);
        zz[j]=r.where((live&bit[j])!=0,r.u32(0),[&]{
            V value=s.load(s.load(k+2)+pop(support&(bit[j]-1)));
            return tiles::unsigned_zigzag(value).u32();
        });
        length[j]=spill_count(zz[j]);
    }
    V total=length[0]+length[1];
    V pos=a.sum(total)-total;
    if constexpr(Phase==1) return;
    V bytes=r.arg(Phase?5:3).addr(s.load(k+3));
    V tail=bytes.addr(pop(live));
    for(unsigned j=0;j<2;++j) {
        r.when(zz[j]!=0,[&]{
            V digit=min(zz[j]-1,r.u32(255));
            bytes.store(pop(live&(bit[j]-1)),digit.u8());
            r.when(zz[j]>=256,[&]{spill(r,tail,pos,zz[j]-256);});
        });
        pos=pos+length[j];
    }
}
} // namespace cca::air
