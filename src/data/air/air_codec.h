#pragma once
#include "air_dict.h"

namespace cca::air {
// The three partial sums (27 + 27 + 10 bits) each fit an unsigned
// 32-bit register across 32 lanes, even when the total crosses 2^32.
inline V prefix64(V value) {
    constexpr uint32_t mask=(1u<<27)-1;
    V a=exclusive(value.u32()&mask),b=exclusive((value>>27).u32()&mask);
    V c=exclusive((value>>54).u32());
    return a.u64()+(b.u64()<<27)+(c.u64()<<54);
}
struct Ordinal {
    V i,n,tags,x,totals;
    explicit Ordinal(Region& r) {
        V row=r.gid()>>5,j=span_rank(r,row)*2,view=r.arg(1),slab=r.arg(2);
        V start=view.load(j+1).u32(),entry=slab.addr(view.load(j));
        x=slab.addr(entry.load(0)>>3);
        totals=slab.addr(entry.load(1)>>3);
        i=(r.gid()-(start<<5)).u64();n=entry.load(2);tags=entry.load(3);
    }
};
inline void rank_reduce(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    auto [i,n,tags,x,totals]=Ordinal{r};
    V v=r.where(i<n,r.u64(0),[&]{return x.load(i);});
    V rank=prefix64(v),sum=rank+v;
    // Negative tagged counts name the first faulty word. Every raw
    // rank is below 2^54, leaving the upper bit outside its domain.
    V total=r.where((tags&1)!=0,sum,[&]{
        V seen=unite(choose((v>>63)!=0,1<<r.lane(),0));
        V first=pop((seen&(0-seen))-1)&31;
        V tag=shuffle64(v,first);
        return choose(seen!=0,tag,sum);
    });
    r.when((i<n)&((tags&2)!=0),[&]{x.store(i,rank);});
    r.when(r.lane()==31,[&]{totals.store(i>>5,total);});
}
inline void rank_rebase(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    auto [i,n,tags,x,totals]=Ordinal{r};
    V width=r.where(i<n,r.u64(0),[&]{return x.load(i);});
    V rank=prefix64(width)+totals.load(i>>5);
    r.when(i<n,[&]{x.store(i,rank);});
}

// Two byte broadcasts per 16 scope entries. Seeding channel zero
// suffices for the lower-triangular product to fill a whole column.
// A plain byte copy has no scope column and bids for memory moves only.
template<int Phase> void transfer(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI8,TY_GI8,TY_GI16,TY_GI8},2);
    V cfg=r.arg(0),flags=cfg.load(0),i=r.gid().u64()+cfg.load(4);
    V key=cfg.load(1);
    if constexpr(Phase) {
        Rank32<Phase> rank(r);
        V col=(r.gid()>>5).u64()*2,lane=r.lane();
        if constexpr(Phase==1) {
            V part=(key>>((lane>>4).u64()*8))&255;
            rank.send(col+(lane>>4).u64(),lane&15,choose((lane&15)==0,part,0));
            return;
        } else {
            V lo=rank.read(col,lane>>1),hi=rank.read(col+1,lane>>1);
            key=(lo|(hi<<8)).u64();
        }
    }
    r.when(i<cfg.load(2),[&]{
        r.when((flags&1)!=0,[&]{r.arg(2).store(i,r.arg(1).load(i));});
        r.when(((flags&2)!=0)&((i&1)==0),[&]{r.arg(3).store(i>>1,key.u16());});
    });
}

// A single transition at the first admitted prediction generates all
// the weights in a warp. A physical stripe cannot move this logical cut.
template<int Phase> void targets(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI16,TY_GI16,TY_GI16,TY_GI32},2);
    V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),key=cfg.load(0),skip=cfg.load(1),n=cfg.load(2);
    V shape=cfg.load(3),materialize=(shape&1)!=0;
    V active=i>=skip;
    if constexpr(Phase) {
        V start=(i==skip)|((r.lane()==0)&active);
        V w=Rank32<Phase>(r).sum(start.u32());
        if constexpr(Phase==1) return;
        active=w!=0;
    }
    r.when(i<(shape>>1),[&]{
        V id=r.arg(1).load(i);
        r.when(materialize,[&]{r.arg(2).store(i,id);});
        r.when(i<n,[&]{
            r.arg(3).store(i,id);
            r.when(materialize,[&]{r.arg(4).store(i,key.u16());});
        });
        r.arg(5).store(i,choose(active,r.u32(0x3f800000),0));
    });
}

// A 32-lane group keeps two bins per lane. The bit planes of the
// first significant bit give both the membership of a bin and all
// earlier sites in the same bin. No atomics or dense site directory.
template<bool Scatter,int Phase>
void planes(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},Scatter?3:2);
    Rank32<Phase> scan(r);
    V shape=r.arg(0),input=r.arg(1),counts=r.arg(2),sites=r.arg(3),values=r.arg(4);
    V row=(r.gid().u64()+shape.load(4))>>5,lane=r.lane(),bit=1<<lane;
    V size=shape.load(0),grain=shape.load(1),left=row*grain,right=min(left+grain,size);
    V minimum=shape.load(2).u32();
    V column=(r.gid()>>5).u64()*64*((grain+511)>>9)+lane.u64();
    auto end=r.loop(std::array{left,r.u32(0),r.u32(0)},
        [&](auto x){return x[0]<right;},[&](auto x) {
            V item=x[0]-left;
            if constexpr(Phase==2 && !Scatter) {
                V j=min(right-left-1,item+511);
                return std::array{x[0]+512,x[1]+scan.template included<64>(column,j),
                                             x[2]+scan.template included<64>(column+32,j)};
            }
            V i=x[0]+lane.u64();
            V v=r.where(i<right,r.u64(0),[&]{return input.load(i);});
            V bits=tiles::absolute_value(v);
            for(unsigned d=1;d<=32;d*=2) bits=bits|(bits>>d);
            V level=pop(bits).u32()-1;
            V live=unite(choose(v!=0,bit,0)),bin=live,peers=live;
            V high;
            for(unsigned k=0;k<6;++k) {
                V domain=(level&(1u<<k))!=0;
                V occupancy=unite(choose(domain,bit,0));
                if(k==5) high=occupancy;
                else bin=bin&choose((lane&(1u<<k))!=0,occupancy,occupancy^0xffffffffu);
                if constexpr(Scatter)
                    peers=peers&choose(domain,occupancy,occupancy^0xffffffffu);
            }
            V low=pop(bin&(high^0xffffffffu)),upper=pop(bin&high);
            if constexpr(Phase==1) {
                scan.template ballot<64>(column,item,low);
                scan.template ballot<64>(column+32,item,upper);
                return std::array{x[0]+32,x[1],x[2]};
            }
            if constexpr(Scatter) {
                V a=x[1],b=x[2];
                if constexpr(Phase==2) {
                    a=a+scan.template before<64>(column,item);
                    b=b+scan.template before<64>(column+32,item);
                    low=scan.template advance<64>(column,item);
                    upper=scan.template advance<64>(column+32,item);
                }
                a=shuffle(a,level&31);b=shuffle(b,level&31);
                V offset=choose(level<32,a,b)+pop(peers&(bit-1));
                r.when((v!=0)&(level>=minimum),[&]{
                    V base=counts.load((63-level).u64()*shape.load(3)+row);
                    V at=base+offset.u64();
                    sites.store(at,i);values.store(at,v);
                });
            }
            return std::array{x[0]+32,x[1]+low,x[2]+upper};
        });
    if constexpr(!Scatter && Phase!=1) {
        V n=shape.load(3);
        counts.store((63-lane).u64()*n+row,choose(lane>=minimum,end[1],0).u64());
        counts.store((31-lane).u64()*n+row,choose(lane+32>=minimum,end[2],0).u64());
    }
}

template<int Phase> void binding_index(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},2);
    auto cfg=r.arg(0),sites=r.arg(1),bases=r.arg(2),values=r.arg(3),dst=r.arg(4);
    auto i=r.gid().u64()+cfg.load(4),row=i>>5,n=cfg.load(2);
    V k=sites.load(min(i,n-1))-cfg.load(0),hit=(i<n)&(k<cfg.load(1));
    V end=Rank32<Phase>(r).sum(hit.u32());
    if constexpr(Phase==1) return;
    r.when((cfg.load(3)==0)&(r.lane()==31),[&]{bases.store(row,end.u64());});
    r.when((cfg.load(3)!=0)&hit,[&]{
        V slot=2*(bases.load(row)+end.u64()-1);
        dst.store(slot,k);
        dst.store(slot+1,values.load(i));
    });
}

// Bit counts modulo two are XOR prefixes. Subtract the prefix just
// before the first occurrence of this key. Only a run extending into
// an earlier block can have a nonzero inherited parity.
template<int Phase> void restore_values(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI8,TY_GI64},1);
    V cfg=r.arg(0),sites=r.arg(1),values=r.arg(2),out=r.arg(3),parent=r.arg(4);
    V lo=cfg.load(0),extent=cfg.load(1),n=cfg.load(2),mode=cfg.load(3);
    V i=r.gid().u64()+cfg.load(4),j=min(i,n-1),row=i>>5,lane=r.lane();
    V ordered=(mode&4)!=0,fold=(mode&tiles::BindingFold)!=0,prefix=(mode&tiles::BindingPrefix)!=0;
    V k=sites.load(choose(ordered,j*2,j))-choose(ordered,0,lo);
    V value=r.either(ordered,[&]{return std::array{sites.load(2*j+1)};},
        [&]{return std::array{values.load(j)};})[0];
    V result=r.where((mode&6)==6,value,[&]{
        V bit=1<<lane,all=r.u32(0);
        Rank32<Phase> scan(r);
        for(unsigned b=0;b<8;++b) {
            V x=(value.u32()>>b)&1;
            V parity=scan.sum(x,b,8)&1;
            all=all|(parity<<b);
        }
        if constexpr(Phase==1) return value;
        V previous=(lane-1)&31;
        V prev=shuffle64(k,previous);
        V heads=unite(choose((k!=prev)|(lane==0),bit,0))&(bit|(bit-1));
        for(unsigned b=1;b<32;b*=2) heads=heads|(heads>>b);
        V v=all^choose(heads!=1,shuffle(all,(pop(heads)-2)&31),0);
        return r.where(((mode&32)!=0)&(fold==0)&(row!=0),v.u64(),[&]{
            V p=2*row-2;
            return v.u64()^choose(parent.load(p)==k,parent.load(p+1),0);
        });
    });
    if constexpr(Phase==1) return;
    r.when(fold&(i<n)&((lane==31)|(i+1==n)),[&]{
        parent.store(row*2,k);parent.store(row*2+1,result);
    });
    r.when(prefix&(i<n),[&]{sites.store(2*i+1,result);});
    r.when(((mode&24)==0)&(i<n)&(k<extent),[&]{
        V next=sites.load(choose(ordered,min(j+1,n-1)*2,j));
        r.when((ordered==0)|((j+1)==n)|(next!=k),[&]{
            r.when((mode&1)!=0,[&]{out.as(TY_GI64).store(k,result);});
            r.when((mode&1)==0,[&]{
                V v=r.where((mode&2)!=0,result,[&]{return result^out.load(k).u64();});
                out.store(k,v.u8());
            });
        });
    });
}

// One warp owns 32 output addresses. A sorted support has at most 32
// hits in this interval. One common lower bound and an OR ballot give
// every output lane its value rank with no private rank buffer.
template<int Phase> void refinements(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},4);
    Rank32<Phase> rank(r);
    auto cfg=r.arg(0),sites=r.arg(1),values=r.arg(2),steps=r.arg(3),out=r.arg(4);
    V i=r.gid().u64()+cfg.load(4),begin=i&(UINT64_MAX-31),limit=cfg.load(1);
    V lane=r.lane(),bit=1<<lane,zero=r.u64(0);
    auto answer=r.loop(std::array{zero,zero},[&](auto x){return x[0]<limit;},[&](auto x){
        V rec=x[0]*4,start=steps.load(rec),count=steps.load(rec+2);
        V value=r.where((sites.load(start)<(begin+32))&(sites.load(start+count-1)>=begin),x[1],[&]{
            V first=r.loop(std::array{zero,count},[&](auto b){return b[0]<b[1];},[&](auto b) {
                V m=(b[0]+b[1])>>1,lower=sites.load(start+m)<begin;
                return std::array{choose(lower,m+1,b[0]),choose(lower,b[1],m)};
            })[0];
            V j=first+lane.u64();
            V pos=sites.load(start+min(j,count-1))-begin;
            V domain=unite(choose((j<count)&(pos<32),1<<(pos.u32()&31),0));
            V ordinal;
            if constexpr(!Phase) ordinal=pop(domain&(bit-1));
            else {
                V group=(r.gid()>>5).u64()*limit+x[0];
                ordinal=rank.sum_at((domain>>lane)&1,2*group)-1;
                if constexpr(Phase==1) return x[1];
            }
            return r.where((domain&bit)!=0,x[1],[&]{
                V k=steps.load(rec+1)+first+ordinal.u64();
                V code=steps.load(rec+3),mag=r.u64(1)<<(code>>1);
                V set=values.load(k)!=0,neg=(x[1]>>63)!=0;
                V delta=choose(neg,0-mag,mag);
                return choose((code&1)!=0,choose(set,0-mag,mag),x[1]+choose(set,delta,0));
            });
        });
        return std::array{x[0]+1,value};
    });
    if constexpr(Phase!=1) r.when(i<cfg.load(0),[&]{out.store(i,answer[1]);});
}

// The support tree is in breadth-first order. Starting at a root,
// each population rank names a child word, then a byte. A missing
// parent ends the lookup without touching any of its implicit children.

struct Tree {
    Region& r;
    V shape,roots,wire,local,blocks;
    explicit Tree(Region& r):r(r),shape(r.arg(0)),roots(r.arg(1)),
        wire(r.arg(2)),local(r.arg(3)),blocks(r.arg(4)) {}
    template<int Phase=0> static void init(Region& r,int reads) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI8,TY_GI8},reads);
    }
    static constexpr unsigned pitch=sizeof(tiles::ByteRoot)/8;
    V owner(V pos,unsigned axis) {
        auto found=r.loop(std::array{r.u64(0),shape.load(0)},
            [&](auto a){return a[0]+1<a[1];},[&](auto a){
                V mid=(a[0]+a[1])>>1,inside=roots.load(mid*pitch+axis)<=pos;
                return std::array{choose(inside,mid,a[0]),choose(inside,a[1],mid)};
            });
        return roots.addr(found[0]*pitch);
    }
    V word(V t,V index) {
        return r.where(t.load(7)!=0,t.load(6),[&]{
            return wire.addr(t.load(3)).as(TY_GI64).load(index);
        });
    }
    V rank(V i) {return blocks.load(i>>5)+local.load(i).u64();}
    std::array<V,2> survey(V i) {
        auto& x=*this;
        V live=i<x.shape.load(1);
        V raw=x.shape.load(0)==0;
        V value=r.where(live,r.u64(0),[&]{
            return r.either(raw,[&]{
                return std::array{x.wire.as(TY_GI64).load(i)};
            },[&]{
                V t=x.owner(i,0);
                return std::array{x.word(t,i-t.load(0))};
            })[0];
        });
        V flags=x.shape.load(2),last=i+1==x.shape.load(1);
        V exceeds=last&((value&(x.shape.load(3)^UINT64_MAX))!=0);
        V invalid=live&raw&((((flags&1)!=0)&(value==0))|exceeds);
        V faults=unite(choose(invalid,1<<r.lane(),0));
        V first=(i&~uint64_t(31))+pop((faults&(0-faults))-1).u64();
        return {pop(value).u32(),choose(faults!=0,first^UINT64_MAX,0)};
    }
    static void inventory(Region& r) {
        init(r,3);
        Tree x(r);
        V i=r.gid().u64()+x.shape.load(4),live=i<x.shape.load(1),flags=x.shape.load(2);
        auto [count,fault]=x.survey(i);
        V start=exclusive(count);
        V sum=choose(fault!=0,fault,(start+count).u64());
        r.when(live&((flags&2)!=0),[&]{x.local.store(i,start.u16());});
        r.when(r.lane()==31,[&]{x.blocks.store(i>>5,sum);});
    }
    template<int Phase> static void sites(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI16,TY_GI64,TY_GI64},5);
        V row=(r.gid().u64()+r.arg(0).load(4))>>5,lane=r.lane().u64()*2;
        V bases=r.where(r.arg(0).load(1)==0,row*64,[&]{return r.arg(1).load(row);});
        V mask=r.arg(2).load(row);
        V first=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        V begin=r.arg(3).load(row).u64()+r.arg(4).load(row>>5)+first;
        for(unsigned h:{0,1}) {
            V k=lane+h,bit=r.u64(1)<<k;
            r.when((mask&bit)!=0,[&]{
                V pos=begin+((mask>>lane)&h);
                r.arg(5).store(pos,bases+(k<<r.arg(0).load(0)));
            });
        }
    }
    template<int Phase> static void read(Region& r) {
        init<Phase>(r,6);
        Tree x(r);
        V row=(r.gid().u64()+x.shape.load(4))>>5,t=x.owner(row,1),lane=r.lane().u64()*2;
        V first=t.load(0),base=(row-t.load(1))<<6,origin=x.rank(first);
        V zero=r.u64(0),one=r.u64(1);
        auto end=r.loop(std::array{t.load(7),zero,x.word(t,zero)},
            [&](auto a){return (a[0]!=0)&(a[2]!=0);},[&](auto a){
                auto [shift,j,mask]=a;
                V bit=one<<((base>>shift)&63);
                V child=tiles::first_child(x.rank(first+j),origin)+pop(mask&(bit-1));
                return r.where((mask&bit)!=0,std::array{zero,zero,zero},[&]{
                    return std::array{shift-6,child,x.word(t,child)};
                });
            });
        V values=t.load(5)+tiles::first_child(x.rank(first+end[1]),origin)-t.load(4);
        V mask=end[2],limit=t.load(2),dest=t.load(8)>>1,prior=t.load(8)&1;
        V pair=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        for(unsigned h:{0,1}) {
            V local=base+lane+h,at=dest+local,bit=one<<(lane+h);
            r.when(local<limit,[&]{
                V value=r.where((mask&bit)!=0,r.u32(0),[&]{
                    return x.wire.load(values+pair+((mask>>lane)&h)).u32();
                });
                V inherited=r.where((prior!=0)&(at<x.shape.load(2)),r.u32(0),[&]{
                    return r.arg(5).load(at).u32();
                });
                r.arg(6).store(at,(value^inherited).u8());
            });
        }
    }
};

// Rank contraction over one 16-channel physical surface. Support counts
// use one column. Arbitrary unsigned counts use ten base-128 digits.
// The largest partial sum is 16*127=2032, and 16*64=1024 for a mask.
// Recombination is integer addition, including carry between digits.
template<bool Support,bool Gather,bool Down=false> void rank_columns(Region& r) {
    V j,i,n,pitch,tags,columns,values,totals;
    if constexpr(Support) {
        r.init({TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI8,TY_GI8,TY_GI8,TY_GF16},1);
        auto config=r.arg(0);
        j=r.gid().u64();i=j+config.load(4);pitch=config.load(5);
        n=config.load(1);tags=config.load(2);columns=r.arg(8);totals=r.arg(4);
    } else {
        r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2);
        Ordinal a(r);
        j=r.gid().u64();i=a.i;n=a.n;tags=a.tags;values=a.x;totals=a.totals;
        pitch=r.arg(3).load(0).u64();columns=r.arg(4);
    }
    V live=i<n;
    auto lane=r.lane();
    constexpr unsigned digits=Support?1:10;
    V start=(j&15)*pitch+(j>>4)*digits;
    if constexpr(Gather) {
        V value,tag;
        if constexpr(Support) {
            Tree x(r);
            auto [count,fault]=x.survey(i);
            value=count.u64();tag=fault;
        } else {
            value=r.where(live,r.u64(0),[&]{return values.load(i);});
            V seen=unite(choose((value>>63)!=0,1<<lane,0));
            V first=pop((seen&(0-seen))-1)&31;
            V fault=Paths::move(value,first);
            tag=choose(((tags&1)!=0)&(seen!=0),fault,0);
        }
        for(unsigned k=0;k<digits;++k)
            columns.store(start+k,((value>>(7*k))&127).u16().convert(TY_F16));
        if constexpr(!Down) r.when(lane==31,[&]{totals.store(i>>5,tag);});
    } else {
        V sum=r.u64(0);
        for(unsigned k=0;k<digits;++k)
            sum=sum+(columns.load(start+k).convert(TY_I16).u64()<<(7*k));
        V left=Paths::move(sum,r.u32(15));
        V prev=Paths::move(sum,(lane-1)&31);
        V before=choose((lane&15)==0,0,prev)+choose(lane>=16,left,0);
        if constexpr(Support) {
            r.when(live&((tags&2)!=0),[&]{r.arg(3).store(i,before.u16());});
        } else if constexpr(Down) {
            r.when(live,[&]{values.store(i,totals.load(i>>5)+before);});
        } else r.when(live&((tags&2)!=0),[&]{values.store(i,before);});
        if constexpr(!Down) r.when(lane==31,[&]{
            V fault=totals.load(i>>5);
            totals.store(i>>5,choose(fault!=0,fault,left+sum));
        });
    }
}

// One warp per exit column. Each lane holds the two vertices i and i+32
// of the same 64-start word. Frontier k adds exactly the starts which can
// first reach this exit in k dictionary entries. A start beyond the word
// is a through edge, never a new byte read. There is no document scan.
struct Frontiers : Spelling {
    using Record=std::array<V,4>;  // selected starts, numeric starts, signed credit
    using State=std::array<V,9>;
    V start,width,stop,entries,score,zero;
    explicit Frontiers(Region& k,V shape,V b):Spelling(k) {
        V input=r.arg(2).addr(shape.load(0)>>3);
        size=input.load(0);
        src=r.arg(3).addr(input.load(1));
        parts=r.arg(2).addr(input.load(2)>>3);
        index=r.arg(2).addr(input.load(3)>>3);
        fragmented=(input.load(4)>>33)!=0;
        entries=input.load(4).u32();reverse=((input.load(4)>>32)&1)!=0;
        pairs=r.arg(4);arcs=r.arg(5);children=r.arg(6);off=r.arg(7);
        score=off.as(TY_GI64).addr((entries+2)&~1u);
        start=shape.load(1);width=(shape.load(4)>>32).u32();
        stop=width+b;zero=r.u64(0);
    }
    Record advance(State x,unsigned base,V i,V head) {
        V unsettled=(i<width)&(x[base]==0),bit=r.u64(1)<<i.u64();
        // Visit all terminals in increasing length, comparing exact
        // credits only within the current count frontier.
        auto y=r.loop(std::array{r.u32(1),unsettled.u32(),zero,zero,zero,zero},
            [&](auto t){return unite(t[1])!=0;},[&](auto t) {
                auto [k,node,mask,numeric,lo,hi]=t;
                V end=i+k,b=end&31,inside=end<width;
                Record suffix;
                for(unsigned j=0;j<4;++j) {
                    V v=choose(end<32,Paths::move(x[j],b),Paths::move(x[j+4],b));
                    suffix[j]=choose(inside,v,0);
                }
                V atom=k==1,id=choose(atom,r.u32(0),terminal(node));
                V valid=(node!=0)&(atom|(id!=0))&((end==stop)|(suffix[0]!=0));
                V low=choose(reverse,zero,score.load(id*2))+suffix[2];
                V high=choose(reverse,zero,score.load(id*2+1))+suffix[3]+(low<suffix[2]).u64();
                V normal=atom|((off.load(entries+1+id)&1)!=0);
                V sign=r.u64(1)<<63;
                V better=((high^sign)>(hi^sign))|((high==hi)&((low>lo)|((low==lo)&normal)));
                V take=valid&((mask==0)|better);
                V next=r.where((node!=0)&(atom==0)&(start+end.u64()<size)&(end<stop),r.u32(0),
                               [&]{return child(node,byte(start+end.u64()));});
                next=choose(atom&unsettled,head,next);
                return std::array{k+1,next,choose(take,bit|suffix[0],mask),
                                  choose(take,choose(normal,zero,bit)|suffix[1],numeric),
                                  choose(take,low,lo),choose(take,high,hi)};
            });
        Record z;
        for(unsigned j=0;j<4;++j) z[j]=choose(unsettled,y[2+j],x[base+j]);
        return z;
    }
    V first(V i) {
        return r.where((i<width)&(start+i.u64()+1<size),r.u32(0),[&]{
            V p=start+i.u64();
            return root(byte(p),byte(p+1));
        });
    }
    void column(V p,V cols,V shape) {
        V lane=r.lane(),u=first(lane),v=first(lane+32);
        auto solution=r.loop(State{zero,zero,zero,zero,zero,zero,zero,zero,r.u64(1)},
            [&](auto x){return x[8]!=0;},[&](auto x) {
                auto a=advance(x,0,lane,u),b=advance(x,4,lane+32,v);
                V changed=unite(((x[0]!=a[0])|(x[4]!=b[0])).u32());
                return State{a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],changed.u64()};
            });
        V n=shape.load(4).u32(),dst=r.arg(2).addr(shape.load(2)>>3);
        V choices=r.arg(2).addr(shape.load(3)>>3);
        r.loop(std::array{r.u32(0)},[&](auto t){return t[0]<n;},[&](auto t) {
            V i=t[0]+lane,k=i*cols+p;
            auto fetch=[&](unsigned j) {
                return choose(i<64,choose(i<32,solution[j],solution[j+4]),0);
            };
            r.when(i<n,[&]{
                V mask=fetch(0),present=(mask!=0)|(i==stop);
                choices.store(k*2,mask);choices.store(k*2+1,fetch(1));
                dst.store(k*4,fetch(2));dst.store(k*4+1,fetch(3));
                dst.store(k*4+2,pop(mask));
                dst.store(k*4+3,choose(present,zero,65535));
            });
            return std::array{t[0]+32};
        });
    }
    static void solve(Region& r) {
        r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI32,TY_GI32,TY_GI32},2);
        auto [cell,shape]=Paths::locate(r);
        V cols=shape.load(5).u32();
        r.when(cell<cols,[&]{Frontiers(r,shape,cell).column(cell,cols,shape);});
    }
};
// One range of up to 32 already solved words, or a selected port pair.
// A tile may have no starts at all when one edge spans an entire word.
template<int Phase> void rank_starts(Region& r) {
    Rank32<Phase> a(r,sizeof(tiles::WordRank)/8);
    V u=a.slab.addr(a.row),i=a.lane;
    V n=u.load(2).u32(),base=(u.load(2)>>32).u32();
    V one=(u.load(3)>>32)!=0,at=(u.load(0)>>3)+2*i.u64();
    V mask=r.where(i<n,r.u64(0),[&]{
        return a.slab.load(choose(one,u.load(1)>>3,at));
    });
    V size=pop(mask).u32(),end=a.sum(size);
    if constexpr(Phase!=1) r.when(i<n,[&] {
        V tail=choose(one,u.load(3).u32(),(a.slab.load(at+1)>>32).u32());
        a.slab.store(at,mask);
        a.slab.store(at+1,(base+end-size).u64()|(tail.u64()<<32));
    });
}

// The word ending at b owns exactly those terminations in (b-64,b].
// At most 64 can occur. The contraction gives each word the rank of
// its first owner independently of how the bytes were partitioned.
template<int Phase> void directory(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,m=s.addr(a.row),src=(m.load(0)>>3)-1,step=m.load(4);
    V first=((r.gid()>>5).u64()-a.origin)*32;
    V j=first+a.lane.u64(),hi=64*(j+1);
    auto end=[&](V p){return s.load(src+(p+1)*step);};
    auto rank=[&](V bound) {
        return r.loop(std::array{r.u64(0),m.load(2)},[&](auto b){return b[0]<b[1];},
            [&](auto b){
                V k=(b[0]+b[1])>>1,left=end(k)<=bound;
                return std::array{choose(left,k+1,b[0]),choose(left,b[1],k)};
            })[0];
    };
    V base;
    if constexpr(!Phase) base=rank(hi-64);
    else {
        V anchor=rank(first*64);
        if constexpr(Phase==1) {
            V through=(rank(hi)-anchor).u32();
            V count=through-choose(a.lane!=0,shuffle(through,(a.lane-1)&31),0);
            a.sum(count);
            return;
        } else {
            V through=a.sum(r.u32(0));
            base=anchor+choose(a.lane!=0,shuffle(through,(a.lane-1)&31),0).u64();
        }
    }
    r.when(j<m.load(3),[&]{
        auto x=r.loop(std::array{base,r.u64(0)},[&](auto b) {
            return (b[0]<m.load(2))&(end(min(m.load(2)-1,b[0]))<=hi);
        },[&](auto b){
            return std::array{b[0]+1,b[1]|(r.u64(1)<<((end(b[0])-1)&63))};
        });
        V p=(m.load(1)>>3)+2*j;
        s.store(p,base);s.store(p+1,x[1]);
    });
}

// A logical row names 32 entries in a ragged view. The outer address
// directory finds the source, the inner one finds the spatial interval.
template<bool Place,int Phase> void records(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2);
    V slab=r.arg(2),arr=r.arg(1);
    V group=r.gid()>>5,p=2*span_rank(r,group);
    V row=arr.load(p),word=group.u64()-arr.load(p+1);
    auto get=[&](unsigned k){return slab.load(row+k);};
    V src=get(0)>>3,parts=get(1)>>3,positions=get(2)>>2;
    V bits=(get(3)>>2)+word,totals=(get(4)>>3)+word,dst=get(5)>>3;
    V n=get(6),key=get(7),heads=key!=0,lane=r.lane(),flag=1<<lane;
    V j=word*32+lane.u64(),valid=j<n,u=slab.as(TY_GI32);
    auto segment=[&] {
        V k=span_rank(r,slab.addr(src),j);
        V cell=parts+k*3,address=slab.load(cell)+2*j;
        return std::array{address,cell};
    };
    V mask,keep;
    if constexpr(Place || Phase==2) {
        mask=u.load(bits);keep=(mask&flag)!=0;
    } else {
        keep=r.where(valid,r.u32(0),[&]{
            return r.either(heads,[&]{
                auto at=[&](V k) {
                    return r.either(key==unsigned(tiles::HeadKey::Tick),[&]{
                        return std::array{slab.load(src+3*k).u32().u64()};
                    },[&]{
                        V tick=key==unsigned(tiles::HeadKey::LowTick);
                        V i=r.where(tick,k,[&]{return slab.load(parts+k);});
                        V p=(get(0)>>2)+3*i;
                        return std::array{(u.load(p).u64()<<32)|choose(tick,0,u.load(p+1).u64()>>5)};
                    })[0];
                };
                return std::array{((j==0)|(at(j)!=at(choose(j==0,j,j-1)))).u32()};
            },[&]{return std::array{(slab.load(segment()[0])!=0).u32()};})[0];
        })!=0;
        mask=unite(choose(keep,flag,0));
        r.when(lane==0,[&]{u.store(bits,mask);});
    }
    V prefix;
    if constexpr(Phase==0) prefix=pop(mask&(flag|(flag-1)));
    else {
        V at=(lane&15).u64()*r.arg(3).load(0).u64()+(r.gid()>>4).u64();
        V plane=r.arg(4);
        if constexpr(Phase==1) {
            plane.store(at,keep.u32().u16().convert(TY_F16));
            return;
        } else {
            V sum=plane.load(at).convert(TY_I16).u32();
            prefix=sum+choose(lane>=16,shuffle(sum,r.u32(15)),0);
        }
    }
    if constexpr(!Place) {
        r.when(lane==31,[&]{slab.store(totals,prefix.u64());});
    } else r.when(keep,[&]{
        V index=slab.load(totals)+(prefix-1).u64();
        r.when(heads,[&]{slab.store(dst+index,j);});
        r.when(heads==0,[&]{
            auto [record,part]=segment();
            V receipt=slab.load(record+1),tick=receipt.u32();
            V key=r.where(tick!=0,r.u32(0),[&]{return u.load(positions+tick.u64())+1;});
            V target=dst+3*index;
            slab.store(target,key.u64()|(receipt&0xffffffff00000000ULL));
            slab.store(target+1,slab.load(part+1));
            slab.store(target+2,slab.load(record));
        });
    });
}

// An assignment at t consumes its own rank, plus one further rank
// precisely when its disposal is observable between t and the next draw.
template<int Phase> void carries(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,m=s.addr(a.row),group=(r.gid()>>5).u64()-a.origin;
    V j=32*group+a.lane.u64(),key=m.load(3),count=key.u32().u64();
    V src=(m.load(0)>>3)+4*j,valid=j<count;
    V gap=r.where(valid,r.u32(0),[&]{
        V next=r.where(j+1<count,(key>>32).u32(),[&]{return s.load(src+4).u32();});
        return tiles::insert_carry((s.load(src+3)>>32).u32(),s.load(src).u32(),next).u32();
    });
    V prefix=a.sum(gap);
    if constexpr(Phase==1) return;
    V at=(m.load(2)>>3)+group,dst=m.load(1),only=count<=32;
    r.when((a.lane==31)&((dst==0)|only),[&]{s.store(at,prefix.u64());});
    r.when(valid&(dst!=0),[&]{
        V base=r.where(only==0,r.u64(0),[&]{return s.load(at);});
        V out=(dst>>3)+4*(base+j+(prefix-gap).u64());
        for(unsigned k=0;k<4;++k) s.store(out+k,s.load(src+k));
        r.when(gap!=0,[&]{
            s.store(out+4,s.load(src).u32().u64()+1);
            for(unsigned k=5;k<8;++k) s.store(out+k,r.u64(0));
        });
    });
}

// One warp per promoted clock. The row keys are a set, so the order
// used to obtain the low coefficients cannot affect the index.
template<int Phase> void claim_rows(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,u=s.as(TY_GI32),m=s.addr(a.row),lane=a.lane;
    V j=(r.gid()>>5).u64()-a.origin,points=m.load(0),first=m.load(1)>>3;
    V t=(m.load(2)>>3)+j,lo=s.load(t),hi=s.load(t+1);
    V k=lo+lane.u64(),valid=k<hi,w=choose(valid,k,lo);
    V at=s.load(first+w),cell=(points>>2)+3*at;
    V y=u.load(cell+1)>>5,bit=1<<y;
    V mask=unite(choose(valid,bit,0)),rank;
    if constexpr(!Phase) rank=pop(mask&(bit-1));
    else {
        V sum=a.sum((mask>>lane)&1);
        if constexpr(Phase==1) return;
        rank=shuffle(sum,y)-1;
    }
    r.when(valid,[&]{
        V map=(m.load(6)>>3)+3*k,target=m.load(5)+4*(at+2*k);
        s.store(map,points+at*sizeof(tiles::LowPoint));
        s.store(map+1,target);
        s.store(map+2,s.load(first+k+1)-at);
        s.store((m.load(4)>>3)+lo+rank.u64(),target);
    });
    r.when(lane==0,[&]{
        V dst=(m.load(3)>>3)+4*j;
        s.store(dst,u.load(cell).u64()|(mask.u64()<<32));
        s.store(dst+1,r.u64(0));
        s.store(dst+2,m.load(4)+8*lo);
        s.store(dst+3,(s.load(first+hi)-at)*sizeof(tiles::LowPoint));
    });
}

struct Section {
    Region& r;
    V size,extent,prior,flags,width,plane,raw,base,words,dst;
    explicit Section(Region& r):r(r),size(r.arg(0).load(0)),extent(r.arg(0).load(1)),
        prior(r.arg(0).load(2)),flags(r.arg(0).load(3)),width((flags>>8)&255),
        plane(flags>>16),raw(r.arg(1)),base(r.arg(2)),words(r.arg(3)),dst(r.arg(4)) {}
    V flag(unsigned k) const {return (flags&k)!=0;}
    V read(V i) {
        auto zero=r.u64(0);
        return r.either(flag(tiles::ByteField),[&]{
            V a=r.where(i<extent,zero,[&]{return raw.load(i).u64();});
            V b=r.where(i<prior,zero,[&]{return base.load(i).u64();});
            return std::array{a^b};
        },[&]{
            return std::array{r.where(i<extent,zero,[&]{return raw.as(TY_GI64).load(i);})};
        })[0];
    }
    V code(V i) {
        V v=read(i);
        V z=tiles::unsigned_zigzag(v);
        V all=choose(flag(tiles::Zigzag),z-(flag(tiles::OmitZero)&(v!=0)).u64(),v);
        V one=choose(plane==tiles::SignBit,v>>63,(tiles::absolute_value(v)>>(plane&63))&1);
        return choose(plane==tiles::AllBits,all,one);
    }
    template<int Phase=0> static void init(Region& r,int reads) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI8,TY_GI64,TY_GI8,TY_GI8},reads);
    }
    template<int Phase> static void presence(Region& r) {
        init<Phase>(r,3);
        Section s(r);
        Rank32<Phase> rank(r);
        V start=r.arg(0).load(4),row=(start+r.gid().u64())>>5;
        V i=row*64+r.lane().u64(),bit=1<<r.lane();
        V column=(r.gid()>>5).u64()*4;
        if constexpr(Phase==2) {
            r.when(r.lane()==0,[&]{
                V mask=r.u64(0);
                for(unsigned j=0;j<4;++j) {
                    V lo=rank.read(column+j,r.u32(7));
                    V hi=rank.read(column+j,r.u32(15))-lo;
                    mask=mask|((lo|(hi<<8)).u64()<<(16*j));
                }
                s.words.store(row*3,mask);
            });
            return;
        }
        V a=s.read(i),b=s.read(i+32);
        if constexpr(Phase==1) {
            V x=column+(r.lane()>>4).u64(),y=r.lane()&15;
            V weight=1<<(r.lane()&7);
            rank.send(x,y,choose(a!=0,weight,0));
            rank.send(x+2,y,choose(b!=0,weight,0));
        } else {
            V lo=unite(choose(a!=0,bit,0)),hi=unite(choose(b!=0,bit,0));
            r.when(r.lane()==0,[&]{s.words.store(row*3,lo.u64()|(hi.u64()<<32));});
        }
        V z=choose(s.flag(tiles::Zigzag),max(tiles::unsigned_zigzag(a),tiles::unsigned_zigzag(b)),max(a,b));
        V peak=choose(s.flag(tiles::ByteField),r.u64(0),z);
        auto largest=[](V x){return simd_max(x);};
        V top=largest((peak>>32).u32());
        V low=largest(choose((peak>>32).u32()==top,peak.u32(),0));
        r.when(r.lane()==0,[&]{
            s.words.store(row*3+1,low.u64()|(top.u64()<<32));
        });
    }
    template<int Phase> static void pack(Region& r) {
        init<Phase>(r,4);
        Section s(r);
        V row=(r.arg(0).load(4)+r.gid().u64())>>5,mask=s.words.load(row*3);
        V first=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        V shift=2*r.lane().u64(),index=s.words.load(row*3+1)+first;
        V hits=mask&(r.u64(3)<<shift);
        r.loop(std::array{hits,index},[&](auto x){return x[0]!=0;},[&](auto x){
            V bit=x[0]&(0-x[0]),i=row*64+pop(bit-1),rank=x[1];
            V start=rank*s.width;
            // First field owns the entire byte, including the last
            // partial one. next is the next nonempty word's index.
            r.when((start&7)==0,[&]{
                V byte=start>>3;
                r.when(s.width>=8,[&]{
                    V v=s.code(i);
                    r.loop(std::array{r.u64(0)},[&](auto x){return x[0]<(s.width>>3);},[&](auto x){
                        s.dst.store(byte+x[0],(v>>(x[0]*8)).u8());
                        return std::array{x[0]+1};
                    });
                });
                r.when(s.width<8,[&]{
                    V clip=(r.u64(1)<<(s.width&63))-1;
                    auto result=r.loop(std::array{row,mask&(0-bit),r.u64(0),r.u64(0)},
                        [&](auto x){return (x[1]!=0)&(x[2]<8);},[&](auto x) {
                            auto [j,remaining,shift,word]=x;
                            V k=pop((remaining&(0-remaining))-1);
                            V v=s.code(j*64+k);
                            V more=remaining&(remaining-1);
                            V jump=(more==0)&(shift+s.width<8);
                            auto step=r.where(jump,std::array{j,more},[&] {
                                V h=s.words.load(j*3+2);
                                V next=r.where(h*64<s.size,r.u64(0),[&]{return s.words.load(h*3);});
                                return std::array{h,next};
                            });
                            return std::array{step[0],step[1],shift+s.width,word|((v&clip)<<shift)};
                        });
                    s.dst.store(byte,result[3].u8());
                });
            });
            return std::array{x[0]&(x[0]-1),x[1]+1};
        });
    }
    template<int Phase> static void unpack(Region& r) {
        init<Phase>(r,3);
        Section s(r);
        V i=r.gid().u64()+r.arg(0).load(4),bit=min(i,s.size-1)*s.width,at=bit>>3;
        auto x=r.loop(std::array{r.u64(0),r.u64(0)},[&](auto a){return a[0]<s.width;},
            [&](auto a){
                V octet=s.raw.load(at+(a[0]>>3)).u64();
                return std::array{a[0]+8,a[1]|(octet<<a[0])};
            });
        V mask=choose(s.width==64,r.u64(UINT64_MAX),(r.u64(1)<<(s.width&63))-1);
        V v=(x[1]>>(bit&7))&mask,z=v+s.flag(tiles::OmitZero).u64();
        // Signed codes contribute a half and a parity term. Their
        // eight pair sums fit a column exactly, even at 8 * 256.
        V result;
        if constexpr(!Phase) result=choose(s.flag(tiles::Zigzag),tiles::signed_unzigzag(z),v);
        else {
            Rank32<Phase> rank(r);
            V col=(r.gid()>>3).u64(),at=(r.lane()&7)*2;
            if constexpr(Phase==1) {
                rank.send(col,at,(z>>1)&255);
                rank.send(col,at+1,z&1);
                return;
            } else {
                V prior=r.where(at!=0,r.u32(0),[&]{return rank.read(col,at-1);});
                V low=rank.read(col,at+1)-prior;
                V mag=((z>>1)&(UINT64_MAX-255))+low.u64();
                result=choose((z&1)!=0,0-mag,mag);
            }
        }
        r.when(i<s.size,[&]{s.words.store(i,result);});
    }
};

// A mask rank identifies the packed digits following all the masks.
// A parent edge gives the six-bit coordinate at its enclosing level.
// The index contains only present edges, independent of the universe.
struct Wire {
    static V prefix(V x) {return (x.literal(1)<<(x&63))-1;}
    static V section(Region& r,V sections,V count,V site) {
        auto bounds=r.loop(std::array{r.u64(0),count},[](auto x){return x[0]+1<x[1];},[&](auto x){
            V m=(x[0]+x[1])>>1,take=sections.load(m*3)<=site;
            return std::array{choose(take,m,x[0]),choose(take,x[1],m)};
        });
        return sections.addr(bounds[0]*3);
    }
    static V first(V base,V mask,V bit,V prior,V prev,V start) {
        V from=max(base,start)-base,offset=max(prior,start)-prior;
        V left=(prev&(prefix(offset)^UINT64_MAX));
        return ((mask&(bit-1)&(prefix(from)^UINT64_MAX))==0)&((offset>=64)|(left==0));
    }
    static V mask(Region& r,V j) {
        V s=r.arg(0),n=s.load(1);
        return r.either(n==1,[&]{return std::array{r.arg(4).load(0)};},[&]{
            V at=s.load(2)-8*(n-j);
            return std::array{r.arg(1).addr(at).as(TY_GI64).load(0)};
        })[0];
    }
    static V base(Region& r,V j) {
        return r.loop(std::array{j,r.u64(0),r.u64(6)},[](auto x){return x[0]!=0;},[&](auto x){
            V p=r.arg(4).load(x[0]);
            return std::array{p>>6,x[1]|((p&63)<<x[2]),x[2]+6};
        })[1];
    }
    template<int Phase> static void leaves(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},6);
        V cfg=r.arg(0),row=(r.gid().u64()+cfg.load(4))>>5;
        V j=row+cfg.load(0),m=mask(r,j),pair=Rank32<Phase>(r).pair_begin(m);
        if constexpr(Phase==1) return;
        V x=base(r,j),prior=base(r,max(j,r.u64(1))-1);
        V prev=r.where(row!=0,r.u64(0),[&]{return mask(r,j-1);});
        V rank=r.arg(3).load(j>>5)+r.arg(2).load(j).u64()+1-cfg.load(1);
        V heads=r.u32(0),escapes=r.u32(0),l=2*r.lane().u64();
        for(unsigned h:{0,1}) {
            V k=l+h,bit=r.u64(1)<<k;
            auto result=r.where((m&bit)!=0,std::array{r.u32(0),r.u32(0)},[&]{
                V site=x+k,s=section(r,r.arg(5),cfg.load(3),site);
                V start=site-(((site-s.load(0))%s.load(1))&63);
                V lead=first(x,m,bit,prior,prev,start);
                V v=r.arg(1).load(cfg.load(2)+rank+pair+((m>>l)&h));
                V laneBit=r.u32(1u<<h);
                return std::array{choose(lead,laneBit,0),choose(v==255,laneBit,0)};
            });
            heads=heads|result[0];escapes=escapes|result[1];
        }
        V a=live_bits(r,heads),b=live_bits(r,escapes);
        r.when(r.lane()==0,[&]{
            auto y=r.arg(6);
            y.store(5*row,x);y.store(5*row+1,m);y.store(5*row+2,rank);
            y.store(5*row+3,a);y.store(5*row+4,b);
            r.arg(7).store(row,pop(a));
        });
    }
    // A destination interval has length at most 64. At most one
    // following occupied mask can contribute to the same interval.
    static V recenter(V here,V next,V right,V left,V keep) {
        V high=choose(right!=0,next<<((0-right)&63),0);
        return (((here>>right)|high)<<left)&keep;
    }
    template<int Phase> static void words(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GI64,TY_GI64,TY_GI64},5);
        V cfg=r.arg(0),row=(r.gid().u64()+cfg.load(4))>>5;
        V items=r.arg(1),p=items.addr(5*row),starts=p.load(3);
        V rank=Rank32<Phase>(r).pair_begin(starts);
        if constexpr(Phase==1) return;
        V x=p.load(0),m=p.load(1),esc=p.load(4),idx=r.arg(2).load(row)+rank;
        V prev=items.addr(5*(max(row,r.u64(1))-1)),prior=prev.load(0);
        V old=choose(row!=0,prev.load(1),0);
        V next=items.addr(5*min(row+1,cfg.load(0)-1));
        V near=next.load(0)==x+64,other=choose(near,next.load(1),0),extra=choose(near,next.load(4),0);
        V l=r.lane().u64()*2;
        for(unsigned h:{0,1}) {
            V k=l+h,bit=r.u64(1)<<k;
            r.when((starts&bit)!=0,[&]{
                V j=idx+((starts>>l)&h),site=x+k;
                V s=section(r,r.arg(3),cfg.load(1),site);
                V u=site-s.load(0),width=s.load(1),lane=u/width,off=u%width;
                V base=off&~uint64_t(63),origin=site-off,start=origin+base;
                V right=max(start,x)-x,left=max(start,x)-start;
                V keep=choose(width-base>=64,r.u64(UINT64_MAX),prefix(width-base));
                V bits=recenter(m,other,right,left,keep);
                V escapes=recenter(esc,extra,right,left,keep);
                V spec=s.load(2),pivot=spec>>32,group=(spec&0xffffffffu)+(lane&3);
                V tick=r.where(pivot!=UINT32_MAX,r.u32(0),[&]{
                    return r.arg(4).load(5*(pivot+(lane>>2)));
                });
                auto out=r.arg(5);
                out.store(4*j,(group<<32)|tick.u64());out.store(4*j+1,base);
                out.store(4*j+2,bits);out.store(4*j+3,p.load(2)+pop(m&(bit-1)));
                r.arg(6).store(j,pop(escapes));
                r.arg(7).store(j,first(x,m,bit,prior,old,origin).u64());
            });
        }
    }
    template<int Phase> static void stops(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI64,TY_GI64},2);
        V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),k=2*i,row=i>>5;
        V bits=r.u32(0);
        for(unsigned t:{0,1}) {
            V v=r.where(k+t<cfg.load(0),r.u32(128),[&]{return r.arg(1).load(k+t).u32();});
            bits=bits|choose(v<128,r.u32(1u<<t),0);
        }
        V total=Rank32<Phase>(r).sum(pop(bits));
        if constexpr(Phase==1) return;
        V a=live_bits(r,bits);
        r.when(r.lane()==31,[&]{r.arg(2).store(row,a);r.arg(3).store(row,total.u64());});
    }
    static V locate(Region& r,V marks,V stops,V count,V n) {
        return r.where(n!=0,r.u64(0),[&]{
            auto b=r.loop(std::array{r.u64(0),count},[](auto x){return x[0]+1<x[1];},[&](auto x){
                V mid=(x[0]+x[1])>>1,use=stops.load(mid)<n;
                return std::array{choose(use,mid,x[0]),choose(use,x[1],mid)};
            })[0];
            V bits=marks.load(b),i=n-stops.load(b)-1,pos=r.u64(0);
            for(unsigned k=32;k;k>>=1) {
                V q=pop(bits&((uint64_t(1)<<k)-1)),right=i>=q;
                bits=choose(right,bits>>k,bits);pos=choose(right,pos+k,pos);
                i=choose(right,i-q,i);
            }
            return b*64+pos+1;
        });
    }
    template<int Phase> static void emit(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI8,TY_GI8,TY_GI8},1);
        V cfg=r.arg(0),slab=r.arg(1),j=(r.gid().u64()+cfg.load(4))>>5;
        V shape=slab.addr(cfg.load(0));
        auto view=[&](unsigned k){return slab.addr(shape.load(k));};
        V src=view(0),e=src.addr(j*4),m=e.load(2);
        V first=Rank32<Phase>(r).pair_begin(m);
        if constexpr(Phase==1) return;
        V escaped=view(1),marks=view(2),stops=view(3),tracks=view(4);
        V lo=locate(r,marks,stops,cfg.load(3),escaped.load(j));
        V hi=locate(r,marks,stops,cfg.load(3),escaped.load(j+1));
        V rank=e.load(3),key=e.load(0),n=pop(m);
        V pos=tiles::wire_address(j,rank,lo),next=tiles::wire_address(j+1,rank+n,hi);
        V tail=(j+1==cfg.load(1))|(src.load(min(j+1,cfg.load(1)-1)*4)!=key);
        V dst=r.arg(4).addr(pos),head=dst.as(TY_GI64);
        V data=dst.addr(r.u64(tiles::word_header_bytes));
        V lane=r.lane().u64(),l=lane*2;
        r.when(lane==0,[&]{
            head.store(r.u64(0),choose(tail,r.u64(0),cfg.load(2)+next));
            head.store(r.u64(1),e.load(1));head.store(r.u64(2),m);
            head.store(r.u64(3),(key&0xffffffffu)|((hi-lo)<<32));
            V t=tracks.load(j+1),off=4*(t-1),a=view(5);
            r.when(t!=tracks.load(j),[&]{
                a.store(off,pos);a.store(off+2,j);a.store(off+3,lo);
            });
            r.when(tail,[&]{a.store(off+1,pos);});
        });
        for(unsigned h:{0,1}) r.when(((m>>(l+h))&1)!=0,[&]{
            V u=first+((m>>l)&h);
            data.store(u,r.arg(2).load(rank+u));
        });
        r.loop(std::array{lane},[&](auto a){return a[0]<hi-lo;},[&](auto a){
            data.store(n+a[0],r.arg(3).load(lo+a[0]));
            return std::array{a[0]+32};
        });
    }
};
} // namespace cca::air
