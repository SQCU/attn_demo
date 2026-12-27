#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
inline V packed_row(Region& r,V row,unsigned words) {
    V index=r.arg(0),shifts=r.arg(1);
    V i=(row>>6)*2,ends=index.load(i+1);
    V j=index.load(i)+pop(ends&((r.u64(1)<<(row&63).u64())-1));
    return shifts.load(j)+row.u64()*words;
}

// A warp transposes two bit matrices of at most 64 rows. The two
// 32-bit halves of each ballot are already in temporal order. No lane
// reads a clock outside its interval. Emit complete columns by rank.
inline void incidence(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V tasks=r.arg(2),slab=r.arg(2),k=packed_row(r,r.gid()>>5,3);
    V first=tasks.load(k)>>3,out=tasks.load(k+1)>>3,shape=tasks.load(k+2);
    V n=(shape>>32).u32(),starts=shape.u32(),lane=r.lane(),bit=1<<lane;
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

// One warp owns one interval map. Each lane addresses its own predecessor
// set. Allocate the value slice by exclusive rank, then compact only the
// run heads selected by the output ballot.
inline void display(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V slab=r.arg(2),pixels=slab.as(TY_GI32);
    V row=packed_row(r,r.gid()>>5,sizeof(tiles::TimelineMap)/8);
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
    V initial=read(8),carry=read(10);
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
    V live=tiles::change_times(draw,clear,restore,(initial!=carry).u64(),valid);
    V offset=(at(13)>>2)+exclusive(choose(present,pop(live).u32()+1,0)).u64();
    r.when(present,[&]{pixels.store(offset,initial);});
    V assigned=(draw&keep)|clear;
    auto x=r.loop(std::array{live,r.u64(0),initial},[&](auto x){return x[0]!=0;},[&](auto x){
        V rem=x[0],t=rem&(0-rem),prior=assigned&(t-1);
        for(unsigned d=1;d<64;d*=2) prior=prior|(prior>>d);
        V prev=prior^(prior>>1);
        V shown=(draw&t)!=0,source=choose(shown,t,prev);
        V value=r.where(source!=0,carry,[&]{
            V tick=pop(source-1);
            return r.either((shown==0)&((clear&source)!=0),[&]{
                return std::array{pixels.load(bg+tick)};
            },[&]{
                V p=slab.load(runs+tick)>>2;
                return std::array{pixels.load(p+pop(pixels.load(p)&through).u64())};
            })[0];
        });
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
    r.when(lane==0,[&]{
        pixels.store(at(14)>>2,active);
        pixels.store(at(15)>>2,starts);
    });
}

// A 16-lane row owns one occupied instant at one spatial cut. The four
// endpoint ranks and the low rank use bit predecessors at that instant.
// No thread chooses an address by appending to another thread's output.
inline void support(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V tasks=r.arg(2),slab=r.arg(2),pixels=slab.as(TY_GI32);
    V row=packed_row(r,r.gid()>>4,4),lane=r.lane()&15,bit=1<<lane,half=r.lane()&16;
    V cells=tasks.load(row)>>3,t=tasks.load(row+1),output=tasks.load(row+2)>>3;
    V mapping=tasks.load(row+3),active=mapping.u32(),starts=(mapping>>32).u32();
    V site=slab.load(output)>>3;
    V zero=r.u64(0);
    auto values=r.where((active&bit)!=0,std::array{zero,zero,zero,zero,zero},[&]{
        V at=cells+10*pop(starts&(bit-1)).u64();
        V history=zero;
        std::array<V,4> p;
        for(unsigned j=0;j<4;++j) {
            V mask=slab.load(at+j);
            history=history|mask;
            V pos=(slab.load(at+4+j)>>2)+pop(mask&(t-1));
            V a=pixels.load(pos),b=pixels.load(pos+((mask&t)!=0).u64());
            p[j]=a.u64()|(b.u64()<<32);
        }
        auto [low,diff]=tiles::square(p,tiles::mean_pair<V>);
        V first=slab.load(at+8)>>2,rank=pop(history&(t-1));
        r.when(rank==0,[&]{pixels.store(first,low.u32());});
        pixels.store(first+rank+1,(low>>32).u32());
        return std::array{p[0],p[1],p[2],p[3],choose(diff!=0,slab.load(at+9),zero)};
    });
    V span=values[4].u32(),live=span!=0;
    V mask=(unite(choose(live,1<<r.lane(),0))>>half)&65535;
    V columns=(unite(span<<half)>>half)&65535;
    r.when(lane==0,[&]{
        V p=output*2+3;
        pixels.store(p,mask|(columns<<16));
    });
    r.when(live,[&]{
        V pos=site+4*pop(mask&(bit-1)).u64();
        for(unsigned i=0;i<4;++i) slab.store(pos+i,values[i]);
    });
}

// Both an isolated spatial row and a temporal contraction end in this
// rank map. No global offset, spare value lane or branch on modality.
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
        V n=(zz>=256).u32();
        for(unsigned k=7;k<=MaxShift;k+=7) n=n+(zz>=((uint64_t(1)<<k)+256u)).u32();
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
                    auto state=r.loop(std::array{at,carry[c]},[](auto x){return x[1]>=128;},[&](auto x){
                        bytes.store(x[0],(x[1]|128).u8());
                        return std::array{x[0]+1,x[1]>>7};
                    });
                    bytes.store(state[0],state[1].u8());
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

// Contraction of a sparse incidence row with four signed channels.
// Address rank, channel presence, digit and carry ranks remain in SSA.
// No scratch output for absent lanes and no append counter.
template<bool Wide> void project(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI8},2);
    V tasks=r.arg(0),points=r.arg(1),slab=r.arg(2);
    V row=r.gid()>>4,lane=r.gid()&15,bit=1<<lane;
    V span=tasks.load(row*4),weights=tasks.load(row*4+1),output=tasks.load(row*4+2);
    V start=span.u32(),stop=start+(span>>32).u32();
    V initial=r.u64(1ULL<<31);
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
            V rank=pop((label>>32).u32()&((bit<<1)-1))-1;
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
    auto size=emit_digits<Wide?63:28>(r,slab.addr(output>>16),values);
    r.when((lane==0)&(size==sizeof(tiles::RankHeader)),[&]{
        V cell=tasks.load(row*4+3);
        slab.addr(cell).as(TY_GI64).store(r.u32(0),r.u64(0));
    });
}
// Inverse triangular Q32 contraction. Each set bit has one packed
// destination at its rank. Inputs are published descendant values.
// No unoccupied tick or column has either a value or a summand.
inline void recover(Region& r) {
    r.init({TY_GI64,TY_GI64},1);
    V tasks=r.arg(0),page=r.arg(1),row=(r.gid()>>6)*4;
    V bit=r.u64(1)<<(r.gid()&63).u64(),live=tasks.load(row);
    r.when((live&bit)!=0,[&]{
        V at=tasks.load(row+2)+pop(live&(bit-1));
        V own=r.where((tasks.load(row+1)&bit)!=0,r.u64(0),[&]{return page.load(at);});
        auto x=r.loop(std::array{tasks.load(row+3),r.u64(1ULL<<31),r.u64(0)},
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
        page.store(at,own-x[2]);
    });
}
} // namespace cca::air
