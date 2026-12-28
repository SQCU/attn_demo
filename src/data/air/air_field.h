#pragma once
#include "air_dsl.h"

namespace cca::air {
template<int Phase> inline void init_phased(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
}
template<int Phase> inline V phased_row(Region& r,V i,unsigned stride) {
    if constexpr(Phase==0) return packed_row(r,i,stride);
    return r.arg(1).load(span_rank(r,i)*2)+i.u64()*stride;
}
inline V highest_lane(V mask) {
    for(unsigned d=1;d<32;d*=2) mask=mask|(mask>>d);
    return (pop(mask)-1)&31;
}
template<int Phase> inline V ext_arg(Region& r) {return r.arg(Phase?5:3);}
// A transfer cell is a pair of boundary states. Thirty-two lanes
// enumerate the shared states and contract the exact lexicographic
// order (count, -credit, left order, right order, shared state).
// Credit is a signed 128-bit integer, least-significant limb first.
struct Paths {
    using Record=std::array<V,4>;
    static V move(V x,V lane) {return shuffle64(x,lane);}
    static Record best(Record a,Record b) {
        auto [na,ha,la,oa]=a;
        auto [nb,hb,lb,ob]=b;
        V win=(na<nb)|((na==nb)&((ha>hb)|((ha==hb)&((la>lb)|((la==lb)&(oa<ob))))));
        return {choose(win,na,nb),choose(win,ha,hb),choose(win,la,lb),choose(win,oa,ob)};
    }
    struct Cell {
        V cell,shape;
    };
    static Cell locate(Region& r) {
        V index=r.gid()>>5,part=span_rank(r,index)*2,table=r.arg(1);
        return {index-table.load(part+1).u32(),r.arg(2).addr(table.load(part))};
    }
    template<int Phase=0> static Cell init(Region& r) {
        init_phased<Phase>(r);
        return locate(r);
    }
    static void compose(Region& r) {
        auto [cell,shape]=init(r);
        V lane=r.lane(),slab=r.arg(2);
        V inner=(shape.load(4)>>32).u32(),cols=shape.load(5).u32();
        V row=cell/cols,col=cell%cols;
        V left=slab.addr(shape.load(0)>>3),right=slab.addr(shape.load(1)>>3);
        V result=slab.addr(shape.load(2)>>3);
        V sign=r.u64(1)<<63;
        const Record zero{r.u64(UINT64_MAX),r.u64(0),r.u64(0),r.u32(UINT32_MAX)};
        auto out=r.loop(std::array{r.u32(0),zero[0],zero[1],zero[2],zero[3]},
            [&](auto x){return x[0]<inner;},[&](auto x) {
                V k=x[0]+lane;
                auto pair=r.where(k<inner,zero,[&]{
                    V l=(row*inner+k)*4,ri=(k*cols+col)*4;
                    V a=left.load(l),b=right.load(ri),lo=a+b;
                    V hi=left.load(l+1)+right.load(ri+1)+(lo<a).u64();
                    V count=left.load(l+2)+right.load(ri+2);
                    V i=left.load(l+3).u32()&65535,j=right.load(ri+3).u32()&65535;
                    V valid=(i!=65535)&(j!=65535);
                    V tie=((i*128+j)<<16)|k;
                    return Record{choose(valid,count,zero[0]),hi^sign,lo,choose(valid,tie,zero[3])};
                });
                auto y=best(pair,{x[1],x[2],x[3],x[4]});
                return std::array{x[0]+32,y[0],y[1],y[2],y[3]};
            });
        Record v{out[1],out[2],out[3],out[4]};
        for(unsigned d=16;d;d>>=1) {
            Record other;
            for(unsigned i=0;i<4;++i) other[i]=move(v[i],lane^d);
            v=best(v,other);
        }
        r.when(lane==0,[&]{
            V valid=v[3]!=UINT32_MAX;
            V index=cell*4,order=v[3]>>16;
            V rank=choose((cols==1)&valid,r.u32(0),order);
            V info=choose(valid,(v[3]<<16)|rank,65535);
            result.store(index,choose(valid,v[2],0));
            result.store(index+1,choose(valid,v[1]^sign,0));
            result.store(index+2,choose(valid,v[0],0));
            result.store(index+3,info.u64());
            r.when(cols>1,[&]{slab.as(TY_GI32).store((shape.load(3)>>2)+cell.u64(),order);});
        });
    }
    // Each cell reads the immutable pair orders and writes only its
    // own row rank. Rank never depends on a sibling's new rank.
    // The earliest differing boundary ends the shorter of two tokens.
    // Their last common start identifies the longer token's preference
    // bit. Equal start sets differ at the terminal overhang itself.
    // The empty suffix at an incoming port has a single reachable exit.
    static V earlier(V x,V digits,V j,V y,V others,V k) {
        V diff=x^y,first=diff&(0-diff);
        V start=latest(x&(first-1));
        V shorter=choose(diff==0,j<k,(x&first)!=0);
        V numeric=(choose(shorter,others,digits)&start)!=0;
        return shorter==numeric;
    }
    template<int Phase,bool Word=false> static void ordinal(Region& r) {
        auto [cell,shape]=init<Phase>(r);
        V lane=r.lane(),cols=shape.load(5).u32(),slab=r.arg(2);
        r.when(cols>1,[&]{
            V base=cell-cell%cols,own,words,digits;
            V order=slab.as(TY_GI32).addr(shape.load(3)>>2);
            if constexpr(Word) {
                words=slab.addr(shape.load(3)>>3);
                V present=(words.load(cell*2)!=0)|(cell/cols==(shape.load(4)>>32).u32()+cell%cols);
                own=choose(present,cell%cols,65535);
                digits=words.load(cell*2+1);
            } else own=order.load(cell);
            // One tensor column per cell requiring ordinal competition.
            // Each residue class j mod 16 has at most eight competitors.
            V rank,column,pitch;
            if constexpr(Phase!=0) {
                V part=span_rank(r,r.gid()>>5);
                column=(r.arg(1).load(2*part+1)>>32)+cell.u64();
                pitch=r.arg(3).load(0).u64();
            }
            if constexpr(Phase==2) rank=r.arg(4).load(column+pitch*15).convert(TY_I16).u32();
            else {
                V terms=r.loop(std::array{r.u32(0),r.u32(0)},[&](auto x){return x[0]<cols;},
                    [&](auto x){
                        V j=x[0]+lane;
                        V wins;
                        if constexpr(Word) {
                            V k=base+min(j,cols-1),m=words.load(2*k);
                            wins=(j<cols)&(j!=own)&(m!=0)&
                                earlier(m,words.load(2*k+1),j,words.load(2*cell),digits,own);
                        } else {
                            V p=r.where(j<cols,r.u32(65535),[&]{return order.load(base+j);});
                            wins=p<own;
                        }
                        if constexpr(Phase==0) {
                            V less=unite(choose(wins,1<<lane,0));
                            return std::array{x[0]+32,x[1]+pop(less)};
                        } else return std::array{x[0]+32,x[1]+wins.u32()};
                    })[1];
                if constexpr(Phase==1) {
                    V pair=terms+shuffle(terms,lane^16);
                    r.when(lane<16,[&]{r.arg(4).store(column+pitch*lane.u64(),pair.u16().convert(TY_F16));});
                    return;
                } else rank=terms;
            }
            r.when((lane==0)&(own!=65535),[&]{
                V v=slab.as(TY_GI16).addr(shape.load(2)>>1);
                v.store(cell*16+12,rank.u16());
            });
        });
    }
};


template<int Phase> void accumulate(Region& r) {
    Rank32<Phase> scan(r,sizeof(tiles::DisplayDelta)/8,true);
    V s=scan.slab,q=s.as(TY_GI32),desc=s.addr(scan.row);
    V w=ext_arg<Phase>(r).addr(desc.load(0));
    V cell=desc.load(1)>>3,mask=w.as(TY_GI64).load(2);
    V before=s.load(cell),prior=desc.load(2)>>2,dest=s.load(cell+1)>>2;
    auto delta=read_digits(r,scan,w,mask);
    if constexpr(Phase==1) return;
    std::array<V,2> value,bit;
    V zero=r.u32(0),here=zero,lane=scan.lane;
    for(unsigned j=0;j<2;++j) {
        bit[j]=r.u64(1)<<(lane.u64()*2+j);
        V old=r.where((before&bit[j])!=0,zero,[&]{
            return q.load(prior+pop(before&(bit[j]-1)));
        });
        value[j]=old+delta[j];
        here=here|choose(value[j]!=0,r.u32(1u<<j),0);
    }
    V active=live_bits(r,here);
    r.when(lane==0,[&]{s.store(cell,active);});
    for(unsigned j=0;j<2;++j) r.when(value[j]!=0,[&]{
        q.store(dest+pop(active&(bit[j]-1)),value[j]);
    });
}

// Components are 32-bit residues. Balanced radix-256 digits permit
// addition with carry by reconstruction in the integer epilogue.
// A column has four groups of three terms in [-128,127]. Its largest
// possible prefix magnitude is 1536, including for damaged input.
template<int Phase> void pixels(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI32},2);
    using Row=std::array<V,4>;
    V cfg=r.arg(0),s=r.arg(1),p=s.as(TY_GI32),out=r.arg(2);
    V width=cfg.load(0),height=cfg.load(1),depth=cfg.load(2),layers=cfg.load(3)>>3;
    V i=cfg.load(4)+r.gid().u64(),count=width*((height+1)>>1);
    V pos=min(i,count-1),x=pos%width,y=(pos/width)*2;
    auto read=[&](V layer,V site) {
        Row v;
        V bit=r.u64(1)<<(site&63);
        for(unsigned c=0;c<4;++c) {
            V page=s.load((s.load(layer+2+c)>>3)+(site>>12));
            v[c]=r.where(page!=0,r.u32(0),[&]{
                V at=(page>>3)+4*((site>>6)&63);
                V mask=s.load(at);
                return r.where((mask&bit)!=0,r.u32(0),[&]{
                    return p.load((s.load(at+1)>>2)+pop(mask&(bit-1)));
                });
            });
        }
        return tiles::opponent(v);
    };
    Rank32<Phase> scan(r);
    V zero=r.u32(0);
    std::array<V,9> result;
    if constexpr(Phase!=2) {
        auto root=read(layers,r.u64(0));
        for(unsigned c=0;c<4;++c) root[c]=root[c]+((tiles::neutral_bgra>>(8*c))&255);
        result=r.loop(std::array{r.u64(1),root[0],root[1],root[2],root[3],zero,zero,zero,zero},
            [&](auto b){return b[0]<=depth;},[&](auto b){
                V d=b[0],layer=layers+6*d,u=x>>(depth-d),v=y>>(depth-d);
                V k=u>>1,t=v>>1,w=s.load(layer),prior=s.load(layer-6),pitch=w-prior;
                V under=s.load(layer-5)*pitch+t*w,east=k<pitch,south=2*t+1<s.load(layer+1);
                const Row vacant{zero,zero,zero,zero};
                auto h=r.where(east,vacant,[&]{return read(layer,t*pitch+k);});
                auto low=r.where(south,vacant,[&]{return read(layer,under+k);});
                auto cross=r.where(east&south,vacant,[&]{return read(layer,under+prior+k);});
                b[0]=d+1;
                for(unsigned c=0;c<4;++c) {
                    V a=b[c+1]+tiles::haar_side(h[c],u.u32()&1);
                    V value=low[c]+tiles::haar_side(cross[c],u.u32()&1);
                    b[c+1]=choose(d==depth,a,a+tiles::haar_side(value,v.u32()&1));
                    b[c+5]=value;
                }
                return b;
            });
    }
    V top=zero,bottom=zero;
    auto clip=[&](V x){return choose((x>>31)!=0,0,min(x,r.u32(255)));};
    for(unsigned c=0;c<4;++c) {
        V a,b;
        V column=4*r.gid().u64()+c;
        if constexpr(!Phase) {
            V vertical=result[5+c];
            b=result[1+c]-tiles::half_floor(vertical);
            a=b+vertical;
        } else if constexpr(Phase==1) {
            V delta=result[5+c];
            std::array parts{result[1+c],0-tiles::half_floor(delta),delta};
            for(unsigned j=0;j<4;++j) for(unsigned k=0;k<3;++k) {
                V digit=(((parts[k]+0x80808080u)>>(8*j))&255)-128;
                scan.send(column,r.u32(j*3+k),digit);
            }
        } else {
            a=b=zero;
            V prev=zero;
            for(unsigned j=0;j<4;++j) {
                V second=scan.read(column,r.u32(j*3+1)).u16().i32();
                V third=scan.read(column,r.u32(j*3+2)).u16().i32();
                b=b+((second-prev)<<(8*j));
                a=a+((third-prev)<<(8*j));
                prev=third;
            }
        }
        if constexpr(Phase!=1) {
            top=top|(clip(a)<<(8*c));
            bottom=bottom|(clip(b)<<(8*c));
        }
    }
    if constexpr(Phase!=1) {
        V base=y*width+x;
        r.when(i<count,[&]{out.store(base,top);});
        r.when((i<count)&(y+1<height),[&]{out.store(base+width,bottom);});
    }
}

// One warp per (ordered input span, support depth). A live lane names
// one partial word. Lane zero retains the preceding open word. Distinct
// words are independent and an empty lane contributes no destination.
template<int Phase> void collapse(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::MaskColumn)/8,true);
    V pool=rank.slab.as(TY_GI8),row=rank.slab.addr(rank.row);
    V raw=ext_arg<Phase>(r).addr(row.load(0));
    V n=row.load(1),origin=row.load(2),shape=row.load(3);
    V shift=shape&255,form=(shape>>8)&255,channel=shape>>16;
    V dst=pool.addr(row.load(4)).as(TY_GI64),lane=r.lane(),bit=1<<lane;
    auto is=[&](tiles::ClaimSource k){return form==unsigned(k);};
    V two=is(tiles::ClaimSource::Pairs)|is(tiles::ClaimSource::Channel)|
          (is(tiles::ClaimSource::Words)&((origin&63)!=0));
    V zero=r.u64(0),one=r.u64(1),src=raw.as(TY_GI64);
    V length=choose(two,n*2,n);
    auto state=r.loop(std::array{zero,zero,zero,zero,zero},[&](auto x){return x[0]<length;},
        [&](auto x){
            auto [base,tail,carry,size,first]=x;
            V at=base+lane.u64()-1,i=choose(two,at>>1,at);
            auto pair=r.where((lane!=0)&(at<length),std::array{tail,choose(lane==0,carry,0)},[&] {
                auto entry=r.either(is(tiles::ClaimSource::Channel),[&]{
                    V p=src.load(i*3+2);
                    V data=pool.addr(p).as(TY_GI16).load(channel).u64();
                    return std::array{origin+src.load(i*3+1),data};
                },[&]{
                    return r.either(is(tiles::ClaimSource::Pairs),[&]{
                        return std::array{src.load(2*i),src.load(2*i+1)};
                    },[&]{
                        V v=src.load(choose(is(tiles::ClaimSource::Measured),3*i,i));
                        V point=is(tiles::ClaimSource::Ordinals);
                        return std::array{choose(point,v,origin+64*i),choose(point,one,v)};
                    });
                });
                auto [site,data]=entry;
                V k=site&63,second=two&((at&1)!=0);
                V key=(site>>6)+second.u64();
                V bits=choose(second,choose(k!=0,data>>((64-k)&63),0),data<<k);
                V child=key>>((shift-6)&63);
                V parent=choose(bits!=0,one<<(child&63),0);
                return std::array{choose(shift!=0,child>>6,key),choose(shift!=0,parent,bits)};
            });
            auto [key,bits]=pair;
            V live=bits!=0,previous=unite(choose(live,bit,0))&(bit-1);
            V head=live&((previous==0)|(Paths::move(key,highest_lane(previous))!=key));
            V heads=unite(choose(head,bit,0)),id;
            if constexpr(Phase==0) id=pop(heads&(bit|(bit-1)));
            else {
                // The tail is itself a head in the next ballot. For rank
                // preparation its nonemptiness and key suffice.
                id=rank.sum_at(head.u32(),rank.origin+row.load(8)+2*(base/31));
                if constexpr(Phase==1) {
                    V key0=Paths::move(key,highest_lane(heads));
                    return std::array{base+31,key0,choose(heads!=0,one,0),size,first};
                }
            }
            for(unsigned d=1;d<32;d*=2) {
                V next=(lane+d)&31;
                V same=(lane+d<32)&(shuffle(id,next)==id);
                bits=bits|choose(same,Paths::move(bits,next),0);
            }
            V last=highest_lane(heads),end=base+31>=length;
            V put=head&(end|(lane!=last));
            V pos=size+(id-1).u64();
            r.when(put,[&]{dst.store(pos,bits);});
            V amount=pop(unite(choose(put,bit,0))).u64();
            V start=Paths::move(key,pop((heads&(0-heads))-1)&31);
            V next=Paths::move(bits,last);
            return std::array{base+31,Paths::move(key,last),choose(heads!=0,next,0),
                              size+amount,choose((size==0)&(heads!=0),start,first)};
        });
    if constexpr(Phase==1) return;
    r.when(lane==0,[&]{
        row.store(r.u32(5),state[4]);row.store(r.u32(6),state[1]);row.store(r.u32(7),state[3]);
    });
}


template<unsigned MaxShift=28>
inline V emit_digits(Region& r,V bytes,const std::array<V,4>& values) {
    V lane=r.gid()&15,bit=1<<lane,first=r.lane()&16;
    std::array<V,4> mask,digit,carry,extra,prefix,position;
    V size=r.u32(sizeof(tiles::RankHeader));
    for(unsigned c=0;c<4;++c) {
        V v=values[c];
        V zz=v.v.ty==TY_I64?tiles::unsigned_zigzag(v):tiles::unsigned_zigzag(v.i64()).u32();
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
                spill(r,bytes,at,carry[c]);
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
            from=half+highest_lane(prior);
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
                    V q=shuffle64(quad,from);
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
inline std::array<V,2> q32_mac(V frac,V integer,V weight,V value) {
    V fraction=frac+(weight&0xffffffffu)*value;
    return {fraction&0xffffffffu,integer+weight.ashr(32)*value+fraction.ashr(32)};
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
                    auto [lo,hi]=q32_mac(x[c+1],x[c+5],weight,v);
                    next[c+1]=lo;
                    next[c+5]=hi;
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


// Inverse triangular Q32 contraction. Each set bit has one packed
// destination at its rank. Inputs are published descendant values.
// No unoccupied tick or column has either a value or a summand.
template<int Phase> void recover(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::UndoRow)/8,true);
    V page=rank.slab,row=rank.row,live=page.load(row);
    V w=ext_arg<Phase>(r).addr(page.load(row+4));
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
                    auto [lo,hi]=q32_mac(a[1],a[2],weight,value);
                    return std::array{page.load(e+3),lo,hi};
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
    V count=simd_sum(extra);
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
    V bytes=ext_arg<Phase>(r).addr(s.load(k+3));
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
