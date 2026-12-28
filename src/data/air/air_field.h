#pragma once
#include "air_dsl.h"

namespace cca::air {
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
        V shape=r.arg(2).addr(table.load(part));
        return {index-table.load(part+1).u32(),shape};
    }
    template<int Phase=0> static Cell init(Region& r) {
        if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
        else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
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

// Clock and contrast both operate on disjoint 32-element segments.
// In each operation the second half inherits the first inclusive total.
template<int Phase> struct Clock {
    Region& r;
    V row,slab,lane,pitch,surface,column;
    Clock(Region& r):r(r) {
        if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
        else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
        slab=r.arg(2);lane=r.lane();
        constexpr auto stride=sizeof(tiles::ClockRow)/8;
        V i=r.gid()>>5;
        if constexpr(Phase==0) {
            row=packed_row(r,i,stride);
            column=r.u64(0);
        } else {
            V j=span_rank(r,i)*2;
            row=r.arg(1).load(j)+i.u64()*stride;
            column=r.arg(1).load(j+1)+read(17);
            pitch=r.arg(3).load(0).u64();surface=r.arg(4);
        }
    }
    V read(unsigned k){return slab.load(row+k);}
    void write(unsigned k,V x){slab.store(row+k,x);}
    V inclusive(V x,V base,V valid) {
        if constexpr(Phase==0) return exclusive(x)+x;
        else {
            V k=base+(lane>>4).u64()+(lane&15).u64()*pitch;
            if constexpr(Phase==1) {
                r.when(valid,[&]{surface.store(k,x.u16().convert(TY_F16));});
                return x;
            }
            V prefix=r.where(valid,r.u32(0),[&]{return surface.load(k).convert(TY_I16).u32();});
            return prefix+choose(lane>=16,shuffle(prefix,r.u32(15)),0);
        }
    }
    V last(V m,V value,V prior) {
        auto b=m;
        for(unsigned i=1;i<32;i*=2) b=b|(b>>i);
        return choose(m!=0,shuffle(value,(pop(b)-1)&31),prior);
    }
    V sum(V x){return simd_sum(x);}
};

// Zero, one and 64 encode absence, a temporal operand and an already
// projected digit row. Both ordinal components fit a 16-column sum.
template<int Phase> void fold_clock(Region& r) {
    Clock<Phase> c(r);
    V slab=c.slab,src=c.read(0)>>3,n=c.read(1),bound=c.read(2);
    V filter=c.read(3)>>3,points=(c.read(4)>>3)+2*c.read(5);
    V z=r.u64(0),none=r.u32(tiles::no_clock),lane=c.lane,bit=1<<lane;
    auto totals=r.loop(std::array{z,z,c.column,none,z,z,z,z,z,z,z},[&](auto x){
        return x[0]<n;
    },[&](auto x){
        V span=src+2*x[0],count=slab.load(span+1),at=x[1]+lane.u64();
        V here=(slab.load(span)>>3)+2*at,valid=at<count;
        auto item=r.where(valid,std::array{z,z},[&]{
            return std::array{slab.load(here),slab.load(here+1)};
        });
        V label=item[0],tick=label.u32(),starts=(label>>32).u32()&65535;
        V address=item[1],mask=address.u32()&65535;
        V present=mask!=0,temporal=present&(starts!=0);
        V value=choose(present,choose(temporal,r.u32(1),64),0);
        V prefix=c.inclusive(value,x[2],valid);
        if constexpr(Phase!=1) {
            V live=unite(choose(temporal,bit,0));
            V prev=c.last(live&(bit-1),tick,x[3]);
            V prior=prefix-value;
            V before=x[4]+(prior&63).u64(),tail=x[5]+(prior>>6).u64();
            // A pivot belongs to this point iff the preceding live point
            // lies outside its half-open support. This includes the root.
            auto path=r.loop(std::array{choose(temporal,tick,none),r.u32(0)},
                [&](auto p){return p[0]!=none;},[&](auto p){
                    V k=filter+4*p[0].u64();
                    V fresh=(prev==none)|(prev<slab.load(k+1).u32());
                    return std::array{choose(fresh,slab.load(k+2).u32(),none),p[1]+fresh.u32()};
                });
            r.when(present,[&]{
                V j=points+2*choose(temporal,before,bound-tail-1);
                slab.store(j,(label&0xffffffffffffull)|(path[1].u64()<<48));
                slab.store(j+1,address);
            });
            V taps=r.where(temporal,r.u32(0),[&]{
                return (slab.load(filter+4*tick.u64()+2)>>32).u32();
            });
            V final=shuffle(prefix,min(r.u32(31),(count-x[1]-1).u32()));
            V channels=choose(present,(label>>48).u32(),0);
            x[3]=c.last(live,tick,x[3]);
            x[4]=x[4]+(final&63).u64();
            x[5]=x[5]+(final>>6).u64();
            x[6]=x[6]+c.sum(path[1]).u64();
            x[7]=x[7]+c.sum(channels).u64();
            x[8]=x[8]+c.sum(taps*channels).u64();
            x[9]=x[9]+c.sum(choose(temporal,pop(mask)*4*(1+taps),0)).u64();
            x[10]=x[10]+c.sum(choose(temporal,pop(starts),0)).u64();
        }
        V end=x[1]+32>=count;
        x[2]=x[2]+choose(x[1]+16<count,r.u64(2),1);
        x[0]=x[0]+end.u64();x[1]=choose(end,0,x[1]+32);
        return x;
    });
    if constexpr(Phase!=1) r.when(lane==0,[&]{
        for(unsigned k=0;k<7;++k) c.write(6+k,totals[4+k]);
    });
}

// The first point of the support owns its entire coefficient. Its
// end is the first point beyond that support. Their masks combine by
// OR. A warp reserves only bytes reached by these masks.
template<int Phase> void contrast(Region& r) {
    Clock<Phase> c(r);
    V slab=c.slab,lane=c.lane,z=r.u64(0),nil=r.u32(0);
    V bound=c.read(2),filter=c.read(3)>>3,first=c.read(5),points=(c.read(4)>>3)+2*first;
    V n=c.read(6),direct=c.read(7),measures=c.read(13)>>3,results=c.read(14)>>3;
    auto out=r.loop(std::array{z,z,z,z},[&](auto x){return x[0]<n;},[&](auto x){
        V i=x[0]+lane.u64(),valid=i<n;
        V head=r.where(valid,z,[&]{return slab.load(points+2*i);});
        V fresh=(head>>48).u32();
        V prefix=c.inclusive(fresh,c.column+(x[0]>>4),valid);
        if constexpr(Phase!=1) {
            V j=x[1]+(prefix-fresh).u64();
            auto next=r.loop(std::array{nil,head.u32(),x[2],x[3]},
                [&](auto y){return unite((y[0]<fresh).u32())!=0;},[&](auto y){
                    auto info=r.where(y[0]<fresh,std::array{nil,nil,nil},[&]{
                        V t=y[1],f=filter+4*t.u64(),limit=(slab.load(f+1)>>32).u32();
                        auto support=r.loop(std::array{i,nil},[&](auto b){
                            V tick=slab.load(points+2*min(b[0],n-1)).u32();
                            return (b[0]<n)&(tick<limit);
                        },[&](auto b){
                            V mask=slab.load(points+2*b[0]+1).u32()&65535;
                            return std::array{b[0]+1,b[1]|mask};
                        });
                        V count=support[0]-i,mask=support[1],slot=j+y[0].u64();
                        V m=measures+4*slot,a=results+2*slot;
                        slab.store(m,(first+i)|(count<<32));
                        slab.store(m+1,slab.load(f));
                        slab.store(m+2,((c.row+15)<<19)|mask.u64());
                        slab.store(m+3,a<<3);
                        slab.store(a+1,t.u64());
                        V size=sizeof(tiles::RankHeader)+slab.load(f+3).u32()*pop(mask);
                        return std::array{size,count.u32(),slab.load(f+2).u32()};
                    });
                    V rank=exclusive(info[0]),sum=shuffle(rank+info[0],r.u32(31));
                    r.when(y[0]<fresh,[&]{
                        slab.store(results+2*(j+y[0].u64()),y[2]+rank.u64());
                    });
                    return std::array{y[0]+1,info[2],y[2]+sum.u64(),y[3]+c.sum(info[1]).u64()};
                });
            V total=shuffle(prefix,min(r.u32(31),(n-x[0]-1).u32()));
            x[1]=x[1]+total.u64();x[2]=next[2];x[3]=next[3];
        }
        x[0]=x[0]+32;return x;
    });
    if constexpr(Phase!=1) {
        r.loop(std::array{lane.u64()},[&](auto x){return x[0]<direct;},[&](auto x){
            V i=points+2*(bound-1-x[0]),a=results+2*(out[1]+x[0]);
            slab.store(a,slab.load(i+1)>>16);
            slab.store(a+1,slab.load(i).u32().u64());
            return std::array{x[0]+32};
        });
        r.when(lane==0,[&]{c.write(15,out[2]);c.write(16,out[3]*64);});
    }
}

template<int Phase> void accumulate(Region& r) {
    Rank32<Phase> scan(r,sizeof(tiles::DisplayDelta)/8,true);
    V s=scan.slab,q=s.as(TY_GI32),desc=s.addr(scan.row);
    V w=r.arg(Phase?5:3).addr(desc.load(0));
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

struct Lzw {
    // A sub-block has <=255 bytes and a phrase has <4096 positions.
    // Two radix-64 limbs fit an exact 16-input prefix on the ANE.
    template<int Phase> static V prefix(Rank32<Phase>& a,V x) {
        V lo=a.sum(x&63,0,2),hi=a.sum(x>>6,1,2);
        return lo+(hi<<6);
    }
    template<int Phase> static void codes(Region& r) {
        Rank32<Phase> a(r,sizeof(tiles::CodeWindow)/8,true);
        V slab=a.slab,row=a.row,lane=a.lane;
        V block=slab.load(row+3),n=min(block,r.u64(32)).u32();
        V sizes=slab.load(row);
        V len=r.where(lane<n,r.u32(0),[&]{
            return slab.as(TY_GI8).load(sizes+lane.u64()).u32();
        });
        V ends=prefix(a,len);
        if constexpr(Phase==1) return;
        V bytes=shuffle(ends,r.u32(31)),offset=slab.load(row+1);
        V src=r.arg(Phase?5:3).addr(offset),link=slab.as(TY_GI32).addr(slab.load(row+2)>>2);
        V form=slab.load(row+4),index=slab.load(row+5),limit=slab.load(row+6);
        V minimum=(form>>32).u32(),clear=1<<(minimum-1),cap=limit.u32();
        V carry=(limit>>32).u32(),filled=slab.load(row+7).u32(),extent=bytes*8+filled;
        // Select a physical byte using the cumulative sub-block endpoints.
        // All 32 lengths remain in the lanes throughout the whole packet.
        auto octet=[&](V k) {
            V at=min(k,bytes-1),j=r.u32(0);
            for(unsigned step=16;step;step>>=1) {
                V b=j+step;
                j=choose(shuffle(ends,b-1)<=at,b,j);
            }
            return choose(k<bytes,src.load(at+j).u32(),0);
        };
        auto bits=[&](V pos) {
            V shift=max(pos,filled)-filled,start=shift>>3;
            V u=octet(start)|(octet(start+1)<<8)|(octet(start+2)<<16);
            return choose(pos<filled,(carry>>(pos&31))|(u<<((filled-pos)&31)),u>>(shift&7));
        };
        // Inside one fixed width all candidates are independent. Commit
        // through the first reset, end, width transition or bad reference.
        auto result=r.loop(std::array{r.u32(0),form.u32(),index.u32(),(index>>32).u32(),r.u32(0)},
            [&](auto s){return (s[0]+s[1]<=extent)&(s[3]<cap)&(s[4]==0);},
            [&](auto s) {
                V pos=s[0],width=s[1],epoch=s[2],head=s[3];
                V step=max(tiles::width_change(width,clear),r.u32(2));
                V bound=choose(width<12,step-epoch,32);
                V length=min(min(min(bound,r.u32(32)),(extent-pos)/width),cap-head);
                V symbol=bits(pos+lane*width)&((1<<width)-1);
                V stop=((symbol>=clear)&(symbol<clear+2))|(symbol>=clear+2+epoch+lane);
                V mask=unite(choose(stop&(lane<length),1<<lane,0));
                V take=min(length,pop((mask&(0-mask))-1));
                V found=mask!=0,reset=found&(shuffle(symbol,take&31)==clear);
                r.when(lane<take,[&]{
                    V parent=tiles::code_link(head,epoch,symbol,clear);
                    link.store(head+lane,choose(symbol<clear,symbol,parent));
                });
                V next=epoch+take;
                V grow=(width<12)&(next>=step);
                return std::array{pos+(take+found.u32())*width,choose(reset,minimum,width+grow.u32()),
                                  choose(reset,r.u32(0),next),head+take,(found&(reset==0)).u32()};
            });
        V pos=result[0],width=result[1],epoch=result[2],head=result[3];
        V chunk=bits(pos),remaining=choose((result[4]!=0)|(head>=cap),r.u64(0),block-n.u64());
        r.when(lane==0,[&]{
            slab.store(row,sizes+n.u64());
            slab.store(row+1,offset+(bytes+n).u64());
            slab.store(row+3,remaining);
            slab.store(row+4,width.u64()|(minimum.u64()<<32));
            slab.store(row+5,epoch.u64()|(head.u64()<<32));
            slab.store(row+6,cap.u64()|(chunk.u64()<<32));
            slab.store(row+7,(extent-pos).u64());
        });
    }

    // Fully parallel binary-lifting phrase expansion (no lane==0 recurrence).
    // Dispatched via Vectors::map (Arrays ABI) across Vector and AIR routes.
    // shape[0]=mode (0..7), shape[1]=count (or num_hints), shape[2]=extent (or used), shape[3]=alpha.
    static void phrases(Region& r) {
        r.array<0>({TY_GI64,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32},1);
        V cfg=r.arg(0),mode=cfg.load(0).u32(),n=cfg.load(1),extra=cfg.load(2);
        V alpha=cfg.load(3).u32(),i=r.gid().u64()+cfg.load(4);
        V inf=r.u32(UINT32_MAX),zero=r.u32(0),one=r.u32(1);
        r.when(i<n,[&]{
            r.when(mode==zero,[&]{
                V ref=r.arg(1).load(i),lit=ref<256;
                r.arg(2).store(i,choose(lit,inf,ref-256));
                r.arg(3).store(i,choose(lit,zero,one));
                r.arg(4).store(i,choose(lit,ref,zero));
            });
            r.when(mode==one,[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(2).store(i,r.where(active,inf,[&]{return r.arg(1).load(q);}));
                r.arg(4).store(i,r.arg(3).load(i)+r.where(active,zero,[&]{return r.arg(3).load(q);}));
                r.arg(6).store(i,r.where(active,r.arg(5).load(i),[&]{return r.arg(5).load(q);}));
            });
            r.when(mode==r.u32(2),[&]{
                V ref=r.arg(1).load(i);
                V col=r.either(ref<256,[&]{return std::array{ref};},[&]{
                    V prev=(ref-256).u64();
                    V at=choose(prev+1==i,prev,prev+1);
                    return std::array{r.arg(2).load(at)};
                })[0];
                r.arg(3).store(i,col);
            });
            r.when(mode==r.u32(3),[&]{
                V ref=r.arg(1).load(i),col=r.arg(2).load(i),nonlit=ref>=256;
                V prev=choose(nonlit,ref-256,zero);
                V same=nonlit&(col==r.where(nonlit,inf,[&]{return r.arg(2).load(prev.u64());}));
                r.arg(3).store(i,choose(same,prev,inf));
                r.arg(4).store(i,one);
                r.arg(5).store(i,i.u32());
                r.arg(6).store(i,((same==0)&(col!=alpha)).u32());
                r.arg(7).store(i,(col==alpha).u32());
            });
            r.when(mode==r.u32(4),[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(2).store(i,r.where(active,inf,[&]{return r.arg(1).load(q);}));
                r.arg(4).store(i,r.arg(3).load(i)+r.where(active,zero,[&]{return r.arg(3).load(q);}));
                r.arg(6).store(i,r.where(active,r.arg(5).load(i),[&]{return r.arg(5).load(q);}));
            });
            r.when(mode==r.u32(5),[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(3).store(i,r.arg(2).load(i)+r.where(active,zero,[&]{return r.arg(2).load(q);}));
                r.arg(5).store(i,r.arg(4).load(i)+r.where(active,zero,[&]{return r.arg(4).load(q);}));
            });
            r.when(mode==r.u32(6),[&]{
                V len=r.arg(2).load(i)+one,col=r.arg(3).load(i),tail=r.arg(4).load(i);
                V e=r.arg(5).load(i),er=r.arg(1).load(e.u64());
                V parent=choose(er<256,e,er-256);
                V term=tail|(len<<12)|(col<<24);
                V ref=r.arg(1).load(i),base=choose(ref<256,i.u32(),ref-256);
                V cur=r.where((len>32)&((len&one)==zero),base,[&]{
                    V less=len&(len-one),goal=choose(less==zero,len>>1,less);
                    V steps=len-goal,at=i.u32();
                    for(unsigned b=0;b<12;++b)
                        at=r.where((steps&(1u<<b))!=zero,at,[&]{return r.arg(6).load(n*uint64_t(b)+at.u64());});
                    return at;
                });
                V w=i*4;
                r.arg(7).store(w,zero);
                r.arg(7).store(w+1,parent);
                r.arg(7).store(w+2,term);
                r.arg(7).store(w+3,cur);
            });
            r.when(mode==r.u32(7),[&]{
                V target=i<<tiles::IndexedShape::shift;
                auto b=r.loop(std::array{r.u64(0),extra},[](auto x){return x[0]<x[1];},[&](auto x){
                    V mid=(x[0]+x[1])>>1;
                    V take=r.arg(1).load(mid*4).u64()<=target;
                    return std::array{choose(take,mid+1,x[0]),choose(take,x[1],mid)};
                });
                r.arg(2).store(i,b[0].u32());
            });
        });
    }
};

// The input and compact output overlap. Both 32-lane ballots are
// complete before either half can store. A later word only reads
// bytes to the right of the current word's last possible destination.
template<int Phase> void compact(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::OctetRow)/8);
    V slab=rank.slab,a=rank.row;
    V data=slab.as(TY_GI8).addr(slab.load(a)),n=slab.load(a+1),words=slab.load(a+2)>>3;
    V lane=r.lane(),bit=1<<lane,below=bit-1,zero=r.u64(0);
    V first=slab.load(a+4);
    auto result=r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x) {
        V i=x[0]+lane.u64(),j=x[1];
        auto get=[&](V k){return r.where(k<n,r.u32(0).u8(),[&]{return data.load(k);});};
        V p=get(i),q=get(i+32);
        V word=x[0]>>6,mask,lo,hi;
        if constexpr(Phase==2) {
            mask=slab.load(words+word);
            lo=mask.u32();hi=(mask>>32).u32();
        } else {
            lo=unite(choose(p!=0,bit,0));hi=unite(choose(q!=0,bit,0));
            mask=lo.u64()|(hi.u64()<<32);
            r.when(lane==0,[&]{
                slab.store(words+word,mask);
                if constexpr(Phase==1) rank.send(first+(word>>4),word&15,pop(mask));
            });
            if constexpr(Phase==1) return std::array{x[0]+64,j};
        }
        V total;
        if constexpr(Phase==2) {
            V block=x[0]>>10,k=(x[0]>>6)&15;
            V stop=x[1]+rank.read(first+block,k).u64();
            j=stop-pop(mask);
            total=choose((k==15)|(x[0]+64>=n),stop,x[1]);
        }
        V next=j+pop(lo).u64();
        r.when((lo&bit)!=0,[&]{data.store(j+pop(lo&below).u64(),p);});
        r.when((hi&bit)!=0,[&]{data.store(next+pop(hi&below).u64(),q);});
        if constexpr(Phase==0) total=next+pop(hi).u64();
        return std::array{x[0]+64,total};
    });
    if constexpr(Phase!=1) r.when(lane==0,[&]{slab.store(a+3,result[1]);});
}
// One warp per (ordered input span, support depth). A live lane names
// one partial word. Lane zero retains the preceding open word. Distinct
// words are independent and an empty lane contributes no destination.
template<int Phase> void collapse(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::MaskColumn)/8,true);
    V pool=rank.slab.as(TY_GI8),row=rank.slab.addr(rank.row);
    V raw=r.arg(Phase==0?3:5).addr(row.load(0));
    V n=row.load(1),origin=row.load(2),shape=row.load(3);
    V shift=shape&255,form=(shape>>8)&255,channel=shape>>16;
    V dst=pool.addr(row.load(4)).as(TY_GI64),lane=r.lane(),bit=1<<lane;
    auto is=[&](tiles::ClaimSource k){return form==unsigned(k);};
    V two=is(tiles::ClaimSource::Pairs)|is(tiles::ClaimSource::Channel)|
          (is(tiles::ClaimSource::Words)&((origin&63)!=0));
    V zero=r.u64(0),one=r.u64(1),src=raw.as(TY_GI64);
    V length=choose(two,n*2,n);
    auto highest=[](V mask){
        for(unsigned d=1;d<32;d*=2) mask=mask|(mask>>d);
        return (pop(mask)-1)&31;
    };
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
            V head=live&((previous==0)|(Paths::move(key,highest(previous))!=key));
            V heads=unite(choose(head,bit,0)),id;
            if constexpr(Phase==0) id=pop(heads&(bit|(bit-1)));
            else {
                // The tail is itself a head in the next ballot. For rank
                // preparation its nonemptiness and key suffice.
                id=rank.sum_at(head.u32(),rank.origin+row.load(8)+2*(base/31));
                if constexpr(Phase==1) {
                    V key0=Paths::move(key,highest(heads));
                    return std::array{base+31,key0,choose(heads!=0,one,0),size,first};
                }
            }
            for(unsigned d=1;d<32;d*=2) {
                V next=(lane+d)&31;
                V same=(lane+d<32)&(shuffle(id,next)==id);
                bits=bits|choose(same,Paths::move(bits,next),0);
            }
            V last=highest(heads),end=base+31>=length;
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

// One warp owns a source square. An exclusive sum of nonempty row
// capacities locates each claim. At most 35 words per lane and 560
// per half-column, including the row status and two membership masks.
template<int Phase> void indexed_shape(Region& r) {
    Rank32<Phase> a(r,0);
    V p=a.slab.as(TY_GI32),s=a.slab,row=a.row,lane=a.lane;
    auto get=[&](unsigned i){return s.load(row+i);};
    V words=get(0)>>3,hints=get(1)>>2,starts=get(2)>>2,hits=get(3)>>2,counts=get(4)>>2;
    V extent=get(5),width=extent.u32(),height=(extent>>32).u32();
    V corner=get(6),x=corner.u32(),y=(corner>>32).u32();
    V limit=get(7),right=limit.u32(),bottom=(limit>>32).u32();
    V layout=get(8),columns=layout.u32();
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
    V total=p.load(starts+end.u64())-p.load(starts+first.u64());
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
    V block=span_rank(r,slab.addr(slab.load(row+3)>>3),k);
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
