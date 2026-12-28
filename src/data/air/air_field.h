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
inline V prefix16(Region& r,V plane,V index,V valid,V lane) {
    V part=r.where(valid,r.u32(0),[&]{return plane.load(index).convert(TY_I16).u32();});
    return part+choose(lane>=16,shuffle(part,r.u32(15)),0);
}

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

// Stage 1: GIF LZW -> flat index plane using 28.4 KiB on-chip threadgroup SRAM
// (sm0..sm3: 4096-entry dict_meta; sm4..sm6: 3072-entry head4) and 64-bit
// register write-combining with zero per-symbol SIMD shuffles.
inline void decode_frame(Region& r) {
    Rank32<0> a(r,sizeof(tiles::FrameTask)/8,true,32);
    V slab=a.slab,row=a.row,lane=a.lane;
    V s32=slab.as(TY_GI32),s8=slab.as(TY_GI8);
    V raw=r.arg(3);
    V sm0=r.tg_sram_u32("sm0"),sm1=r.tg_sram_u32("sm1");
    V sm2=r.tg_sram_u32("sm2"),sm3=r.tg_sram_u32("sm3");
    V sm4=r.tg_sram_u32("sm4"),sm5=r.tg_sram_u32("sm5"),sm6=r.tg_sram_u32("sm6");
    auto tg_load=[&](V idx) {
        V b=idx>>10,off=idx&1023;
        return r.either(b<2,[&]{
            return r.either(b==0,[&]{return std::array{sm0.load(off)};},
                                 [&]{return std::array{sm1.load(off)};});
        },[&]{
            return r.either(b==2,[&]{return std::array{sm2.load(off)};},
                                 [&]{return std::array{sm3.load(off)};});
        })[0];
    };
    auto tg_store=[&](V idx,V val) {
        V b=idx>>10,off=idx&1023;
        r.when(b==0,[&]{sm0.store(off,val);});
        r.when(b==1,[&]{sm1.store(off,val);});
        r.when(b==2,[&]{sm2.store(off,val);});
        r.when(b==3,[&]{sm3.store(off,val);});
    };

    V data_off=slab.load(row);
    V len_w=slab.load(row+1),len_off=len_w&0xffffffffffULL,num_blocks=(len_w>>40).u32();
    V pal_w=slab.load(row+2),pal_off=pal_w&0xffffffffffffULL,colors_n=(pal_w>>48).u32();
    V scr_off=slab.load(row+3),stat_off=slab.load(row+6);
    V w8=slab.load(row+8),w9=slab.load(row+9),w10=slab.load(row+10),w11=slab.load(row+11);
    V fw=(w8>>32).u32(),fh=w9.u32(),fstart=(w10>>32).u32(),fstop=w11.u32(),flags=(w11>>32).u32();
    V code_bits=flags&255,transparent=(flags>>16)&4095;
    V extent=fw.u64()*fh.u64(),zero64=r.u64(0),zero32=r.u32(0);

    r.when(fstart>=fstop,[&]{
        r.when(lane==0,[&]{
            V st=slab.addr(stat_off>>3);
            st.store(0,zero64);st.store(1,zero64);st.store(2,zero64);
        });
    });
    r.when(fstart<fstop,[&]{
        V pal_rgba=s32.addr(scr_off>>2);
        V spill4=s32.addr((scr_off+1024)>>2);
        V pixels=s8.addr(scr_off+5120);
        V pixels32=s32.addr((scr_off+5120)>>2);
        V pixels64=slab.addr((scr_off+5120)>>3);
        V lengths=s8.addr(len_off);
        auto h4_load=[&](V idx) {
            V b=idx>>10,off=idx&1023;
            return r.either(b<2,[&]{
                return r.either(b==0,[&]{return std::array{sm4.load(off)};},
                                     [&]{return std::array{sm5.load(off)};});
            },[&]{
                return r.either(b==2,[&]{return std::array{sm6.load(off)};},
                                     [&]{return std::array{spill4.load(off)};});
            })[0];
        };
        auto h4_store=[&](V idx,V val) {
            V b=idx>>10,off=idx&1023;
            r.when(b==0,[&]{sm4.store(off,val);});
            r.when(b==1,[&]{sm5.store(off,val);});
            r.when(b==2,[&]{sm6.store(off,val);});
            r.when(b==3,[&]{spill4.store(off,val);});
        };

        r.loop(std::array{zero32},[&](auto x){return x[0]<256;},[&](auto x){
            V k=x[0]+lane;
            V rgba=r.where(k<colors_n,zero32,[&]{
                V p=pal_off+k.u64()*3;
                return r.u32(0xff000000u)|(raw.load(p).u32()<<16)|(raw.load(p+1).u32()<<8)|raw.load(p+2).u32();
            });
            pal_rgba.store(k,rgba);
            return std::array{x[0]+32};
        });

        V em0=r.where(lane==0,zero64,[&]{
            V clear=r.u32(1)<<code_bits,eoi=clear+1,min_bits=code_bits+1;
            V init_brem=r.where(num_blocks>0,zero32,[&]{return lengths.load(0).u32();});
            auto lzw=r.loop(std::array{
                    zero64,init_brem,data_off,zero64,zero32,min_bits,
                    zero32,clear+2,r.u32(4096),zero64,zero32,zero64},
                [&](auto s){return (s[9]<extent)&(s[10]==0);},
                [&](auto s){
                    auto rf=r.loop(std::array{s[0],s[1],s[2],s[3],s[4],zero32},
                        [&](auto q){return (q[4]<s[5])&(q[5]==0);},
                        [&](auto q){
                            return r.either(q[1]==0,[&]{
                                V more=q[0]+1<num_blocks.u64();
                                V nb=choose(more,q[0]+1,q[0]);
                                V nr=r.where(more,zero32,[&]{return lengths.load(nb).u32();});
                                return std::array{nb,nr,q[2]+more.u64(),q[3],q[4],choose(more,zero32,r.u32(1))};
                            },[&]{
                                return r.either((q[1]>=4)&(q[4]<=32),[&]{
                                    V b0=raw.load(q[2]).u64(),b1=raw.load(q[2]+1).u64(),
                                      b2=raw.load(q[2]+2).u64(),b3=raw.load(q[2]+3).u64();
                                    V w32=b0|(b1<<8)|(b2<<16)|(b3<<24);
                                    return std::array{q[0],q[1]-4,q[2]+4,q[3]|(w32<<q[4].u64()),q[4]+32,zero32};
                                },[&]{
                                    V byte=raw.load(q[2]).u64();
                                    return std::array{q[0],q[1]-1,q[2]+1,q[3]|(byte<<q[4].u64()),q[4]+8,zero32};
                                });
                            });
                        });
                    V has_sym=rf[4]>=s[5];
                    V sym=rf[3].u32()&((r.u32(1)<<s[5])-1);
                    V nbits=choose(has_sym,rf[3]>>s[5].u64(),rf[3]);
                    V nhave=choose(has_sym,rf[4]-s[5],rf[4]);
                    V is_clear=has_sym&(sym==clear);
                    V bad_sym=(rf[4]<s[5])|(sym==eoi)|(sym>=clear+2+s[6])|
                              ((sym>=clear)&((s[8]>=4096)|(sym>s[7])|(sym>=4096)));
                    return r.either(is_clear,[&]{
                        return std::array{rf[0],rf[1],rf[2],nbits,nhave,min_bits,
                                          zero32,clear+2,r.u32(4096),s[9],zero32,s[11]};
                    },[&]{
                        return r.either(bad_sym,[&]{
                            return std::array{rf[0],rf[1],rf[2],nbits,nhave,s[5],
                                              s[6],s[7],s[8],s[9],r.u32(1),s[11]};
                        },[&]{
                            V prev=s[8],next_c=s[7],em=s[9],acc=s[11];
                            V can_add=(prev<4096)&(next_c<4096);
                            V pm=r.where((prev<4096)&(prev>=clear),zero32,[&]{return tg_load(prev);});
                            V prev_bh=choose(prev<clear,prev,pm&4095);
                            V prev_len=choose(prev<clear,r.u32(1),((pm>>12)&4095)+1);
                            V prev_first=choose(prev<clear,prev,pm>>24);
                            V sm=r.where((sym>=clear)&(sym!=next_c),zero32,[&]{return tg_load(sym);});
                            V fb=choose(sym<clear,sym,choose(sym==next_c,prev_first,sm>>24));
                            V sym_len=choose(sym<clear,r.u32(1),choose(sym==next_c,prev_len+1,((sm>>12)&4095)+1));
                            V added_h4=r.where(can_add,zero32,[&]{
                                V rem4=prev_len&3;
                                V new_bh=choose(rem4==0,prev,prev_bh);
                                V prev_h4=r.where(rem4!=0,zero32,[&]{
                                    return choose(prev<clear,prev,h4_load(prev));
                                });
                                V new_h4=choose(rem4==0,fb,prev_h4|(fb<<(rem4*8)));
                                tg_store(next_c,new_bh|(prev_len<<12)|(prev_first<<24));
                                h4_store(next_c,new_h4);
                                return new_h4;
                            });
                            V nem=min(extent,em+sym_len.u64());
                            V next_acc=r.either((sym_len<=4)&(em+sym_len.u64()<=extent),[&]{
                                V w32=choose(sym<clear,sym,choose(sym==next_c,added_h4,
                                      r.where(sym>=clear,zero32,[&]{return h4_load(sym);})));
                                V acnt=(em&7).u32();
                                V lo64=acc|(w32.u64()<<(acnt*8).u64());
                                V ncnt=acnt+sym_len;
                                return r.either(ncnt>=8,[&]{
                                    pixels64.store(em>>3,lo64);
                                    return std::array{w32.u64()>>((r.u32(8)-acnt)*8).u64()};
                                },[&]{
                                    return std::array{lo64};
                                });
                            },[&]{
                                V acnt=(em&7).u32(),abase=em&~uint64_t(7);
                                r.loop(std::array{zero32},[&](auto u){return u[0]<acnt;},[&](auto u){
                                    pixels.store(abase+u[0].u64(),(acc>>(u[0]*8).u64()).u8());
                                    return std::array{u[0]+1};
                                });
                                r.loop(std::array{sym_len,sym},
                                    [&](auto w){return w[0]>0;},
                                    [&](auto w){
                                        V rem=w[0],cur=w[1];
                                        V chunk=((rem-1)&3)+1;
                                        V h4=choose(cur<clear,cur,h4_load(cur));
                                        V nxt=r.where(rem>chunk,zero32,[&]{return tg_load(cur)&4095;});
                                        V pos=em+(rem-chunk).u64();
                                        r.either((chunk==4)&((pos&3)==0)&(pos+4<=extent),[&]{
                                            pixels32.store(pos>>2,h4);
                                            return std::array{zero32};
                                        },[&]{
                                            r.loop(std::array{zero32},[&](auto u){return u[0]<chunk;},[&](auto u){
                                                V p=pos+u[0].u64();
                                                r.when(p<extent,[&]{pixels.store(p,(h4>>(u[0]*8)).u8());});
                                                return std::array{u[0]+1};
                                            });
                                            return std::array{zero32};
                                        });
                                        return std::array{rem-chunk,nxt};
                                    });
                                V tcnt=(nem&7).u32();
                                V re_acc=r.where(tcnt>0,zero64,[&]{
                                    return pixels64.load(nem>>3)&((r.u64(1)<<(tcnt*8).u64())-1);
                                });
                                return std::array{re_acc};
                            })[0];
                            V nepoch=s[6]+1;
                            V step_lim=max(r.u32(2),tiles::width_change(s[5],clear));
                            V grow=(s[5]<12)&(nepoch>=step_lim);
                            return std::array{rf[0],rf[1],rf[2],nbits,nhave,s[5]+grow.u32(),
                                              nepoch,next_c+can_add.u32(),sym,nem,zero32,next_acc};
                        });
                    });
                });
            V ed=lzw[9],facc=lzw[11];
            V fcnt=(ed&7).u32(),fbase=ed&~uint64_t(7);
            r.loop(std::array{zero32},[&](auto u){return u[0]<fcnt;},[&](auto u){
                pixels.store(fbase+u[0].u64(),(facc>>(u[0]*8).u64()).u8());
                return std::array{u[0]+1};
            });
            return ed;
        });
        V em_done=shuffle64(em0,r.u32(0));
        V bad_lzw=choose(em_done<extent,r.u32(1),zero32);
        V comp_rows=(em_done/fw.u64()).u32();
        V valid_pix=comp_rows.u64()*fw.u64();
        V skip_total=r.where(transparent<256,zero64,[&]{
            auto vec=r.loop(std::array{zero64,zero64},
                [&](auto q){return q[0]+128<=valid_pix;},
                [&](auto q){
                    V w=pixels32.load((q[0]>>2)+lane.u64());
                    V c4=((w&255)==transparent).u32()+(((w>>8)&255)==transparent).u32()+
                         (((w>>16)&255)==transparent).u32()+((w>>24)==transparent).u32();
                    return std::array{q[0]+128,q[1]+simd_sum(c4).u64()};
                });
            return r.loop(vec,[&](auto q){return q[0]<valid_pix;},[&](auto q){
                V k=q[0]+lane.u64();
                V hit=r.where(k<valid_pix,zero32,[&]{return (pixels.load(k).u32()==transparent).u32();});
                return std::array{q[0]+32,q[1]+simd_sum(hit).u64()};
            })[1];
        });
        r.when(lane==0,[&]{
            V st=slab.addr(stat_off>>3);
            st.store(0,skip_total);
            st.store(1,comp_rows.u64());
            st.store(2,bad_lzw.u64());
        });
    });
}

// Stage 2: Massively parallel 32x32 tile RLE & FrameClaim builder (1 warp per (frame, tile)).
inline void paint_tiles(Region& r) {
    Rank32<0> a(r,sizeof(tiles::PaintTileTask)/8);
    V slab=a.slab,pr=a.row,lane=a.lane;
    V s32=slab.as(TY_GI32),s8=slab.as(TY_GI8);
    V ft=slab.load(pr)>>3;
    V tidx=slab.load(pr+1).u32();
    V pal_w=slab.load(ft+2),colors_n=(pal_w>>48).u32();
    V scr_off=slab.load(ft+3),clm_off=slab.load(ft+4),pool_off=slab.load(ft+5),stat_off=slab.load(ft+6);
    V w7=slab.load(ft+7),w8=slab.load(ft+8),w9=slab.load(ft+9),w10=slab.load(ft+10),w11=slab.load(ft+11);
    V tick=w7.u32(),fx=(w7>>32).u32(),fy=w8.u32(),fw=(w8>>32).u32();
    V fh=w9.u32(),fright=(w9>>32).u32(),fbottom=w10.u32(),fstart=(w10>>32).u32(),flags=(w11>>32).u32();
    V dispose=(flags>>8)&255,transparent=(flags>>16)&4095,interlaced=(flags>>28)!=0;
    V zero32=r.u32(0),zero64=r.u64(0);

    V pal_rgba=s32.addr(scr_off>>2);
    V pixels=s8.addr(scr_off+5120);
    V comp_rows=s32.load((stat_off>>2)+2);
    V lzw_bad=s32.load((stat_off>>2)+4);

    V lo=fx>>5,hi=(fright+31)>>5,cols=hi-lo;
    V sr=fstart+tidx/cols,col=lo+tidx%cols;
    V py_lo=max(fy,sr*32),py_hi=min(fbottom,(sr+1)*32);
    V px=col*32+lane,in_span=(px>=fx)&(px<fright);
    V p0=(fh+7)>>3,p1=p0+((fh+3)>>3),p2=p1+((fh+1)>>2);
    auto scanline_of=[&](V py) {
        V rel=py-fy;
        V il=choose((rel&7)==0,rel>>3,
             choose((rel&7)==4,p0+(rel>>3),
             choose((rel&3)==2,p1+(rel>>2),p2+(rel>>1))));
        return choose(interlaced,il,rel);
    };

    auto pa=r.loop(std::array{py_lo,zero32,zero32,zero32,zero32,zero32},
        [&](auto x){return x[0]<py_hi;},
        [&](auto x){
            V py=x[0],l=scanline_of(py);
            auto step=r.where(l<comp_rows,std::array{x[1],x[2],x[3],x[4],x[5]},[&]{
                V c=r.where(in_span,transparent,[&]{
                    return pixels.load(l.u64()*fw.u64()+(px-fx).u64()).u32();
                });
                V opaque=in_span&(c!=transparent);
                V draw=unite(choose(opaque,1<<lane,0));
                return r.where(draw!=0,std::array{x[1],x[2],x[3],x[4],x[5]},[&]{
                    V prev_c=shuffle(c,(lane-1)&31);
                    V prev_op=(draw&(1<<((lane-1)&31)))!=0;
                    V is_head=opaque&((lane==0)|(prev_op==0)|(c!=prev_c));
                    V heads=unite(choose(is_head,1<<lane,0));
                    V pal_n=pop(heads);
                    V rgba=r.where(is_head,r.u32(1),[&]{return pal_rgba.load(c&255);});
                    V rbad=unite(choose(is_head&((c>=colors_n)|(rgba==0)),r.u32(2),0));
                    return std::array{x[1]|(r.u32(1)<<(py&31)),x[2]+pop(draw),
                                      x[3]+pal_n,x[4]+2+pal_n,x[5]|rbad};
                });
            });
            return std::array{py+1,step[0],step[1],step[2],step[3],step[4]};
        });

    V rmask=pa[1],sites=pa[2],truns=pa[3],pwords=pa[4],bad_acc=pa[5];
    r.when((lane==0)&(bad_acc!=0),[&]{atomic_or_u32(s32.addr((stat_off>>2)+4),bad_acc);});

    V offs_b=r.where(rmask!=0,zero64,[&]{
        V k=pop(rmask);
        V aligned_w=(pwords+1)&~uint32_t(1);
        V need_u32=aligned_w+k*2;
        V b0=r.where(lane==0,zero32,[&]{
            return atomic_add_u32(s32.addr((stat_off>>2)+3),need_u32);
        });
        V base_u32=shuffle(b0,r.u32(0));
        V ob=pool_off+(base_u32+aligned_w).u64()*4;
        r.loop(std::array{rmask,base_u32,zero32},
            [&](auto x){return x[0]!=0;},
            [&](auto x){
                V m=x[0],cur_u32=x[1],ord=x[2];
                V lsb=m&(zero32-m);
                V sy=pop(lsb-1);
                V py=sr*32+sy,l=scanline_of(py);
                V c=r.where(in_span,transparent,[&]{
                    return pixels.load(l.u64()*fw.u64()+(px-fx).u64()).u32();
                });
                V opaque=in_span&(c!=transparent);
                V draw=unite(choose(opaque,1<<lane,0));
                V prev_c=shuffle(c,(lane-1)&31);
                V prev_op=(draw&(1<<((lane-1)&31)))!=0;
                V is_head=opaque&((lane==0)|(prev_op==0)|(c!=prev_c));
                V heads=unite(choose(is_head,1<<lane,0));
                V pal_n=pop(heads);
                V rgba=r.where(is_head,r.u32(1),[&]{return pal_rgba.load(c&255);});
                V rec_base=(pool_off>>2)+cur_u32.u64();
                r.when(lane==0,[&]{
                    s32.store(rec_base,draw);
                    s32.store(rec_base+1,heads);
                    slab.store((ob>>3)+ord.u64(),pool_off+cur_u32.u64()*4);
                });
                r.when(is_head,[&]{
                    s32.store(rec_base+2+pop(heads&below(lane)).u64(),rgba);
                });
                return std::array{m^lsb,cur_u32+2+pal_n,ord+1};
            });
        return ob;
    });

    r.when(lane==0,[&]{
        V cl=slab.addr((clm_off>>3)+tidx.u64()*4);
        cl.store(0,offs_b);
        cl.store(1,tick.u64()|(rmask.u64()<<32));
        cl.store(2,sites.u64()|(truns.u64()<<32));
        cl.store(3,dispose.u64()|((lzw_bad|bad_acc).u64()<<32));
    });
}

// Promoted LowPoint packing across coarse 32x32 parent tiles (modes 0, 1, 2).
inline void promote_step(Region& r) {
    r.init({TY_GI64,TY_GI32,TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GI32},1);
    V cfg=r.arg(0),mode=cfg.load(0),n=cfg.load(1),i=r.gid().u64()+cfg.load(4);
    r.when(i<n,[&]{
        r.when(mode==0,[&]{
            V lp=r.arg(1),out=r.arg(3);
            V tick=lp.load(i*3).u64(),ps=lp.load(i*3+1).u64(),col=lp.load(i*3+2).u64();
            V key=((ps>>10)<<42)|(tick<<10)|(ps&1023);
            out.store(i*2,key);
            out.store(i*2+1,col);
        });
        r.when(mode==1,[&]{
            V keys=r.arg(2),cflags=r.arg(3),lflags=r.arg(4);
            V k=keys.load(i*2);
            V prev=r.where(i>0,r.u64(UINT64_MAX),[&]{return keys.load((i-1)*2);});
            cflags.store(i,((i==0)|((prev>>10)!=(k>>10))).u64());
            lflags.store(i,((i==0)|((prev>>5)!=(k>>5))).u64());
        });
        r.when(mode==2,[&]{
            V idx_base=cfg.load(2),words_base=cfg.load(3);
            V claims_out=r.arg(1).as(TY_GI64);
            V keys=r.arg(2),cranks=r.arg(3),lranks=r.arg(4);
            V words=r.arg(5),bounds=r.arg(6);
            V k=keys.load(i*2);
            V prev=r.where(i>0,r.u64(UINT64_MAX),[&]{return keys.load((i-1)*2);});
            V is_lhead=(i==0)|((prev>>5)!=(k>>5));
            V is_chead=(i==0)|((prev>>10)!=(k>>10));
            r.when(is_lhead,[&]{
                V li=lranks.load(i),wi=2*li+i,pt_line=k>>5;
                auto ln=r.loop(std::array{i,r.u32(0)},
                    [&](auto x){return (x[0]<n)&((keys.load(min(x[0],n-1)*2)>>5)==pt_line);},
                    [&](auto x){
                        V kv=keys.load(x[0]*2),cv=keys.load(x[0]*2+1).u32();
                        V bit=r.u32(1)<<(kv.u32()&31);
                        words.store(wi+2+(x[0]-i),cv);
                        return std::array{x[0]+1,x[1]|bit};
                    });
                words.store(wi,ln[1]);
                words.store(wi+1,ln[1]);
                claims_out.store(cranks.load(n)*4+li,words_base+wi*4);
            });
            r.when(is_chead,[&]{
                V ci=cranks.load(i),l0=lranks.load(i),pt_tick=k>>10;
                V pid=(k>>42).u32(),tick=((k>>10)&0xffffffffu).u32();
                auto cl=r.loop(std::array{i,r.u32(0)},
                    [&](auto x){return (x[0]<n)&((keys.load(min(x[0],n-1)*2)>>10)==pt_tick);},
                    [&](auto x){
                        V y=((keys.load(x[0]*2)>>5)&31).u32();
                        return std::array{x[0]+1,x[1]|(r.u32(1)<<y)};
                    });
                V npts=(cl[0]-i).u32();
                V dst=claims_out.addr(ci*4);
                dst.store(0,idx_base+l0*8);
                dst.store(1,tick.u64()|(cl[1].u64()<<32));
                dst.store(2,npts.u64()|(pid.u64()<<32));
                dst.store(3,r.u64(0));
                V new_p=(i==0)|((prev>>42).u32()!=pid);
                V end_p=(cl[0]>=n)|((keys.load(min(cl[0],n-1)*2)>>42).u32()!=pid);
                r.when(new_p,[&]{bounds.store(pid*2,ci.u32());});
                r.when(end_p,[&]{bounds.store(pid*2+1,(ci+1).u32());});
            });
        });
    });
}

// One lane binds a time step of one occupied strip. All rank queries
// are relative to the time step's own directory, including interlace.
template<int Phase> void bind_strip(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::StripMap)/8);
    V slab=rank.slab,p=slab.as(TY_GI32),lane=rank.lane,row=rank.row;
    V epochs=slab.load(row)>>3,steps=slab.load(row+1)>>3;
    V runs=slab.load(row+2)>>3,summary=slab.load(row+3)>>3;
    V restore=slab.load(row+4),shape=slab.load(row+5);
    V bit=shape.u32(),count=(shape>>32).u32()&65535;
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
    auto a=r.loop(std::array{lane,r.u32(0),r.u32(0),r.u32(0)},[&](auto t){return t[0]<count;},[&](auto t){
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
        V rbit=((restore>>j)&1)!=0;
        V chg=pop(draw)+choose(t[0]+1<count,pop(clear|choose(rbit,draw,0)),0);
        return std::array{t[0]+32,t[1]|draw|clear,t[2]|cuts,t[3]+chg};
    });
    V occupied=unite(a[1]),boundary=unite(a[2]),changes=simd_sum(a[3]);
    r.when(lane==0,[&]{
        slab.store(summary,occupied.u64()|(boundary.u64()<<32));
        slab.store(summary+1,changes.u64());
    });
}

inline void incidence(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V tasks=r.arg(2),slab=r.arg(2),k=packed_row(r,r.gid()>>5,3);
    V first=tasks.load(k)>>3,out=tasks.load(k+1)>>3,shape=tasks.load(k+2);
    V n=(shape>>32).u32()&65535,starts=shape.u32(),lane=r.lane(),bit=1<<lane;
    V a=r.where(lane<n,r.u64(0),[&]{return slab.load(first+lane.u64());});
    V b=r.where(lane+32<n,r.u64(0),[&]{return slab.load(first+lane.u64()+32);});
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

template<bool Gather> void bit_columns(Region& r) {
    init_phased<Gather?1:2>(r);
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
        V combined;
        if constexpr(Phase!=0) {
            combined=rank.sum((carry!=0).u32()|((visible!=0).u32()<<6));
            if constexpr(Phase==1) return;
        }
        auto emit=[&](V dest,V source,V vis,unsigned shift) {
            V retain=source!=0;
            V active=unite(choose(retain,span,0)),starts=unite(choose(retain,bit,0));
            V x=assignment(source,vis,r.u32(0));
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

template<int Phase> void support(Region& r) {
    init_phased<Phase>(r);
    V slab=r.arg(2),pixels=slab.as(TY_GI32);
    V pitch,column,plane;
    constexpr unsigned words=sizeof(tiles::Support)/8;
    V i=r.gid()>>4,row=phased_row<Phase>(r,i,words);
    if constexpr(Phase!=0) {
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

template<int Phase> void lift_layout(Region& r) {
    init_phased<Phase>(r);
    V slab=r.arg(2),column,plane,pitch;
    constexpr unsigned words=sizeof(tiles::LiftLayout)/8;
    V i=r.gid()>>5,row=phased_row<Phase>(r,i,words);
    if constexpr(Phase!=0) {
        column=r.arg(1).load(span_rank(r,i)*2+1)+(slab.load(row+7)>>32);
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
                if constexpr(Phase==2) scan=prefix16(r,plane,index,valid,lane);
                else scan=exclusive(counts[c])+counts[c];
                rank[c]=x[1+c]+scan-counts[c];
                x[1+c]=x[1+c]+shuffle(scan,min(n-x[0]-1,r.u32(31)));
            }
        }
        if constexpr(Phase!=1) r.when(valid,[&]{
            V k=pop(direct&((r.u64(1)<<t)-1));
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

template<int Phase> struct Clock {
    Region& r;
    V row,slab,lane,pitch,surface,column;
    Clock(Region& r):r(r) {
        init_phased<Phase>(r);
        slab=r.arg(2);lane=r.lane();
        constexpr auto stride=sizeof(tiles::ClockRow)/8;
        V i=r.gid()>>5;
        row=phased_row<Phase>(r,i,stride);
        if constexpr(Phase==0) column=r.u64(0);
        else {
            column=r.arg(1).load(span_rank(r,i)*2+1)+read(17);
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
            return prefix16(r,surface,k,valid,lane);
        }
    }
    V last(V m,V value,V prior) {
        return choose(m!=0,shuffle(value,highest_lane(m)),prior);
    }
    V sum(V x){return simd_sum(x);}
};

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
                        auto sup=r.loop(std::array{i,nil},[&](auto b){
                            V tick=slab.load(points+2*min(b[0],n-1)).u32();
                            return (b[0]<n)&(tick<limit);
                        },[&](auto b){
                            V mask=slab.load(points+2*b[0]+1).u32()&65535;
                            return std::array{b[0]+1,b[1]|mask};
                        });
                        V count=sup[0]-i,mask=sup[1],slot=j+y[0].u64();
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

template<int Phase> void compact(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::OctetRow)/8);
    V slab=rank.slab,a=rank.row;
    V data=slab.as(TY_GI8).addr(slab.load(a)),n=slab.load(a+1),words=slab.load(a+2)>>3;
    V lane=r.lane(),bit=1<<lane,below_m=bit-1,zero=r.u64(0);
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
        r.when((lo&bit)!=0,[&]{data.store(j+pop(lo&below_m).u64(),p);});
        r.when((hi&bit)!=0,[&]{data.store(next+pop(hi&below_m).u64(),q);});
        if constexpr(Phase==0) total=next+pop(hi).u64();
        return std::array{x[0]+64,total};
    });
    if constexpr(Phase!=1) r.when(lane==0,[&]{slab.store(a+3,result[1]);});
}

// Flat layer packing over RankRowFlat -> RankItem -> contiguous layer slices.
inline void result_index(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GI32,TY_GI64,TY_GI64},5);
    V cfg=r.arg(0),n_rows=cfg.load(0),gn=cfg.load(1),mode=cfg.load(2);
    V i=r.gid().u64()+cfg.load(4);
    r.when(i<n_rows,[&]{
        V slab=r.arg(1),rows=r.arg(2),pos=r.arg(3),gid_tbl=r.arg(4),offs=r.arg(5),items=r.arg(6);
        V base=rows.load(i*3),res_off=rows.load(i*3+1)>>3,meta=rows.load(i*3+2);
        V d=meta.u32(),cnt=(meta>>32).u32();
        V start_out=choose(mode!=0,offs.load(i),r.u64(0));
        auto st=r.loop(std::array{r.u32(0),r.u64(0)},[&](auto x){return x[0]<cnt;},[&](auto x){
            V addr=slab.load(res_off+x[0].u64()*2);
            V info=slab.load(res_off+x[0].u64()*2+1);
            V live=addr!=0;
            r.when((mode!=0)&live,[&]{
                V t=info.u32(),air_b=(info>>32).u32();
                V k=r.where(t!=0,r.u32(0),[&]{return pos.load(t)+1;});
                V g=gid_tbl.load(d.u64()*gn+k.u64());
                V at=(start_out+x[1])*3;
                items.store(at,g.u64()|(air_b.u64()<<32));
                items.store(at+1,base);
                items.store(at+2,addr);
            });
            return std::array{x[0]+1,x[1]+live.u64()};
        });
        r.when(mode==0,[&]{offs.store(i,st[1]);});
    });
}

inline void group_bounds(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI32,TY_GI32},2);
    V cfg=r.arg(0),n=cfg.load(0),i=r.gid().u64()+cfg.load(4);
    r.when(i<n,[&]{
        V items=r.arg(1),glo=r.arg(2),ghi=r.arg(3);
        V g=items.load(i*3).u32();
        V first=(i==0)|(items.load(max(i,r.u64(1))*3-3).u32()!=g);
        V last=(i+1==n)|(items.load(min(i+1,n-1)*3).u32()!=g);
        r.when(first,[&]{glo.store(g,i.u32());});
        r.when(last,[&]{ghi.store(g,(i+1).u32());});
    });
}

inline void channel_count(Region& r) {
    r.init({TY_GI64,TY_GI8,TY_GI64,TY_GI32,TY_GI32,TY_GI64,TY_GI64,TY_GI64},5);
    V cfg=r.arg(0),total_ch=cfg.load(0),idx=(r.gid().u64()+cfg.load(4))>>5,lane=r.lane();
    r.when(idx<total_ch,[&]{
        V slab=r.arg(1),items=r.arg(2),glo=r.arg(3),ghi=r.arg(4);
        V poffs=r.arg(5),doffs=r.arg(6),eoffs=r.arg(7);
        V g=idx>>2,c=(idx&3).u32();
        V lo=glo.load(g).u64(),hi=ghi.load(g).u64();
        auto sums=r.loop(std::array{lo,r.u64(0),r.u64(0),r.u64(0),r.u64(0)},
            [&](auto x){return x[0]<hi;},
            [&](auto x){
                V j=x[0]+lane.u64(),valid=j<hi;
                auto vals=r.where(valid,std::array{r.u32(0),r.u32(0),r.u32(0),r.u32(0)},[&]{
                    V w0=items.load(j*3),woff=items.load(j*3+2);
                    V rw=slab.addr(woff);
                    V m=rw.as(TY_GI16).load(c).u32();
                    V ex=rw.load(r.u32(8)+c).u32();
                    return std::array{(m!=0).u32(),pop(m),choose(m!=0,ex,0),(w0>>32).u32()};
                });
                return std::array{x[0]+32,
                    x[1]+simd_sum(vals[0]).u64(),
                    x[2]+simd_sum(vals[1]).u64(),
                    x[3]+simd_sum(vals[2]).u64(),
                    x[4]+simd_sum(vals[3]).u64()};
            });
        r.when(lane==0,[&]{
            poffs.store(idx,sums[1]);
            doffs.store(idx,sums[2]);
            eoffs.store(idx,sums[3]);
            r.when(c==0,[&]{eoffs.store(total_ch+1+g,sums[4]);});
        });
    });
}

inline void channel_pack(Region& r) {
    r.init({TY_GI64,TY_GI8,TY_GI64,TY_GI32,TY_GI64,TY_GI64,TY_GI8,TY_GI8},5);
    V cfg=r.arg(0),total_ch=cfg.load(0),num_g=total_ch>>2;
    V idx=(r.gid().u64()+cfg.load(4))>>5,lane=r.lane();
    r.when(idx<total_ch,[&]{
        V slab=r.arg(1),items=r.arg(2),bounds=r.arg(3),meta=r.arg(4);
        V pairs=r.arg(5),digits=r.arg(6),carry=r.arg(7);
        V g=idx>>2,c=(idx&3).u32();
        V lo=bounds.load(g*2).u64(),hi=bounds.load(g*2+1).u64();
        V site_base=meta.load(g*2)+c.u64()*meta.load(g*2+1);
        V p_tbl=meta.addr(num_g*2);
        V d_tbl=p_tbl.addr(total_ch+1);
        V e_tbl=d_tbl.addr(total_ch+1);
        V p0=p_tbl.load(idx),d0=d_tbl.load(idx),e0=e_tbl.load(idx);
        r.loop(std::array{lo,p0,d0,e0},[&](auto x){return x[0]<hi;},[&](auto x){
            V j=x[0]+lane.u64(),valid=j<hi;
            auto info=r.where(valid,std::array{r.u64(0),r.u64(0),r.u32(0),r.u32(0),r.u64(0)},[&]{
                V ibase=items.load(j*3+1),woff=items.load(j*3+2);
                V rw=slab.addr(woff),rw16=rw.as(TY_GI16);
                V m=rw16.load(c).u32();
                V ex=choose(m!=0,rw.load(r.u32(8)+c).u32(),0);
                V choff=r.u64(12);
                for(unsigned q=0;q<3;++q) {
                    V mq=rw16.load(q).u32(),eq=rw.load(8+q).u32();
                    choff=choff+choose(c>q,(pop(mq)+eq).u64(),0);
                }
                return std::array{ibase,woff+choff,m,ex,pop(m).u64()};
            });
            V m=info[2],ex=info[3],dn=info[4].u32();
            V has=valid&(m!=0);
            V prk=exclusive(has.u32()),drk=exclusive(dn),erk=exclusive(ex);
            r.when(has,[&]{
                V pat=(x[1]+prk.u64())*2;
                pairs.store(pat,site_base+info[0]);
                pairs.store(pat+1,m.u64());
                V pay=slab.addr(info[1]);
                V dat=x[2]+drk.u64();
                r.loop(std::array{r.u32(0)},[&](auto k){return k[0]<dn;},[&](auto k){
                    digits.store(dat+k[0].u64(),pay.load(k[0].u64()));
                    return std::array{k[0]+1};
                });
                V eat=x[3]+erk.u64();
                r.loop(std::array{r.u32(0)},[&](auto k){return k[0]<ex;},[&](auto k){
                    carry.store(eat+k[0].u64(),pay.load(dn.u64()+k[0].u64()));
                    return std::array{k[0]+1};
                });
            });
            return std::array{x[0]+32,
                x[1]+simd_sum(has.u32()).u64(),
                x[2]+simd_sum(dn).u64(),
                x[3]+simd_sum(ex).u64()};
        });
    });
}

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
