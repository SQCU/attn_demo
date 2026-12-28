// GIF89a front end. Descriptors share indexed palettes and borrow compressed
// sub-block views. An opaque run writes a local paint claim, a transparent run
// advances only the source ordinal. No index plane is allocated.
#pragma once
#include "field_geometry.h"
#include "../tile_cohort.h"

namespace cca::field::program {
constexpr U32 transparent_white=0x00ffffffu;
inline U32 le(const U8* p) {return load_le16(p);}
struct Palette {
    const U8* base;
    U32 count;
    U32 at(U32 i) const {
        const auto* p=base+3*i;
        return 0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
    }
};
struct Reader {
    Bytes bytes;
    auto take(Size count) {
        if(count>bytes.size()) throw std::invalid_argument("short indexed source");
        auto* p=bytes.data();
        bytes=bytes.subspan(count);
        return p;
    }
    U32 byte() {return *take(1);}
    Palette table(U32 flags) {
        if(!(flags&128)) return {};
        auto n=2u<<(flags&7);
        return {take(3*n),n};
    }
    void skip() {while(auto n=byte()) take(n);}
};

struct Frame;
struct Slice;
// One row is final on crossing a spatial tile or a source scanline.
// The header is followed by a start mask and exactly popcount(starts)
// colours. Frame order, including interlace, never revisits this row.
template<bool Low> inline void project_row(const Pages& slab,mesh_tile view,mesh_tile) {
    const auto& a=*tiles::row<RowProjection>(slab,view,0);
    auto* base=slab.data();
    if constexpr(Low) {
        auto* output=reinterpret_cast<U32*>(base+a.destination);
        auto* in=reinterpret_cast<const U32*>(base+a.source);
        U32 mask=0;
        for(U32 i=0;i<a.count;++i) mask|=1u<<(in[3*i+1]&31);
        output[0]=output[1]=mask;
        for(U32 i=0;i<a.count;++i) {
            auto bit=1u<<(in[3*i+1]&31);
            output[2+std::popcount(mask&(bit-1))]=in[3*i+2];
        }
    } else {
        auto* offsets=reinterpret_cast<U64*>(base+a.source);
        PaintCounts counts{};
        U64 slot[side];
        for(U32 j=0;j<a.count;++j) {
            auto* p=reinterpret_cast<const U32*>(base+offsets[j]);
            counts.invalid|=p[0]>>31;
            counts.runs+=(p[0]>>8)&127;
            if(p[1]) {
                counts.sites+=std::popcount(p[1]);
                U32 y=p[0]&31;
                slot[y]=offsets[j]+4;
                counts.rows|=1u<<y;
            }
        }
        U32 i=0;
        for(auto m=counts.rows;m;m&=m-1) offsets[i++]=slot[std::countr_zero(m)];
        *reinterpret_cast<PaintCounts*>(base+a.destination)=counts;
    }
}
template<bool Low,class Done>
inline void project_rows(Worker& w,RowProjection* rows,Size n,Size lanes,Done done) {
    if(!n) {done(w);return;}
    auto v=borrow(w.team->pages(),rows,n,sizeof(RowProjection)/8,8,TILE_I64);
    RowPool::offer(w,Low?Kernel::Promote:Kernel::PaintIndex,project_row<Low>,v,
                   lanes,sizeof(RowProjection)*n+24*lanes,12*lanes,done);
}

struct Paint {
    Paint* neighbour;
    Slice* owner;
    const Frame* source;
    PaintCounts counts;
    U64* offsets;
};

struct Slice {
    Size readers;
    Arena pages;
    // Lookup is private to a single descriptor and expires with its
    // expansion. Only the linked occupied claims cross that boundary.
    Paint** lookup;
};
struct Frame {
    Frame* next;
    Palette colors;
    const Port* payload;
    List<U8> lengths;
    Size data;
    Size encoded;
    Arena grammar;
    Slice* slices;
    U32 tick,x,y,width,height,right,bottom,start,stop;
    U32 code_bits,dispose,delay,transparent;
    bool interlaced;
    U64 skipped,runs;

    Paint* activate(Worker& w,U32 col,U32 row) {
        auto& s=slices[row-start];
        if(!s.lookup) s.lookup=zeros<Paint*>(grammar,ceil_div(right,side)-x/side);
        auto*& cell=s.lookup[col-x/side];
        if(!cell) {
            s.pages.enter(w.output);
            cell=s.pages.make<Paint>();
            cell->source=this;
            cell->owner=&s;++s.readers;
        }
        return cell;
    }
    U32 outside(U32 background) const {return transparent<256?transparent_white:background;}
    template<class Submit> void read(Worker& w,CodeWindow* packet,Submit submit);
    template<class Submit> void map(Worker& w,const CodeWindow& packet,Submit submit);
    template<class Submit> void project(Worker& w,const PhraseTable& p,Submit submit);
    template<class Submit> void expand_present(Worker& w,Submit submit);
};

struct Source {
    Frame* head;
    Frame** frame;
    U32 width,height,background,loops,size;
    U64 indices;
    void parse_view(Worker& w,Bytes input) {
        auto& a=w.output;
        auto view=borrow(w.team->pages(),input.data(),input.size(),1,1,TILE_U8);
        auto* port=a.make<Port>(bind_port(w,view,input.data()));
        Reader r{input};
        auto* file=r.take(13);
        if(std::memcmp(file,"GIF",3)) throw std::invalid_argument("expected indexed GIF stream");
        width=le(file+6);height=le(file+8);
        if(!width || !height) throw std::invalid_argument("empty canvas");
        const auto global=r.table(file[10]);
        background=file[11]<global.count?global.at(file[11]):transparent_white;
        U32 transparent=256,dispose=0,delay=0;
        auto** link=&head;
        for(;;) {
            auto label=r.byte();
            if(label==0x3b) break;
            if(label==0x21) {
                U32 tag=r.byte(),length=r.byte();
                const auto* data=r.take(length);
                if(tag==1) {transparent=256;dispose=delay=0;}
                if(tag==0xf9 && length==4) {
                    transparent=(data[0]&1)?data[3]:256;
                    dispose=(data[0]>>2)&7;delay=le(data+1);
                }
                if(tag==0xff && length==11 && (!std::memcmp(data,"NETSCAPE2.0",11)
                          || !std::memcmp(data,"ANIMEXTS1.0",11))) {
                    length=r.byte();auto* app=r.take(length);
                    if(length==3 && *app==1) loops=le(app+1)+1;
                }
                if(length) r.skip();
                continue;
            }
            if(label!=0x2c) throw std::invalid_argument("unknown indexed block");
            const auto* d=r.take(9);
            auto* f=a.make<Frame>();
            *link=f;link=&f->next;
            f->x=le(d);f->y=le(d+2);
            f->width=le(d+4);f->height=le(d+6);
            if(!f->width || !f->height) throw std::invalid_argument("empty graphic");
            f->right=std::min(width,f->x+f->width);
            f->bottom=std::min(height,f->y+f->height);
            if(f->x<f->right && f->y<f->bottom) {
                f->start=f->y/side;f->stop=U32(ceil_div(f->bottom,side));
                f->slices=zeros<Slice>(a,f->stop-f->start);
            }
            f->colors=d[8]&128?r.table(d[8]):global;
            f->interlaced=(d[8]&64)!=0;
            f->tick=size++;f->delay=delay;f->dispose=dispose;f->transparent=transparent;
            transparent=256;dispose=delay=0;
            f->code_bits=r.byte();
            if(!f->code_bits || f->code_bits>8) throw std::invalid_argument("indexed code width");
            f->payload=port;f->lengths.arena=&a;
            f->data=Size(r.bytes.data()-input.data())+1;
            while(auto length=r.byte()) {
                f->lengths.push_back(U8(length));
                f->encoded+=length;r.take(length);
            }
            indices+=U64(f->width)*f->height;
        }
        if(!size) throw std::invalid_argument("missing graphic");
        frame=a.array<Frame*>(size);
        for(auto* f=head;f;f=f->next) frame[f->tick]=f;
    }
};

// The two references are a shorter phrase and a dyadic prefix. Jumps
// can truncate a run on its right but never change its left endpoint.
inline IndexedWord select_run(const IndexedWord* words,IndexedWord word,U32 pos) {
    while(pos<word.size()-word.tail()) {
        const auto& skip=words[word.jump];
        word=pos<skip.size() && skip.size()<word.size()-word.tail()?skip:words[word.parent];
    }
    return word;
}

// A source packet ends between compressed sub-blocks. The four
// carried scalars describe the next bit and the current code width.
// No lane ever grows a dictionary. A new definition always points to
// the preceding observation, including the KwKwK case.
struct Phrases {
    static void codes(const Pages& s,mesh_tile x,mesh_tile y) {
        auto& a=*tiles::row<CodeWindow>(s,x,0);
        auto* dst=reinterpret_cast<U32*>(s.data()+a.links);
        const auto* len=s.data()+a.lengths;
        const auto* p=RowPool::source(s,y)+a.source;
        U32 spans[32],n=std::min<U64>(32,a.blocks),bytes=0;
        for(U32 i=0;i<n;++i) spans[i]=bytes+=len[i];
        const U32 clear=1u<<(a.minimum-1);
        U64 bits=a.carry;
        U32 have=a.filled,used=a.head,width=a.bits,epoch=a.epoch;
        for(U32 j=0;j<n;++j) {
            auto* last=p+spans[j]+j;
            auto* at=p+(j?spans[j-1]:0)+j;
            while(at<last || have>=width) {
                while(have<width && at<last) {
                    if(last-at>=4) {
                        U32 next;std::memcpy(&next,at,4);
                        bits|=U64(next)<<have;have+=32;at+=4;
                    } else {bits|=U64(*at++)<<have;have+=8;}
                }
                if(have<width) break;
                const U32 symbol=U32(bits)&((1u<<width)-1);
                have-=width;bits>>=width;
                if(symbol==clear) {width=a.minimum;epoch=0;continue;}
                if(symbol==clear+1 || symbol>=clear+2+epoch) {
                    a.head=used;a.blocks=0;return;
                }
                dst[used]=symbol<clear?symbol:code_link(used,epoch,symbol,clear);
                if(++used==a.capacity) {a.head=used;a.blocks=0;return;}
                if(++epoch>=std::max(2u,width_change(width,clear)) && width<12) ++width;
            }
        }
        a.lengths+=n;a.source+=bytes+n;a.blocks-=n;
        a.head=used;a.bits=width;a.epoch=epoch;
        a.carry=U32(bits);a.filled=have;
    }

    // Fully parallel binary-lifting phrase expansion routed via Vectors::map
    // across Vector and AIR engines (no single-core recurrence).
    template<class Done>
    static void expand(Worker& w,PhraseTable* p,Done done) {
        const Size n=p->count,extent=p->extent,alpha=p->alpha;
        const unsigned rounds=n>1?std::min<unsigned>(12,std::bit_width(std::min<Size>(n-1,4094))):0;
        const Size planes=std::max<Size>(1,rounds+1);
        auto& slab=w.team->pages();
        struct State {
            PhraseTable* p;
            U32* links;
            IndexedWord* words;
            U32* starts;
            U32* hints;
            U32 *up,*dist_a,*dist_b,*root_a,*root_b,*col;
            U32 *same_a,*same_b,*sdist_a,*sdist_b,*edge_a,*edge_b;
            U32 *run_a,*run_b,*hold_a,*hold_b;
            Size *len_sz,*run_sz,*hold_sz;
            Arena scratch;
            Size n,extent,alpha;
            unsigned rounds;
            Done done;
            static constexpr U32 inf=UINT32_MAX;
            static Grid grid_for(Worker& q,Size m,Size elem) {
                return {m,0,0,std::max<Size>(1,ceil_div(m,std::max<Size>(1,q.team->size())*4)),elem};
            }
            template<class F,class Next>
            void launch(Worker& q,Slot64 mode,Size m,Slot64 extra,
                        const std::array<std::tuple<U32*,Size,bool>,7>& bufs,
                        Size bytes,Size ops,F fn,Next next) {
                Vectors v{};
                v.threads=m;
                v.args.shape[0]=mode;v.args.shape[1]=m;
                v.args.shape[2]=extra;v.args.shape[3]=alpha;
                for(unsigned i=0;i<7;++i) {
                    auto [ptr,cnt,in]=bufs[i];
                    if(ptr && cnt) v.set(q,i,ptr,cnt,TILE_I32,in);
                }
                v.map(q,{Kernel::Phrases,m,bytes,ops},grid_for(q,m,8),fn,next);
            }
            void step_up(Worker& q,unsigned k) {
                if(k>=rounds) {
                    const U32* root=(rounds&1)?root_b:root_a;
                    launch(q,2,n,0,{{{links,n,true},{const_cast<U32*>(root),n,true},{col,n,false},{},{},{},{}}},
                           n*12,n*6,[this,root](Worker&,Size i){
                               const U32 ref=links[i];
                               if(ref<256) col[i]=ref;
                               else {const U32 prev=ref-256;col[i]=prev+1==i?root[prev]:root[prev+1];}
                           },[this](Worker& r){init_same(r);});
                    return;
                }
                U32* ui=up+Size(k)*n;
                U32* uo=up+Size(k+1)*n;
                U32* di=(k&1)?dist_b:dist_a;
                U32* d_o=(k&1)?dist_a:dist_b;
                U32* ri=(k&1)?root_b:root_a;
                U32* ro=(k&1)?root_a:root_b;
                launch(q,1,n,0,{{{ui,n,true},{uo,n,false},{di,n,true},{d_o,n,false},{ri,n,true},{ro,n,false},{}}},
                       n*24,n*8,[ui,uo,di,d_o,ri,ro](Worker&,Size i){
                           const U32 pr=ui[i];
                           if(pr==inf) {uo[i]=inf;d_o[i]=di[i];ro[i]=ri[i];}
                           else {uo[i]=ui[pr];d_o[i]=di[i]+di[pr];ro[i]=ri[pr];}
                       },[this,k](Worker& r){step_up(r,k+1);});
            }
            void init_same(Worker& q) {
                launch(q,3,n,0,{{{links,n,true},{col,n,true},{same_a,n,false},{sdist_a,n,false},{edge_a,n,false},{run_a,n,false},{hold_a,n,false}}},
                       n*28,n*10,[this](Worker&,Size i){
                           const U32 ref=links[i],c=col[i];
                           const bool lit=ref<256;
                           const U32 prev=lit?0:ref-256;
                           const bool same=!lit && c==col[prev];
                           same_a[i]=same?prev:inf;
                           sdist_a[i]=1;edge_a[i]=U32(i);
                           run_a[i]=!same && c!=alpha;
                           hold_a[i]=c==alpha;
                       },[this](Worker& r){step_same(r,0);});
            }
            void step_same(Worker& q,unsigned k) {
                if(k>=rounds) {step_sums(q,0);return;}
                U32* si=(k&1)?same_b:same_a;
                U32* so=(k&1)?same_a:same_b;
                U32* sdi=(k&1)?sdist_b:sdist_a;
                U32* sdo=(k&1)?sdist_a:sdist_b;
                U32* ei=(k&1)?edge_b:edge_a;
                U32* eo=(k&1)?edge_a:edge_b;
                launch(q,4,n,0,{{{si,n,true},{so,n,false},{sdi,n,true},{sdo,n,false},{ei,n,true},{eo,n,false},{}}},
                       n*24,n*8,[si,so,sdi,sdo,ei,eo](Worker&,Size i){
                           const U32 pr=si[i];
                           if(pr==inf) {so[i]=inf;sdo[i]=sdi[i];eo[i]=ei[i];}
                           else {so[i]=si[pr];sdo[i]=sdi[i]+sdi[pr];eo[i]=ei[pr];}
                       },[this,k](Worker& r){step_same(r,k+1);});
            }
            void step_sums(Worker& q,unsigned k) {
                if(k>=rounds) {finalize(q);return;}
                U32* uk=up+Size(k)*n;
                U32* ri=(k&1)?run_b:run_a;
                U32* ro=(k&1)?run_a:run_b;
                U32* hi=(k&1)?hold_b:hold_a;
                U32* ho=(k&1)?hold_a:hold_b;
                launch(q,5,n,0,{{{uk,n,true},{ri,n,true},{ro,n,false},{hi,n,true},{ho,n,false},{},{}}},
                       n*20,n*6,[uk,ri,ro,hi,ho](Worker&,Size i){
                           const U32 pr=uk[i];
                           if(pr==inf) {ro[i]=ri[i];ho[i]=hi[i];}
                           else {ro[i]=ri[i]+ri[pr];ho[i]=hi[i]+hi[pr];}
                       },[this,k](Worker& r){step_sums(r,k+1);});
            }
            void finalize(Worker& q) {
                U32* dist=(rounds&1)?dist_b:dist_a;
                U32* sdist=(rounds&1)?sdist_b:sdist_a;
                U32* edge=(rounds&1)?edge_b:edge_a;
                U32* run=(rounds&1)?run_b:run_a;
                U32* hold=(rounds&1)?hold_b:hold_a;
                const Size up_elems=std::max<Size>(1,rounds)*n;
                launch(q,6,n,0,{{{links,n,true},{dist,n,true},{col,n,true},{sdist,n,true},{edge,n,true},{up,up_elems,true},{reinterpret_cast<U32*>(words),n*4,false}}},
                       n*44,n*24,[this,dist,sdist,edge](Worker&,Size i){
                           const U32 len=dist[i]+1,c=col[i],tail=sdist[i];
                           const U32 e=edge[i],er=links[e];
                           const U32 parent=er<256?e:er-256;
                           const U32 term=tail|(len<<12)|(c<<24);
                           const U32 ref=links[i];
                           U32 jump=ref<256?U32(i):ref-256;
                           if(len>32 && !(len&1)) {
                               const U32 goal=std::has_single_bit(len)?len/2:(len&(len-1));
                               const U32 steps=len-goal;
                               U32 at=U32(i);
                               for(unsigned b=0;b<12;++b)
                                   if(steps&(1u<<b)) at=up[Size(b)*n+at];
                               jump=at;
                           }
                           words[i]={0,parent,term,jump};
                       },[this,dist,run,hold](Worker& r){
                           map_tiles(r,grid_for(r,n,24),[this,dist,run,hold](Worker&,Size i){
                               len_sz[i]=Size(dist[i])+1;
                               run_sz[i]=run[i];
                               hold_sz[i]=hold[i];
                           },[this](Worker& t){
                               auto* left=t.output.make<Size>(3);
                               auto after=[this,left](Worker& u){
                                   u.arrived(*left,[this](Worker& v){finish_indices(v);});
                               };
                               ranks(t,n,len_sz,[after](Worker& u,Size){after(u);});
                               ranks(t,n,run_sz,[after](Worker& u,Size){after(u);});
                               ranks(t,n,hold_sz,[after](Worker& u,Size){after(u);});
                           });
                       });
            }
            void finish_indices(Worker& q) {
                starts[0]=0;
                map_tiles(q,grid_for(q,n,16),[this](Worker&,Size i){
                    words[i].end=U32(len_sz[i+1]);
                    starts[i+1]=U32(run_sz[i+1]);
                },[this](Worker& r){
                    if(len_sz[n]<extent) {
                        p->used=0;p->active=U32(run_sz[n]);p->skipped=U32(hold_sz[n]);
                        scratch.retire(r.output);
                        done(r);
                        return;
                    }
                    const Size last_idx=Size(std::lower_bound(len_sz+1,len_sz+n+1,extent)-(len_sz+1));
                    const Size used=last_idx+1;
                    const U32 decoded_last=U32(len_sz[last_idx]);
                    const U32 end_last=U32(len_sz[last_idx+1]);
                    U32 skipped=U32(hold_sz[last_idx+1]);
                    const Size nh=ceil_div(extent,Size(1)<<IndexedShape::shift);
                    auto build_hints=[this,used,nh,skipped](Worker& t,U32 final_skipped){
                        p->used=U32(used);p->active=starts[used];p->skipped=final_skipped;
                        hints[nh]=U32(used);
                        if(!nh) {scratch.retire(t.output);done(t);return;}
                        launch(t,7,nh,used,{{{reinterpret_cast<U32*>(words),used*4,true},{hints,nh,false},{},{},{},{},{}}},
                               nh*8+used*16,nh*16,[this,used](Worker&,Size h){
                                   const U32 target=U32(h<<IndexedShape::shift);
                                   Size lo=0,hi=used;
                                   while(lo<hi) {
                                       const Size mid=(lo+hi)>>1;
                                       if(words[mid].end<=target) lo=mid+1; else hi=mid;
                                   }
                                   hints[h]=U32(lo);
                               },[this](Worker& u){scratch.retire(u.output);done(u);});
                    };
                    if(end_last<=extent) {build_hints(r,skipped);return;}
                    const Size tail_n=end_last-extent;
                    auto* drop=scratch.make<std::atomic<U32>>(0);
                    const IndexedWord last_word=words[last_idx];
                    map_tiles(r,grid_for(r,tail_n,8),[this,drop,last_word,decoded_last](Worker&,Size k){
                        if(select_run(words,last_word,U32(extent+k)-decoded_last).index()==alpha)
                            drop->fetch_add(1,std::memory_order_relaxed);
                    },[build_hints,skipped,drop](Worker& t){
                        build_hints(t,skipped-drop->load(std::memory_order_relaxed));
                    });
                });
            }
        };
        auto* st=w.output.make<State>();
        st->p=p;st->n=n;st->extent=extent;st->alpha=alpha;st->rounds=rounds;st->done=done;
        st->links=reinterpret_cast<U32*>(slab.data()+p->links);
        st->words=reinterpret_cast<IndexedWord*>(slab.data()+p->words);
        st->starts=reinterpret_cast<U32*>(slab.data()+p->starts);
        st->hints=reinterpret_cast<U32*>(slab.data()+p->hints);
        st->scratch.bind(slab);
        auto& a=st->scratch;
        st->up=a.array<U32>(planes*n);
        st->dist_a=a.array<U32>(n);st->dist_b=a.array<U32>(n);
        st->root_a=a.array<U32>(n);st->root_b=a.array<U32>(n);
        st->col=a.array<U32>(n);
        st->same_a=a.array<U32>(n);st->same_b=a.array<U32>(n);
        st->sdist_a=a.array<U32>(n);st->sdist_b=a.array<U32>(n);
        st->edge_a=a.array<U32>(n);st->edge_b=a.array<U32>(n);
        st->run_a=a.array<U32>(n);st->run_b=a.array<U32>(n);
        st->hold_a=a.array<U32>(n);st->hold_b=a.array<U32>(n);
        st->len_sz=a.array<Size>(n+1);
        st->run_sz=a.array<Size>(n+1);
        st->hold_sz=a.array<Size>(n+1);
        st->launch(w,0,n,0,{{{st->links,n,true},{st->up,n,false},{st->dist_a,n,false},{st->root_a,n,false},{},{},{}}},
                   n*16,n*6,[st](Worker&,Size i){
                       const U32 ref=st->links[i];
                       const bool lit=ref<256;
                       st->up[i]=lit?State::inf:ref-256;
                       st->dist_a[i]=lit?0:1;
                       st->root_a[i]=lit?ref:0;
                   },[st](Worker& q){st->step_up(q,0);});
    }
};

// One square per row of the mesh view. The monotone endpoint index
// bounds each search by 128 phrases even on a literal source. Phrases
// straddling two cuts contribute capacity to both. The emitted palette
// starts can only be fewer after clipping and coalescing equal runs.
inline void index_shape(const Pages& slab,mesh_tile view,mesh_tile,Range rows) {
    const auto& a=*tiles::row<IndexedShape>(slab,view,0);
    auto* words=reinterpret_cast<const IndexedWord*>(slab.data()+a.words);
    auto* hints=reinterpret_cast<const U32*>(slab.data()+a.hints);
    auto* prefix=reinterpret_cast<const U32*>(slab.data()+a.starts);
    auto* hits=reinterpret_cast<IndexedHit*>(slab.data()+a.hits);
    auto* counts=reinterpret_cast<U32*>(slab.data()+a.counts);
    auto owner=[&](U32 at) {
        U32 k=at>>IndexedShape::shift,lo=hints[k],hi=hints[k+1];
        while(lo<hi) {
            U32 mid=lo+((hi-lo)>>1);
            if(words[mid].end<=at) lo=mid+1;else hi=mid;
        }
        return lo;
    };
    for(Size j=rows.lo;j<rows.hi;++j) {
        U32 dx=j%a.columns,dy=j/a.columns;
        U32 x=(a.x/side+dx)*side,y=(a.y/side+dy)*side;
        U32 left=std::max(a.x,x),n=std::min(a.right,x+side)-left;
        U32 start=std::max(a.y,y),stop=std::min(a.bottom,y+side);
        auto* item=hits+Size(dx)*(a.bottom-a.y)+start-a.y;
        U32 occupied=0,slots=0;
        for(U32 i=start;i<stop;++i) {
            U32 line=i-a.y;
            if(a.interlace) {
                if(line&1) line=(a.height+1)/2+line/2;
                else if(line&2) line=(a.height+3)/4+line/4;
                else if(line&4) line=(a.height+7)/8+line/8;
                else line/=8;
            }
            U32 begin=line*a.width+(left-a.x);
            U32 first=owner(begin),end=owner(begin+n-1)+1;
            const U32 capacity=std::min(n,prefix[end]-prefix[first]);
            if(!capacity) continue;
            U32 shape=left%side|((n-1)<<5)|((end-first-1)<<10)|((i%side)<<15)|
                      (slots<<20)|(U32(left==a.x)<<31);
            item[occupied++]={first,begin,shape};
            slots+=capacity+3;
        }
        counts[j]=occupied|(slots<<6);
    }
}
inline void index_rows(const Pages& slab,mesh_tile view,mesh_tile y,Range rows) {
    const auto& r=*tiles::row<IndexedRows>(slab,view,0);
    auto* words=reinterpret_cast<const IndexedWord*>(slab.data()+r.words);
    const Palette palette{RowPool::source(slab,y)+r.palette,r.colours};
    auto* groups=reinterpret_cast<const IndexedGroup*>(slab.data()+r.groups);
    auto* spans=reinterpret_cast<const SpanIndex*>(slab.data()+r.spans);
    for(Size k=rows.lo;k<rows.hi;++k) {
        const auto span=spans[k>>6];
        const auto& g=groups[span.base+std::popcount(span.ends&((U64(1)<<(k&63))-1))];
        const auto& a=reinterpret_cast<const IndexedHit*>(slab.data()+g.hits)[k-g.base];
        U64 dest=g.output+4*a.offset();
        reinterpret_cast<U64*>(slab.data()+g.offsets)[k-g.base]=dest;
        auto* out=reinterpret_cast<U32*>(slab.data()+dest);
        U32 draw=0,heads=0,count=0,last=256,status=a.line();
        U8 index[side];
        // Visit the homogeneous runs right to left. Merge equal neighbours
        // even when the phrase and the output cut cross in opposite orders.
        for(U32 j=a.count();j;--j) {
            auto word=words[a.first+j-1];
            const U32 origin=word.end-word.size();
            U32 hi=std::min(word.end,a.begin+a.length());
            const U32 lo=std::max(origin,a.begin);
            while(hi>lo) {
                word=select_run(words,word,hi-1-origin);
                const U32 start=origin+word.size()-word.tail(),bottom=std::max(start,lo);
                const U32 colour=word.index(),width=hi-bottom;
                const U32 x=a.left()+bottom-a.begin;
                const U32 bit=1u<<x,end=U32(U64(1)<<(x+width));
                if(colour!=r.alpha) {
                    count+=bottom==start || ((a.shape>>31) && bottom==a.begin);
                    if(colour>=r.colours) status|=1u<<31;
                    draw|=end-bit;
                    if(colour==last) heads&=~end;
                    heads|=bit;
                    index[x]=U8(colour);
                }
                last=colour;
                hi=bottom;
            }
        }
        out[0]=status|(count<<8);out[1]=draw;out[2]=heads;
        if(status>>31) continue;
        out+=3;
        for(auto m=heads;m;m&=m-1) *out++=palette.at(index[std::countr_zero(m)]);
    }
}

template<class Submit> inline void Frame::expand_present(Worker& w,Submit submit) {
    grammar.enter(w.output);
    auto& slab=w.team->pages();
    const Size capacity=std::min(Size(width)*height,8*encoded/(code_bits+1));
    if(!capacity) throw std::invalid_argument("short index plane");
    auto links=byte_offset(slab,grammar.array<U32>(capacity));
    auto* packet=grammar.make<CodeWindow>(byte_offset(slab,lengths.data),data,links,
        lengths.size(),code_bits+1,code_bits+1,0u,0u,U32(capacity),0u,0u,0u);
    read(w,packet,submit);
}
template<class Submit> inline void Frame::read(Worker& w,CodeWindow* packet,Submit submit) {
    auto view=borrow(w.team->pages(),packet,1,sizeof(CodeWindow)/8,8,TILE_I64);
    const Size n=std::min<Size>(32,packet->blocks),bytes=std::min<Size>(255*n,encoded);
    RowPool::offer(w,Kernel::ReadCodes,Phrases::codes,view,n,bytes+sizeof(CodeWindow),bytes*14,
        [this,packet,submit](Worker& q){
            if(packet->blocks) read(q,packet,submit);
            else map(q,*packet,submit);
        },payload);
}
template<class Submit> inline void Frame::map(Worker& w,const CodeWindow& pkt,Submit submit) {
    auto& slab=w.team->pages();
    const Size n=pkt.head,extent=Size(width)*height;
    if(!n) throw std::invalid_argument("short index plane");
    grammar.enter(w.output);
    auto* p=grammar.make<PhraseTable>();
    p->links=pkt.links;p->count=U32(n);p->alpha=transparent;p->extent=U32(extent);
    p->words=byte_offset(slab,grammar.array<IndexedWord>(n));
    p->starts=byte_offset(slab,grammar.array<U32>(n+1));
    p->hints=byte_offset(slab,grammar.array<U32>(ceil_div(extent,1<<IndexedShape::shift)+1));
    Phrases::expand(w,p,[this,p,submit](Worker& q) {
        if(!p->used) throw std::invalid_argument("short index plane");
        skipped=p->skipped;
        project(q,*p,submit);
    });
}
template<class Submit> inline void Frame::project(Worker& w,const PhraseTable& p,Submit submit) {
    grammar.enter(w.output);
    auto& mem=w.team->pages();
    if(start==stop) {grammar.retire(w.output);return;}
    const U32 lo=x/side,hi=U32(ceil_div(right,side)),columns=hi-lo;
    const Size squares=Size(columns)*(stop-start),bound=Size(columns)*(bottom-y);
    auto& slab=mem;
    const auto tape=p.words;
    const U64 palette=colors.base?U64(colors.base-static_cast<const U8*>(payload->pointer)):0;
    auto publish=[this,submit,lo,hi](Worker& q) {
        for(U32 j=start;j<stop;++j) {
            auto& s=slices[j-start];
            if(s.lookup) {
                for(U32 i=0;i<hi-lo;++i) if(auto* p=s.lookup[i]) {
                    if(p->counts.invalid) throw std::invalid_argument("absent indexed colour");
                    runs+=p->counts.runs;
                    if(!p->counts.rows && dispose!=2) {s.lookup[i]=nullptr;--s.readers;}
                }
                if(!s.readers) s.pages.retire(q.output);
            }
            for(U32 i=lo;i<hi;++i) submit(q,i,j,s.lookup?s.lookup[i-lo]:nullptr);
        }
        grammar.retire(q.output);
    };
    if(!p.active) {
        if(dispose==2) for(U32 j=start;j<stop;++j)
            for(U32 i=lo;i<hi;++i) activate(w,i,j);
        publish(w);
        return;
    }
    auto* hits=grammar.array<IndexedHit>(bound);
    auto* counts=grammar.array<U32>(squares);
    auto* shape=grammar.make<IndexedShape>(tape,p.hints,p.starts,
        byte_offset(slab,hits),byte_offset(slab,counts),width,height,x,y,right,bottom,columns,U32(interlaced));
    auto plan=borrow(slab,shape,1,sizeof(*shape)/8,8,TILE_I64);
    plan.stride_r=0;plan.rows=Slot32(squares);
    RowPool::offer(w,Kernel::IndexShape,index_shape,plan,bound,36*bound+4*squares,44*bound,
      [=,this](Worker& q) {
        grammar.enter(q.output);
        auto& pages=q.team->pages();
        auto* groups=grammar.array<IndexedGroup>(squares);
        auto* rows=grammar.array<RowProjection>(squares);
        SpanDirectory index(grammar,bound);
        Size addresses=0,occupied=0,work=0;
        // Only square ownership crosses the allocator boundary. All
        // row addresses inside the allocation are the tile's own ranks.
        for(U32 j=start;j<stop;++j) {
            const U32 top=std::max(y,j*side);
            for(U32 i=lo;i<hi;++i) {
                U32 shape=counts[Size(j-start)*columns+i-lo];
                const U32 count=shape&63;
                if(!count && dispose!=2) continue;
                auto* p=activate(q,i,j);
                if(!count) continue;
                auto& a=p->owner->pages;
                auto* out=a.array<U32>(shape>>6);
                p->offsets=a.array<U64>(count);
                auto* first=hits+Size(i-lo)*(bottom-y)+(top-y);
                const auto offsets=byte_offset(pages,p->offsets);
                groups[occupied]={byte_offset(pages,first),byte_offset(pages,out),offsets,addresses};
                rows[occupied++]={offsets,byte_offset(pages,&p->counts),count,0};
                work+=count*(std::min(right,(i+1)*side)-std::max(x,i*side));
                addresses+=count;
                index.end(addresses);
            }
        }
        if(!addresses) {publish(q);return;}
        auto* batch=grammar.make<IndexedRows>(tape,palette,byte_offset(pages,groups),
                                              byte_offset(pages,index.data),transparent,colors.count);
        auto v=borrow(pages,batch,1,sizeof(*batch)/8,8,TILE_I64);
        v.rows=Slot32(addresses);v.stride_r=0;
        RowPool::offer(q,Kernel::IndexRuns,index_rows,v,work,
            addresses*(sizeof(IndexedHit)+8)+occupied*sizeof(IndexedGroup)+work*sizeof(U32),work*12,
            [=](Worker& r){project_rows<false>(r,rows,occupied,addresses,publish);},payload);
      });
}
} // namespace cca::field::program
