// Invert a disclosed field over its actual support, never its extent.
// Each accepted layer contributes one disjoint graph to the same team.
#pragma once
#include "field_chirplet.h"

namespace cca::field::program {
struct ReadLayer {
    using W=tiles::Worker;
    using Entry=tiles::WireWord;
    using Leaf=tiles::WireLeaf;
    using SpanRow=tiles::WireSection;
    const Geometry* geom;
    const Span* support;
    U32 id;
    Size height,words,internal,n,items,tracks,blocks;
    Bytes wire,carry;
    SpanRow* sections;
    Slot64* parents;
    Slot64* marks;
    Size *stops,*positions,*escapes,*starts;
    Leaf* leaves;
    Entry* entries;
    WireTrack* heads;
    U8* output;
    tiles::Arena target;
    Size pending=3,needed,available;
    Size size() const {return support->data_hi-support->data_lo;}
    const U8* digits() const {return wire.data()+support->wire_hi;}
    void begin(W& w) {
        const auto& s=*support;
        const auto& d=geom->domain[id];
        sections=w.output.array<SpanRow>(d.slots);
        for(auto* r=d.head;r;r=r->next)
            sections[r->slot]={r->base,geom->axis[r->d].width,4*r->d,id&1?r->first:UINT32_MAX};
        blocks=ceil_div(carry.size(),64);
        stops=w.output.array<Size>(blocks+1);
        marks=w.output.array<Slot64>(blocks);
        if(blocks) {
            Vectors v{};
            v.args.shape[0]=carry.size();
            v.threads=32*blocks;
            v.input(w,0,carry.data(),carry.size());
            v.set(w,1,marks,blocks,TILE_I64,false);
            v.set(w,2,stops,blocks,TILE_I64,false);
            v.map(w,{Kernel::WireStops,carry.size(),carry.size()+16*blocks,2*carry.size()},
                  {blocks,0,0,1,80},[this](W&,Size j) {
                auto bytes=carry.subspan(j*64,std::min<Size>(64,carry.size()-j*64));
                Slot64 bits=0;
                for(Size i=0;i<bytes.size();++i) bits|=Slot64(bytes[i]<128)<<i;
                marks[j]=bits;stops[j]=std::popcount(bits);
            },[this](W& q){
                ranks(q,blocks,stops,[this](W& r,Size k){available=k;join(r);});
            });
        } else {available=0;join(w);}
        const auto width=s.wire_hi-s.wire_lo;
        words=height>1?width/8:1;
        parents=w.output.array<Slot64>(words);
        const auto src=wire.subspan(s.wire_lo,width);
        if(words==1) {
            Slot64 mask=width?0:1;
            for(Size j=0;j<width;++j) mask|=Slot64(src[j])<<(8*j);
            parents[0]=mask;
            if(Size(std::popcount(mask))!=size()) throw invalid_argument("inconsistent field support");
            internal=0;
            auto* block=w.output.make<Size>(0);
            auto* local=w.output.make<Slot16>(0);
            unpack(w,block,local);
            return;
        }
        ByteTrees tree{src,{},{},nullptr};
        tree.words=words;
        tree.index(w,UINT64_MAX,false,true,[this](W& q,ByteTrees t,Size count) {
            if(count!=words-1+size()) throw invalid_argument("inconsistent field support");
            Size l=0,h=words;
            while(l<h) {
                auto m=(l+h)/2;
                if(t.rank(m)<words-1) l=m+1;else h=m;
            }
            internal=l;
            t.words=internal;
            t.expand(q,nullptr,parents+1,words-1,0,[this,t](W& r){unpack(r,t.block,t.local);});
        });
    }
    // Every internal edge has the child's absolute mask ordinal. The
    // path back to zero takes at most the declared number of levels.
    U base(Size j) const {
        U rank=0;
        for(unsigned shift=6;j;shift+=6) {
            const auto parent=parents[j];
            rank|=(parent&63)<<shift;
            j=parent>>6;
        }
        return rank;
    }
    U mask(Size j) const {
        return words==1?parents[0]:load_le64(digits()-8*(words-j));
    }
    const SpanRow& region(U site) const {
        return *(std::upper_bound(sections,sections+geom->domain[id].slots,site,
            [](U x,const SpanRow& s){return x<s.begin;})-1);
    }
    static bool first(U b,U m,U bit,U prior,U previous,U origin) {
        if(m&(bit-1)&~Register::below(unsigned(std::max(origin,b)-b))) return false;
        return prior+64<=origin || !(previous&~Register::below(unsigned(std::max(origin,prior)-prior)));
    }
    void unpack(W& w,const Size* block,const Slot16* local) {
        n=words-internal;
        leaves=w.output.array<Leaf>(n);
        positions=w.output.array<Size>(n+1);
        Vectors v{};
        v.args.shape[0]=internal;v.args.shape[1]=words;v.args.shape[2]=support->wire_hi;
        v.args.shape[3]=geom->domain[id].slots;
        v.threads=32*n;
        v.input(w,0,wire.data(),wire.size());
        v.set(w,1,local,words,TILE_I16,true);
        v.set(w,2,block,ceil_div(words,32),TILE_I64,true);
        v.set(w,3,parents,words,TILE_I64,true);
        v.set(w,4,sections,geom->domain[id].slots,TILE_I64,true);
        v.set(w,5,leaves,n,TILE_I64,false);
        v.set(w,6,positions,n,TILE_I64,false);
        v.map(w,{Kernel::WireLeaves,size(),n*(sizeof(Leaf)+26)+size(),size()*10},
              {n,0,0,1,sizeof(Leaf)+90},[this,block,local](W&,Size i) {
            const auto j=i+internal;
            U x=base(j),m=mask(j),rank=block[j>>5]+local[j]+1-words;
            U prev=i?mask(j-1):0,prior=i?base(j-1):0;
            U starts=0,extra=0;
            Register{{m}}.each([&](unsigned,unsigned k,unsigned ordinal) {
                const auto& s=region(x+k);
                U origin=x+k-(((x+k-s.begin)%s.width)&63),bit=U(1)<<k;
                if(first(x,m,bit,prior,prev,origin)) starts|=bit;
                if(digits()[rank+ordinal]==255) extra|=bit;
            });
            leaves[i]={x,m,rank,starts,extra};positions[i]=std::popcount(starts);
        },[this](W& q) {
            ranks(q,n,positions,[this](W& r,Size k){items=k;place(r);});
        });
    }
    void place(W& w) {
        entries=w.output.array<Entry>(items);
        escapes=w.output.array<Size>(items+1);
        starts=w.output.array<Size>(items+1);
        Vectors v{};
        v.args.shape[0]=n;v.args.shape[1]=geom->domain[id].slots;
        v.threads=n*32;
        v.set(w,0,leaves,n,TILE_I64,true);
        v.set(w,1,positions,n,TILE_I64,true);
        v.set(w,2,sections,geom->domain[id].slots,TILE_I64,true);
        if(id&1) v.set(w,3,geom->pivot,geom->n-1,TILE_I32,true);
        v.set(w,4,entries,items,TILE_I64,false);
        v.set(w,5,escapes,items,TILE_I64,false);
        v.set(w,6,starts,items,TILE_I64,false);
        v.map(w,{Kernel::WireWords,items,(sizeof(Leaf)+8)*n+(sizeof(Entry)+16)*items,items*24},
              {n,0,0,1,sizeof(Leaf)+sizeof(Entry)+24},[this](W&,Size i) {
            const auto& p=leaves[i];
            const auto x=p.base;
            const Leaf prior=i?leaves[i-1]:Leaf{};
            const Leaf next=i+1<n && leaves[i+1].base==x+64?leaves[i+1]:Leaf{};
            Register{{p.heads}}.each([&](unsigned,unsigned k,unsigned ordinal) {
                const auto j=positions[i]+ordinal;
                auto site=x+k;
                const auto& s=region(site);
                auto u=site-s.begin,lane=u/s.width,off=u%s.width;
                auto b=off&~U(63),origin=site-off,start=origin+b;
                auto right=std::max(start,x)-x,left=std::max(start,x)-start;
                const U valid=Register::below(unsigned(std::min<U>(64,s.width-b)));
                auto align=[&](U a,U h) {
                    return (((a>>right)|(right?h<<(64-right):0))<<left)&valid;
                };
                const U bits=align(p.mask,next.mask);
                const U time=s.first==UINT32_MAX?0:geom->pivot[s.first+lane/4].tick;
                entries[j]={((s.group+(lane&3))<<32)|time,b,bits,p.rank+Register::rank(p.mask,k)};
                escapes[j]=std::popcount(align(p.escapes,next.escapes));
                starts[j]=first(x,p.mask,U(1)<<k,prior.base,prior.mask,origin);
            });
        },[this](W& q) {
            ranks(q,items,escapes,[this](W& r,Size k){needed=k;join(r);});
            ranks(q,items,starts,[this](W& r,Size k){tracks=k;join(r);});
        });
    }
    Size locate(Size ordinal) const {
        if(!ordinal) return 0;
        auto j=Size(std::lower_bound(stops,stops+blocks+1,ordinal)-stops-1);
        auto bits=marks[j];
        Size n=ordinal-stops[j]-1,offset=0;
        for(unsigned k=32;k;k>>=1) {
            const Size q=std::popcount(bits&Register::below(k));
            if(n>=q) {bits>>=k;n-=q;offset+=k;}
        }
        return j*64+offset+1;
    }
    void join(W& w) {
        w.arrived(pending,[this](W& q){publish(q);});
    }
    void publish(W& w) {
        if(needed!=available || (blocks && carry.back()>=128))
            throw invalid_argument("inconsistent field carry");
        heads=w.output.array<WireTrack>(tracks);
        const auto bytes=(word_header_bytes+7)*items+size()+carry.size();
        output=static_cast<U8*>(target.get(bytes,alignof(Word)));
        auto& s=w.team->pages();
        auto at=[&](const void* p){return p?byte_offset(s,p)>>3:0;};
        auto* shape=w.output.make<WireTarget>(at(entries),at(escapes),at(marks),
                                              at(stops),at(starts),at(heads));
        Vectors v{};
        v.args.shape[0]=at(shape);v.args.shape[1]=items;
        v.args.shape[2]=uintptr_t(output);v.args.shape[3]=blocks;
        v.set(w,0,s.data(),1,TILE_U8,false);
        v.input(w,1,digits(),size());
        v.input(w,2,carry.data(),carry.size());
        v.output(w,3,output,bytes);
        v.threads=items*32;
        v.map(w,{Kernel::WireEmit,size(),(sizeof(Entry)+16)*items+2*bytes,4*items+size()},
              {items,0,0,1,sizeof(Entry)+sizeof(Word)+64},[this](W&,Size j) {
            const auto& e=entries[j];
            const auto first=locate(escapes[j]),end=locate(escapes[j+1]);
            const Size n=std::popcount(e.mask),begin=e.rank;
            const auto pos=wire_address(j,begin,first);
            bool last=j+1==items || e.key!=entries[j+1].key;
            auto* next=last?nullptr:reinterpret_cast<Word*>(output+wire_address(j+1,begin+n,end));
            ::new(output+pos) Word{next,e.base,e.mask,U32(e.key),U32(end-first)};
            auto* body=output+pos+sizeof(Word);
            copy_bytes(body,digits()+begin,n);
            if(first!=end) copy_bytes(body+n,carry.data()+first,end-first);
            auto& track=heads[starts[j+1]-1];
            if(starts[j]!=starts[j+1]) {track.first=pos;track.index=j;track.carry=first;}
            if(last) track.last=pos;
        },[](W&){});
    }
    void append(cca::field::Planes& dst) const {
        auto word=[&](Size off){return reinterpret_cast<Word*>(output+off);};
        for(Size i=0;i<tracks;++i) {
            const auto& x=heads[i];
            const auto& entry=entries[x.index];
            const auto next=i+1<tracks?heads[i+1].index:items;
            const auto count=(next<items?entries[next].rank:size())-entry.rank;
            const auto bytes=(next<items?heads[i+1].carry:carry.size())-x.carry;
            dst.rows[entry.key>>32].push_back({word(x.first),word(x.last),next-x.index,count,bytes});
        }
        dst.words+=items;dst.count+=size();dst.bytes+=items*sizeof(Word)+size()+carry.size();
    }
};
} // namespace cca::field::program
