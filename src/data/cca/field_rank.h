// The spatial ordinal maps each producer to its immediate neighbours.
// Only recipes and borrowed byte pointers cross an ordered fold.
#pragma once
#include "field_disclosure.h"

namespace cca::field::program {
struct Track {
    U32 key;
    Fragment* channel[4];
};
struct Tracks {
    Arena pages;
    Track* first;
    Size size;
};
struct Scheme;
struct Neighbourhood {
    Scheme* owner;
    std::span<RankRow*> rows;
    Size pending,number;
    Arena ranks;
    Readers readers;
    void summarize(Worker& w);
    void arrive(Worker& w) {
        w.arrived(pending,[this](Worker& r) {
            r.submit(number,[this](Worker& q){summarize(q);});
        });
    }
};
struct Scheme {
    const Geometry* geometry;
    Publication* pub;
    U32 depth;
    U64 active_channels,through,occupied;
    RankRow** grid;
    Size rows;
    Neighbours<Tracks> neighbours;
    const Vocab* book() const {return pub->root.dictionary;}

    // A merge touches only temporal addresses present in both operands.
    // Unrelated tracks pass through by reference. A consumed descriptor
    // table is returned to the last reader's cache at this join.
    static Tracks merge(void* ctx,Worker& w,Tracks a,Tracks b) {
        if(!a.size) return b;
        if(!b.size) return a;
        auto* dict=static_cast<Scheme*>(ctx)->book();
        Tracks r{};
        r.pages.enter(w.output);
        r.first=r.pages.array<Track>(a.size+b.size);
        Size i=0,j=0;
        while(i<a.size && j<b.size) {
            auto& x=a.first[i];auto& y=b.first[j];
            if(x.key<y.key) {r.first[r.size++]=x;++i;continue;}
            if(y.key<x.key) {r.first[r.size++]=y;++j;continue;}
            for(U32 c=0;c<4;++c) if(y.channel[c]) {
                if(x.channel[c]) x.channel[c]->merge(w,dict,*y.channel[c]);
                else x.channel[c]=y.channel[c];
            }
            r.first[r.size++]=x;++i;++j;
        }
        while(i<a.size) r.first[r.size++]=a.first[i++];
        while(j<b.size) r.first[r.size++]=b.first[j++];
        a.pages.retire(w.output);b.pages.retire(w.output);
        return r;
    }
    void disclose(Worker& w,Tracks tracks) {
        const auto& g=*geometry;
        Size i=0;
        U64 high[4]{};
        auto submit=[&](U32 id,const Section& section,U32 end) {
            Fragment value{};
            while(i<tracks.size && tracks.first[i].key<end) {
                auto& x=tracks.first[i++];
                U32 tick=x.key?g.pivot[x.key-1].tick:0;
                for(U32 c=0;c<4;++c) if(x.channel[c]) {
                    ++active_channels;high[c]=std::max(high[c],U64(tick)+1);
                    value.merge(w,book(),*x.channel[c]);
                }
            }
            pub->layer[id].order.offer(w,section.slot,value);
        };
        submit(2*depth,*g.domain[2*depth].head,1);
        if(g.n>1) for(U32 d=0;d<=g.height;++d) {
            const auto& part=*g.basis[d*(g.depth+1)+depth];
            submit(2*std::max(depth,d)+1,part,1+part.first+part.count);
        }
        for(auto end:high) through+=end;
        tracks.pages.retire(w.output);
    }
    void bind(Worker& w,const Geometry& g,Publication& publication,U32 d,Size capacity) {
        geometry=&g;pub=&publication;depth=d;
        grid=w.output.array<RankRow*>(capacity);
    }
    void launch(Worker& w) {
        if(!rows) {disclose(w,Tracks{});return;}
        const auto grain=book()?book()->grain:hardware().l1/8;
        const auto record=sizeof(Ranked)+sizeof(Result)+sizeof(U64);
        const Size max_rows=std::max<Size>(1,grain/16);
        const Size span=std::clamp<Size>(hardware().share/(record*geometry->n),1,max_rows);
        auto n=ceil_div(rows,span);
        neighbours.open(w.output,n,this,merge,[](void* s,Worker& r,Tracks result) {
            static_cast<Scheme*>(s)->disclose(r,result);
        });
        for(Size j=0;j<n;++j) {
            const auto first=j*span,count=std::min(rows-first,span);
            auto* node=w.output.make<Neighbourhood>(this,std::span<RankRow*>(grid+first,count),count,j);
            for(auto* r:node->rows) r->neighbours=node;
        }
    }
};

inline void Neighbourhood::summarize(Worker& w) {
    // Stable grouping of the references in a single L2 tile. The
    // coefficient, support and carry bytes stay in their original pages.
    struct Ref {U32 tick;Ranked source;};
    auto mark=w.temporary.mark();
    const auto& g=*owner->geometry;
    Size n=0;
    for(auto* row:rows) n+=row->results.size();
    auto* items=w.temporary.array<Ref>(n);
    Size live=0;
    for(auto* row:rows) for(const auto& v:row->results) if(v.bytes) {
        const auto key=v.tick?g.position[v.tick]+1:0;
        items[live++]={key,{row->interval.base,&v.word()}};
    }
    readers={1,this,[](void* ctx,Worker& lane) {
        auto* n=static_cast<Neighbourhood*>(ctx);
        n->ranks.retire(lane.output);
        for(auto* row:n->rows) row->owner->users.drop(lane);
    }};
    for(auto* row:rows) {
        auto* p=row->owner;
        w.arrived(p->fragments,[p](Worker& q){p->labels.retire(q.output);});
    }
    Tracks result{};
    if(live) {
        std::atomic_ref<U64>(owner->occupied).fetch_add(live,std::memory_order_relaxed);
        Claims::order(w.temporary,items,live);
        ranks.enter(w.output);
        auto* resident=ranks.array<Ranked>(live);
        Size entries=0;
        for(Size j=0;j<live;++j) {
            resident[j]=items[j].source;
            entries+=(!j || items[j].tick!=items[j-1].tick);
        }
        result.pages.enter(w.output);
        result.first=result.pages.array<Track>(entries);
        const auto d=owner->depth;
        for(Size i=0;i<live;) {
            const Size start=i;
            const auto key=items[i++].tick;
            while(i<live && items[i].tick==key) ++i;
            const auto t=key?g.pivot[key-1].tick:0;
            const auto base=g.address(d,t),width=g.axis[d].width;
            const auto extent=g.domain[g.layer(d,t)].extent;
            auto& entry=result.first[result.size++];
            entry={key,{}};
            for(U32 c=0;c<4;++c) {
                auto segment=Fragment::write(w,owner->book(),extent,base+c*width,c,{resident+start,i-start},readers);
                if(segment.digits.size) entry.channel[c]=w.output.make<Fragment>(segment);
            }
        }
    }
    w.temporary.restore(mark);
    readers.drop(w);
    owner->neighbours.offer(w,number,result);
}

struct RankPlan {
    Scheme* groups;
    void build(Worker& w,TimeGrid& input,Publication& pub,U64 clock) {
        const auto& g=*input.geometry;
        groups=zeros<Scheme>(w.output,g.depth+1);
        for(Size i=0;i<g.layers;++i) pub.layer[i].open(w.output,i,g.domain[i],clock);
        for(Size i=0;i<g.layers;++i) if(!g.domain[i].slots) pub.layer[i].out.commit(w);
        for(auto* space=input.first;space;space=space->parent) {
            auto d=space->depth;
            auto levels=std::min(d,steps);
            for(U32 y=0;y<space->rows;++y) {
                const auto& line=space->lines[y];
                for(U32 i=0;i<line.n;++i) {
                    auto& slot=line.slots[i];
                    auto* p=slot.dest=w.output.make<Projected>();
                    ranks(g,slot.owner,[&](U32 j,Rank rank) {
                        p->row[j]=w.output.make<RankRow>();
                        p->row[j]->interval=rank;
                        p->row[j]->owner=p;
                        ++p->fragments;
                    });
                    p->init();
                }
            }
            for(U32 k=0;k<levels;++k) {
                auto& layer=groups[d-k];
                layer.bind(w,g,pub,d-k,space->squares*(3*side>>(k+1)));
                for(U32 phase=0;phase<2;++phase) {
                    const U32 split=first_row(k)+(side>>(k+1));
                    const auto start=phase?split:first_row(k),stop=phase?first_row(k+1):split;
                    for(U32 y=0;y<space->rows;++y) {
                        const auto& line=space->lines[y];
                        for(U32 j=start;j<stop;++j) for(U32 x=0;x<line.n;++x)
                            if(auto* row=line.slots[x].dest->row[j]) layer.grid[layer.rows++]=row;
                    }
                }
                layer.launch(w);
            }
            if(!space->parent) {
                groups[0].bind(w,g,pub,0,1);
                groups[0].grid[groups[0].rows++]=space->lines[0].slots[0].dest->row[root_slot];
                groups[0].launch(w);
            }
        }
    }
    static void publish(Worker& w,Square& tile) {
        for(auto* r:tile.dest->row) if(r) r->neighbours->arrive(w);
    }
};
} // namespace cca::field::program
