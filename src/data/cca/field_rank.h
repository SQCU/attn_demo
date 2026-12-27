// The spatial ordinal maps each producer to its immediate neighbours.
// Only recipes and borrowed byte pointers cross an ordered fold.
#pragma once
#include "field_disclosure.h"
#include "../tile_record.h"

namespace cca::field::program {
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
    Arena ranks,staging;
    Readers readers;
    Tracks result{};
    Columns* columns=nullptr;
    Size pitch=0;
    MaskColumn* levels=nullptr;
    OctetsMap extra{};
    void combine(Worker&,mesh_tile,Size);
    void publish(Worker&);
    void summarize(Worker& w);
    void order(Worker&,Ranked*,Size);
    void group(Worker&,Ranked*,Size,const Size*,Size);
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
    U64 active_channels,through,occupied,air_payload;
    RankRow** grid;
    Size rows;
    Neighbours<Tracks> neighbours;

    // A merge touches only temporal addresses present in both operands.
    // Unrelated tracks pass through by reference. A consumed descriptor
    // table is returned to the last reader's cache at this join.
    static Tracks merge(void*,Worker& w,Tracks a,Tracks b) {
        if(!a.size) return b;
        if(!b.size) return a;
        Tracks r{};
        r.pages.enter(w.output);
        r.first=r.pages.array<Track>(a.size+b.size);
        Size i=0,j=0;
        while(i<a.size && j<b.size) {
            auto& x=a.first[i];auto& y=b.first[j];
            if(x.key<y.key) {r.first[r.size++]=x;++i;continue;}
            if(y.key<x.key) {r.first[r.size++]=y;++j;continue;}
            for(U32 c=0;c<4;++c) if(y.channel[c]) {
                if(x.channel[c]) x.channel[c]->merge(w,*y.channel[c]);
                else x.channel[c]=y.channel[c];
            }
            r.first[r.size++]=x;++i;++j;
        }
        while(i<a.size) r.first[r.size++]=a.first[i++];
        while(j<b.size) r.first[r.size++]=b.first[j++];
        a.pages.retire(w.output);b.pages.retire(w.output);
        return r;
    }
    struct SectionValue {
        Fragment data;
        U64 channels,high[4];
    };
    void disclose(Worker& w,Tracks tracks) {
        const auto& g=*geometry;
        const auto n=g.n>1?g.height+2:1;
        auto* pending=w.output.make<Size>(Size(n));
        auto* parts=w.output.array<SectionValue>(n);
        auto* pages=w.output.make<Arena>(tracks.pages);
        Size first=0;
        auto submit=[&](U32 j,U32 id,const Section& section,U32 end) {
            auto lo=first,hi=tracks.size;
            while(lo<hi) {
                const auto mid=lo+(hi-lo)/2;
                if(tracks.first[mid].key<end) lo=mid+1;else hi=mid;
            }
            Range range{first,lo};
            first=lo;
            auto complete=To<SectionValue>::bind(w,[=,this,slot=section.slot](Worker& q,SectionValue x) {
                parts[j]=x;
                pub->layer[id].order.offer(q,slot,x.data);
                q.arrived(*pending,[=,this](Worker& lane) {
                    U64 high[4]{};
                    for(Size i=0;i<n;++i) {
                        active_channels+=parts[i].channels;
                        for(U32 c=0;c<4;++c) high[c]=std::max(high[c],parts[i].high[c]);
                    }
                    for(auto finish:high) through+=finish;
                    pages->retire(lane.output);
                });
            });
            tiles::adjacent(w,range,4,
              [this,rows=tracks.first](Worker& q,Range r,To<SectionValue> out) {
                SectionValue part{};
                for(auto i=r.lo;i<r.hi;++i) {
                    auto& x=rows[i];
                    U32 tick=x.key?geometry->pivot[x.key-1].tick:0;
                    for(U32 c=0;c<4;++c) if(x.channel[c]) {
                        ++part.channels;part.high[c]=std::max(part.high[c],U64(tick)+1);
                        part.data.merge(q,*x.channel[c]);
                    }
                }
                out(q,part);
              },[](Worker& q,SectionValue a,SectionValue b) {
                a.data.merge(q,b.data);a.channels+=b.channels;
                for(U32 c=0;c<4;++c) a.high[c]=std::max(a.high[c],b.high[c]);
                return a;
              },complete);
        };
        submit(0,2*depth,*g.domain[2*depth].head,1);
        if(g.n>1) for(U32 d=0;d<=g.height;++d) {
            const auto& part=*g.basis[d*(g.depth+1)+depth];
            submit(d+1,2*std::max(depth,d)+1,part,1+part.first+part.count);
        }
    }
    void bind(Worker& w,const Geometry& g,Publication& publication,U32 d,Size capacity) {
        geometry=&g;pub=&publication;depth=d;
        grid=w.output.array<RankRow*>(capacity);
    }
    void launch(Worker& w) {
        if(!rows) {disclose(w,Tracks{});return;}
        const auto grain=hardware().l1/8;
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
    const auto& g=*owner->geometry;
    auto& slab=w.team->pages();
    Size n=0,parts=0;
    for(auto* row:rows) {
        n+=row->results.size();
        parts+=!row->results.empty();
    }
    staging.enter(w.output);
    if(!n) {order(w,nullptr,0);return;}
    auto* ranges=staging.array<RankSegment>(parts);
    Size cursor=0,head=0;
    for(auto* row:rows) if(!row->results.empty()) {
        const auto base=(byte_offset(slab,row->results.data())>>3)-2*cursor;
        cursor+=row->results.size();
        ranges[head++]={base,row->interval.base,cursor};
    }
    Directory::index(w,staging,ranges,parts,n,[this,&g,n,ranges](Worker& q,SpanIndex* index) {
        staging.enter(q.output);
        auto* selected=staging.make<Records>();
        selected->open(q,staging,n,index,ranges,g.position);
        selected->select<Ranked>(q,staging,[this](Worker& r,Ranked* items,Size live){
            order(r,items,live);
        });
    });
}
inline void Neighbourhood::order(Worker& w,Ranked* items,Size live) {
    const auto& g=*owner->geometry;
    readers={1,this,[](void* ctx,Worker& lane) {
        auto* n=static_cast<Neighbourhood*>(ctx);
        n->ranks.retire(lane.output);
    }};
    for(auto* row:rows) {
        auto* p=row->owner;
        w.arrived(p->fragments,[p](Worker& q){p->labels.retire(q.output);});
    }
    if(!live) {publish(w);return;}
    std::atomic_ref<U64>(owner->occupied).fetch_add(live,std::memory_order_relaxed);
    staging.enter(w.output);
    Order::by_key(w,staging,items,live,std::bit_width(g.n-1),
        [this,live](Worker& q,Ranked* sorted) {
            if(sorted[0].tick==sorted[live-1].tick) {
                Size limits[]={0,live};
                group(q,sorted,live,limits,1);
                return;
            }
            staging.enter(q.output);
            auto* boundaries=staging.make<Records>();
            boundaries->open(q,staging,live,sorted);
            boundaries->select<Size>(q,staging,[=,this](Worker& r,Size* starts,Size count){
                group(r,sorted,live,starts,count);
            });
        });
}
inline void Neighbourhood::group(Worker& w,Ranked* items,Size live,const Size* starts,Size entries) {
    const auto& slab=w.team->pages();
    staging.enter(w.output);
    result.pages.enter(w.output);
    result.first=result.pages.array<Track>(entries);
    result.size=entries;
    columns=staging.array<Columns>(entries);
    for(Size j=0;j<entries;++j) {
        const Size start=starts[j],count=starts[j+1]-start;
        columns[j]={byte_offset(slab,items+start),count};
        columns[j].column=pitch;
        pitch+=12*ceil_div(count,16);
        result.first[j]={items[start].tick,{}};
    }
    auto view=borrow(slab,columns,entries,sizeof(Columns)/8,8,TILE_I64);
    RowPool::offer(w,Kernel::ChannelCount,inventory,view,live,
                   live*(sizeof(Ranked)+sizeof(RankWord))+entries*sizeof(Columns),12*live,
                   [this,view,live](Worker& q){combine(q,view,live);},nullptr,pitch);
}
inline void Neighbourhood::combine(Worker& w,mesh_tile x,Size live) {
    ranks.enter(w.output);
    const auto& slab=w.team->pages();
    const auto& g=*owner->geometry;
    const auto d=owner->depth;
    Size total=0,n=0,parts=0,air_bytes=0;
    for(Size i=0;i<result.size;++i) {
        auto& p=columns[i];
        const auto k=result.first[i].key;
        const auto t=k?g.pivot[k-1].tick:0;
        const auto h=pyramid_height(g.domain[g.layer(d,t)].extent);
        Size bytes=0;
        for(U32 c=0;c<4;++c) {
            bytes+=p.digits[c]+p.more[c];
            if(p.digits[c]) n+=h;
            parts+=p.more[c]!=0;
        }
        air_bytes+=p.output;
        p.output=byte_offset(slab,ranks.array<U8>(bytes));
        total+=bytes;
    }
    staging.enter(w.output);
    if(air_bytes) std::atomic_ref<U64>(owner->air_payload).fetch_add(air_bytes,std::memory_order_relaxed);
    levels=staging.array<MaskColumn>(n);
    extra.rows=staging.array<OctetRow>(parts);
    MaskProjection masks{levels};
    auto start=columns[0].input;
    for(Size i=0;i<result.size;++i) {
        const auto& p=columns[i];
        const auto k=result.first[i].key;
        const auto t=k?g.pivot[k-1].tick:0;
        const auto extent=g.domain[g.layer(d,t)].extent;
        const auto base=g.address(d,t),width=g.axis[d].width;
        const auto h=pyramid_height(extent);
        const auto domain=records(slab,p);
        const auto span=domain.back().base-domain.front().base+16;
        auto* cursor=slab.data()+p.output;
        for(U32 c=0;c<4;++c) if(p.digits[c]) {
            cursor+=p.digits[c];
            if(p.more[c]) extra.append(ranks,cursor,p.more[c]);
            cursor+=p.more[c];
            masks.append(ranks,extent,h,std::min<Size>(p.count*2,p.digits[c]),
                         ClaimSource::Channel,p.input-start,p.count,base+c*width,c,span);
        }
    }
    pending=2;
    auto done=[this](Worker& q){q.arrived(pending,[this](Worker& r){publish(r);});};
    RowPool::offer(w,Kernel::ChannelPlace,weave,x,total,
                   live*(sizeof(Ranked)+sizeof(RankWord))+result.size*sizeof(Columns)+2*total,
                   16*live+2*total,[this,done](Worker& q){extra.run(q,done);},nullptr,pitch);
    masks.run(w,{slab.data()+start,live*sizeof(Ranked)},done);
}
inline void Neighbourhood::publish(Worker& w) {
    ranks.enter(w.output);
    const auto& g=*owner->geometry;
    const auto d=owner->depth;
    auto* level=levels;
    auto* more=extra.rows;
    for(Size i=0;i<result.size;++i) {
        auto& x=result.first[i];
        const auto t=x.key?g.pivot[x.key-1].tick:0;
        const auto h=pyramid_height(g.domain[g.layer(d,t)].extent);
        x.disclose(w,level,h,columns[i],more,readers);
    }
    staging.retire(w.output);
    for(auto* row:rows) row->owner->users.drop(w);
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
