// Only intersecting producers have a dependency edge to a spatial
// owner. Promotion targets one enclosing owner, never a canvas barrier.
#pragma once
#include "field_resident.h"

namespace cca::field::program {
struct Space;
// Each scale is an antichain. A panel can join any already ready
// panel at the same cut. No child can be held behind its parent.
struct ScaleMaps {
    RowPool time,display,spatial[steps];
    void open(Size squares,U32 levels) {
        time.open(Kernel::Incidence,squares,sizeof(TimeBits),Panel::transpose);
        display.open(Kernel::Timeline,squares,20,Panel::emit_row);
        for(U32 k=0;k<levels;++k)
            spatial[k].open(Kernel::Support,squares,sizeof(LiftSite)+sizeof(U32),support_row);
    }
    void refine(Size n,U32 levels) {
        if(n<=1) return;
        time.refine(n);display.refine(n);
        for(U32 k=0;k<levels;++k) spatial[k].refine(n);
    }
};
struct Projected;
struct Square {
    Owner owner;
    ScaleMaps* maps;
    Size pending;
    Paint* claims;
    Square *parent,*child,*sibling;
    Arena analysis,table,history;
    std::span<Signal> signals;
    Size readers;
    Metrics tally;
    Size index,lanes;
    Projected* dest;
    void consumed(Worker& w) {
        w.arrived(readers,[this](Worker& lane) {
            for(auto& signal:signals) signal.pages.retire(lane.output);
            history.retire(lane.output);
        });
    }
};

// A sparse row directory uses one bit per candidate owner. Its lifetime
// and ordering are independent of the arrival order of the descriptors.
struct Line {
    struct Word {U64 bits;U32 prefix;};
    Square* slots;
    Word* map;
    U32 n;
    struct Span {Span* next;U32 first,end;};
    Span* inputs;
    Square& at(U32 x) const {
        const auto m=map[x/64];
        return slots[m.prefix+std::popcount(m.bits&((U64(1)<<(x%64))-1))];
    }
    void build(Arena& a,U32 d,U32 y,U32 columns,const int* degree,Size& ordinal) {
        if(!columns) return;
        auto size=ceil_div(columns,64);
        n=0;
        int count=0;
        map=zeros<Word>(a,size);
        for(U32 x=0;x<columns;++x) {
            count+=degree[x];
            auto& b=map[x/64];
            if(x%64==0) b.prefix=n;
            if(count) {b.bits|=U64(1)<<(x%64);++n;}
        }
        slots=a.array<Square>(n);
        U32 i=0;
        count=0;
        for(U32 x=0;x<columns;++x) {
            count+=degree[x];
            if(!count) continue;
            auto& r=slots[i++];
            r.owner={d,x,y};r.pending=count;
            r.claims=nullptr;r.parent=r.child=r.sibling=nullptr;
            r.readers=1;r.index=ordinal++;r.lanes=0;
            r.tally={};
        }
    }
};
struct Space {
    U32 depth,columns,rows;
    Line* lines;
    Space* parent;
    Size squares;
    ScaleMaps maps;
};

struct TimeGrid {
    Source* source;
    const Geometry* geometry;
    U32 seed;
    Space* first;
    bool empty;
    void* context;
    void (*on_lift)(void*,Worker&,Square&);
    void plan(Worker& w,Source& input,const Geometry& g) {
        geometry=&g;source=&input;empty=true;
        seed=input.head->outside(input.background);
        auto& a=w.output;
        auto mark=w.temporary.mark();
        Space* below=nullptr;
        for(U32 d=g.depth;;d-=steps) {
            auto* s=a.make<Space>();
            if(below) below->parent=s;else first=s;
            s->depth=d;
            s->columns=U32(ceil_div(g.axis[d].x,side));
            s->rows=U32(ceil_div(g.axis[d].y,side));
            s->lines=zeros<Line>(a,s->rows);
            if(!below) for(auto* f=input.head;f;f=f->next)
                for(U32 y=f->start;y<f->stop;++y) {
                    empty=false;
                    auto*& link=s->lines[y].inputs;
                    link=w.temporary.make<Line::Span>(link,f->x/side,U32(ceil_div(f->right,side)));
                }
            auto* degree=w.temporary.array<int>(Size(s->columns)+1);
            for(U32 y=0;y<s->rows;++y) {
                auto& line=s->lines[y];
                auto children=[&](auto visit) {
                    for(U32 j=y*side;j<std::min((y+1)*side,below->rows);++j) {
                        const auto& row=below->lines[j];
                        for(U32 i=0;i<row.n;++i) visit(row.slots[i]);
                    }
                };
                std::fill_n(degree,Size(s->columns)+1,0);
                if(below) children([&](Square& child) {
                    auto x=child.owner.x/side;
                    ++degree[x];--degree[x+1];
                });
                else for(auto* f=line.inputs;f;f=f->next) {
                    ++degree[f->first];--degree[f->end];
                }
                line.inputs=nullptr;
                if(d<=steps && !degree[0]) {++degree[0];--degree[1];}
                line.build(a,d,y,s->columns,degree,s->squares);
                for(U32 i=0;i<line.n;++i) line.slots[i].maps=&s->maps;
                if(below) children([&](Square& child) {
                    auto& parent=line.at(child.owner.x/side);
                    child.parent=&parent;child.sibling=parent.child;
                    ++child.readers;
                    parent.child=&child;
                });
            }
            s->maps.open(s->squares,std::min(d,steps));
            if(d<=steps) break;
            below=s;
        }
        w.temporary.restore(mark);
    }

    // All child inputs have already been lifted. Only their compact
    // low changes and ticks cross the square boundary.
    void promoted(Worker& w,Square& square,To<Claims> ready) {
        Size n=0;
        for(auto* p=square.child;p;p=p->sibling)
            for(auto& s:p->signals) n+=s.lows.size();
        auto* data=square.analysis.array<Low>(n);
        Size i=0;
        for(auto* p=square.child;p;p=p->sibling) {
            for(auto& s:p->signals) if(!s.lows.empty()) {
                std::copy_n(s.lows.data(),s.lows.size(),data+i);
                i+=s.lows.size();
            }
            p->consumed(w);
        }
        Order::by_key(w,square.analysis,data,n,std::bit_width(geometry->n-1),
            [ready,&square,n](Worker& q,Low* sorted){
                square.analysis.enter(q.output);
                ready(q,Claims::inherited(square.analysis,sorted,n));
            });
    }

    void ready(Worker& w,Square& square) {
        w.submit(square.index,[this,&square](Worker& q){start(q,square);});
    }
    void start(Worker& w,Square& square) {
        auto& a=square.analysis;
        a.enter(w.output);
        auto publish=To<Claims>::bind(w,[this,&square](Worker& q,Claims x){divide(q,square,x);});
        if(square.child) promoted(w,square,publish);
        else Claims::indexed(w,a,square.claims,geometry->n,publish);
    }
    void divide(Worker& w,Square& square,Claims in) {
        auto& a=square.analysis;
        a.enter(w.output);
        square.history.enter(w.output);
        if(!in.size) in={a.make<Claim>(),1};
        auto intervals=partition_by_live_bytes(a,in);
        auto n=intervals.size();
        square.maps->refine(n,square.owner.levels());
        square.signals={zeros<Signal>(square.history,n),n};
        auto use=[this,&square,intervals](Worker& r,Size i,Interval prefix,auto done) {
            lift_changed_sites(r,square.signals[i],*geometry,square.owner,intervals[i],prefix,seed,i==0,square.maps->display,square.maps->spatial,done);
        };
        auto release=[this,&square,intervals](Worker& r) {
            for(auto& p:intervals) p.pages.retire(r.output);
            for(auto& s:square.signals) {square.tally+=s.tally;square.lanes+=s.tally.representatives;}
            square.analysis.retire(r.output);
            if(auto* p=square.parent)
                r.arrived(p->pending,[this,p](Worker& lane){ready(lane,*p);});
            on_lift(context,r,square);
        };
        auto* scan=ordered_scan(a,w,n,Interval{},compose_interval,use,release);
        map_tiles(w,{n,sizeof(Plane)*2,0,1,hardware().l1/2},
          [this,&square,scan,intervals](Worker& r,Size i) {
            intervals[i].summarize(r,square.maps->time,square.owner,source->background,i+1<intervals.size(),
                [scan,i](Worker& q,Interval item){scan->supply(q,i,item);});
          },[](Worker&){});
    }
    void expand(Worker& w) {
        // If every descriptor lies outside the canvas, the root still
        // describes the initial uniform appearance.
        if(empty) {
            auto* p=first;
            while(p->parent) p=p->parent;
            ready(w,p->lines[0].slots[0]);
        }
        map_tiles(w,{source->size,4096*(sizeof(Run)+2),0,1,sizeof(Frame)},
          [this](Worker& r,Size i) {
            source->frame[i]->expand_present(r,[this](Worker& q,U32 x,U32 y,Paint* p) {
                auto& slot=first->lines[y].at(x);
                if(p) {
                    std::atomic_ref<Paint*> head(slot.claims);
                    p->neighbour=head.load(std::memory_order_relaxed);
                    while(!head.compare_exchange_weak(p->neighbour,p,std::memory_order_release,
                                                       std::memory_order_relaxed)) {}
                }
                q.arrived(slot.pending,[this,&slot](Worker& lane){ready(lane,slot);});
            });
          },[](Worker&){});
    }
};
} // namespace cca::field::program
