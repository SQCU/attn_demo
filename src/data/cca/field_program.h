// The graph has local fan-ins only. Column i waits for its overlapping
// descriptors. A low is routed to its parent. A disclosure waits for
// exactly the spatial shells contributing to its joint depth.
#pragma once
#include "field_indexed.h"

namespace cca::field::program {

struct Segment {
    Segment* next;
    U32 tick;
    Series series;
    Strip* strip;
};
struct RunPair {Segment* front[2];};
struct Band {
    Size pending,lifting;
    U32 y,count;
    Slice* input;
    Band* parent;
    Band* children;
    U32 rows;
    Region* live;
    RunPair runs[steps+1],observations[steps+1];
    Metrics stats;
};
struct Shell {
    U32 k,nrows;
    Band* bands;
    Part** parts;
    Series** observed;
};

struct Graph {
    Geometry g;
    Source source;
    Publication publication;
    Shell* shells;
    Size* pending;
    Size clock_size;
    bool observe;
    tiles::Devices* machine;

    // A band turns its own bounded records directly into the final
    // support and value strips. Only neighbouring rank edges and word
    // offsets remain to be joined by later arrivals.
    void drain(Worker& w,Band& band,U32 d) {
        if(!band.count) return;
        auto saved=w.temporary.mark();
        auto** index=zeros<Segment*>(w.temporary,g.n);
        auto phase=[&](U32 k,U32 which,U32 start,U32 stop,bool raw) {
            auto& bins=raw?band.observations[k]:band.runs[k];
            auto*& first=bins.front[which];
            for(U32 slot=start;slot<stop;++slot) for(U32 col=0;col<band.count;++col) {
                auto* stream=band.live[col].fragment[slot];
                if(!stream) continue;
                auto* p=raw?stream->observation.first:stream->projected.first;
                while(p) {
                    auto* next=p->next;
                    auto*& entry=index[p->tick];
                    if(!entry) {
                        entry=w.output.make<Segment>();
                        entry->tick=p->tick;
                        entry->next=first;first=entry;
                    }
                    p->next=nullptr;
                    entry->series.append(p);
                    p=next;
                }
            }
            const auto depth=k==steps?0:d-k;
            for(auto* seg=first;seg;seg=seg->next) {
                const auto t=seg->tick;
                index[t]=nullptr;
                if(raw) continue;
                const auto id=g.layer(depth,t);
                const auto& dest=publication.layer[id];
                auto* strip=w.output.make<Strip>();
                strip->encode(w,seg->series,g.address(depth,t),g.axis[depth].width,
                              dest.extent,dest.out.dictionary);
                seg->series={};
                seg->strip=strip;
            }
        };
        for(U32 k=0;k<std::min(d,steps);++k) {
            const U32 a=first_row(k),b=a+(side>>(k+1)),c=first_row(k+1);
            phase(k,0,a,b,false);phase(k,1,b,c,false);
            if(observe) {phase(k,0,a,b,true);phase(k,1,b,c,true);}
        }
        if(d<=steps) {
            phase(steps,0,root_slot,root_slot+1,false);
            if(observe) phase(steps,0,root_slot,root_slot+1,true);
        }
        for(U32 i=0;i<band.count;++i) band.live[i].records.retire(w.output);
        w.temporary.restore(saved);
    }
    void complete(Worker& w,U32 id) {
        auto mark=w.temporary.mark();
        Size n=0;
        U64 seen=0;
        auto* ports=w.temporary.array<Part*>(domain_width(id));
        for(auto* section=g.domain[id].head;section;section=section->next) {
            const auto d=section->d;
            auto& shell=shells[d];
            // Repeated spatial depths above the diagonal share the
            // same strips. Only one visit order mutates a given tick.
            if(!(seen&(U64(1)<<d))) {
                for(U32 phase=0;phase<2;++phase) for(U32 y=0;y<shell.nrows;++y) {
                    const auto& band=shell.bands[y];
                    for(auto* s=band.runs[shell.k].front[phase];s;s=s->next) {
                        if(g.layer(d,s->tick)!=id) continue;
                        auto*& p=shell.parts[s->tick];
                        if(!p) p=w.output.make<Part>();
                        p->add(s->strip);
                    }
                    if(!observe) continue;
                    for(auto* s=band.observations[shell.k].front[phase];s;s=s->next) {
                        if(g.layer(d,s->tick)!=id) continue;
                        auto*& q=shell.observed[s->tick];
                        if(!q) q=w.output.make<Series>();
                        q->absorb(s->series);
                    }
                }
                seen|=U64(1)<<d;
            }
            for(U32 i=0;i<section->count;++i) {
                if(auto* p=shell.parts[g.tick(*section,i,id)]) ports[n++]=p;
            }
        }
        publication.layer[id].close(w,id,clock_size,{ports,n});
        w.temporary.restore(mark);
    }
    Size domain_width(U32 id) const {
        Size n=0;
        for(auto* p=g.domain[id].head;p;p=p->next) n+=p->count;
        return n;
    }
    template<class F> void outputs(U32 d,F visit) const {
        visit(2*d);
        if(g.n>1) for(U32 td=d;td<=std::max(d,g.height);++td) visit(2*td+1);
    }

    void promoted(Worker& w,Resident& resident,Band& band,U32 x) {
        struct Item {Item* next;U32 x,y,color;};
        auto** at=zeros<Item*>(w.temporary,g.n);
        U32 start=g.n,stop=0;
        for(U32 y=0;y<band.rows;++y) {
            auto& child=band.children[y];
            for(U32 j=0;j<child.count;++j) {
                const auto& below=child.live[j];
                if(below.column/side!=x) continue;
                for(auto* p=below.lows;p;p=p->next) {
                    auto*& q=at[p->tick];
                    q=w.temporary.make<Item>(q,below.column%side,y,p->value);
                    start=std::min(start,p->tick);stop=std::max(stop,p->tick+1);
                }
            }
        }
        for(U32 t=start;t<stop;++t) if(at[t]) {
            for(auto* q=at[t];q;q=q->next) resident.change.set(q->x,q->y,1,q->color);
            resident.arrive(t);
        }
    }

    void lifted(Worker& w,U32 d,Band& row) {
        // Promoted lows are disjoint from rank packets. A parent may
        // start while its children are draining the detail runs.
        if(auto* p=row.parent) w.arrived(p->pending,[=,this](Worker& r) {
            r.submit(p->y,[=,this](Worker& q){schedule(q,d-steps,*p);});
        });
        for(auto* s=row.input;s;s=s->previous) s->pages.retire(w.output);
    }

    void sealed_row(Worker& w,U32 d,Band& row) {
        for(U32 j=0;j<row.count;++j) row.stats+=row.live[j].tally;
        drain(w,row,d);
        for(U32 k=0;k<=std::min(steps,d);++k) {
            if(k==steps && d>steps) break;
            outputs(d-k,[&](U32 id) {
                w.arrived(pending[id],[=,this](Worker& r) {
                    r.submit(id,[=,this](Worker& q){complete(q,id);});
                });
            });
        }
    }

    struct Port {
        Graph* graph;
        Band* band;
        Region* region;
        U32 depth;
        Size* remaining;
        void publish(Worker& r) const {
            r.arrived(*remaining,[self=*this](Worker& q) {
                self.graph->sealed_row(q,self.depth,*self.band);
            });
        }
        void contract(Worker& r,Signal& signal,tiles::ColorSlot* colour) const {
            const Geometry& g=graph->g;
            auto* gpu=(g.filter_words && !g.wide_gpu)?graph->machine->projection(r.id):nullptr;
            {
                region->records.enter(r.output);
                Projector project(g,r,region->records,region->tally,graph->observe,gpu);
                for(U32 j=0;j<=root_slot;++j) if(signal.history[j].head) {
                    auto* port=region->records.make<Stream>();
                    region->fragment[j]=port;
                    project.apply(signal.history[j],signal.base[j],*port);
                }
            }
            if(colour) colour->release();
            if(gpu && gpu->outputs) {
                gpu->send(r.defer(r.id,[gpu,self=*this](Worker& q) {
                    self.region->records.enter(q.output);
                    Projector::receive(self.region->records,*gpu,self.region->tally);
                    gpu->release();
                    self.publish(q);
                }));
            } else {
                if(gpu) gpu->release();
                publish(r);
            }
        }
        void lift(Worker& r,Paint* paint,U32 seed) const {
            auto mark=r.temporary.mark();
            auto* colour=graph->machine->color(r.id);
            auto& store=colour?colour->history:r.temporary;
            auto* data=store.make<Signal>();
            Resident tile(graph->g,r,*region,depth,band->y,seed,store,*data,colour);
            if(band->children) graph->promoted(r,tile,*band,region->column);
            else scan_paint(tile,paint,graph->source.background);
            tile.finish();
            r.arrived(band->lifting,[self=*this](Worker& q) {
                self.graph->lifted(q,self.depth,*self.band);
            });
            if(colour && colour->used) {
                colour->send(r.defer(r.id,[colour,data,self=*this](Worker& q) {
                    data->receive(*colour,self.region->tally);
                    self.contract(q,*data,colour);
                }));
            } else contract(r,*data,colour);
            r.temporary.restore(mark);
        }
    };

    void schedule(Worker& w,U32 d,Band& band) {
        const auto nx=U32(ceil_div(g.axis[d].x,side));
        auto** paints=zeros<Paint*>(w.output,nx);
        auto* active=zeros<U8>(w.output,nx);
        if(!band.children) {
            // Slices were linked in reverse clock order. Prepending to
            // a column gives real-time order without a sort or lock.
            for(auto* s=band.input;s;s=s->previous) for(auto* p=s->head;p;p=p->next) {
                auto& first=paints[p->column];
                p->later=first;first=p;active[p->column]=1;
            }
        } else for(U32 y=0;y<band.rows;++y) {
            auto& below=band.children[y];
            for(U32 i=0;i<below.count;++i) {
                auto& child=below.live[i];
                if(child.lows) active[child.column/side]=1;
            }
        }
        if(d<=steps) active[0]=1;
        band.count=U32(tiles::fold(std::span(active,nx),0u,[](U32 x,U8 y){return x+y;}));
        band.live=zeros<Region>(w.output,band.count);
        U32 used=0;
        for(U32 x=0;x<nx;++x) if(active[x]) band.live[used++].column=x;
        const auto seed=source.head->outside(source.background);
        band.lifting=band.count;
        if(!band.count) {lifted(w,d,band);sealed_row(w,d,band);return;}
        auto* remaining=w.output.make<Size>(band.count);
        map_tiles(w,{band.count,sizeof(Resident)+sizeof(Patch),Size(g.n)*sizeof(Link),1,side*side*4},
          [=,this,&band](Worker& r,Size i) {
            auto& region=band.live[i];
            Port{this,&band,&region,d,remaining}.lift(r,paints[region.column],seed);
          },[](Worker&){});
    }

    Band* grid(Arena& a) {
        pending=zeros<Size>(a,publication.n);
        shells=zeros<Shell>(a,g.depth+1);
        Band *first=nullptr,*below=nullptr;
        for(U32 d=g.depth;;d-=steps) {
            const U32 rows=U32(ceil_div(g.axis[d].y,side));
            auto* band=zeros<Band>(a,rows);
            if(!first) first=band;
            for(U32 k=0;k<std::min(steps,d);++k) shells[d-k]={k,rows,band,nullptr,nullptr};
            for(U32 y=0;y<rows;++y) {
                auto& row=band[y];
                row.y=y;
                if(!below) continue;
                row.children=below+y*side;
                row.pending=row.rows=std::min(side,g.axis[d].y-y*side);
                for(U32 j=0;j<row.rows;++j) row.children[j].parent=&row;
            }
            if(d<=steps) {
                shells[0]={steps,1,band,nullptr,nullptr};
                break;
            }
            below=band;
        }
        for(U32 d=0;d<=g.depth;++d) {
            auto& shell=shells[d];
            shell.parts=zeros<Part*>(a,g.n);
            if(observe) shell.observed=zeros<Series*>(a,g.n);
            outputs(d,[&](U32 id){pending[id]+=shell.nrows;});
        }
        for(auto* f=source.head;f;f=f->next)
            for(U32 y=f->start;y<f->stop;++y) {
                auto& s=f->slices[y-f->start];
                s.previous=first[y].input;first[y].input=&s;++first[y].pending;
            }
        return first;
    }

    void start(Worker& w,Bytes raw,const Vocab* dict,bool audit) {
        observe=audit;
        machine=&tiles::devices();
        source.parse_view(w.output,raw);
        g.build(w.output,source.width,source.height,source.size);
        publication.n=g.layers;
        publication.layer=zeros<Layer>(w.output,g.layers);
        publication.root.dictionary=publication.end.dictionary=dict;
        for(Size i=0;i<g.layers;++i) {
            publication.layer[i].extent=g.domain[i].extent;
            publication.layer[i].out.dictionary=dict;
        }
        clock_size=source.disclose(w,publication);
        auto* bands=grid(w.output);
        const Size rows=ceil_div(source.height,side);
        for(Size y=0;y<rows;++y) if(!bands[y].pending)
            w.submit(y,[=,this](Worker& r){schedule(r,g.depth,bands[y]);});
        map_tiles(w,{source.size,4096*(sizeof(Run)+2),0,1,sizeof(Frame)},
          [=,this](Worker& r,Size i) {
            auto& f=*source.frame[i];
            f.expand_present(r);
            for(U32 j=f.start;j<f.stop;++j)
                r.arrived(bands[j].pending,[=,this](Worker& lane) {
                    lane.submit(j,[=,this](Worker& task){schedule(task,g.depth,bands[j]);});
                });
          },[](Worker&){});
    }

    Metrics report() const {
        Metrics out{};
        for(U32 d=g.depth;;d-=steps) {
            const auto& level=shells[d];
            for(Size i=0;i<level.nrows;++i) out+=level.bands[i].stats;
            if(d<=steps) break;
        }
        return out;
    }
};

// No continuation borrows a caller frame. All publication fragments
// remain valid until the next begin on this owner.
inline const Graph& encode(Bytes raw,const Vocab* book=nullptr,bool observe=false,Team& pool=Team::local()) {
    auto& w=pool.begin();
    auto* graph=w.output.make<Graph>();
    graph->start(w,raw,book,observe);
    pool.finish();
    graph->publication.assign();
    return *graph;
}
} // namespace cca::field::program
