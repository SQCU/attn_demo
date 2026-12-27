// A ready row names a span of occupied sites in the original pages.
// Only its position in a physical submission depends on arrival order.
// Its coefficient addresses and disclosure rank come from the parser.
#pragma once
#include "field_rank.h"

namespace cca::field::program {
struct Machine {
    struct Batch {
        std::span<Square*> members;
        Arena table;
        Projector projector;
        RunStats& cost() {return members.front()->tally.device;}
    };
    Devices* engines;
    const Geometry* geometry;
    struct Member {Square* square;Member* next;};
    struct Ready {Size size,count;Member *first,*last;};
    Pack<Ready> pack;
    bool observe;

    void open(Worker&,TimeGrid& grid,Devices& devices,bool audit) {
        engines=&devices;geometry=grid.geometry;observe=audit;
        const Size page=std::bit_floor(hardware().share/sizeof(LiftSite));
        pack.capacity=devices.spatial?std::min(devices.spatial,page):page;
        pack.remaining=0;
        for(auto* s=grid.first;s;s=s->parent) pack.remaining+=s->squares;
        grid.context=this;
        grid.direct=devices.air.depth!=0;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            auto& self=*static_cast<Machine*>(ctx);
            auto* member=r.output.make<Member>(&s,nullptr);
            auto* ready=r.output.make<Ready>(s.lanes,Size(1),member,member);
            bool last=self.pack.push(r,*ready,[](Ready& a,Ready& b){
                a.last->next=b.first;a.last=b.last;
                a.count+=b.count;a.size+=b.size;
            },[&self](Worker& w,Ready& group) {
                auto* b=w.output.make<Batch>();
                auto** members=w.output.array<Square*>(group.count);
                b->members={members,group.count};
                for(auto* p=group.first;p;p=p->next) *members++=p->square;
                self.lift(w,*b,group.size);
            });
            if(last) r.team->finish_input();
        };
    }

    static void publish(Worker& w,Batch& batch) {
        batch.table.retire(w.output);
        for(auto* s:batch.members) {
            s->consumed(w);
            RankPlan::publish(w,*s);
        }
    }
    void project(Worker& w,Batch& b) {
        b.table.retire(w.output);
        b.table.enter(w.output);
        for(auto* s:b.members) for(auto& sig:s->signals) sig.inputs.retire(w.output);
        auto& p=b.projector;
        auto& g=*geometry;
        p.begin(w,g,b.members,b.table);
        for(auto* s:b.members) p.collect(w,g,*s,observe);
        if(!p.nr) {publish(w,b);return;}
        if(g.wide || !engines->air.depth) {
            for(auto* s:b.members) s->tally.device.cpu_products+=s->tally.products;
            b.cost().cpu_wide_lanes+=p.work;
            map_rows(w,p.x,p.y,Projector::contract,[&b](Worker& q){publish(q,b);});
            return;
        }
        for(auto* s:b.members) s->tally.device.gpu_products+=s->tally.products;
        b.cost().gpu_lanes+=p.work;
        b.cost().q32_slots+=p.capacity;
        b.cost().q32_rows+=p.nr;
        // Three unconditional words per filter row. Only empty results
        // need the fourth word, which locates their pointer to clear.
        b.cost().q32_inputs+=24*p.nr+sizeof(Point)*p.np+sizeof(Quad)*p.packed;
        engines->apply(w,p.x,p.y,{Kernel::Project,nullptr,0,p.work},[&b](Worker& q,const Operation& op) {
            ++b.cost().gpu_calls;b.cost().gpu_ns+=op.ns;
            publish(q,b);
        });
    }
    static void host_lift(Worker& w,mesh_tile view,mesh_tile) {
        auto& slab=w.team->pages();
        auto& r=*row<LiftRun>(slab,view,0);
        auto* cells=reinterpret_cast<LiftSite*>(slab.data()+r.offset);
        U32 head=0,mask[3]{},channels[3]{},n[3]{};
        auto* rows=reinterpret_cast<Sample*>(slab.data()+r.target);
        auto* values=reinterpret_cast<Quad*>(slab.data()+r.target+8*r.values);
        const U32 width=std::popcount(r.starts);
        for(U32 m=r.starts;m;m&=m-1) {
            const auto bit=m&-m,tail=m&(m-1);
            const auto span=r.columns&((tail&-tail)-bit);
            auto& cell=cells[head++];
            auto eval=[&](unsigned t) {
                std::array<int,16> x;
                for(unsigned i=0;i<16;++i) x[i]=U8(cell.pair[i/4]>>(32*t+8*(i%4)));
                return lift_round(lift_linear(x),[](int a,unsigned s){return a>>s;});
            };
            auto a=eval(0),b=eval(1);
            for(unsigned j=0;j<3;++j) {
                Quad quad;
                for(unsigned c=0;c<4;++c) quad[c]=int16_t(b[4*j+c]-a[4*j+c]);
                if(!std::bit_cast<U64>(quad)) continue;
                mask[j]|=span;
                for(auto v:quad) channels[j]+=(v!=0)*std::popcount(span);
                values[j*width+n[j]++]=quad;
            }
        }
        for(U32 j=0;j<3;++j)
            rows[j*r.stride]={r.tick,U16(r.starts&mask[j]),U16(channels[j]),
                            (byte_offset(slab,values+j*width)<<16)|mask[j]};
    }
    void lift(Worker& w,Batch& b,Size sites) {
        for(auto* s:b.members) s->dest->pages.enter(w.output);
        if(!sites) {project(w,b);return;}
        b.table.enter(w.output);
        auto& slab=w.team->pages();
        Size n=0;
        for(auto* s:b.members) for(auto& sig:s->signals) n+=sig.runs;
        auto* runs=b.table.array<LiftRun>(n);
        // Partition independent output coordinates from both ends.
        // Their tensor indices remain consecutive with no second scan.
        U32 left=0,right=U32(sites);
        auto* front=runs;
        auto* back=runs+n;
        for(auto* s:b.members) for(auto& sig:s->signals) {
            auto& arena=observe?w.output:s->dest->pages;
            auto* digits=static_cast<Byte*>(arena.get(sig.digits,alignof(RankWord)));
            for(auto* g=sig.groups;g;g=g->next) {
                auto* label=g->labels;
                auto* value=g->values;
                for(auto source:g->runs) {
                    const U32 width=std::popcount(source.starts);
                    auto target=byte_offset(slab,label);
                    if(engines->air.depth && geometry->isolated(source.tick)) {
                        label->source=byte_offset(slab,digits);
                        digits+=source.digit_bytes();
                        *front++={source.offset,left,source.starts,source.columns,
                                  target,source.tick,U16(g->runs.size()),0};
                        left+=width;
                    } else {
                        right-=width;
                        auto skip=(byte_offset(slab,value)-target)/sizeof(Quad);
                        *--back={source.offset,right,source.starts,source.columns,
                                 target,source.tick,U16(g->runs.size()),U16(skip)};
                        value+=3*width;
                    }
                    ++label;
                }
            }
        }
        auto x=borrow(slab,runs,n,4,8,TILE_I64);
        if(!engines->air.depth) {
            b.cost().cpu_color+=sites;
            map_rows(w,x,{},host_lift,[this,&b](Worker& q){project(q,b);});
            return;
        }
        Operation op{Kernel::Lift,nullptr,0,sites};
        op.isolated_rows=Size(front-runs);
        engines->apply(w,x,{},op,[this,&b](Worker& q,const Operation& result) {
            b.cost().air_color+=result.lanes-result.tensor_sites;
            b.cost().ane_color+=result.tensor_sites;
            b.cost().ane_lanes+=result.planes*engines->spatial;
            if(result.planes) {
                b.cost().ane_calls+=result.planes;
                b.cost().ane_ns+=result.ns;
                b.cost().ane_submit_ns+=result.submit_ns;
                b.cost().gather_ns+=result.gather_ns;
                b.cost().ready_ns+=result.ready_ns;
                b.cost().queue_ns+=result.queue_ns;
                b.cost().reply_ns+=result.reply_ns;
                b.cost().scatter_ns+=result.scatter_ns;
            }
            project(q,b);
        });
    }
};
} // namespace cca::field::program
