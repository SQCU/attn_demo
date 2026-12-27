// A ready row names a span of occupied sites in the original pages.
// Only its position in a physical submission depends on arrival order.
// Its coefficient addresses and disclosure rank come from the parser.
#pragma once
#include "field_rank.h"

namespace cca::field::program {
struct Machine {
    struct Batch {
        std::span<Square*> members;
        Size waiting;
        Arena table;
        Projector projector;
        RunStats& cost() {return members.front()->tally.device;}
    };
    Devices* engines;
    const Geometry* geometry;
    Batch* groups;
    std::atomic<Size> next{0};
    Size width;
    bool observe;

    void open(Worker& w,TimeGrid& grid,Devices& devices,bool audit) {
        engines=&devices;geometry=grid.geometry;observe=audit;
        Size n=0;
        for(auto* s=grid.first;s;s=s->parent) n+=s->squares;
        auto** members=w.output.array<Square*>(n);
        width=std::max<Size>(1,ceil_div(n,3*w.team->size()));
        groups=w.output.array<Batch>(ceil_div(n,width));
        for(Size i=0;i<n;i+=width) {
            auto& batch=groups[i/width];
            batch.waiting=std::min(width,n-i);
            batch.members={members+i,batch.waiting};
        }
        grid.context=this;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            auto& self=*static_cast<Machine*>(ctx);
            auto i=self.next.fetch_add(1,std::memory_order_relaxed);
            auto& b=self.groups[i/self.width];
            b.members[i%self.width]=&s;
            r.arrived(b.waiting,[&](Worker& lane){self.basis(lane,b);});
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
        b.table.enter(w.output);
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
        b.cost().q32_slots+=p.issued;
        engines->apply(w,p.x,p.y,{Kernel::Project,nullptr,0,p.work},
            [&b](Worker& q,const Operation& op) {
                ++b.cost().gpu_calls;b.cost().gpu_ns+=op.ns;
                publish(q,b);
            });
    }

    static void host_basis(Worker& w,mesh_tile run,mesh_tile) {
        auto& pages=w.team->pages();
        const auto& r=*row<SurfaceRun>(pages,run,0);
        auto* begin=reinterpret_cast<Quad*>(pages.data()+r.byte_off);
        for(auto& q:std::span(begin,r.count)) q=opponent(q);
    }
    void basis(Worker& w,Batch& b) {
        b.table.enter(w.output);
        Size lanes=0,spans=0;
        for(auto* s:b.members) {
            lanes+=s->lanes;
            for(auto& signal:s->signals)
                for(auto v:signal.rows) spans+=!v.empty();
        }
        if(!lanes) {project(w,b);return;}
        const auto spatial=engines->ane.depth?engines->spatial:lanes;
        auto& pages=w.team->pages();
        auto* run=b.table.array<SurfaceRun>(spans+ceil_div(lanes,spatial)-1);
        auto surface=strided(surface_slab,0,4,spatial,spatial*2,2,TILE_I16);
        Size n=0,used=0;
        b.waiting=1+ceil_div(lanes,spatial);
        auto completed=[this,&b](Worker& q){
            q.arrived(b.waiting,[this,&b](Worker& r){project(r,b);});
        };
        auto issue=[&]{
            auto x=borrow(pages,run,n,2,8,TILE_I64);
            auto& cost=b.cost();
            auto target=engines->contract(w,x,surface,used,host_basis,
                [completed,&cost](Worker& q,const Operation& op) {
                    auto add=[](uint64_t& sum,uint64_t value) {
                        std::atomic_ref<uint64_t>(sum).fetch_add(value,std::memory_order_relaxed);
                    };
                    if(op.engine==Engine::Ane) {
                        add(cost.ane_ns,op.ns);
                        add(cost.ane_submit_ns,op.submit_ns);
                    }
                    if(op.engine==Engine::Air) add(cost.air_color_ns,op.ns);
                    completed(q);
                });
            switch(target) {
                case Engine::Ane: cost.ane_color+=used;cost.ane_lanes+=spatial;++cost.ane_calls;break;
                case Engine::Air: cost.air_color+=used;++cost.air_color_calls;break;
                case Engine::Cpu: cost.cpu_color+=used;break;
            }
            run+=n;n=used=0;
        };
        for(auto* s:b.members) for(auto& sig:s->signals) for(auto v:sig.rows) {
            if(v.empty()) continue;
            auto* src=v.front().values;
            const auto* end=v.back().values+v.back().size();
            while(src!=end) {
                auto count=std::min<Size>(end-src,spatial-used);
                run[n++]={byte_offset(pages,src),U32(used),U32(count)};
                src+=count;used+=count;
                if(used==spatial) issue();
            }
        }
        if(used) issue();
        completed(w);
    }
};
} // namespace cca::field::program
