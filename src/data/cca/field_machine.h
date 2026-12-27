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
        pack.capacity=devices.spatial?devices.spatial:
            std::bit_floor(hardware().share/(2*sizeof(Quad)));
        pack.remaining=0;
        for(auto* s=grid.first;s;s=s->parent) pack.remaining+=s->squares;
        grid.context=this;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            auto& self=*static_cast<Machine*>(ctx);
            auto* member=r.output.make<Member>(&s,nullptr);
            auto* ready=r.output.make<Ready>(s.lanes,Size(1),member,member);
            self.pack.push(r,*ready,[](Ready& a,Ready& b){
                a.last->next=b.first;a.last=b.last;
                a.count+=b.count;a.size+=b.size;
            },[&self](Worker& w,Ready& group) {
                auto* b=w.output.make<Batch>();
                auto** members=w.output.array<Square*>(group.count);
                b->members={members,group.count};
                for(auto* p=group.first;p;p=p->next) *members++=p->square;
                self.project(w,*b);
            });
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
            b.cost().cpu_color+=p.sites;
            map_rows(w,p.x,p.y,Projector::contract,[&b](Worker& q){publish(q,b);});
            return;
        }
        for(auto* s:b.members) s->tally.device.gpu_products+=s->tally.products;
        b.cost().gpu_lanes+=p.work;
        b.cost().q32_slots+=p.capacity;
        // The projection consumes the mapped ANE plane directly. Its
        // ordinal comes from the same Point used by the sparse sum.
        // Additional occupied sites use the matrix in AIR registers.
        auto* port=p.sites>=engines->spatial?engines->ane.acquire(w.id,p.work):nullptr;
        Operation op{Kernel::Project,nullptr,0,p.work};
        op.tensor_sites=port?engines->spatial:0;
        b.cost().air_color+=p.sites-op.tensor_sites;
        if(port) {
            b.cost().ane_color+=op.tensor_sites;b.cost().ane_lanes+=op.tensor_sites;
            ++b.cost().ane_calls;
        }
        engines->apply(w,p.x,p.y,op,[&b](Worker& q,const Operation& result) {
            ++b.cost().gpu_calls;
            if(result.tensor_sites) {
                b.cost().ane_ns+=result.ns;
                b.cost().ane_submit_ns+=result.submit_ns;
            } else b.cost().gpu_ns+=result.ns;
            publish(q,b);
        },port);
    }
};
} // namespace cca::field::program
