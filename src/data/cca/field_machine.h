// A job is a disjoint set of present rows. Completion hands the same
// rows to their next consumer. Nothing in a job denotes temporal order.
#pragma once
#include "field_rank.h"

namespace cca::field::program {
struct Inboxes {
    struct alignas(128) Port {
        std::atomic<Square*> head{nullptr};
        bool put(Square& s) {
            auto* prev=head.load(std::memory_order_relaxed);
            do s.ready_link=prev;
            while(!head.compare_exchange_weak(prev,&s,std::memory_order_release,std::memory_order_relaxed));
            return !prev;
        }
        Square* claim(){return head.exchange(nullptr,std::memory_order_acquire);}
    };
    Port colour,projection;
};
struct Batch {
    Square** member;
    Size n,lanes;
    Square& first() const {return *member[0];}
    std::span<Square*> all() const {return {member,n};}
};

struct Machine {
    Devices* engines;
    const Geometry* geometry;
    Inboxes* inbox;
    bool observe;
    void open(Worker& w,TimeGrid& grid,Devices& devices,bool audit) {
        engines=&devices;geometry=grid.geometry;observe=audit;
        inbox=w.output.array<Inboxes>(hardware().groups(w.team->size()));
        grid.context=this;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            static_cast<Machine*>(ctx)->offer<true>(r,s);
        };
    }

    // The first writer wakes one packer. If completion takes work first,
    // the earlier notification becomes a no-op. Work remains stealable.
    template<bool Colour> void offer(Worker& w,Square& s) {
        auto& group=inbox[w.group];
        auto& port=Colour?group.colour:group.projection;
        if(port.put(s)) w.submit(w.near(s.index),[this,&port](Worker& q){drain<Colour>(q,port);});
    }
    template<bool Colour> void drain(Worker& w,Inboxes::Port& port) {
        auto* row=port.claim();
        if(!row) return;
        Size count=0;
        for(auto* p=row;p;p=p->ready_link) ++count;
        auto** next=w.output.array<Square*>(count);
        const Size target=Colour?ColorSlot::span:
            std::min(ProjectionSlot::sites,std::max<Size>(1,hardware().share/(4*sizeof(Quad))));
        while(row) {
            Batch batch{next,0,0};
            do {
                *next++=row;
                ++batch.n;batch.lanes+=row->lanes;
                row=row->ready_link;
            } while(row && row->lanes<=target-std::min(target,batch.lanes));
            auto ready=[this,batch](Worker& q) {
                if constexpr(Colour) change_basis(q,batch);
                else project(q,batch);
            };
            if(row) w.submit(w.near(batch.first().index),ready);
            else ready(w);
        }
    }

    static void cpu_colour(Sample& s) {
        const auto n=s.size();
        for(U32 i=0;i<n;++i) s.values[i]=opponent(s.values[i]);
        s.count();
    }
    void change_basis(Worker& w,Batch batch) {
        // A planar ANE strip contains only submitted observations; the
        // unaddressed lanes cannot influence a 1x1 convolution. Samples
        // belong to exactly one engine, including at the end of a strip.
        SlotLease<ColorSlot> job{batch.lanes?engines->color(w.id):nullptr};
        Size waiting=0;
        bool full=false;
        for(auto* square:batch.all()) {
            auto& cost=square->tally.device;
            auto start=job.slot?job.slot->used:0;
            for(auto& signal:square->signals) signal.each([&](Sample& s) {
                const auto n=s.size();
                if(job.slot && !full && n<=ColorSlot::span-job.slot->used) {
                    for(U32 i=0;i<n;++i) job.slot->put(s.values[i]);
                    cost.ane_color+=n;
                } else {
                    full=true;
                    cpu_colour(s);
                    cost.cpu_color+=n;
                }
            });
            if(job.slot && start!=job.slot->used) batch.member[waiting++]=square;
            else offer<false>(w,*square);
        }
        if(!waiting) return;
        batch.n=waiting;
        auto* slot=job.slot;
        job.dispatch(w.defer(w.near(batch.first().index),[this,slot,batch](Worker& q) {
            SlotLease<ColorSlot> received{slot};
            if(!slot->success) throw std::runtime_error("ANE colour contraction");
            auto& cost=batch.first().tally.device;
            ++cost.ane_calls;
            cost.ane_ns+=slot->nanos;
            cost.ane_lanes+=ColorSlot::span;
            Size i=0;
            for(auto* square:batch.all()) {
                for(auto& signal:square->signals) signal.each([&](Sample& s) {
                    if(i>=slot->used) return;
                    const auto n=s.size();
                    for(U32 j=0;j<n;++j) s.values[j]=slot->get(i++);
                    s.count();
                });
            }
            received.release();
            for(auto* square:batch.all()) offer<false>(q,*square);
            drain<true>(q,inbox[q.group].colour);
        }));
    }

    void project(Worker& w,Batch batch) {
        const auto& g=*geometry;
        SlotLease<ProjectionSlot> job{batch.lanes && g.filter_words && !g.wide_gpu?
                                            engines->projection(w.id):nullptr};
        auto* slot=job.slot;
        Size waiting=0;
        for(auto* square:batch.all()) {
            const Size first=slot?slot->outputs:0;
            Projector{g,w,*square,*square->dest,observe,slot}.apply();
            if(slot && first!=slot->outputs) batch.member[waiting++]=square;
            else RankPlan::publish(w,*square);
        }
        if(!waiting) return;
        batch.n=waiting;
        job.dispatch(w.defer(w.near(batch.first().index),[this,slot,batch](Worker& q) {
            SlotLease<ProjectionSlot> received{slot};
            if(!slot->success) throw std::runtime_error("Metal rank contraction");
            auto& cost=batch.first().tally.device;
            ++cost.gpu_calls;cost.gpu_ns+=slot->nanos;
            auto* pages=slot->transfer(q,batch.n);
            received.release();
            for(auto* square:batch.all()) {
                square->dest->external=pages;
                RankPlan::publish(q,*square);
            }
            drain<false>(q,inbox[q.group].projection);
        }));
    }
};
} // namespace cca::field::program
