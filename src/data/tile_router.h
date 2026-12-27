// Physical scheduling of a Mesh operation over borrowed tile views.
// Unit counts are logical. Queue credits use predicted service nanoseconds.
// Neither coordinate ranks nor traversal order depend on a routing choice.
#pragma once
#include "tile.h"
#include <chrono>

namespace cca::tiles {
// The first four ordinals are also the dictionary entries in the AIR archive.
enum class Kernel : unsigned { Match, Select, Measure, Expand, Project, Lift,
                               Incidence, Support, Periodic, Basis, Count };
enum class Engine : unsigned { Vector, Air, Ane, Count };
struct Demand {
    Kernel kind;
    Size lanes,bytes,ops;
    // Memory visibility, accumulator range and shape are facts about the
    // operands. They are independent of engine load or the source format.
    bool shared=true,wide=false;
    Size parallelism=1,plane=0;
};

struct Router {
    using Tick=uint64_t;
    static constexpr unsigned count=unsigned(Engine::Count),kinds=unsigned(Kernel::Count);
    static constexpr const char* tag[kinds]={"match","select","measure","expand",
        "project","lift","incidence","support","periodic","basis"};
    static constexpr const char* runner[count]={"simd","air","ane"};
    static constexpr auto relaxed=std::memory_order_relaxed;
    static Tick now() {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }
    struct alignas(128) Service {
        std::atomic<Tick> lanes{},calls{},elapsed{},rate[16]{};
        auto& estimate(Tick n) {return rate[(std::bit_width(n|1)-1)/4];}
    };
    struct alignas(128) EngineState {
        std::atomic<Tick> queued{};
        Size slots=0;
        // Startup estimates in ns, B/ns and scalar operations/ns. The first
        // completion at a given operation replaces the throughput estimate.
        Tick issue=0,bandwidth=1,compute=1;
        Service service[kinds];
    } state[count];
    Router() {configure(0,0);}
    void configure(Size queues,Size surfaces) {
        auto init=[&](Engine e,Size slots,Tick issue,Tick bytes,Tick ops) {
            auto& p=state[unsigned(e)];
            p.slots=slots;p.issue=issue;p.bandwidth=bytes;p.compute=ops;
        };
        init(Engine::Vector,hardware().workers,0,12,8);
        init(Engine::Air,queues,15000,506,969);
        init(Engine::Ane,surfaces,50800,146,15810);
    }

    // ANE consumes the static integral lift. Its gather and its exact
    // rounding/pack are part of the same route. A partial plane can instead
    // use the direct product at the very same coordinates.
    static bool implements(Engine e,const Demand& op) {
        if(op.kind==Kernel::Periodic) return e==Engine::Air;
        if(op.kind==Kernel::Basis) return e==Engine::Ane;
        if(e==Engine::Vector) return true;
        if(!op.shared || op.wide) return false;
        return e==Engine::Air || op.kind==Kernel::Lift;
    }
    struct Route {
        Router* pool;
        Engine engine;
        Kernel kind;
        Tick lanes,charge,issued,backlog,parallel;
        void complete(Tick service=0) const {
            auto& p=pool->state[unsigned(engine)];
            auto& s=p.service[unsigned(kind)];
            const Tick ns=now()-issued;
            p.queued.fetch_sub(charge,relaxed);
            s.calls.fetch_add(1,relaxed);
            s.lanes.fetch_add(lanes,relaxed);
            s.elapsed.fetch_add(ns,relaxed);
            // Do not feed time spent behind already reserved work back
            // into per-lane cost. Fused commands share the issue floor.
            const Tick execution=service?service:(ns>backlog+p.issue?ns-backlog-p.issue:0);
            if(!execution || !lanes) return;
            const Tick sample=execution*parallel*256/lanes;
            auto& rate=s.estimate(lanes);
            auto prior=rate.load(relaxed);
            const Tick next=prior?(prior*7+sample+4)/8:sample;
            rate.compare_exchange_strong(prior,next,relaxed);
        }
    };
    Route route(Demand op) {
        Route best{};
        Tick finish=~Tick(0);
        for(unsigned i=0;i<count;++i) {
            auto& p=state[i];
            const auto e=Engine(i);
            if(!p.slots || !implements(e,op)) continue;
            const Tick parallel=e==Engine::Vector?std::min(op.parallelism,p.slots):1;
            auto& s=p.service[unsigned(op.kind)];
            const Tick rate=s.estimate(op.lanes).load(relaxed);
            const Tick bytes=e==Engine::Ane?128*op.plane:op.bytes;
            const Tick ops=e==Engine::Ane?1024*op.plane:op.ops;
            const Tick roof=std::max(ceil_div(bytes,p.bandwidth),ceil_div(ops,p.compute));
            const Tick cost=std::max<Tick>(roof,(rate*op.lanes+255)/256);
            const Tick debt=e==Engine::Vector && parallel==1?0:p.queued.load(relaxed)/p.slots;
            const Tick ns=debt+p.issue+ceil_div(cost,parallel);
            if(ns>=finish) continue;
            finish=ns;
            best={this,e,op.kind,op.lanes,cost+p.issue,0,debt,parallel};
        }
        state[unsigned(best.engine)].queued.fetch_add(best.charge,relaxed);
        best.issued=now();
        return best;
    }
    // Both implementations publish through exactly the same continuation.
    // This boundary owns the credit up to, and only up to, publication.
    template<class Local,class Remote,class Done>
    void map(Worker& w,Demand demand,Local local,Remote remote,Done done) {
        auto r=route(demand);
        auto ready=[r,done](Worker& q,auto... result) {
            r.complete();
            done(q,result...);
        };
        if(r.engine==Engine::Vector) local(w,ready);
        else remote(w,r.engine,ready);
    }
    template<class F> void report(F field) const {
        for(unsigned k=0;k<kinds;++k) for(unsigned i=0;i<count;++i) {
            auto& s=state[i].service[k];
            const Tick calls=s.calls.load(relaxed);
            if(!calls) continue;
            auto emit=[&](const char* name,Tick n) {
                char key[80];
                std::snprintf(key,sizeof(key),"route_%s_%s_%s",tag[k],runner[i],name);
                field(key,n);
            };
            emit("calls",calls);
            emit("lanes",s.lanes.load(relaxed));
            emit("ns",s.elapsed.load(relaxed));
        }
        for(unsigned i=0;i<count;++i) {
            char key[80];
            std::snprintf(key,sizeof(key),"route_%s_outstanding_ns",runner[i]);
            field(key,state[i].queued.load(relaxed));
        }
    }
};
} // namespace cca::tiles
