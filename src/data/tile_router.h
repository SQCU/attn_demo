// Physical scheduling of a Mesh operation over borrowed tile views.
// Unit counts are logical. Queue credits use predicted service nanoseconds.
// Neither coordinate ranks nor traversal order depend on a routing choice.
#pragma once
#include "tile.h"
#include <chrono>

namespace cca::tiles {
enum class Engine : unsigned { Vector, Air, Ane, Count };
struct Demand {
    Kernel kind;
    Size lanes,bytes,ops;
    // Memory visibility, accumulator range and shape are facts about the
    // operands. They are independent of engine load or the source format.
    bool shared=true;
    Size parallelism=1,plane=0,alignment=1,columns=0,filled=0;
    // Attribute a contiguous share of a ragged aggregate. The work
    // estimates telescope exactly, even after successive physical cuts.
    Demand section(Size start,Size end,Size length) const {
        if(!start && end==length) return *this;
        auto share=[&](Size n) {
            return Size((__uint128_t(n)*end)/length-(__uint128_t(n)*start)/length);
        };
        auto d=*this;
        d.lanes=share(lanes);d.bytes=share(bytes);d.ops=share(ops);
        return d;
    }
};

struct Router {
    using Tick=uint64_t;
    static constexpr unsigned count=unsigned(Engine::Count),kinds=unsigned(Kernel::Count);
    static constexpr const char* runner[count]={"simd","air","ane"};
    static constexpr auto relaxed=std::memory_order_relaxed;
    static Tick now() {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }
    struct alignas(128) Service {
        std::atomic<Tick> lanes{},calls{},elapsed{},active{},rate[16]{};
        std::atomic<Tick> pending{};
        Size capacity=0;
        std::atomic<unsigned> admitted{};
        std::atomic<Tick> probes{},occupied{},cuts{},sliced{};
        static unsigned bin(Tick n) {return (std::bit_width(n|1)-1)/4;}
        auto& estimate(Tick n) {return rate[bin(n)];}
    };
    struct alignas(128) EngineState {
        std::atomic<Tick> queued{},delivery{},active{},high{};
        Size slots=0;
        // Startup estimates in ns, B/ns and scalar operations/ns. The first
        // completion at a given operation replaces the throughput estimate.
        Tick issue=0,bandwidth=1,compute=1;
        Service service[kinds];
    } state[count];
    Size columns=0;
    std::atomic<Tick> planes{},mixed_planes{},blocks{};
    // One 16x16 inclusive rank program. The unit of a column is derived
    // from the tile contract. Even the 64-bit ordinal path has exact
    // integral intermediates after the radix projection.
    static Size projection(const Demand& d) {
        if(d.columns) return d.filled?d.filled:d.columns;
        // Occupied tensor columns. Padding used to round a warp to 32
        // lanes contributes surface traffic, never a useful column.
        switch(signature(d.kind).contract) {
        case Contract::Haar:return 2*d.lanes;
        case Contract::Prefix:return 2*ceil_div(d.lanes,512);
        case Contract::Offsets:case Contract::Population:return ceil_div(d.lanes,16);
        case Contract::Ordinal:return 10*ceil_div(d.lanes,16);
        case Contract::Cover:return ceil_div(d.lanes,std::min<Size>(1024,d.alignment));
        case Contract::Rows:return d.columns;
        default:return 0;
        }
    }
    // This is a traffic budget for one ready band, before bidding.
    // The pitch of one tensor surface limits that bid alone. Every
    // producer can expose a longer band to all the other runners.
    static Size band(Size alignment,Size bytes_per_lane) {
        static const Size bytes=option("CCCTOK_BAND_BYTES",
            option("CCCTOK_AIR_STRIP_BYTES",hardware().share/4));
        return std::max<Size>(1,bytes/bytes_per_lane/alignment);
    }
    Size capacity(const Demand& d) const {
        if(d.columns) return d.columns<=columns?d.lanes:0;
        switch(signature(d.kind).contract) {
        case Contract::Prefix: return columns*256;    // 2 limbs / 512 IDs
        case Contract::Offsets: return columns*16;   // start bits or lengths <= 128
        case Contract::Population: return columns*16; // popcount <= 64
        case Contract::Ordinal: return columns/20*32; // 10 limbs x 2 halves
        case Contract::Cover: return columns*std::min<Size>(1024,d.alignment);
        case Contract::Rows:return 0;
        default:return d.plane;
        }
    }
    // Prefix projections share the same mapped surfaces. A reservation
    // in one spelling reduces the available count for all the others.
    Service& resource(Kernel k) {
        auto t=triangular(signature(k).contract)?Kernel::Measure:k;
        return state[unsigned(Engine::Ane)].service[unsigned(t)];
    }
    Router() {configure(0,0);}
    void configure(Size queues,Size surfaces,Size prefixes=0,Size pitch=0) {
        columns=pitch;
        auto init=[&](Engine e,Size slots,Tick issue,Tick bytes,Tick ops) {
            auto& p=state[unsigned(e)];
            p.slots=slots;p.issue=issue;p.bandwidth=bytes;p.compute=ops;
        };
        init(Engine::Vector,hardware().workers,0,12,8);
        init(Engine::Air,queues,15000,506,969);
        init(Engine::Ane,surfaces+prefixes,50800,146,15810);
        // The programs issue to one tensor unit. Their physical surface
        // sets are disjoint, so a busy prefix surface cannot hold a lift.
        for(unsigned k=0;k<kinds;++k) {
            const auto contract=signatures[k].contract;
            state[unsigned(Engine::Ane)].service[k].capacity=
                contract==Contract::Haar?surfaces:triangular(contract)?prefixes:0;
        }
    }

    // Tensor routes include the rank gather and exact integer epilogue.
    // A projection's capacity is expressed in sites or dictionary IDs.
    static bool implements(Engine e,const Demand& op) {
        if(op.kind==Kernel::Periodic) return e==Engine::Air;
        if(op.kind==Kernel::Basis) return e==Engine::Ane;
        if(e==Engine::Vector) return true;
        if(!op.shared) return false;
        return e==Engine::Air || (op.plane && op.lanes<=op.plane &&
            signature(op.kind).contract!=Contract::None);
    }
    // Only hardware start/end or a dispatch owner's active computation
    // supplies a service sample. Elapsed time includes ready list delay
    // and return-to-owner latency and is reported separately.
    void observe(Engine e,Kernel k,Tick lanes,Tick ns,Tick parallel=1) {
        if(!lanes || !ns) return;
        auto& s=state[unsigned(e)].service[unsigned(k)];
        s.active.fetch_add(ns,relaxed);
        auto& rate=s.estimate(lanes);
        auto prior=rate.load(relaxed);
        const Tick sample=std::max<Tick>(1,ns*parallel*256/lanes);
        // Recover from temporary contention quickly when it clears.
        // One descheduled callback can be longer than an entire slab of
        // work. Keep a single observation from multiplying the forecast
        // by the preemption interval, without ignoring sustained changes.
        const auto ceiling=prior?std::max(prior*2,Tick(256)):sample;
        const Tick next=prior<sample && prior?(prior*7+std::min(sample,ceiling)+4)/8:sample;
        rate.compare_exchange_strong(prior,next,relaxed);
    }
    void handoff(Engine e,Tick live,Tick active) {
        auto& estimate=state[unsigned(e)].delivery;
        const Tick delta=live>active?live-active:0;
        auto before=estimate.load(relaxed);
        estimate.compare_exchange_strong(before,(before*7+delta+4)/8,relaxed);
    }
    struct Route {
        Router* pool;
        Engine engine;
        Kernel kind;
        Tick lanes,charge,issued,backlog,parallel,occupied;
        void complete(Tick service=0) const {
            auto& p=pool->state[unsigned(engine)];
            auto& s=p.service[unsigned(kind)];
            const Tick ns=now()-issued;
            p.queued.fetch_sub(charge,relaxed);
            p.active.fetch_sub(1,relaxed);
            if(engine==Engine::Ane) pool->resource(kind).pending.fetch_sub(1,relaxed);
            if(occupied) s.occupied.fetch_add(occupied,relaxed);
            s.calls.fetch_add(1,relaxed);
            s.lanes.fetch_add(lanes,relaxed);
            s.elapsed.fetch_add(ns,relaxed);
            if(engine==Engine::Vector && ns>backlog)
                pool->observe(engine,kind,lanes,ns-backlog,parallel);
            else if(engine==Engine::Ane) pool->observe(engine,kind,lanes,service);
        }
    };
    // A queue grants an independent submission, never another copy of
    // the physical machine. A packed contract can reserve an idle surface
    // if the remaining space is smaller than one indivisible row.
    Route route(Demand full,const Demand* face=nullptr) {
        // An engine prices the largest contiguous view it can accept.
        // A smaller contraction competes on projected time per occupied
        // lane. Only the winning route can split the requested band.
        auto tensor=face?*face:full;
        tensor.plane=capacity(tensor);
        Route best{};
        unsigned priority;
        // At most one lost first-sample race per eligible runner. Each
        // loss removes that runner's sample bid on the next selection.
        for(;;) {
            Tick finish=~Tick(0);
            priority=0;
            for(unsigned i=0;i<count;++i) {
                auto& p=state[i];
                const auto e=Engine(i);
                const auto& op=e==Engine::Ane?tensor:full;
                const unsigned bin=1u<<Service::bin(op.lanes);
                if(!p.slots || !implements(e,op)) continue;
                const Tick parallel=e==Engine::Vector?std::clamp<Tick>(op.parallelism,1,p.slots):1;
                const bool plane=e==Engine::Ane && op.plane;
                const Tick occupied=plane?projection(op):0;
                const bool whole=plane && (op.columns?occupied==columns:op.lanes+op.alignment>op.plane);
                auto& record=p.service[unsigned(op.kind)];
                if(plane && !record.capacity) continue;
                const bool prefix=triangular(signature(op.kind).contract);
                const Tick matrix=prefix?columns:2*op.plane;
                const Tick rate=record.estimate(op.lanes).load(relaxed);
                const Tick bytes=plane?64*matrix:op.bytes;
                const Tick ops=plane?512*matrix:op.ops;
                const Tick roof=std::max(ceil_div(bytes,p.bandwidth),ceil_div(ops,p.compute));
                const Tick cost=std::max<Tick>(roof,(rate*op.lanes+255)/256);
                const Tick debt=e==Engine::Vector && parallel==1?0:p.queued.load(relaxed)/p.slots;
                const Tick overhead=std::max(p.issue,p.delivery.load(relaxed)/p.slots);
                const Tick ns=debt+overhead+ceil_div(cost,parallel);
                const bool available=plane ? resource(op.kind).pending.load(relaxed)<record.capacity :
                                              p.active.load(relaxed)<p.slots;
                // A fresh size class takes one service observation on a free
                // eligible resource, using the original job exactly once.
                // A tensor sample needs the real contracted plane shape.
                const bool sample=available && !rate && (!plane || whole || (prefix && occupied*4>=columns)) &&
                                  !(record.admitted.load(relaxed)&bin);
                const unsigned rank=sample?2:whole && available && !prefix?1:0;
                const Tick estimate=op.lanes==full.lanes?ns:ns*full.lanes/std::max<Tick>(1,op.lanes);
                if(rank==priority?estimate>=finish:rank<priority) continue;
                priority=rank;
                finish=estimate;
                best={this,e,op.kind,op.lanes,cost+overhead,0,debt,parallel,occupied};
            }
            if(priority!=2) break;
            const unsigned bin=1u<<Service::bin(best.lanes);
            auto& record=state[unsigned(best.engine)].service[unsigned(best.kind)];
            if(record.admitted.fetch_or(bin,relaxed)&bin) continue;
            record.probes.fetch_add(1,relaxed);
            break;
        }
        auto& p=state[unsigned(best.engine)];
        if(best.engine==Engine::Ane)
            resource(best.kind).pending.fetch_add(1,relaxed);
        p.queued.fetch_add(best.charge,relaxed);
        auto live=p.active.fetch_add(1,relaxed)+1;
        auto peak=p.high.load(relaxed);
        while(peak<live && !p.high.compare_exchange_weak(peak,live,relaxed)) {}
        best.issued=now();
        return best;
    }
    // One arbitration rule for a whole grid, a ragged union of rows
    // or a sequence of retained intervals. A producer supplies its legal
    // cut and the corresponding quotient. Only a selected cut constructs
    // another continuation. The full bid remains intact otherwise.
    template<class View,class Price,class Fit,class Drop,class Issue>
    void schedule(View work,Price price,Fit fit,Drop drop,Issue issue) {
        for(;;) {
            const Demand all=price(work);
            if(all.shared && columns && all.columns>columns) {
                auto part=fit(work,columns);
                const Demand small=price(part);
                if(small.lanes && small.columns) {
                    auto r=route(all,&small);
                    if(r.engine!=Engine::Ane) {issue(work,all,r,false);return;}
                    auto& s=state[unsigned(Engine::Ane)].service[unsigned(all.kind)];
                    s.cuts.fetch_add(1,relaxed);
                    s.sliced.fetch_add(small.columns,relaxed);
                    drop(work,part);
                    issue(part,small,r,true);
                    continue;
                }
            }
            issue(work,all,route(all),false);
            return;
        }
    }
    // Every engine publishes through the same continuation.
    // This boundary owns the credit up to, and only up to, publication.
    template<class Local,class Remote,class Done>
    void map(Worker& w,Demand demand,Local local,Remote remote,Done done) {
        launch(w,route(demand),local,remote,done);
    }
    template<class Local,class Remote,class Done>
    void launch(Worker& w,Route r,Local local,Remote remote,Done done) {
        auto ready=[r,done](Worker& q,auto... result) {
            r.complete();
            done(q,result...);
        };
        if(r.engine==Engine::Vector) local(w,ready);
        else remote(w,r.engine,ready);
    }
    void contracted(Size n,bool mixed) {
        planes.fetch_add(1,relaxed);
        if(mixed) mixed_planes.fetch_add(1,relaxed);
        blocks.fetch_add(n,relaxed);
    }
    struct Columns { Tick occupied=0,issued=0; };
    Columns contractions() const {
        Columns out;
        for(unsigned k=0;k<kinds;++k) if(triangular(signatures[k].contract)) {
            auto& s=state[unsigned(Engine::Ane)].service[k];
            out.occupied+=s.occupied.load(relaxed);
        }
        out.issued=planes.load(relaxed)*columns;
        return out;
    }
    template<class F> void report(F field) const {
        field("ane_prefix_planes",planes.load(relaxed));
        field("ane_prefix_mixed_planes",mixed_planes.load(relaxed));
        field("ane_prefix_blocks",blocks.load(relaxed));
        for(unsigned k=0;k<kinds;++k) for(unsigned i=0;i<count;++i) {
            auto& s=state[i].service[k];
            const Tick calls=s.calls.load(relaxed);
            if(!calls) continue;
            auto emit=[&](const char* name,Tick n) {
                char key[80];
                std::snprintf(key,sizeof(key),"route_%s_%s_%s",signatures[k].tag,runner[i],name);
                field(key,n);
            };
            emit("calls",calls);
            emit("lanes",s.lanes.load(relaxed));
            emit("ns",s.elapsed.load(relaxed));
            emit("observed_ns",s.active.load(relaxed));
            emit("samples",s.probes.load(relaxed));
            if(i==unsigned(Engine::Ane)) {
                emit("columns",s.occupied.load(relaxed));
                emit("cuts",s.cuts.load(relaxed));
                emit("cut_columns",s.sliced.load(relaxed));
            }
        }
        for(unsigned i=0;i<count;++i) {
            char key[80];
            std::snprintf(key,sizeof(key),"route_%s_outstanding_ns",runner[i]);
            field(key,state[i].queued.load(relaxed));
            std::snprintf(key,sizeof(key),"route_%s_peak_requests",runner[i]);
            field(key,state[i].high.load(relaxed));
        }
    }
};
} // namespace cca::tiles
