#include "ccc_prefetch.h"
#include <cstring>
#include <algorithm>
#include <atomic>
#include <bit>
#include <stdexcept>
#include <thread>

namespace ccc {
namespace {
void pause_cpu() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}
void wait_for_credit(std::atomic<Count>& credit,Count value) {
#if defined(__aarch64__)
    // Arm the monitor before comparing. Both release and shutdown write
    // this word. Only park when no worker completion needs attention.
    Count actual;
    __asm__ volatile("ldaxr %0,[%1]\n"
                     "cmp %0,%2\n"
                     "b.ne 1f\n"
                     "wfe\n"
                     "1: clrex" : "=&r"(actual) : "r"(&credit),"r"(value) : "memory","cc");
#else
    pause_cpu();
#endif
}

// Use the lower of measured worker and I/O-slot capacities. Exclude
// consumer idle time. No measurement is an operand of the sampling law.
struct Regulator : Horizon {
    const unsigned workers;
    size_t depth;
    double estimate=0,reads_s=0;
    std::vector<Count> delays;
    Count busy=0,residence=0,targets=0;
    unsigned surplus=0;
    Regulator(Lookahead p,Replay r,unsigned w,size_t n):Horizon(p,r,n),workers(w),depth(floor(0,0)) {
        delays.reserve(4*p.slots);
    }

    void observe(const Receipt& r,Count demand) {
        if (plan.minimum==plan.maximum) return;
        delays.push_back(r.finished-r.offered);
        residence+=delays.back();
        busy+=r.finished-r.started;
        targets+=r.targets;
        if (delays.size()<4*plan.slots) return;
        auto p95=delays.begin()+((delays.size()*95+99)/100-1);
        std::nth_element(delays.begin(),p95,delays.end());
        double scale=1.e9*std::min(double(workers)/busy,double(plan.slots)/residence);
        double rate=targets*scale,capacity=delays.size()*scale;
        estimate=estimate ? (estimate+rate)*.5 : rate;
        reads_s=reads_s ? (reads_s+capacity)*.5 : capacity;
        auto goal=desired(reads_s,demand,*p95);
        if (goal>=depth) {
            depth=goal;
            surplus=0;
        } else if (++surplus>=3) {
            depth=std::max(goal,depth-std::max<size_t>(1,depth/4));
            surplus=0;
        }
        busy=residence=targets=0;
        delays.clear();
    }
};
} // namespace

struct Prefetch::Impl {
    static constexpr Count cancel=UINT64_MAX;
    struct alignas(128) Page {
        std::atomic<bool> published{false};
        Delivery value{};
        size_t outstanding=0;
    };
    // One intrusive node per outstanding draw. Hash chains contain distinct
    // pending documents. Window::next links their disjoint output spans.
    struct Node : Window {
        size_t document;
        Page* page;
        Location* location;
        Node *collision,*tail;
    };
    struct Lane {Node* head=nullptr;Receipt receipt;};

    Service& service;
    const Replay replay;
    const Lookahead plan;
    const size_t population;
    const Count pages;
    Regulator control;
    std::vector<Page> ring;
    Words storage;
    std::vector<Location> locations;
    std::vector<size_t> ends;
    std::vector<Node> nodes;
    std::vector<Node*> table,fifo;
    std::vector<Lane> lanes;
    Reads reads;
    Count in=0,out=0,admitted=0;
    size_t required,prefix=0;
    std::atomic<bool> started=false;
    uint64_t active=0;
    alignas(128) std::atomic<Count> retired{0};
    alignas(128) std::atomic<Count> demand;
    std::exception_ptr failure;
    std::atomic<bool> failed=false;
    std::thread issuer;

    Impl(Service& s,Replay r,Lookahead p)
        :service(s),replay(r),plan(p),population(s.size(r.source)),
         pages(r.count/p.contexts+(r.count%p.contexts!=0)),
         control(p,r,s.workers(),population),ring(p.maximum),
         storage(p.maximum*p.contexts*stride(r.targets)),locations(p.maximum*p.contexts),
         ends(locations.size()),nodes(locations.size()),table(p.combine ? std::bit_ceil(2*nodes.size()) : 0),fifo(nodes.size()),
         lanes(p.slots),required(p.prime),demand(p.targets_per_second) {
        if (!population) throw std::invalid_argument("empty source");
        if (p.burst && p.minimum!=p.maximum)
            required=std::clamp(1+(4*p.slots-1)/p.contexts,p.prime,p.maximum);
        required=std::min<Count>(required,pages);
        issuer=std::thread([this]{run();});
    }
    void close() {
        if (issuer.joinable()) {
            auto cursor=retired.exchange(cancel,std::memory_order_release);
            issuer.join();
            retired.store(cursor,std::memory_order_relaxed);
        }
    }
    ~Impl() {close();}
    Node*& bucket(size_t doc) {return table[random_word(doc)&(table.size()-1)];}
    void append(Node& draw) {
        if (plan.combine) {
            auto& b=bucket(draw.document);
            for (auto* x=b;x;x=x->collision) if (x->document==draw.document) {
                x->tail->next=&draw;
                x->tail=&draw;
                return;
            }
            draw.collision=b;
            draw.tail=&draw;
            b=&draw;
        }
        fifo[in++%fifo.size()]=&draw;
    }
    Node* pop() {
        auto* x=fifo[out++%fifo.size()];
        if (plan.combine) {
            auto** link=&bucket(x->document);
            while (*link!=x) link=&(*link)->collision;
            *link=x->collision;
        }
        // The worker now owns this immutable chain. A later draw of the
        // same file can create a new request without racing its predecessor.
        return x;
    }
    void admit(size_t depth) {
        auto slot=admitted%ring.size(),base=slot*plan.contexts;
        auto& page=ring[slot];
        auto first=admitted*plan.contexts;
        auto count=std::min<Count>(plan.contexts,replay.count-first);
        auto width=stride(replay.targets);
        auto dest=std::span(storage).subspan(base*width,count*width);
        page.value={replay.ordinal(first),dest,std::span(locations).subspan(base,count),
                    clock_ns(),0,0,0,depth,control.estimate,control.reads_s,
                    std::span(ends).subspan(base,count)};
        page.outstanding=count;
        for (Count i=0;i<count;++i) {
            auto pos=replay.ordinal(first+i);
            auto& draw=nodes[base+i];
            static_cast<Window&>(draw)={replay.position(pos),dest.subspan(i*width,width)};
            draw.document=replay.document(pos,population);
            draw.location=&locations[base+i];
            draw.page=&page;
            append(draw);
        }
        ++admitted;
    }
    void issue(unsigned i) {
        auto* draw=pop();
        auto& lane=lanes[i];
        lane.head=draw;
        service.submit(plan.base+i,{replay.source,draw->document,*draw,&lane.receipt},Route::window);
        ++reads.requests;
        reads.bytes+=lane.receipt.bytes;
        active|=uint64_t(1)<<i;
    }
    // A single pass over context ends. Fixed-width pages stay in place.
    // Only an observed short draw can create a hole needing a move.
    void seal(Delivery& page) {
        size_t base=page.locations.data()-locations.data();
        auto capacity=stride(replay.targets);
        auto* data=storage.data()+base*capacity;
        size_t used=0;
        for (size_t j=0;j<page.locations.size();++j) {
            auto n=ends[base+j];
            if (used!=j*capacity)
                std::memmove(data+used,data+j*capacity,n*sizeof(Word));
            used+=n;
            ends[base+j]=used;
        }
        page.words=page.words.first(used);
    }
    bool complete(unsigned i) {
        auto bit=uint64_t(1)<<i;
        active&=~bit;
        if (!service.take(plan.base+i)) {active|=bit;return false;}
        auto& lane=lanes[i];
        auto& r=lane.receipt;
        auto initial=!control.reads_s;
        control.observe(r,demand.load(std::memory_order_relaxed));
        if (plan.burst && initial && control.reads_s && prefix<required)
            required=std::min<Count>(pages,std::max(required,control.depth));
        auto* head=lane.head;
        ++head->page->value.requests;
        head->page->value.source_bytes+=r.bytes;
        for (const Node* draw=head;draw;draw=static_cast<const Node*>(draw->next)) {
            auto [first,width]=draw->interval(r.ids);
            *draw->location={draw->document,first};
            ends[draw->location-locations.data()]=stride(width);
            auto& page=*draw->page;
            if (!--page.outstanding) {
                seal(page.value);
                page.value.ready_ns=clock_ns();
                page.published.store(true,std::memory_order_release);
                // The initial reserve can be large. Visit each ordered
                // page once here, leaving poll constant time.
                if (prefix<required) {
                    while (prefix<required && ring[prefix].published.load(std::memory_order_relaxed))
                        ++prefix;
                    if (prefix==required) started.store(true,std::memory_order_release);
                }
            }
        }
        return true;
    }
    void run() noexcept {
        try {
            const uint64_t mask=plan.slots==64 ? ~uint64_t(0) : (uint64_t(1)<<plan.slots)-1;
            while (admitted<pages || in!=out || active) {
                auto used=retired.load(std::memory_order_acquire);
                if (used==cancel) break;
                // When depth contracts, retain every draw already in flight.
                auto depth=used ? control.depth : std::max(control.depth,required);
                while (admitted<pages && admitted-used<depth) admit(depth);
                for (auto free=mask&~active;free && in!=out;free&=free-1)
                    issue(std::countr_zero(free));
                if (!active) {wait_for_credit(retired,used);continue;}
                bool moved=false;
                for (auto live=active;live;live&=live-1) moved|=complete(std::countr_zero(live));
                if (!moved) pause_cpu();
            }
        } catch (...) {
            failure=std::current_exception();
            failed.store(true,std::memory_order_release);
        }
        // A cancelled prefetch must retire actual I/O before its destination
        // storage can be reclaimed. It never issues the remaining plan.
        for (auto live=active;live;live&=live-1) {
            try {while (!service.take(plan.base+std::countr_zero(live))) pause_cpu();}
            catch (...) {}
        }
    }
};

Prefetch::Prefetch(Service& service,Replay replay,Lookahead plan) {
    if (!plan.slots || plan.base>=service.slots() || plan.slots>service.slots()-plan.base ||
        !plan.minimum || plan.maximum<plan.minimum || !plan.contexts || !replay.targets ||
        !plan.prime || plan.prime>plan.maximum ||
        !replay.step || replay.first>(Count(1)<<63) ||
        replay.count>((Count(1)<<63)-replay.first)/replay.step ||
        replay.targets>=SIZE_MAX/2 || plan.maximum>SIZE_MAX/plan.contexts/stride(replay.targets)/sizeof(Word))
        throw std::invalid_argument("invalid source interval, context or prefetch depth");
    impl=std::make_unique<Impl>(service,replay,plan);
}
Prefetch::~Prefetch()=default;
Reads Prefetch::close() {
    impl->close();
    return impl->reads;
}
bool Prefetch::done() const {
    return !impl->issuer.joinable() || impl->retired.load(std::memory_order_relaxed)==impl->pages;
}
Count Prefetch::cursor() const {
    auto j=impl->retired.load(std::memory_order_relaxed);
    return impl->replay.ordinal(std::min(impl->replay.count,j*impl->plan.contexts));
}
void Prefetch::rate(Count rate) {impl->demand.store(rate,std::memory_order_relaxed);}
const Delivery* Prefetch::poll() const {
    if (impl->failed.load(std::memory_order_acquire)) std::rethrow_exception(impl->failure);
    auto j=impl->retired.load(std::memory_order_relaxed);
    if (j>=impl->pages || !impl->issuer.joinable()) return nullptr;
    if (!j && !impl->started.load(std::memory_order_acquire)) return nullptr;
    auto& p=impl->ring[j%impl->ring.size()];
    return p.published.load(std::memory_order_acquire) ? &p.value : nullptr;
}
void Prefetch::release() {
    auto j=impl->retired.load(std::memory_order_relaxed);
    impl->ring[j%impl->ring.size()].published.store(false,std::memory_order_relaxed);
    impl->retired.store(j+1,std::memory_order_release);
}
} // namespace ccc
