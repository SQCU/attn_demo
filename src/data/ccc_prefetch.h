#pragma once
#include "ccc_reader.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ccc {
// Replay names an immutable source within the Service, plus a draw interval.
// A checkpoint records the first unconsumed draw, never the producer cursor.
struct Replay {
    size_t source;
    Count seed,first,count;
    size_t targets;
    enum Order {uniform,manifest} order=uniform;
    Count step=1;
    Count ordinal(Count local) const {return first+local*step;}
    // Lane r owns logical indices r, r+m, r+2m, ... in the parent.
    Replay partition(Count r,Count m) const {
        if (!m || r>=m || !step || step>UINT64_MAX/m || r>(UINT64_MAX-first)/step)
            throw std::invalid_argument("invalid replay partition");
        auto lane=*this;
        lane.first=ordinal(r);
        lane.step=step*m;
        lane.count=r<count ? 1+(count-r-1)/m : 0;
        return lane;
    }
    size_t document(Count ordinal,size_t population) const {
        return order==manifest ? ordinal%population : choose(seed+2*ordinal,population);
    }
    Count position(Count ordinal) const {return seed+2*ordinal+1;}
};

struct Lookahead {
    // One consumer uses [base,base+slots) of the service. Page counts
    // include the page in use. Equal limits give fixed-depth buffering.
    unsigned base,slots;
    size_t contexts,minimum,maximum;
    Count targets_per_second;
    bool combine;
    size_t prime=1; // contiguous pages ready before the first poll succeeds
    size_t burst=0; // pages at peak rate before a replenishment interval
};

// The offline capacity projection and the live controller price the
// same set of pending, still mergeable requests.
struct Horizon {
    const Lookahead plan;
    const Replay replay;
    const size_t population,period;
    const double log_miss;
    Horizon(Lookahead p,Replay r,size_t n):plan(p),replay(r),population(n),
        period(n/std::gcd(n,r.step)),log_miss(n>1 ? std::log1p(-1./n) : 0.) {}

    // In H planned draws, a uniform population of N files gives
    // N(1-(1-1/N)^H) different documents on average. For manifest order
    // this count is exact. A sliding queue has different edge effects.
    double distinct(size_t h) const {
        if (!h || !plan.combine) return h;
        if (replay.order==Replay::manifest) return std::min(period,h);
        return population==1 ? 1 : -double(population)*std::expm1(h*log_miss);
    }
    size_t horizon(size_t depth) const {
        auto future=(depth-1)*plan.contexts;
        return future>plan.slots ? future-plan.slots : 0;
    }
    // Before the first observation we can already cover the slot pool
    // and the page still in use. A fixed depth remains exactly fixed.
    size_t floor(double demand,Count p95) const {
        auto pending=std::max(double(plan.slots),p95*1.e-9*demand/replay.targets);
        auto intervals=std::ceil(pending/plan.contexts);
        if (intervals>=plan.maximum) return plan.maximum;
        return std::max(plan.minimum,1+size_t(intervals));
    }
    size_t desired(double reads_s,double demand,Count p95) const {
        size_t low=floor(demand,p95),high=plan.maximum;
        double need=1.1*demand/(reads_s*replay.targets);
        if (plan.burst && need>1) {
            // Cover a finite peak even when no two draws can share a read.
            // Floor already includes the page at the first deadline.
            auto deficit=std::ceil((plan.burst-1)*(1-1/need));
            return deficit>=high-low ? high : low+size_t(deficit);
        }
        if (!plan.combine || need<=1 || (replay.order==Replay::manifest && replay.count<=period))
            return low;
        // One page in use, Q sealed requests can't acquire new draws.
        // Estimate the smallest remaining horizon supporting the rate.
        while (low<high) {
            auto mid=low+(high-low)/2;
            auto h=horizon(mid);
            if (h && h>=need*distinct(h)) high=mid;
            else low=mid+1;
        }
        return low;
    }
};
struct Location {Count document,first;};
struct Reads {Count requests=0,bytes=0;};
struct Delivery {
    Count first;                          // absolute logical draw
    std::span<const Word> words;          // packed [n+1 IDs][n roles] per draw
    std::span<const Location> locations;  // document and offset for each
    Count issued_ns,ready_ns;
    Count requests,source_bytes;          // charged to the earliest user
    Count depth;
    double estimated_targets_s,estimated_reads_s;
    std::span<const size_t> ends;         // exclusive word offsets within this page
    size_t predictions() const {return (words.size()-locations.size())/2;}
    std::span<const Word> window(size_t i) const {
        auto from=i?ends[i-1]:0;
        return words.subspan(from,ends[i]-from);
    }
};

// One background issuer, independent Metal and tokenization workers, one
// nonblocking consumer. It is safe to have multiple such streams per Service
// with disjoint input slot intervals. Service outlives its prefetchers.
class Prefetch {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Prefetch(Service&,Replay,Lookahead);
    ~Prefetch();
    bool done() const;
    Count cursor() const;
    void rate(Count targets_per_second);
    // The delivery remains immutable until release. An empty poll does no
    // work on behalf of the producer and changes no draw or queue state.
    const Delivery* poll() const;
    void release();
    // End of stream or explicit cancellation. Includes reads of draws
    // that were scheduled speculatively but discarded on restart.
    Reads close();
};
} // namespace ccc
