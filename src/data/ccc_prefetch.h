#pragma once
#include "ccc_reader.h"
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
};
struct Location {Count document,first;};
struct Reads {Count requests=0,bytes=0;};
struct Delivery {
    Count first;                          // absolute logical draw
    std::span<const Word> words;          // stride(targets) per draw
    std::span<const Location> locations;  // document and offset for each
    Count issued_ns,ready_ns;
    Count requests,source_bytes;          // charged to the earliest user
    Count depth;
    double estimated_targets_s,estimated_reads_s;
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
