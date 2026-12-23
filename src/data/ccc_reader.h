#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ccc {
using Count=uint64_t;
using Word=uint16_t;
using Words=std::vector<Word>;
using Files=std::vector<std::string>;
Count clock_ns();
std::string digest(const void* p,size_t n);
constexpr size_t stride(size_t predictions) {return 2*predictions+1;}

// A counter word has no mutable generator state. Adjacent counters separately
// select a document and a position on its sealed tape.
inline Count random_word(Count x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline size_t choose(Count counter,size_t extent) {
    return size_t((__uint128_t(random_word(counter))*extent)>>64);
}

struct Receipt {
    Count offered=0,loaded=0,started=0,parsed=0,canonical=0,spelled=0,selected=0,finished=0;
    Count bytes=0,wire=0,ids=0,controls=0,motion=0,motion_targets=0,first=0,targets=0;
    Count recovered=0;
    uint32_t ids_crc=0,scope_crc=0;
    std::string source,original,hash;
};
// The tape stores one run per change of inherited scope, never one
// metadata word per coefficient. A window is filled only for its consumer.
struct Tape {
    struct Run {size_t stop; Word scope; bool motion;};
    Words ids;
    std::vector<Run> runs;
    void mark(size_t stop,Word scope,bool motion=false);
    static size_t describe(std::span<const Run> runs,size_t first,std::span<Word> window);
    size_t describe(size_t start,std::span<Word> window) const;
    size_t read(size_t start,std::span<Word> window) const;
};
struct Window {
    Count seed;
    std::span<Word> window;
    // One-based explicit start, or zero for a seeded draw.
    Count begin=0;
    // All selected intervals refer to this same immutable publication.
    // Keep the chain and output storage stable through take().
    const Window* next=nullptr;
    // The destination is a capacity. A short document consumes only its
    // own predictions. No part of the following document fills the tail.
    struct Interval {size_t first,targets;};
    Interval interval(size_t length) const;
};
// A single law for source gathers, whole tapes and indexed range loads.
// select() only has to populate a chosen interval and return its moving
// target count. No additional draw or position is sampled by a backend.
template<class Select>
void select_windows(const Window* draws,size_t length,Receipt* obs,Select select) {
    Count targets=0,motion=0;
    for (auto draw=draws;draw;draw=draw->next) {
        auto [start,width]=draw->interval(length);
        if (obs && draw==draws) obs->first=start;
        motion+=select(start,draw->window.first(stride(width)));
        targets+=width;
    }
    if (obs) {
        obs->selected=clock_ns();
        obs->motion_targets=motion;
        obs->targets=targets;
    }
}
struct PublicationConsumer;
struct Request {
    size_t source,document;
    Window draw;
    Receipt* receipt=nullptr;
    // With an empty window the caller takes the complete tape only.
    // Its storage stays with the slot until take() returns true.
    Tape* keep=nullptr;
    // Persistence and inverse readers consume on the owning lane.
    PublicationConsumer* consumer=nullptr;
};
enum class Route {audit,resident,stream,load,window,drain,publish,flat,receive};
// Local Metal I/O and a remote source receive the same byte intervals.
// Slot ownership protects both the descriptor list and its destinations
// until completion. Offsets are relative to this document only.
struct Catalog;
struct Range {size_t offset,bytes;void* output;};
struct Completion {
    void* engine;
    void (*complete)(void*,unsigned,bool);
    void operator()(unsigned slot,bool failed) const {complete(engine,slot,failed);}
};
struct Transport {
    virtual ~Transport()=default;
    virtual void open(const Catalog&,unsigned slots)=0;
    virtual void submit(unsigned slot,size_t document,std::span<const Range>,Completion)=0;
};
// A source can also be a list of manifests ("collection", table, "-").
// Document ordinals are stable across the collection in declared order.
struct FileSet {
    std::string kind,manifest,source;
    Transport* transport=nullptr; // owned by the caller, outlives Service
};
class Service {
    struct Engine;
    std::unique_ptr<Engine> engine;
public:
    Service(const std::vector<FileSet>& sets,const std::string& vocabulary,
            unsigned lanes,unsigned capacity,bool keep_resident=false);
    ~Service();
    size_t size(size_t source) const;
    unsigned workers() const;
    unsigned slots() const;
    size_t vocabulary() const;
    struct Origin {size_t set,ordinal;std::string_view label,kind,name,hash,split;bool published;};
    Origin origin(size_t source,size_t document) const;
    // Caller owns a slot until it publishes. A successful take returns
    // ownership to the caller. Different slots never share a lifetime.
    void submit(unsigned slot,Request request,Route route);
    bool take(unsigned slot);
};
} // namespace ccc
