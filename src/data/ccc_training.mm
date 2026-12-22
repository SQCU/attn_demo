// Persistent file and spelling channels. Ownership flows from the caller
// to a Metal I/O completion, to one native worker, then back to the caller.
#include "ccc_catalog.h"
#include "enclosure_file.h"
#include "piece_engine.h"
#include <CommonCrypto/CommonDigest.h>
#include <chrono>

namespace ccc {
Count clock_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
std::string digest(const void* p,size_t n) {
    uint8_t hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    while (n) {
        auto m=CC_LONG(std::min<size_t>(n,UINT32_MAX));
        CC_SHA256_Update(&context,p,m);
        p=static_cast<const char*>(p)+m;
        n-=m;
    }
    CC_SHA256_Final(hash,&context);
    const char* symbols="0123456789abcdef";
    Bytes s;
    for (auto b:hash) {s+=symbols[b>>4];s+=symbols[b&15];}
    return s;
}
namespace {
std::unique_ptr<Pieces> dictionary(const Bytes& path) {
    std::ifstream file(path,std::ios::binary);
    auto read=[&](auto& v) {file.read((char*)&v,sizeof(v));};
    std::array<char,4> magic;
    uint8_t method;
    Id n;
    read(magic);read(method);read(n);
    if (!file || View(magic.data(),4)!="CCV1" || method!=2 || n>65536)
        throw std::invalid_argument("expected CCV1 MinGram with short IDs");
    std::vector<Bytes> words(n);
    std::vector<double> scores(n);
    for (Id j=0;j<n;++j) {
        Id len=0;
        read(len);
        read(scores[j]);
        words[j].resize(len);
        if (!file.read(words[j].data(),len)) throw std::invalid_argument("short CCV1");
    }
    if (file.peek()!=EOF) throw std::invalid_argument("trailing CCV1");
    return std::make_unique<Pieces>(std::move(words),std::move(scores),false);
}
struct Page final:enclosure::ImmutableSource {
    id<MTLBuffer> buffer;
    explicit Page(id<MTLDevice> device,size_t n)
        :buffer([device newBufferWithLength:n options:MTLResourceStorageModeShared]) {
        if (!buffer) throw std::bad_alloc();
    }
    void* metal_buffer() const noexcept override {return (__bridge void*)buffer;}
};
struct Source {
    Catalog catalog;
    enclosure::MetalFile input;
    std::vector<std::shared_ptr<Page>> resident;
    explicit Source(const FileSet& fs,bool keep):catalog(fs),input(fs.source) {
        if (keep) for (auto& item:catalog.items)
            resident.push_back(std::make_shared<Page>(input.device,item.size));
    }
};
struct alignas(128) Slot {
    std::atomic<bool> finished=false;
    std::shared_ptr<Page> staging,page;
    std::exception_ptr error;
    const Source* source;
    Request req;
    Route route;
    bool failed;
    const Member& member() const {return source->catalog.items[req.document];}
};

// All intervals are attached to the previously committed declaration.
// A prediction sees the tag of its current ID, never the boundary or tag
// of its target. No tag is materialized outside the destination window.
struct Worker {
    Words tape;
    std::vector<uint32_t> wide;
    void process(Slot& slot,const Pieces& model) {
        auto& r=slot.req;
        auto& member=slot.member();
        auto kind=View(slot.source->catalog.kind);
        auto p=View(static_cast<const char*>(slot.page->buffer.contents),member.size);
        Receipt* obs=r.receipt;
        if (obs) obs->started=clock_ns();
        auto doc=member.parse(kind,p,slot.page);
        if (obs) obs->parsed=clock_ns();
        enclosure::Session stream(true,true);
        doc.encode(stream);
        if (obs) obs->canonical=clock_ns();
        Spelling jobs;
        jobs.prepare<Word>(model,stream,{},false,1,0,stream.wire);
        tape.resize(jobs.total/sizeof(Word));
        for (auto& job:jobs.jobs) job.write<Word>(reinterpret_cast<char*>(tape.data()));
        if (obs) obs->spelled=clock_ns();

        const auto n=r.window.size()/2;
        if (n>=tape.size() || stride(n)!=r.window.size())
            throw std::invalid_argument("need a complete shifted window of short IDs");
        const size_t first=r.begin ? r.begin-1 :
            size_t((__uint128_t(random_word(r.seed))*(tape.size()-n))>>64);
        if (first>=tape.size()-n) throw std::invalid_argument("window outside publication");
        std::copy_n(tape.data()+first,n+1,r.window.data());
        auto tags=r.window.data()+n+1;
        size_t controls=0,motion=0,selected=0,at=0;
        auto fill=[&](size_t a,size_t b,Word key) {
            a=std::max(a,first);
            b=std::min(b,first+n);
            if (a<b) std::fill_n(tags+(a-first),b-a,key);
        };
        for (auto& job:jobs.jobs) {
            const auto stop=at+job.size();
            if (job.controls) {
                controls+=stop-at;
                auto mid=std::clamp<size_t>(stream.meta_end,at,stop);
                const auto end=stream.stages.empty()?stop:std::clamp<size_t>(stream.stages[0][2],at,stop);
                fill(at,mid,0);
                fill(mid,end,1);
                fill(end,stop,2);
            } else {
                const auto& section=doc.chart.sections.at(job.owner);
                fill(at,stop,section.scope);
                if (doc.chart.roots[section.root].family=="M") {
                    motion+=stop-at;
                    auto lo=std::max(at,first+1),hi=std::min(stop,first+n+1);
                    if (lo<hi) selected+=hi-lo;
                }
            }
            at=stop;
        }
        if (obs) {
            obs->selected=clock_ns();
            obs->wire=stream.octets;
            obs->ids=tape.size();
            obs->controls=controls;
            obs->motion=motion;
            obs->motion_targets=selected;
            obs->first=first;
            obs->targets=n;
            if (slot.route==Route::audit) {
                // Widen only in the separate audit for comparison to
                // the conventional immutable 32-bit receipts.
                wide.assign(tape.begin(),tape.end());
                obs->source=digest(p.data(),p.size());
                obs->original=member.hash;
                obs->hash=digest(wide.data(),wide.size()*sizeof(Id));
            }
        }
    }
};
inline void relax() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}
} // namespace

struct Service::Engine {
    std::unique_ptr<Pieces> model;
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<Slot> slots;
    alignas(128) std::atomic<uint64_t> ready{0};
    alignas(128) std::atomic<bool> stop{false};
    std::vector<std::thread> lanes;

    Engine(const std::vector<FileSet>& inputs,const std::string& file,
           unsigned width,unsigned capacity,bool keep)
        :model(dictionary(file)),slots(capacity) {
        if (!width || !capacity || capacity>64 || inputs.empty())
            throw std::invalid_argument("need a nonempty ready word and CPU lanes");
        if (!ready.is_lock_free() || !stop.is_lock_free())
            throw std::runtime_error("native word atomics required");
        configure();
        size_t max_size=0;
        for (auto& set:inputs) {
            auto& s=sources.emplace_back(std::make_unique<Source>(set,keep));
            max_size=std::max(max_size,s->catalog.largest);
        }
        for (auto& s:slots)
            s.staging=std::make_shared<Page>(sources.front()->input.device,max_size);
        for (unsigned i=0;i<width;++i) lanes.emplace_back([this]{consume();});
    }
    void configure() {enclosure::configure_spectral_workers();}
    ~Engine() {
        stop.store(true,std::memory_order_release);
        for (auto& w:lanes) w.join();
    }
    void consume() {
        Worker worker;
        unsigned idle=0;
        while (!stop.load(std::memory_order_acquire)) {
            uint64_t jobs=ready.load(std::memory_order_acquire);
            if (!jobs) {
                if (++idle>512) std::this_thread::yield();
                else relax();
                continue;
            }
            idle=0;
            unsigned i=std::countr_zero(jobs);
            if (!ready.compare_exchange_weak(jobs,jobs&(jobs-1),std::memory_order_acquire,
                                             std::memory_order_relaxed)) continue;
            auto& slot=slots[i];
            @autoreleasepool {
                try {
                    if (slot.failed) throw std::runtime_error("Metal I/O read failed");
                    if (slot.route!=Route::load) worker.process(slot,*model);
                } catch (...) {
                    slot.error=std::current_exception();
                }
                slot.page.reset();
                if (slot.req.receipt) slot.req.receipt->finished=clock_ns();
            }
            slot.finished.store(true,std::memory_order_release);
        }
    }
    void publish(unsigned i,bool failed) {
        auto& slot=slots[i];
        slot.failed=failed;
        if (slot.req.receipt) slot.req.receipt->loaded=clock_ns();
        ready.fetch_or(uint64_t(1)<<i,std::memory_order_release);
    }
    void issue(unsigned i,Request req,Route route) {
        auto& slot=slots.at(i);
        auto& s=*sources.at(req.source);
        auto& item=s.catalog.items.at(req.document);
        slot.source=&s;
        slot.req=req;
        slot.route=route;
        if (req.receipt) {
            req.receipt->offered=clock_ns();
            req.receipt->bytes=item.size;
        }
        if (route==Route::resident || route==Route::load) slot.page=s.resident.at(req.document);
        else slot.page=slot.staging;
        if (route==Route::resident) {
            publish(i,false);
            return;
        }
        @autoreleasepool {
            auto cmd=s.input.command(slot.page->buffer,item.offset,item.size);
            auto* owner=this;
            [cmd addCompletedHandler:^(id<MTLIOCommandBuffer> result) {
                owner->publish(i,result.status!=MTLIOStatusComplete);
            }];
            [cmd commit];
        }
    }
};

Service::Service(const std::vector<FileSet>& inputs,const std::string& file,
                 unsigned lanes,unsigned capacity,bool keep)
    :engine(std::make_unique<Engine>(inputs,file,lanes,capacity,keep)) {}
Service::~Service()=default;
size_t Service::size(size_t s) const {return engine->sources.at(s)->catalog.items.size();}
const std::string& Service::name(size_t s,size_t d) const {
    return engine->sources.at(s)->catalog.items.at(d).name;
}
size_t Service::vocabulary() const {return engine->model->size();}
void Service::submit(unsigned i,Request req,Route mode) {engine->issue(i,req,mode);}
bool Service::take(unsigned i) {
    auto& slot=engine->slots.at(i);
    if (!slot.finished.load(std::memory_order_acquire)) return false;
    slot.finished.store(false,std::memory_order_relaxed);
    if (slot.error) std::rethrow_exception(std::exchange(slot.error,nullptr));
    return true;
}
} // namespace ccc
