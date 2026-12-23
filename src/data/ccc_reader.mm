// Persistent file and spelling channels. Ownership flows from the caller
// to a Metal I/O completion, to one native worker, then back to the caller.
#include "ccc_catalog.h"
#include "enclosure_file.h"
#include "ccc_codec.h"
#include "ccc_integrity.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <thread>

namespace ccc {
Count clock_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
Window::Interval Window::interval(size_t length) const {
    const auto limit=window.size()/2;
    if (!limit || stride(limit)!=window.size() || length<2 || begin>=length)
        throw std::invalid_argument("need a shifted interval within this document");
    const auto n=std::min(limit,length-1);
    const auto first=begin ? size_t(begin-1) : choose(seed,length-n);
    return {first,std::min(n,length-first-1)};
}
void Tape::mark(size_t stop,Word scope,bool motion) {
    if (stop==(runs.empty()?0:runs.back().stop)) return;
    if (!runs.empty() && runs.back().scope==scope && runs.back().motion==motion)
        runs.back().stop=stop;
    else runs.push_back({stop,scope,motion});
}
size_t Tape::read(size_t first,std::span<Word> out) const {
    size_t n=out.size()/2;
    if (out.size()!=stride(n) || n>=ids.size() || first>=ids.size()-n)
        throw std::invalid_argument("incomplete shifted window");
    std::copy_n(ids.data()+first,n+1,out.data());
    return describe(first,out);
}
size_t Tape::describe(size_t first,std::span<Word> out) const {
    return describe(runs,first,out);
}
size_t Tape::describe(std::span<const Run> runs,size_t first,std::span<Word> out) {
    auto n=out.size()/2;
    auto it=std::upper_bound(runs.begin(),runs.end(),first,
        [](size_t pos,const Run& r){return pos<r.stop;});
    auto* tags=out.data()+n+1;
    size_t selected=0;
    for (size_t at=first;at<=first+n;++it) {
        auto stop=std::min(it->stop,first+n+1);
        auto end=std::min(stop,first+n);
        if (at<end) std::fill(tags+(at-first),tags+(end-first),it->scope);
        if (it->motion) selected+=stop-std::max(first+1,at);
        at=stop;
    }
    return selected;
}
namespace {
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
    Transport* remote;
    std::vector<enclosure::MetalFile> inputs;
    std::vector<std::shared_ptr<Page>> resident;
    Source(const FileSet& fs,bool keep,const enclosure::MetalQueue& queue,unsigned slots)
        :catalog(fs),remote(fs.transport) {
        if (catalog.items.empty()) throw std::invalid_argument("empty source catalogue");
        if (remote) remote->open(catalog,slots);
        else {
            inputs.reserve(catalog.blobs.size());
            for (auto& b:catalog.blobs) inputs.emplace_back(b.path,queue);
        }
        if (keep) for (auto& item:catalog.items)
            resident.push_back(std::make_shared<Page>(queue.device,std::max<U>(1,item.size)));
    }
};
struct alignas(128) Slot {
    std::atomic<bool> finished=false;
    // Contending consumers may inspect a slot while another lane claims
    // and recycles it. Only this scheduling hint is read before ownership.
    std::atomic<Count> offered{0};
    std::shared_ptr<Page> staging,page;
    Tape loaded;
    std::vector<Range> ranges;
    bool gather() const {return route==Route::window && !req.keep;}
    Tape& destination() {return req.keep?*req.keep:loaded;}
    std::exception_ptr error;
    const Source* source;
    Request req;
    Route route;
    bool failed,owned=false;
    const Member& member() const {return source->catalog.items[req.document];}
};

// All intervals are attached to the previously committed declaration.
// A prediction sees the tag of its current ID, never the boundary or tag
// of its target. No tag is materialized outside the destination window.
struct Worker {
    Tape scratch;
    void process(Slot& slot,const Codec& codec) {
        auto& r=slot.req;
        auto& member=slot.member();
        auto p=member.publication && slot.route!=Route::resident ? View{} :
               View(static_cast<const char*>(slot.page->buffer.contents),member.size);
        Receipt* obs=r.receipt;
        if (obs) obs->started=clock_ns();
        auto& tape=member.publication?slot.destination():(r.keep?*r.keep:scratch);
        Accounting details;
        if ((slot.route==Route::publish || slot.route==Route::receive || slot.route==Route::flat) && !r.consumer)
            throw std::invalid_argument("volume route requires a consumer");
        if (slot.route==Route::receive || slot.route==Route::flat) {
            tape.ids.clear();
            tape.runs.clear();
            if (slot.route==Route::flat) {
                tape.ids=codec.flat(p);
                details.expanded=p.size();
            }
            r.consumer->accept(codec,member,p,tape,details);
            return;
        }
        const auto n=r.draw.window.size()/2;
        const bool drain=slot.route==Route::drain;
        const bool publish=slot.route==Route::publish;
        const Window* draws=n && !drain?&r.draw:nullptr;
        if (const auto& cached=member.publication) {
            // Selected bytes were loaded straight into the user's page.
            // The retained run ends only accelerate Tape::describe().
            const auto length=member.size/sizeof(Word);
            if (slot.route==Route::resident) {
                tape.ids.resize(length);
                std::memcpy(tape.ids.data(),p.data(),p.size());
            }
            if (!slot.gather()) tape.runs=cached->runs;
            if (obs) {
                obs->parsed=obs->canonical=obs->spelled=obs->started;
                obs->wire=cached->expanded;
                obs->ids=length;
                obs->controls=cached->controls;
                obs->motion=cached->motion;
                obs->first=0;
            }
            select_windows(draws,length,obs,[&](size_t start,std::span<Word> out) {
                return slot.gather()?Tape::describe(cached->runs,start,out):tape.read(start,out);
            });
        } else {
            auto doc=member.parse(p,slot.page);
            if (obs) obs->parsed=clock_ns();
            codec.write(std::move(doc),{tape,publish?&details:nullptr,obs,draws,!slot.gather()});
        }
        if (publish) {
            r.consumer->accept(codec,member,p,tape,details);
            return;
        }
        const auto length=tape.ids.size();
        // Demand every next ID once, including the ragged last interval.
        // Consume both payloads and addresses with a streaming checksum.
        // The independent audit computes its checksum on the complete tape.
        if (obs && drain && n) {
            obs->scope_crc=0;
            obs->recovered=0;
            auto crc=[](uint32_t prior,const Word* w,size_t count) {
                return uint32_t(crc32_z(prior,reinterpret_cast<const Bytef*>(w),count*sizeof(Word)));
            };
            obs->ids_crc=crc(0,tape.ids.data(),1);
            for (size_t i=0;i<length-1;i+=n) {
                auto width=std::min(n,length-i-1);
                auto slice=r.draw.window.first(stride(width));
                tape.read(i,slice);
                obs->ids_crc=crc(obs->ids_crc,slice.data()+1,width);
                obs->scope_crc=crc(obs->scope_crc,slice.data()+width+1,width);
                obs->recovered+=width;
            }
        }
        if (obs && drain) {
            if (n) {
                auto [first,width]=r.draw.interval(length);
                obs->first=first;
                obs->motion_targets=tape.read(first,r.draw.window.first(stride(width)));
            }
            obs->selected=clock_ns();
            obs->targets=obs->recovered;
        }
        if (obs && slot.route==Route::audit) {
            obs->ids_crc=uint32_t(crc32_z(0,reinterpret_cast<const Bytef*>(tape.ids.data()),
                                          length*sizeof(Word)));
            if (!member.publication) obs->source=digest(p.data(),p.size());
            obs->original=member.publication ? member.publication->ids_hash : member.hash;
            obs->hash=identity(tape.ids);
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
    Codec model;
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<Slot> slots;
    alignas(128) std::atomic<uint64_t> ready{0};
    alignas(128) std::atomic<bool> stop{false};
    std::vector<std::thread> lanes;

    Engine(const std::vector<FileSet>& inputs,const std::string& file,
           unsigned width,unsigned capacity,bool keep)
        :model(file),slots(capacity) {
        if (!width || !capacity || capacity>64 || inputs.empty())
            throw std::invalid_argument("need a nonempty ready word and CPU lanes");
        if (!ready.is_lock_free() || !stop.is_lock_free())
            throw std::runtime_error("native word atomics required");
        configure();
        size_t max_size=1;
        enclosure::MetalQueue queue;
        Bytes dictionary;
        for (auto& set:inputs) {
            auto& s=sources.emplace_back(std::make_unique<Source>(set,keep,queue,capacity));
            if (!s->catalog.vocabulary.empty()) {
                if (dictionary.empty()) dictionary=spelling_identity(file);
                if (dictionary!=s->catalog.vocabulary) throw std::invalid_argument("indexed vocabulary mismatch");
            }
            max_size=std::max(max_size,s->catalog.largest);
        }
        for (auto& s:slots)
            s.staging=std::make_shared<Page>(queue.device,max_size);
        for (unsigned i=0;i<width;++i) lanes.emplace_back([this]{consume();});
    }
    void configure() {enclosure::configure_spectral_workers();}
    ~Engine() {
        // The caller may unwind with Metal reads still in flight.
        for (auto& slot:slots) if (slot.owned)
            while (!slot.finished.load(std::memory_order_acquire)) relax();
        stop.store(true,std::memory_order_release);
        ready.store(~uint64_t(0),std::memory_order_release);
        for (auto& w:lanes) w.join();
    }
    void consume() {
        Worker worker;
        unsigned idle=0;
        while (!stop.load(std::memory_order_acquire)) {
            uint64_t jobs=ready.load(std::memory_order_acquire);
            if (!jobs) {
                if (++idle<=128) {relax();continue;}
#if defined(__aarch64__)
                // Arm the exclusive monitor, then recheck before waiting.
                // A write of either a job or the shutdown word wakes WFE.
                uint64_t bits;
                __asm__ volatile("ldaxr %0,[%1]\n"
                                 "cbnz %0,1f\n"
                                 "wfe\n"
                                 "1: clrex" : "=&r"(bits) : "r"(&ready) : "memory");
#else
                std::this_thread::yield();
#endif
                continue;
            }
            if (stop.load(std::memory_order_acquire)) break;
            idle=0;
            // Reusing a low bit must never let newer work starve an older
            // document. Consider ready slots only, so a late read cannot
            // prevent useful work on any other slot.
            unsigned i=std::countr_zero(jobs);
            Count oldest=slots[i].offered.load(std::memory_order_relaxed);
            for (uint64_t left=jobs&(jobs-1);left;left&=left-1) {
                unsigned j=std::countr_zero(left);
                auto age=slots[j].offered.load(std::memory_order_relaxed);
                if (age<oldest) {oldest=age;i=j;}
            }
            if (!ready.compare_exchange_weak(jobs,jobs&~(uint64_t(1)<<i),std::memory_order_acquire,
                                             std::memory_order_relaxed)) continue;
            auto& slot=slots[i];
            @autoreleasepool {
                try {
                    if (slot.failed) throw std::runtime_error("source transport failed for "+slot.member().name);
                    if (slot.route!=Route::load) worker.process(slot,model);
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
        if (item.publication && (route==Route::publish || route==Route::flat || route==Route::receive))
            throw std::invalid_argument("use the transport index to invert a publication");
        slot.source=&s;
        slot.req=req;
        slot.route=route;
        Count offered=clock_ns();
        slot.offered.store(offered,std::memory_order_relaxed);
        if (req.receipt) {
            req.receipt->offered=offered;
            req.receipt->bytes=item.size;
        }
        if (route==Route::resident || route==Route::load) slot.page=s.resident.at(req.document);
        else slot.page=slot.staging;
        if (route==Route::resident || !item.size) {
            slot.owned=true;
            publish(i,false);
            return;
        }
        @autoreleasepool {
            auto* input=s.remote?nullptr:&s.inputs[item.set];
            id<MTLIOCommandBuffer> cmd=input?[input->queue commandBuffer]:nil;
            slot.ranges.clear();
            auto load=[&](size_t offset,size_t bytes,void* dst) {
                if (s.remote) slot.ranges.push_back({offset,bytes,dst});
                else [cmd loadBytes:dst size:bytes sourceHandle:input->file sourceHandleOffset:item.offset+offset];
            };
            if (item.publication && route!=Route::load) {
                if (slot.gather()) {
                    Count bytes=0;
                    for (const auto* draw=&slot.req.draw;draw;draw=draw->next) {
                        auto [start,width]=draw->interval(item.size/sizeof(Word));
                        auto size=(width+1)*sizeof(Word);
                        load(start*sizeof(Word),size,draw->window.data());
                        bytes+=size;
                    }
                    if (req.receipt) req.receipt->bytes=bytes;
                } else {
                    auto& ids=slot.destination().ids;
                    ids.resize(item.size/sizeof(Word));
                    load(0,item.size,ids.data());
                }
            } else if (s.remote) load(0,item.size,slot.page->buffer.contents);
            else [cmd loadBuffer:slot.page->buffer offset:0 size:item.size sourceHandle:input->file
                       sourceHandleOffset:item.offset];
            if (s.remote) {
                s.remote->submit(i,req.document,slot.ranges,{this,[](void* owner,unsigned index,bool failed) {
                    static_cast<Engine*>(owner)->publish(index,failed);
                }});
                slot.owned=true;
                return;
            }
            auto* owner=this;
            [cmd addCompletedHandler:^(id<MTLIOCommandBuffer> result) {
                owner->publish(i,result.status!=MTLIOStatusComplete);
            }];
            slot.owned=true;
            [cmd commit];
        }
    }
};

Service::Service(const std::vector<FileSet>& inputs,const std::string& file,
                 unsigned lanes,unsigned capacity,bool keep)
    :engine(std::make_unique<Engine>(inputs,file,lanes,capacity,keep)) {}
Service::~Service()=default;
size_t Service::size(size_t s) const {return engine->sources.at(s)->catalog.items.size();}
unsigned Service::workers() const {return engine->lanes.size();}
unsigned Service::slots() const {return engine->slots.size();}
Service::Origin Service::origin(size_t s,size_t d) const {
    auto& catalog=engine->sources.at(s)->catalog;
    auto& m=catalog.items.at(d);
    if (auto& p=m.publication)
        return {p->set,p->ordinal,p->label,m.source_kind,m.name,m.hash,m.split_name,true};
    return {m.set,m.ordinal,catalog.blobs.at(m.set).label,m.source_kind,m.name,m.hash,m.split_name,false};
}
size_t Service::vocabulary() const {return engine->model.size();}
void Service::submit(unsigned i,Request req,Route mode) {engine->issue(i,req,mode);}
bool Service::take(unsigned i) {
    auto& slot=engine->slots.at(i);
    if (!slot.finished.load(std::memory_order_acquire)) return false;
    slot.owned=false;
    slot.finished.store(false,std::memory_order_relaxed);
    if (slot.error) std::rethrow_exception(std::exchange(slot.error,nullptr));
    return true;
}
} // namespace ccc
