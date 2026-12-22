// Persistent file and spelling channels. Ownership flows from the caller
// to a Metal I/O completion, to one native worker, then back to the caller.
#include "ccc_catalog.h"
#include "enclosure_file.h"
#include "piece_engine.h"
#include <chrono>

namespace ccc {
Count clock_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
size_t Window::offset(size_t length) const {
    const auto n=window.size()/2;
    if (!n || n>=length || stride(n)!=window.size())
        throw std::invalid_argument("need a complete shifted window of short IDs");
    const size_t first=begin ? begin-1 : choose(seed,length-n);
    if (first>=length-n) throw std::invalid_argument("window outside publication");
    return first;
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
    // Contending consumers may inspect a slot while another lane claims
    // and recycles it. Only this scheduling hint is read before ownership.
    std::atomic<Count> offered{0};
    std::shared_ptr<Page> staging,page;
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
    std::vector<uint32_t> wide;
    // The offsets of sealed fragments address the complete ID tape. Copy
    // just the fragments overlapping a draw, even for many disjoint draws.
    static void gather(const Spelling& spelling,size_t first,std::span<Word> window) {
        const auto stop=first+window.size()/2+1;
        auto& jobs=spelling.jobs;
        auto it=std::lower_bound(jobs.begin(),jobs.end(),first+1,[](auto& job,size_t at) {
            return job.offset/sizeof(Word)+job.size()<at;
        });
        for (;it!=jobs.end();++it) {
            auto at=it->offset/sizeof(Word);
            if (at>=stop) break;
            auto a=std::max(first,at),b=std::min(stop,at+it->size());
            if (a==b) continue;
            auto* dst=window.data()+(a-first);
            if (it->controls)
                widen<Word>(reinterpret_cast<char*>(dst),it->input.substr(a-at,b-a));
            else std::copy_n(it->ids.data()+(a-at),b-a,dst);
        }
    }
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
        auto& tape=r.keep?*r.keep:scratch;
        const auto length=jobs.total/sizeof(Word);
        const auto n=r.draw.window.size()/2;
        const bool whole=r.keep && r.draw.window.empty();
        const size_t first=whole ? 0 : r.draw.offset(length);

        // Only audits and consumers of successive windows need all IDs.
        // The random-window route writes the intersection after the sealed
        // MinGram paths have fixed each fragment's exact output extent.
        const bool keep=r.keep || slot.route!=Route::window;
        if (keep) tape.ids.resize(length);
        tape.runs.clear();
        size_t controls=0,motion=0,at=0;
        for (auto& job:jobs.jobs) {
            const auto stop=at+job.size();
            if (keep) job.write<Word>(reinterpret_cast<char*>(tape.ids.data()));
            if (job.controls) {
                controls+=stop-at;
                auto mid=std::clamp<size_t>(stream.meta_end,at,stop);
                const auto end=stream.stages.empty()?stop:std::clamp<size_t>(stream.stages[0][2],at,stop);
                tape.mark(mid,0);
                tape.mark(end,1);
                tape.mark(stop,2);
            } else {
                const auto& section=doc.chart.sections.at(job.owner);
                bool moving=doc.chart.roots[section.root].family=="M";
                tape.mark(stop,section.scope,moving);
                if (moving) motion+=stop-at;
            }
            at=stop;
        }
        if (obs) obs->spelled=clock_ns();
        // Demand every next ID once, including the ragged last interval.
        // Consume both payloads and addresses with a streaming checksum.
        // The independent audit computes its checksum on the complete tape.
        if (obs && slot.route==Route::drain && !whole) {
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
        size_t targets=0,selected=0;
        if (!whole) for (const Window* draw=&r.draw;draw;draw=draw->next) {
            auto start=draw==&r.draw ? first : draw->offset(length);
            if (!keep) gather(jobs,start,draw->window);
            selected+=keep ? tape.read(start,draw->window) : tape.describe(start,draw->window);
            targets+=draw->window.size()/2;
        }
        if (obs) {
            obs->selected=clock_ns();
            obs->wire=stream.octets;
            obs->ids=length;
            obs->controls=controls;
            obs->motion=motion;
            obs->motion_targets=selected;
            obs->first=first;
            obs->targets=targets;
            if (slot.route==Route::audit) {
                // Widen only in the separate audit for comparison to
                // the conventional immutable 32-bit receipts.
                obs->ids_crc=uint32_t(crc32_z(0,reinterpret_cast<const Bytef*>(tape.ids.data()),
                                              length*sizeof(Word)));
                wide.assign(tape.ids.begin(),tape.ids.end());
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
        Count offered=clock_ns();
        slot.offered.store(offered,std::memory_order_relaxed);
        if (req.receipt) {
            req.receipt->offered=offered;
            req.receipt->bytes=item.size;
        }
        if (route==Route::resident || route==Route::load) slot.page=s.resident.at(req.document);
        else slot.page=slot.staging;
        if (route==Route::resident) {
            slot.owned=true;
            publish(i,false);
            return;
        }
        @autoreleasepool {
            auto cmd=s.input.command(slot.page->buffer,item.offset,item.size);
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
const std::string& Service::name(size_t s,size_t d) const {
    return engine->sources.at(s)->catalog.items.at(d).name;
}
size_t Service::vocabulary() const {return engine->model->size();}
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
