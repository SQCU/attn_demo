#pragma once
#include "ccc_training.h"
#include "ccc_config.h"
#include "tensor_mesh.h"
#include <atomic>
#include <sstream>

// Source producers run independently. Each flow has its own sockets and
// follows only the subtree needed by the destination feature row. Ordering
// is per edge per source. There is no input gather or batch broadcast.
namespace ccc {
namespace {
inline void relax() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

struct Branch {
    int parent=-1;
    std::vector<int> children;
    bool consume=false;
    bool active() const {return consume || !children.empty();}
};
struct Observation {
    size_t doc=0,source=0;
    Count ordinal=0,start=0,done=0;
    Receipt receipt;
};
struct Packet {
    Words data;
    std::vector<size_t> sent;
    size_t received=0;
    bool sent_request=false,complete=false;
    explicit Packet(int length,int links):data(stride(length)),sent(links,0) {}
    void recycle() {
        received=0;
        sent_request=complete=false;
        std::fill(sent.begin(),sent.end(),0);
    }
};
// Each edge has at most one incomplete packet for the current source.
// The send and receive offsets move only on actual transport progress.
struct Flow {
    size_t id,ordinal;
    int local;
    const training::Source& origin;
    std::vector<Link> links;
    std::vector<Branch> path;
    Packet packet;
    Tape tape;
    size_t cursor=0,document=0;

    Flow(const training::Config& cfg,const Cabling& mesh,int row,size_t k,int index)
        :id(k),ordinal(k),local(index),origin(cfg.sources[k]),links(mesh.peers.size()),
         path(cfg.grid.size()),packet(cfg.length,int(links.size())) {
        Cabling::Use use;
        for (size_t r=0;r<path.size();++r) {
            auto& branch=path[r];
            branch.consume=r==size_t(row);
            for (auto& e:mesh.tree(origin.owner,cfg.grid[r],use)) {
                if (e[1]==mesh.rank) branch.parent=mesh.link(e[2]);
                if (e[2]==mesh.rank) branch.children.push_back(mesh.link(e[1]));
            }
        }
        open_links(links,mesh.rank,mesh.peers,mesh.local,mesh.remote,cfg.port+3+int(k));
    }
    bool transfer(int i,size_t& done,bool send) {
        auto& edge=links[i];
        size_t size=packet.data.size()*sizeof(Word);
        if (done==size) return true;
        auto* src=reinterpret_cast<char*>(packet.data.data())+done;
        auto n=send ? ::send(edge.channel.fd,src,size-done,0) :
                      ::recv(edge.channel.fd,src,size-done,0);
        if (n<0 && (errno==EAGAIN || errno==EWOULDBLOCK || errno==EINTR)) return false;
        check(int(n),"CCC input exchange");
        if (!n) throw std::runtime_error("CCC input channel closed early");
        if (send) edge.sent+=n;
        else edge.received+=n;
        done+=n;
        return done==size;
    }
};

struct alignas(128) Frame {
    Words data;
    std::atomic<int> ready{0};
    Count published=0;
};

class Feed {
    const training::Config& cfg;
    int width,header;
    Count total;
    bool successive;
    std::vector<Frame> buffer;
    std::vector<Observation> log;
    std::vector<std::unique_ptr<Flow>> flows;
    // Destroy the feeder before releasing any in-flight packet or receipt.
    std::unique_ptr<Service> service;
    alignas(128) std::atomic<Count> retired{0};
    alignas(128) std::atomic<bool> cancelled{false};
    std::exception_ptr error;
    std::thread lane;

    bool acquire(Flow& f,Observation& obs) {
        auto& p=f.packet;
        if (p.sent_request) {
            if (!service->take(f.local)) return false;
            if (successive) f.cursor=cfg.length;
            return true;
        }
        auto& r=obs.receipt;
        obs.start=clock_ns();
        if (successive && f.cursor+cfg.length<f.tape.ids.size()) {
            obs.doc=f.document;
            r.first=f.cursor;
            r.targets=cfg.length;
            r.motion_targets=f.tape.read(f.cursor,p.data);
            f.cursor+=cfg.length;
            return true;
        }
        size_t available=cfg.documents-cfg.warm;
        size_t ordinal=f.ordinal/cfg.sources.size();
        size_t index=successive && f.cursor ? f.document+1-cfg.warm : ordinal+f.origin.offset;
        obs.doc=f.document=cfg.warm+index%available;
        bool begin=successive || (obs.doc-cfg.warm)%header==0;
        service->submit(f.local,{size_t(f.local),obs.doc,cfg.seed+obs.doc,p.data,&r,
                        begin?1u:0u,successive?&f.tape:nullptr},
                        successive?Route::stream:Route::window);
        p.sent_request=true;
        return false;
    }
    bool progress(Flow& f) {
        const auto step=f.ordinal/cfg.contexts,pos=f.ordinal%cfg.contexts;
        auto& route=f.path[pos/width];
        if (!route.active()) return true;
        auto& p=f.packet;
        auto& obs=log[f.ordinal];
        if (!p.complete) {
            if (f.local>=0) {
                if (!acquire(f,obs)) return false;
            } else if (!f.transfer(route.parent,p.received,false)) return false;
            p.complete=true;
        }
        bool done=true;
        for (int i:route.children) done&=f.transfer(i,p.sent[i],true);
        if (!done) return false;
        if (route.consume) {
            auto& b=buffer[step%buffer.size()];
            std::copy(p.data.begin(),p.data.end(),b.data.data()+(pos%width)*p.data.size());
            b.published=clock_ns();
            b.ready.store(b.ready.load(std::memory_order_relaxed)+1,std::memory_order_release);
        }
        if (f.local>=0) {
            obs.source=f.id;
            obs.ordinal=f.ordinal;
            obs.done=clock_ns();
        }
        p.recycle();
        return true;
    }
    void pump() {
        try {
            while (!cancelled.load(std::memory_order_acquire)) {
                auto head=retired.load(std::memory_order_acquire);
                auto limit=(head+buffer.size())*cfg.contexts;
                bool pending=false,live=false;
                for (auto& f:flows) if (f->ordinal<total) {
                    pending=true;
                    if (f->ordinal>=limit) continue;
                    live=true;
                    if (progress(*f)) f->ordinal+=flows.size();
                }
                if (!pending) return;
                if (live) {relax();continue;}
#if defined(__aarch64__)
                // Only local retirement can return a free frame. Observe
                // the credit word exclusively before leaving this core idle.
                if (cancelled.load(std::memory_order_acquire)) return;
                Count current;
                __asm__ volatile("ldaxr %0,[%1]\n"
                                 "cmp %0,%2\n"
                                 "b.ne 1f\n"
                                 "wfe\n"
                                 "1: clrex" : "=&r"(current) : "r"(&retired),"r"(head) : "memory","cc");
#else
                std::this_thread::yield();
#endif
            }
        } catch (...) {
            error=std::current_exception();
            cancelled.store(true,std::memory_order_release);
        }
    }
public:
    Feed(const training::Config& c,const Cabling& mesh,int row,const std::string& home,
         int iterations,int base_contexts,bool contiguous)
        :cfg(c),width(c.contexts/int(c.grid.size())),header(base_contexts),
         total(Count(iterations)*c.contexts),successive(contiguous),buffer(c.slots),log(total) {
        std::vector<FileSet> sets;
        for (size_t i=0;i<c.sources.size();++i) {
            auto& source=c.sources[i];
            int index=-1;
            if (source.owner==mesh.rank) {
                index=int(sets.size());
                auto pack=home+"/"+source.pack;
                sets.push_back({source.kind,pack+"/sources.tsv",pack+".bin"});
            }
            flows.push_back(std::make_unique<Flow>(c,mesh,row,i,index));
        }
        if (!sets.empty()) {
            service=std::make_unique<Service>(sets,c.dictionary,std::min<int>(c.lanes,sets.size()),
                                              unsigned(sets.size()));
        }
        for (auto& b:buffer) b.data.resize(width*stride(c.length));
    }
    void start() {lane=std::thread([this]{pump();});}
    const Frame& get(size_t step) const {
        auto& b=buffer[step%buffer.size()];
        while (b.ready.load(std::memory_order_acquire)!=width) {
            if (cancelled.load(std::memory_order_acquire)) std::rethrow_exception(error);
            relax();
        }
        return b;
    }
    void release(size_t step) {
        buffer[step%buffer.size()].ready.store(0,std::memory_order_relaxed);
        retired.store(step+1,std::memory_order_release);
    }
    void finish(const std::string& path) {
        lane.join();
        if (error) std::rethrow_exception(error);
        std::ofstream out(path);
        out<<"ordinal\tkind\tdoc\tstart\ttargets\tmotion_targets\tbytes\tids\tio_ns\tqueue_ns"
             "\tparse_ns\tcanonical_ns\tspell_ns\tselect_ns\tpublish_ns\n";
        for (auto& obs:log) if (obs.done) {
            auto& r=obs.receipt;
            out<<obs.ordinal<<'\t'<<cfg.sources[obs.source].kind<<'\t'<<obs.doc<<'\t'
               <<r.first<<'\t'<<r.targets<<'\t'<<r.motion_targets<<'\t'<<r.bytes<<'\t'<<r.ids
               <<'\t'<<r.loaded-r.offered<<'\t'<<r.started-r.loaded<<'\t'<<r.parsed-r.started
               <<'\t'<<r.canonical-r.parsed<<'\t'<<r.spelled-r.canonical<<'\t'
               <<r.selected-r.spelled<<'\t'<<obs.done-obs.start<<'\n';
        }
    }
    ~Feed() {
        if (lane.joinable()) {
            cancelled.store(true,std::memory_order_release);
            retired.fetch_add(1,std::memory_order_release);
            lane.join();
        }
    }
};
} // namespace
} // namespace ccc
