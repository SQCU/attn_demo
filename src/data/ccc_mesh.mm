// Mesh transports byte intervals. Neither endpoint assigns token IDs.
// One request is also the credit returning the preceding use of a slot.
#include "ccc_mesh.h"
#include "ccc_catalog.h"
#include "ccc_integrity.h"
#include "enclosure_file.h"
#include "mesh-call.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <system_error>
#include <thread>

namespace ccc {
namespace {
namespace fs=std::filesystem;
using namespace std::chrono_literals;
using Clock=std::chrono::steady_clock;
constexpr uint32_t page=MESH_PAGE_BYTES;
struct Extent {Count first,size;};
struct Query {
    Count document;
    Extent ranges[(page-sizeof(Count))/sizeof(Extent)];
};
struct Link {
    static void require(int rc,const char* what) {
        if (rc) throw std::system_error(std::abs(rc),std::generic_category(),what);
    }
    struct Window {
        void* base=nullptr;
        uint32_t first=0;
    };
    struct Region {
        mesh_ctx ctx{};
        std::vector<uint32_t> reserved,slots;
        Region() { require(mesh_attach(&ctx),"attach to Mesh"); }
        ~Region() {
            if (!reserved.empty()) mesh_free_indices(&ctx,reserved.data(),uint32_t(reserved.size()));
            if (!slots.empty()) mesh_free_indices(&ctx,slots.data(),uint32_t(slots.size()));
            mesh_detach(&ctx);
        }
        void inputs(unsigned inputs) {
            std::vector<uint32_t> tmp(inputs);
            require(mesh_alloc(&ctx,inputs,0,tmp.data(),nullptr),"Mesh receive indices");
            slots.swap(tmp);
        }
        Window allocate(unsigned outputs) {
            void* start=nullptr;
            std::vector<uint32_t> tmp(outputs);
            require(mesh_alloc_contiguous(&ctx,outputs,tmp.data(),&start),"Mesh send window");
            reserved.insert(reserved.end(),tmp.begin(),tmp.end());
            mesh_entry_info e;
            require(mesh_entry(&ctx,tmp.front(),&e),"first contiguous page");
            if (!e.data || e.data!=start) throw std::runtime_error("invalid Mesh window");
            return {start,e.page};
        }
    };
    Region local;
    uint32_t self=0,peer=0,depth,capacity;
    std::vector<Window> outgoing;
    std::vector<uint32_t> remote;
    Count frames=0,total=0,transfers=0;
    const fs::path exchange;

    Link(const fs::path& folder,const Catalog& catalog,unsigned slots,bool server)
        :depth(slots),exchange(folder) {
        // Long transfers use successive frames within the same slot.
        // The memory cost is bounded independently of movie length.
        U bound=std::clamp<U>(catalog.largest,64u<<10,8u<<20);
        capacity=uint32_t((bound+page-1)/page);
        if (!depth || depth>64 || U(depth)*capacity>=MESH_TABLE)
            throw std::invalid_argument("invalid Mesh transfer window");
        require(std::min(mesh_reached(nullptr,0,&self),0),"Mesh identity");
        local.inputs(server?depth+1:depth*capacity);
        local.reserved.reserve(server?depth*capacity:depth+1);
        for (unsigned i=0;i<(server?depth:depth+1);++i) outgoing.push_back(local.allocate(server?capacity:1));
        Digest hash;
        for (auto& m:catalog.items) {
            std::array<Count,4> shape{m.set,m.offset,m.size,m.hash.size()};
            hash.append(shape.data(),sizeof(shape));
            hash.append(m.hash.data(),m.hash.size());
            if (auto& p=m.publication) hash.append(p->ids_hash.data(),p->ids_hash.size());
        }
        auto identity=hash.finish();
        if (!fs::create_directories(exchange)) throw std::runtime_error("need a fresh endpoint directory");
        std::array<uint32_t,5> spec{0x43434302,self,server,depth,capacity};
        {
            std::ofstream out(exchange/"offer",std::ios::binary);
            out.write(reinterpret_cast<const char*>(spec.data()),sizeof(spec));
            out.write(identity.data(),identity.size());
            out.write(reinterpret_cast<const char*>(local.slots.data()),local.slots.size()*sizeof(uint32_t));
            if (!out.flush()) throw std::runtime_error("cannot publish Mesh indices");
        }
        fs::rename(exchange/"offer",exchange/"local.bin");
        auto deadline=Clock::now()+90s;
        while (!fs::exists(exchange/"peer.bin")) {
            if (Clock::now()>deadline) throw std::runtime_error("no peer ticket");
            std::this_thread::sleep_for(10ms);
        }
        std::ifstream in(exchange/"peer.bin",std::ios::binary);
        std::array<uint32_t,5> other{};
        Bytes remote_identity(identity.size(),0);
        remote.resize(server?depth*capacity:depth+1);
        in.read(reinterpret_cast<char*>(other.data()),sizeof(other));
        in.read(remote_identity.data(),remote_identity.size());
        in.read(reinterpret_cast<char*>(remote.data()),remote.size()*sizeof(uint32_t));
        if (!in || in.peek()!=EOF || identity!=remote_identity || spec[0]!=other[0] ||
            other[2]!=!server || depth!=other[3] || capacity!=other[4])
            throw std::invalid_argument("Mesh endpoints describe different sources or slots");
        mesh_reach neighbors[32]{};
        int n=mesh_reached(neighbors,32,nullptr);
        require(std::min(n,0),"Mesh reachability");
        for (int i=0;i<n;++i)
            if (neighbors[i].node==other[1] && neighbors[i].bandwidth) peer=other[1];
        if (!peer) throw std::runtime_error("peer has no paired direct link");
    }
    mesh_entry_info read(uint32_t input) {
        mesh_entry_info e{};
        require(mesh_entry(&local.ctx,local.slots[input],&e),"Mesh arrival");
        return e;
    }
    void release(uint32_t first,uint32_t count) {
        mesh_clear_indices(&local.ctx,local.slots.data()+first,count);
    }
    void request(unsigned i,uint32_t length) {
        mesh_xfer query{outgoing[i].first,length,peer,remote[i]};
        require(mesh_write(&local.ctx,&query,1),"Mesh request");
    }
    void report() const {
        std::ofstream out(exchange/"transport.tsv");
        out<<"node\tpeer\tslots\tbytes_per_slot\trequests\tpayload_bytes\tpayload_pages\n"
           <<self<<'\t'<<peer<<'\t'<<depth<<'\t'<<capacity*page<<'\t'<<frames<<'\t'<<total<<'\t'<<transfers<<'\n';
    }
    void account(U bytes) {
        ++frames;
        total+=bytes;
        transfers+=(bytes+page-1)/page;
    }
};

// The sender sees only document ordinals and relative byte extents. Each
// slot is free to finish ahead of any other slot. The registered memory
// used for an I/O command stays pinned until every destination has read it.
void serve(const fs::path& folder,const Catalog& catalog,unsigned slots) {
    enclosure::MetalQueue queue;
    std::vector<enclosure::MetalFile> files;
    for (auto& b:catalog.blobs) files.emplace_back(b.path,queue);
    Link link(folder,catalog,slots,true);
    struct Pending {id<MTLIOCommandBuffer> command=nil;size_t bytes=0;};
    std::vector<Pending> pending(slots);
    std::vector<mesh_xfer> packet(link.capacity);
    auto finish=[&](unsigned slot,Pending& current) {
        auto n=(current.bytes+page-1)/page;
        for (unsigned j=0;j<n;++j) {
            auto len=uint32_t(std::min<size_t>(page,current.bytes-j*page));
            packet[j]={link.outgoing[slot].first+j,len,link.peer,link.remote[slot*link.capacity+j]};
        }
        Link::require(mesh_write(&link.local.ctx,packet.data(),uint32_t(n)),"Mesh payload");
        link.account(current.bytes);
        current.command=nil;
    };
    try {
        for (;;) {
            if (link.read(slots).data) {link.release(slots,1);break;}
            bool busy=false;
            for (unsigned slot=0;slot<slots;++slot) {
                auto& current=pending[slot];
                if (current.command) {
                    auto status=current.command.status;
                    if (status==MTLIOStatusComplete) finish(slot,current);
                    else if (status!=MTLIOStatusPending) throw std::runtime_error("remote Metal read failed");
                    busy=true;
                    continue;
                }
                auto incoming=link.read(slot);
                if (!incoming.data) continue;
                if (incoming.bytes<=sizeof(Count) || incoming.bytes>sizeof(Query) ||
                    (incoming.bytes-sizeof(Count))%sizeof(Extent))
                    throw std::invalid_argument("partial Mesh request");
                auto& query=*static_cast<const Query*>(incoming.data);
                auto& member=catalog.items.at(query.document);
                auto& file=files.at(member.set);
                auto* target=static_cast<char*>(link.outgoing[slot].base);
                auto n=(incoming.bytes-sizeof(Count))/sizeof(Extent);
                @autoreleasepool {
                    auto cmd=[queue.queue commandBuffer];
                    size_t size=0;
                    for (size_t j=0;j<n;++j) {
                        auto [first,len]=query.ranges[j];
                        if (!len || first>member.size || len>member.size-first || len>link.capacity*page-size)
                            throw std::invalid_argument("request outside source interval");
                        [cmd loadBytes:target+size size:len sourceHandle:file.file
                            sourceHandleOffset:member.offset+first];
                        size+=len;
                    }
                    if (size%page) std::memset(target+size,0,page-size%page);
                    link.release(slot,1);
                    current.bytes=size;
                    [cmd commit];
                    current.command=cmd;
                }
                busy=true;
            }
            if (!busy) std::this_thread::yield();
        }
    } catch (...) {
        for (auto& p:pending) if (p.command) [p.command waitUntilCompleted];
        throw;
    }
    link.report();
}

struct Client final:Transport {
    struct Flight {
        size_t document;
        std::span<const Range> ranges;
        Completion done;
        size_t consumed=0,remaining=0;
        uint32_t page_index=0;
        Clock::time_point deadline{};
    };
    fs::path exchange;
    std::unique_ptr<Link> link;
    std::vector<Flight> flights;
    std::thread worker;
    alignas(128) std::atomic<uint64_t> pending{0};
    std::atomic<bool> stopping{false};
    explicit Client(const std::string& path):exchange(path) {}
    void open(const Catalog& source,unsigned slots) override {
        if (link) throw std::invalid_argument("use one collection per Mesh connection");
        link=std::make_unique<Link>(exchange,source,slots,false);
        flights.resize(slots);
        worker=std::thread([this]{run();});
    }
    void submit(unsigned i,size_t doc,std::span<const Range> ranges,Completion done) override {
        flights[i]={doc,ranges,done};
        pending.fetch_or(uint64_t(1)<<i,std::memory_order_release);
    }
    void issue(unsigned i,Flight& f) {
        auto& query=*static_cast<Query*>(link->outgoing[i].base);
        query.document=f.document;
        auto left=size_t(link->capacity)*page;
        size_t count=0;
        for (auto& r:f.ranges) {
            auto skip=count?0:f.consumed;
            auto n=std::min(left,r.bytes-skip);
            query.ranges[count++]={r.offset+skip,n};
            left-=n;
            if (!left || count==std::size(query.ranges)) break;
        }
        f.remaining=link->capacity*page-left;
        f.page_index=0;
        f.deadline=Clock::now()+60s;
        link->request(i,uint32_t(sizeof(Count)+count*sizeof(Extent)));
        link->account(f.remaining);
    }
    bool consume(unsigned i,Flight& f) {
        if (!f.remaining) issue(i,f);
        while (f.remaining) {
            auto input=i*link->capacity+f.page_index;
            auto e=link->read(input);
            if (!e.data) {
                if (Clock::now()>f.deadline) throw std::runtime_error("incomplete Mesh transfer");
                return false;
            }
            if (e.bytes!=std::min<size_t>(page,f.remaining))
                throw std::runtime_error("incomplete Mesh page");
            auto* at=static_cast<const char*>(e.data);
            size_t left=e.bytes;
            while (left) {
                auto& dest=f.ranges.front();
                auto n=std::min(left,dest.bytes-f.consumed);
                std::memcpy(static_cast<char*>(dest.output)+f.consumed,at,n);
                left-=n;
                at+=n;
                f.consumed+=n;
                if (f.consumed==dest.bytes) {f.ranges=f.ranges.subspan(1);f.consumed=0;}
            }
            f.remaining-=e.bytes;
            ++f.page_index;
        }
        link->release(i*link->capacity,f.page_index);
        return f.ranges.empty();
    }
    void run() {
        bool failed=false;
        for (;;) {
            auto jobs=pending.load(std::memory_order_acquire);
            if (stopping.load(std::memory_order_acquire)) break;
            if (!jobs) {
#if defined(__aarch64__)
                uint64_t observed;
                __asm__ volatile("ldaxr %0,[%1]\ncbnz %0,1f\nwfe\n1: clrex"
                                 :"=&r"(observed):"r"(&pending):"memory");
#else
                std::this_thread::yield();
#endif
                continue;
            }
            for (;jobs;jobs&=jobs-1) {
                auto i=unsigned(std::countr_zero(jobs));
                auto& f=flights[i];
                try {
                    if (!failed && !consume(i,f)) continue;
                } catch (const std::exception& e) {
                    std::cerr<<e.what()<<'\n';
                    failed=true;
                }
                auto done=f.done;
                pending.fetch_and(~(uint64_t(1)<<i),std::memory_order_release);
                done(i,failed);
            }
        }
    }
    ~Client() {
        if (!worker.joinable()) return;
        stopping.store(true,std::memory_order_release);
        pending.store(UINT64_MAX,std::memory_order_release);
        worker.join();
        try {
            std::memset(link->outgoing[link->depth].base,0,sizeof(Count));
            link->request(link->depth,sizeof(Count));
            link->report();
        } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';}
    }
};
} // namespace

std::unique_ptr<Transport> mesh_input(const std::string& exchange) {
    return std::make_unique<Client>(exchange);
}
void mesh_serve(const std::string& exchange,const FileSet& files,unsigned slots) {
    @autoreleasepool {serve(exchange,Catalog(files),slots);}
}
} // namespace ccc
