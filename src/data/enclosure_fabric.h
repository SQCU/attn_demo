// A client of the already paired Mesh bridge. Payload and credits use
// mesh_write. Only the initial two index lists travel out of band.
// The bridge alone owns the device, queues, registrations and routing.
#pragma once
#include "mesh-call.h"
#include <thread>
#include <system_error>

struct Fabric {
    static constexpr uint32_t page=MESH_PAGE_BYTES;
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    static U ns(Time start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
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
    bool sender;
    unsigned sequence=0;
    std::vector<Window> outgoing;
    Window credits;
    std::vector<uint32_t> remote;
    std::vector<mesh_xfer> packet;
    id<MTLDevice> device=nil;
    std::shared_ptr<Pages> receive_pool;
    U acquire_ns=0,submit_ns=0,ack_ns=0,receive_ns=0,bytes=0,pages=0;

    Fabric(bool sends,unsigned slots,unsigned max_bytes):depth(slots),
        capacity((U(max_bytes)+page-1)/page),sender(sends) {
        if (!depth || !capacity || U(depth)*capacity>=MESH_TABLE)
            throw std::invalid_argument("invalid Mesh transfer window");
        require(std::min(mesh_reached(nullptr,0,&self),0),"Mesh identity");
        local.inputs(sender?depth+1:depth*capacity);
        local.reserved.reserve(sender?depth*capacity:depth+1);
        if (sender) {
            // Only bytes named by a single loadBytes call are adjacent.
            // Neither the NIC page list nor another slot needs that fact.
            outgoing.reserve(depth);
            for (unsigned i=0;i<depth;++i) outgoing.push_back(local.allocate(capacity));
        } else {
            credits=local.allocate(depth+1);
            std::memset(credits.base,0,U(depth+1)*page);
            @autoreleasepool { device=MTLCreateSystemDefaultDevice(); }
            if (!device) throw std::runtime_error("Metal device unavailable");
            receive_pool=std::make_shared<Pages>(128u<<20);
        }
        packet.resize(capacity);
    }

    py::bytes ticket() const {
        std::vector<uint32_t> prefix={0x43434301,self,sender,depth,capacity};
        prefix.insert(prefix.end(),local.slots.begin(),local.slots.end());
        return py::bytes(reinterpret_cast<const char*>(prefix.data()),prefix.size()*4);
    }
    void connect(py::bytes info) {
        const size_t n=5+(sender?depth*capacity:depth+1);
        if (size_t(PyBytes_GET_SIZE(info.ptr()))!=n*4)
            throw std::invalid_argument("inconsistent Mesh index count");
        std::vector<uint32_t> words(n);
        std::memcpy(words.data(),PyBytes_AS_STRING(info.ptr()),n*4);
        if (words[0]!=0x43434301 || words[2]!=!sender || words[3]!=depth || words[4]!=capacity)
            throw std::invalid_argument("inconsistent Mesh endpoints");
        mesh_reach neighbors[32]{};
        int count=mesh_reached(neighbors,32,nullptr);
        require(std::min(count,0),"Mesh reachability");
        for (int i=0;i<count;++i)
            if (neighbors[i].node==words[1] && neighbors[i].bandwidth) peer=words[1];
        if (!peer) throw std::runtime_error("peer has no paired direct link");
        remote.assign(words.begin()+5,words.end());
    }

    mesh_entry_info land(uint32_t index,uint32_t length,Time deadline) {
        mesh_entry_info e{};
        unsigned spins=0,delay=0;
        for (;;) {
            require(mesh_entry(&local.ctx,index,&e),"Mesh completion");
            if (e.data) break;
            if (++spins%2048==0) {
                if (Clock::now()>deadline) throw std::runtime_error("Mesh receive deadline");
                // Payload pages travel back to back. A producer waiting for
                // a credit can instead be several milliseconds ahead of the
                // consumer. Let that CPU go while other slots are in flight.
                if (sender && spins>=8192) {
                    delay=std::min(256u,delay+32);
                    std::this_thread::sleep_for(std::chrono::microseconds(delay));
                } else std::this_thread::yield();
            }
        }
        if (e.bytes!=length) throw std::runtime_error("Mesh page length");
        return e;
    }
    void ack(unsigned sent) {
        const auto start=Clock::now();
        const auto* index=local.slots.data()+sent%depth;
        auto e=land(*index,sizeof(uint32_t),start+std::chrono::seconds(20));
        uint32_t sequence_number;
        std::memcpy(&sequence_number,e.data,4);
        if (sequence_number!=sent) throw std::runtime_error("Mesh credit sequence");
        mesh_clear_indices(&local.ctx,index,1);
        ack_ns+=ns(start);
    }
    void ready() {
        if (!peer) throw std::invalid_argument("Mesh requires a paired endpoint");
        if (sender) {
            auto* slot=local.slots.data()+depth;
            land(*slot,4,Clock::now()+std::chrono::seconds(20));
            mesh_clear_indices(&local.ctx,slot,1);
        } else {
            std::memcpy(static_cast<char*>(credits.base)+depth*page,&sequence,4);
            mesh_xfer start{credits.first+depth,4,peer,remote[depth]};
            require(mesh_write(&local.ctx,&start,1),"Mesh ready");
        }
    }
    void finish(unsigned sent,size_t size) {
        auto start=Clock::now();
        unsigned offset=(sent%depth)*capacity;
        auto n=uint32_t((size+page-1)/page);
        for (unsigned i=0;i<n;++i) {
            auto len=uint32_t(std::min<size_t>(page,size-page*i));
            packet[i]={outgoing[sent%depth].first+i,len,peer,remote[offset+i]};
        }
        require(mesh_write(&local.ctx,packet.data(),n),"Mesh payload");
        submit_ns+=ns(start);
        bytes+=size;
        pages+=n;
    }

    // Reclaim only after credit, for both file and resident producers.
    // Async file loads use the slots beyond the outstanding send window.
    template<class Issue,class Fill>
    void flight(unsigned n,unsigned ahead,Issue issue,Fill fill) {
        for (unsigned i=0;i<std::min(n,depth);++i) issue(i);
        for (unsigned i=0;i<n;++i) {
            finish(sequence+i,fill(i));
            if (i+1>=ahead) {
                auto oldest=i+1-ahead;
                ack(sequence+oldest);
                if (oldest+depth<n) issue(oldest+depth);
            }
        }
        for (unsigned i=n>=ahead ? n+1-ahead : 0;i<n;++i) ack(sequence+i);
        sequence+=n;
    }
    void check_size(U len) const {
        if (!len || len>U(capacity)*page) throw std::invalid_argument("bad Mesh batch");
    }
    char* destination(unsigned i,U len) {
        auto buf=static_cast<char*>(outgoing[(sequence+i)%depth].base);
        // Keep page padding clear even after a longer packet used this slot.
        if (auto tail=len%page) std::memset(buf+len,0,page-tail);
        return buf;
    }

    // Keep the exporters pinned through the final acknowledgement. Copy
    // the occupied extents once, directly to the registered send ring.
    U publish(const std::vector<py::buffer>& sources) {
        if (!sender || !peer) throw std::invalid_argument("Mesh producer needs a peer");
        std::vector<py::buffer_info> views;
        views.reserve(sources.size());
        for (auto& src:sources) {
            auto& v=views.emplace_back(src.request());
            if (v.ndim!=1 || v.itemsize!=1 || v.strides[0]!=1)
                throw std::invalid_argument("expected contiguous bytes");
            check_size(v.size);
        }
        Unlock unlock;
        U copying=0;
        flight(unsigned(views.size()),depth,[](unsigned){},[&](unsigned i) {
            auto t=Clock::now();
            auto& v=views[i];
            std::memcpy(destination(i,v.size),v.ptr,v.size);
            copying+=ns(t);
            return v.size;
        });
        return copying;
    }

    // Prepost independent IO straight into contiguous Mesh pages.
    void pump(const FileInput& input,const std::vector<std::pair<U,U>>& batches) {
        if (!sender || !peer) throw std::invalid_argument("Mesh producer needs a peer");
        for (auto [offset,len]:batches) check_size(len);
        @autoreleasepool {
            std::vector<id<MTLIOCommandBuffer>> issued(depth);
            auto issue=[&](unsigned i) {
                auto cmd=[input.queue commandBuffer];
                const auto [offset,len]=batches[i];
                auto buf=destination(i,len);
                [cmd loadBytes:buf size:len sourceHandle:input.file sourceHandleOffset:offset];
                issued[i%depth]=cmd;
                [cmd commit];
            };
            try {
                flight(unsigned(batches.size()),(depth+1)/2,issue,[&](unsigned i) {
                    auto cmd=issued[i%depth];
                    auto t=Clock::now();
                    [cmd waitUntilCompleted];
                    if (cmd.status!=MTLIOStatusComplete)
                        throw std::runtime_error("Mesh source IO failed");
                    acquire_ns+=ns(t);
                    issued[i%depth]=nil;
                    return batches[i].second;
                });
            } catch (...) {
                for (auto cmd:issued) if (cmd) [cmd waitUntilCompleted];
                throw;
            }
        }
    }

    Source take(size_t size) {
        if (sender || !peer || !size || size>U(capacity)*page)
            throw std::invalid_argument("invalid Mesh receive request");
        @autoreleasepool {
            auto start=Clock::now();
            auto out=std::make_shared<Slab>(device,size,receive_pool);
            char* data=static_cast<char*>(out->memory.contents);
            unsigned slot=sequence%depth;
            auto index=local.slots.data()+slot*capacity;
            auto n=uint32_t((size+page-1)/page);
            auto deadline=start+std::chrono::seconds(20);
            for (unsigned i=0;i<n;++i) {
                auto len=uint32_t(std::min<size_t>(page,size-page*i));
                auto e=land(index[i],len,deadline);
                std::memcpy(data+page*i,e.data,len);
            }
            mesh_clear_indices(&local.ctx,index,n);
            std::memcpy(static_cast<char*>(credits.base)+slot*page,&sequence,4);
            mesh_xfer credit{credits.first+slot,4,peer,remote[slot]};
            require(mesh_write(&local.ctx,&credit,1),"Mesh window credit");
            ++sequence;
            receive_ns+=ns(start);
            bytes+=size;
            pages+=n;
            return out;
        }
    }
    auto counters() const {
        return std::make_tuple(self,peer,sequence,bytes,pages,acquire_ns,submit_ns,ack_ns,receive_ns);
    }
};
