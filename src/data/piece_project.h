// Cooperative preparation for Session::body. All scratch is bounded by
// the active relation, independent of the largest undeclared or empty site.
struct Projection : enclosure::PreparedBody {
    using Size=enclosure::U;
    Buffer incoming=nil,declarations=nil,tags=nil,heads=nil,ranks=nil;
    Pipeline pipe=nil;
    Packet packet;
    size_t capacity=0,occupied=0;
    Clock gpu=0;

    void reserve(id<MTLDevice> device,size_t n) {
        if (n<=capacity) return;
        auto size=(n+65535)&~size_t(65535);
        auto buffer=[&](size_t bytes) {
            Buffer b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b) throw std::bad_alloc();
            return b;
        };
        incoming=buffer(size*2*sizeof(Id));
        declarations=buffer(size/256*8*sizeof(Id));
        tags=buffer(size/32*sizeof(Id));
        heads=buffer(size*2);
        ranks=buffer(size*5);
        capacity=size;
    }
    // A single submission may contain any number of distinct fields. One
    // descriptor per 256 entries, including the final partial group.
    bool start(id<MTLDevice> device,id<MTL4CommandQueue> queue,const enclosure::Session& io) {
        occupied=gpu=0;
        constexpr size_t limit=1<<22;
        const auto count=io.shape.size();
        if (io.rows.size()!=count || !io.writing || !io.retain ||
            io.version!=3 || io.trace_limit) return false;
        auto eligible=[&](size_t j) {
            const auto& [extent,p,m,kind,depth]=io.shape[j];
            size_t n=io.rows[j]->entries.size();
            if (n<4096 || n>limit || extent>INT32_MAX || n>extent) return size_t(0);
            if (!io.rows[j]->entries.compact()) return size_t(0);
            if (kind==2 ? (p!=127 || m!=128) : (p+m<2)) return size_t(0);
            // The rank of observed INT32_MIN can reach 2^32.
            if (kind==1 && p>=Size(1)<<31 && m>=Size(1)<<31) return size_t(0);
            return (n+255)&~size_t(255);
        };
        size_t total=0;
        for (size_t j=0;j<count;++j)
            if (auto m=eligible(j); m<=limit-total) total+=m;
        if (!total) return false;
        reserve(device,total);
        columns.assign(count,{});
        auto words=static_cast<Id*>(incoming.contents);
        auto desc=static_cast<Id*>(declarations.contents);
        auto flags=static_cast<const Id*>(tags.contents);
        auto h=static_cast<const char*>(heads.contents);
        auto v=static_cast<const char*>(ranks.contents);
        size_t first=0;
        for (size_t j=0;j<count;++j) {
            size_t n=eligible(j);
            if (!n || n>total-first) continue;
            auto& list=io.rows[j]->entries;
            std::memcpy(words+2*first,list.narrow_data(),list.size()*sizeof(enclosure::NarrowEntry));
            const auto& [extent,p,m,kind,depth]=io.shape[j];
            // Beyond the largest magnitude or continuation threshold, a
            // larger bound cannot change a comparison on a compact row.
            auto radius=[](Size r){return Id(std::min(r,Size(1)<<31));};
            Id high=Id(std::min<Size>(p+m-1+(kind==1),UINT32_MAX));
            std::array<Id,8> spec{Id(first),Id(list.size()),Id(extent),radius(p),radius(m),
                                  kind,high,0};
            for (size_t t=first;t<first+n;t+=256)
                std::memcpy(desc+(t>>5),spec.data(),sizeof(spec));
            columns[j]={flags+first/32,h+first*2,v+first*5};
            occupied+=list.size();
            first+=n;
        }
        if (!first) return false;
        packet.issue(queue,pipe,{incoming,declarations,tags,heads,ranks},first);
        return true;
    }

    void ready() override {
        if (packet.pending) {
            packet.finish();
            gpu=packet.end-packet.begin;
        }
    }
    void produce(id<MTLDevice> device,id<MTL4CommandQueue> queue,enclosure::Session& io) {
        bool active=start(device,queue,io);
        try {
            // Allocate against present entries while the group prefixes run.
            // This estimate changes neither the output limit nor a field cut.
            if (active) io.wire.reserve(io.wire.size()+2*occupied);
            io.run(io.body(active ? this : nullptr));
        } catch (...) {
            ready();
            throw;
        }
        ready();
    }
};
