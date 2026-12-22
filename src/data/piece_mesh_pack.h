// One SIMD group owns one independently spellable interval. The device
// writes 16-bit IDs. Preserve them or widen once at the public boundary.
struct TileRange {
    size_t first=0,stop=0,offset=0;
};

// Use the original IO allocation when every GPU interval already lies
// inside it. The logical order of the jobs can differ from their physical
// addresses. Only the slot descriptor sees a physical displacement.
struct SpanInput {
    Buffer buffer=nil;
    size_t offset=0;
    uintptr_t first=0;

    SpanInput(const Mesh& x,const enclosure::Session& record,const Spelling& work,size_t span) {
        if (record.splices.empty()) return;
        uintptr_t lo=UINTPTR_MAX,hi=0;
        for (const auto& job:work.jobs) if (!job.controls && job.input.size()>=span) {
            auto p=reinterpret_cast<uintptr_t>(job.input.data());
            lo=std::min(lo,p);
            hi=std::max(hi,p+job.input.size());
        }
        if (!hi) return;
        for (const auto& [_,column]:record.splices) {
            if (!column->owner) continue;
            auto resource=column->owner->metal_buffer();
            if (!resource) continue;
            Buffer input=(__bridge id<MTLBuffer>)resource;
            auto start=reinterpret_cast<uintptr_t>(input.contents);
            if (lo<start || hi-start>input.length || input.device!=x.device) continue;
            // Rebase the 23-bit relative addresses even when a document
            // lives near the end of a much larger shared read.
            offset=(lo-start)&~size_t(16383);
            if (hi-start-offset<=(1u<<23)) {
                buffer=input;
                first=start+offset;
            } else offset=0;
            return;
        }
    }
};

template<class Word>
inline py::bytes mesh_pack(Mesh& x,const enclosure::Session& record,size_t workers,size_t first) {
    require_width<Word>(x.model);
    py::gil_scoped_release unlock;
    std::lock_guard guard(x.work);
    x.packing={};
    Spelling work;
    work.divide(x.model,record,{},workers,first,record.wire);
    vector<TileRange> tiles(work.jobs.size());
    // At most 8 MiB of source per queue. Larger records keep the remaining
    // domains on their native CPU lanes, without another command fence.
    constexpr size_t span=512,minimum=256;
    size_t capacity=0;
    for (const auto& job:work.jobs) if (!job.controls) capacity+=job.input.size()/496;
    capacity=std::min<size_t>(capacity,16384);
    size_t n=0;
    @autoreleasepool {
        SpanInput input(x,record,work,span);
        if (x.lengths.length<capacity*sizeof(Id)) {
            x.ids=x.buffer(span*capacity*sizeof(uint16_t));
            x.counts=x.buffer(capacity*sizeof(Id));
            x.lengths=x.buffer(capacity*sizeof(Id));
        }
        if (!input.buffer && x.source.length<span*capacity) x.source=x.buffer(span*capacity);
        auto data=input.buffer ? nullptr : static_cast<char*>(x.source.contents);
        auto size=static_cast<Id*>(x.lengths.contents);
        for (size_t i=0;i<work.jobs.size();++i) {
            auto& job=work.jobs[i];
            if (job.controls) continue;
            auto& t=tiles[i];
            t.first=n;
            auto& s=job.input;
            const auto src=s.data();
            const auto base=x.packing.bytes;
            while (s.size()>=span && n<capacity) {
                size_t last=span;
                if (last!=s.size()) {
                    // A pair absent from every word proves the cut in one
                    // lookup. Look for that certificate within the spare
                    // sixteen bytes before consulting the full trie.
                    while (last>=span-16 && x.model.possible_pair(s,last)) --last;
                    if (last<span-16) {
                        last=span;
                        while (last>=minimum && x.model.crossed(s,last)) --last;
                    }
                }
                if (last<minimum) break;
                // 23 bits of address within the 8 MiB input and 9 bits
                // of length less one. No padding between certified cuts.
                const size_t at=input.buffer ? reinterpret_cast<uintptr_t>(s.data())-input.first : x.packing.bytes;
                size[n++]=Id((at<<9)|(last-1));
                s.remove_prefix(last);
                x.packing.bytes+=last;
            }
            if (data && x.packing.bytes>base) std::memcpy(data+base,src,x.packing.bytes-base);
            t.stop=n;
        }
        x.packing.groups=n;
        Command cmd=nullptr;
        if (input.buffer) x.packing.direct=x.packing.bytes;
        if (n) cmd=x.submit(x.tiling,{input.buffer ? input.buffer : x.source,x.edges,x.pairs,
                                     x.lengths,x.words,x.counts,x.ids},n*32,128,input.offset);
        // The CPU can make progress without any GPU result or prefix sum.
        try {
            distribute(work.jobs.size(),work.lanes,[&](size_t j) {
                work.jobs[j].encode(x.model,false);
            });
        } catch (...) {
            if (cmd) completed(cmd);
            throw;
        }
        if (cmd) {
            completed(cmd);
            x.packing.gpu=cmd->end-cmd->begin;
        }
    }
    auto count=static_cast<Id*>(x.counts.contents);
    auto ids=static_cast<uint16_t*>(x.ids.contents);
    auto sizes=static_cast<Id*>(x.lengths.contents);
    for (size_t j=0;j<work.jobs.size();++j) {
        auto& t=tiles[j];
        auto& job=work.jobs[j];
        t.offset=work.total;
        for (size_t k=t.first;k<t.stop;++k) {
            if (count[k]>(sizes[k]&511)+1) throw invalid_argument("invalid packed tile length");
            work.total+=count[k]*sizeof(Word);
        }
        job.offset=work.total;
        work.total+=job.size()*sizeof(Word);
    }
    py::gil_scoped_acquire acquire;
    auto b=allocate_result(work.total);
    auto out=PyBytes_AS_STRING(b.ptr());
    {
        py::gil_scoped_release release;
        distribute(work.jobs.size(),work.lanes,[&](size_t j) {
            const auto& t=tiles[j];
            char* dest=out+t.offset;
            for (size_t k=t.first;k<t.stop;++k) {
                const auto* src=ids+k*span;
                const size_t length=count[k];
                if constexpr (sizeof(Word)==2) {
                    std::memcpy(dest,src,length*sizeof(Word));
                    dest+=length*sizeof(Word);
                    continue;
                }
                size_t i=0;
                for (;i+16<=length;i+=16) {
                    auto x=vld1q_u16_x2(src+i);
                    const uint32x4x4_t ids{vmovl_u16(vget_low_u16(x.val[0])),
                        vmovl_high_u16(x.val[0]),vmovl_u16(vget_low_u16(x.val[1])),
                        vmovl_high_u16(x.val[1])};
                    std::memcpy(dest+sizeof(Id)*i,&ids,sizeof(ids));
                }
                for (;i<length;++i) {
                    Id v=src[i];
                    std::memcpy(dest+sizeof(Id)*i,&v,sizeof(Id));
                }
                dest+=length*sizeof(Word);
            }
            work.jobs[j].write<Word>(out);
        });
    }
    return b;
}
