// One SIMD group owns one independently spellable interval. Its transient
// output uses 16-bit IDs. The public tape always uses the original uint32.
struct TileRange {
    size_t first=0,stop=0,offset=0;
};

inline py::bytes mesh_pack(Mesh& x,const enclosure::Session& record,size_t workers,size_t first) {
    py::gil_scoped_release unlock;
    std::lock_guard guard(x.work);
    x.packing={};
    Spelling work;
    work.divide(x.model,record,{},workers,first,record.wire);
    vector<TileRange> tiles(work.jobs.size());
    // At most 8 MiB of source per queue. Larger records keep the remaining
    // domains on their native CPU lanes, without another command fence.
    constexpr size_t span=512,minimum=497;
    size_t capacity=0;
    for (const auto& job:work.jobs) if (!job.controls) capacity+=job.input.size()/minimum;
    capacity=std::min<size_t>(capacity,16384);
    size_t n=0;
    @autoreleasepool {
        if (x.lengths.length<capacity*sizeof(Id)) {
            x.source=x.buffer(span*capacity);
            x.ids=x.buffer(span*capacity*sizeof(uint16_t));
            x.counts=x.buffer(capacity*sizeof(Id));
            x.lengths=x.buffer(capacity*sizeof(Id));
        }
        auto data=static_cast<char*>(x.source.contents);
        auto size=static_cast<Id*>(x.lengths.contents);
        for (size_t i=0;i<work.jobs.size();++i) {
            auto& job=work.jobs[i];
            if (job.controls) continue;
            auto& t=tiles[i];
            t.first=n;
            auto& s=job.input;
            while (s.size()>=span && n<capacity) {
                size_t last=span;
                if (last!=s.size())
                    while (last>=minimum && x.model.crossed(s,last)) --last;
                if (last<minimum) break;
                std::memcpy(data+span*n,s.data(),last);
                s.remove_prefix(last);
                size[n++]=last;
                x.packing.bytes+=last;
            }
            t.stop=n;
        }
        x.packing.groups=n;
        Command cmd=nil;
        if (n) cmd=x.submit(x.tiling,{x.source,x.edges,x.pairs,x.lengths,x.words,
                                     x.counts,x.ids},n*32,128);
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
            x.packing.gpu=Clock(1e9*(cmd.GPUEndTime-cmd.GPUStartTime));
        }
    }
    auto count=static_cast<Id*>(x.counts.contents);
    auto ids=static_cast<uint16_t*>(x.ids.contents);
    auto sizes=static_cast<Id*>(x.lengths.contents);
    auto data=static_cast<const char*>(x.source.contents);
    for (size_t j=0;j<work.jobs.size();++j) {
        auto& t=tiles[j];
        auto& job=work.jobs[j];
        t.offset=work.total;
        for (size_t k=t.first;k<t.stop;++k) {
            if (count[k]>>16) {
                // One interior boundary was not certified. Reconsider that
                // interval alone. Both outer boundaries were already proved.
                ++x.packing.revisited;
                auto path=x.model.encode(Bytes(data+k*span,sizes[k]));
                std::copy(path.begin(),path.end(),ids+k*span);
                count[k]=path.size();
            }
            if (count[k]>sizes[k]) throw invalid_argument("invalid packed tile length");
            work.total+=count[k]*sizeof(Id);
        }
        job.offset=work.total;
        work.total+=job.size()*sizeof(Id);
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
                for (size_t i=0;i<count[k];++i) {
                    Id v=src[i];
                    std::memcpy(dest+sizeof(Id)*i,&v,sizeof(Id));
                }
                dest+=count[k]*sizeof(Id);
            }
            work.jobs[j].write(out);
        });
    }
    return b;
}
