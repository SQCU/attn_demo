// The native cursor owns the cuts. The only further split permitted here
// is one a dictionary path could never cross. Nothing is put on the wire
// to identify these jobs.
struct SegmentJob {
    Bytes input;
    size_t offset=0;
    bool controls, marked;
    vector<Id> ids;
    Trace trace;
    const vector<Id>* width=nullptr;
    SegmentJob(Bytes s,bool literal,bool text) : input(s),controls(literal),marked(text) {}
    size_t size() const {return controls ? input.size() : width ? trace.count : ids.size();}
    void encode(const Pieces& model,bool caps) {
        if (controls) return;
        if (model.longest_last()) {
            width=&model.widths();
            trace=model.trace(input);
        } else if (marked) ids=model.encode(land::mark(input,caps),true);
        else ids=model.encode(input);
    }
    void write(char* out) const {
        char* p=out+offset;
        if (controls) widen(p,input);
        else if (width) trace.visit<false>(p,input,*width);
        else std::memcpy(p,ids.data(),ids.size()*sizeof(Id));
    }
    bool same(const char* tape) const {
        const char* p=tape+offset;
        if (controls) return literal_equal(p,input);
        if (width) return trace.visit<true>(p,input,*width);
        return std::memcmp(p,ids.data(),ids.size()*sizeof(Id))==0;
    }
};

struct Spelling {
    vector<SegmentJob> jobs;
    size_t total=0;
    size_t lanes=1;

    void divide(const Pieces& p, const enclosure::Session& record,
                const vector<size_t>& text, size_t workers, size_t first,Bytes wire) {
        if (!record.ready() || wire.size()!=record.octets)
            throw invalid_argument("need the complete publication bytes");
        const size_t tile=grain(wire.size(),workers);
        if (tile<wire.size()) lanes=concurrency(workers);
        auto cut=[&](Bytes s,bool control,bool marked=false) {
            if (s.empty()) return;
            size_t at=0;
            if ((control || (p.splittable() && !marked)) && s.size()>tile) {
                for (size_t b=tile; b<s.size(); b+=tile) {
                    size_t j=b;
                    if (!control) {
                        const size_t stop=std::min(b+64,s.size());
                        while (j<stop && p.crossed(s,j)) ++j;
                        if (j==stop) continue;
                    }
                    jobs.emplace_back(s.substr(at,j-at),control,marked);
                    at=j;
                }
            }
            jobs.emplace_back(s.substr(at),control,marked);
        };
        size_t cursor=first;
        record.value_spans([&](size_t j,size_t a,size_t b) {
            if (a==b) return;
            if (cursor>a) throw invalid_argument("prefix includes a body value");
            cut(wire.substr(cursor,a-cursor),true);
            cut(wire.substr(a,b-a),false,std::binary_search(text.begin(),text.end(),j));
            cursor=b;
        });
        cut(wire.substr(cursor),true);
    }

    void place() {
        for (auto& job : jobs) {
            job.offset=total;
            total+=job.size()*sizeof(Id);
        }
    }
    void prepare(const Pieces& p,const enclosure::Session& record,
                 const vector<size_t>& text,bool caps,size_t workers,size_t first,Bytes wire) {
        divide(p,record,text,workers,first,wire);
        distribute(jobs.size(),lanes,[&](size_t j){ jobs[j].encode(p,caps); });
        place();
    }
};

py::bytes pack_tape(const Pieces& p,const enclosure::Session& record,
                    const vector<size_t>& text,bool caps,size_t workers,size_t first) {
    Spelling result;
    {
        py::gil_scoped_release unlock;
        result.prepare(p,record,text,caps,workers,first,record.wire);
    }
    auto b=allocate_result(result.total);
    auto* data=PyBytes_AS_STRING(b.ptr());
    {
        py::gil_scoped_release unlock;
        distribute(result.jobs.size(),result.lanes,[&](size_t j){ result.jobs[j].write(data); });
    }
    return b;
}

// The expander knows the exact byte offset at the start of every group.
// Keep one offset per 128 IDs instead of decoding every width a second
// time. The proof is internal, tied to the particular immutable ID slice,
// dictionary and expanded bytes. An arbitrary byte string is never a proof.
struct Replay {
    static constexpr size_t step=128;
    py::object model,owner;
    py::bytes wire;
    Bytes source;
    vector<size_t> base;
    Replay(const Pieces& p,py::buffer ids,Bytes tape)
      : model(py::cast(&p,py::return_value_policy::reference)),source(tape),
        base((tape.size()/sizeof(Id)+step-1)/step+1) {
        auto raw=PyMemoryView_Check(ids.ptr()) ? PyMemoryView_GET_BASE(ids.ptr()) : ids.ptr();
        if (!raw || !PyBytes_Check(raw)) throw invalid_argument("need immutable IDs for a replay index");
        owner=py::reinterpret_borrow<py::object>(raw);
    }
    size_t boundary(const Pieces& p,size_t stop) const {
        const auto it=std::lower_bound(base.begin(),base.end(),stop);
        if (it==base.end()) throw invalid_argument("short CCC value sequence");
        size_t index=it-base.begin();
        if (*it==stop) return std::min(index*step,source.size()/sizeof(Id));
        size_t pos=base[--index],id=index*step;
        const auto& width=p.widths();
        while (pos<stop) pos+=width[read_id(source.data()+sizeof(Id)*id++)];
        if (pos!=stop) throw invalid_argument("piece crosses a value boundary");
        return id;
    }
    py::object finish(py::bytes value) {
        wire=std::move(value);
        base.back()=PyBytes_GET_SIZE(wire.ptr());
        return py::cast(std::move(*this));
    }
};

bool check_expansion(const Pieces& p,const enclosure::Session& record,
                     const Replay& proof,Bytes wire,size_t workers) {
    Spelling work;
    work.divide(p,record,{},workers,0,wire);
    const auto& table=p.actions().verifier();
    if (!table.stride) return false;
    size_t pos=0,end=0;
    for (auto& job:work.jobs) {
        job.offset=pos*sizeof(Id);
        end+=job.input.size();
        size_t stop=proof.boundary(p,end);
        // All words are nonempty. Equal numbers of bytes and IDs
        // force every control to be its unique one-byte atom.
        if (job.controls && stop-pos!=job.input.size())
            throw invalid_argument("compound CCC control");
        pos=stop;
    }
    auto ids=proof.source;
    if (pos*sizeof(Id)!=ids.size()) throw invalid_argument("unused CCC actions");
    distribute(work.jobs.size(),work.lanes,[&](size_t j) {
        auto& job=work.jobs[j];
        if (job.controls) return;
        size_t stop=j+1<work.jobs.size() ? work.jobs[j+1].offset : ids.size();
        if (!table.accepts(ids.data()+job.offset,(stop-job.offset)/sizeof(Id)))
            throw invalid_argument("noncanonical CCC token sequence");
    });
    return true;
}

size_t verify_tape(const Pieces& p,const enclosure::Session& record,
                   const vector<size_t>& text,bool caps,size_t workers,py::buffer ids,size_t off,
                   py::object expanded) {
    auto buf=ids.request();
    auto bytes=id_view(buf);
    Bytes wire=record.wire;
    const Replay* proof=nullptr;
    if (!expanded.is_none()) {
        PyObject* raw=expanded.ptr();
        if (py::isinstance<Replay>(expanded)) {
            proof=expanded.cast<const Replay*>();
            if (proof->model.cast<const Pieces*>()!=&p || proof->source.data()!=bytes.data() ||
                proof->source.size()!=bytes.size())
                throw invalid_argument("different replay basis or ID slice");
            raw=proof->wire.ptr();
        }
        if (!PyBytes_Check(raw)) throw invalid_argument("expected immutable wire");
        wire={PyBytes_AS_STRING(raw),size_t(PyBytes_GET_SIZE(raw))};
    }
    py::gil_scoped_release unlock;
    if (proof && !off && text.empty() && p.longest_last() &&
        check_expansion(p,record,*proof,wire,workers)) return bytes.size();
    Spelling result;
    result.prepare(p,record,text,caps,workers,0,wire);
    if (off>bytes.size() || result.total>bytes.size()-off)
        throw invalid_argument("short CCC token sequence");
    distribute(result.jobs.size(),result.lanes,[&](size_t j) {
        if (!result.jobs[j].same(bytes.data()+off))
            throw invalid_argument("noncanonical CCC token sequence");
    });
    return off+result.total;
}

// Use a stable ID source throughout the length scan and the write. Most
// callers already own an immutable packed byte string through a memoryview.
inline Bytes stable_ids(const py::buffer_info& buf,py::buffer ids,std::string& saved) {
    auto bytes=id_view(buf);
    if (bytes.size()%sizeof(Id)) throw invalid_argument("partial piece ID");
    const bool stable=PyBytes_Check(ids.ptr()) ||
        (PyMemoryView_Check(ids.ptr()) && PyMemoryView_GET_BASE(ids.ptr()) &&
         PyBytes_Check(PyMemoryView_GET_BASE(ids.ptr())));
    if (!stable) {
        saved.assign(bytes);
        bytes=saved;
    }
    return bytes;
}
py::object expand_tape(const Pieces& p,py::buffer ids,size_t workers,bool indexed) {
    auto buf=ids.request();
    std::string saved;
    auto bytes=stable_ids(buf,ids,saved);
    std::optional<Replay> proof;
    if (indexed) proof.emplace(p,ids,bytes);
    constexpr size_t group=Replay::step*sizeof(Id);
    const size_t tile=((grain(bytes.size()/sizeof(Id),workers)+Replay::step-1)/Replay::step)*group;
    const size_t runs=(bytes.size()+tile-1)/tile;
    vector<size_t> offsets(runs+1);
    {
        py::gil_scoped_release unlock;
        distribute(runs,workers,[&](size_t j) {
            auto src=bytes.substr(j*tile,tile);
            if (!proof) {
                offsets[j+1]=p.expanded_length(src);
                return;
            }
            size_t total=0;
            for (size_t b=0;b<src.size();b+=group) {
                proof->base[(j*tile+b)/group]=total;
                total+=p.expanded_length(src.substr(b,group));
            }
            offsets[j+1]=total;
        });
        for (size_t j=0; j<runs; ++j) {
            if (offsets[j+1]>size_t(PY_SSIZE_T_MAX)-offsets[j])
                throw std::length_error("expanded tape exceeds buffer size");
            if (proof && j) {
                size_t end=std::min((j+1)*tile/group,proof->base.size()-1);
                for (size_t k=j*tile/group;k<end;++k) proof->base[k]+=offsets[j];
            }
            offsets[j+1]+=offsets[j];
        }
    }
    auto result=allocate_result(offsets.back());
    char* dst=PyBytes_AS_STRING(result.ptr());
    {
        py::gil_scoped_release unlock;
        distribute(runs,workers,[&](size_t j) {
            p.expand(dst+offsets[j],bytes.substr(j*tile,tile));
        });
    }
    if (proof) return proof->finish(std::move(result));
    return result;
}
