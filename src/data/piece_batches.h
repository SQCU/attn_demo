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

// The producer here is CCC._read. It has already expanded this entire
// immutable ID tape and parsed the resulting wire. Only cut alignment,
// literal control spelling and canonicality remain to be established.
// Mutable fragments, retained publications and marker inverses still use
// the general comparison below, which makes no assumption of provenance.
bool check_expansion(const Pieces& p,const enclosure::Session& record,
                     Bytes ids,Bytes wire,size_t workers) {
    if (!record.ready() || wire.size()!=record.octets || ids.size()%sizeof(Id))
        throw invalid_argument("incomplete expansion");
    Spelling work;
    work.divide(p,record,{},workers,0,wire);
    const auto& table=p.actions().verifier();
    if (!table.stride) return false;
    const auto& widths=p.widths();
    size_t pos=0;
    for (auto& job:work.jobs) {
        job.offset=pos;
        size_t length=job.input.size();
        if (job.controls) {
            if (length>(ids.size()-pos)/sizeof(Id))
                throw invalid_argument("incomplete literal control");
            pos+=length*sizeof(Id);
        } else {
            while (length && pos<ids.size()) {
                Id k=read_id(ids.data()+pos);
                if (k>=widths.size() || widths[k]>length)
                    throw invalid_argument("piece crosses a value boundary");
                length-=widths[k];
                pos+=sizeof(Id);
            }
            if (length) throw invalid_argument("short CCC value sequence");
        }
    }
    if (pos!=ids.size()) throw invalid_argument("unused CCC actions");
    distribute(work.jobs.size(),work.lanes,[&](size_t j) {
        auto& job=work.jobs[j];
        auto begin=ids.data()+job.offset;
        size_t stop=j+1<work.jobs.size() ? work.jobs[j+1].offset : ids.size();
        if (!(job.controls ? literal_equal(begin,job.input) :
                             table.accepts(begin,(stop-job.offset)/sizeof(Id))))
            throw invalid_argument("noncanonical CCC token sequence");
    });
    return true;
}

size_t verify_tape(const Pieces& p,const enclosure::Session& record,
                   const vector<size_t>& text,bool caps,size_t workers,py::buffer ids,size_t off,
                   py::object expanded) {
    auto buf=ids.request();
    auto bytes=id_view(buf);
    // The caller keeps this immutable expansion alive through the comparison.
    // A reader returning only the physical result need not copy it to Session.
    Bytes wire=record.wire;
    if (!expanded.is_none()) {
        if (!PyBytes_Check(expanded.ptr())) throw invalid_argument("expected immutable wire");
        wire={PyBytes_AS_STRING(expanded.ptr()),size_t(PyBytes_GET_SIZE(expanded.ptr()))};
    }
    bool own=!expanded.is_none() && !off && text.empty() && p.longest_last() &&
        PyMemoryView_Check(ids.ptr()) && PyMemoryView_GET_BASE(ids.ptr()) &&
        PyBytes_Check(PyMemoryView_GET_BASE(ids.ptr()));
    py::gil_scoped_release unlock;
    // Sparse matches already have an inexpensive NEON literal proof.
    // Compile only if a substantial field actually uses the dictionary.
    if (own) {
        bool dense=false;
        record.value_spans([&](size_t,size_t a,size_t b) {
            if (!dense && b-a>=4096 && b<=wire.size() && !p.sparse_matches(wire.substr(a,b-a)))
                dense=true;
        });
        if (dense && check_expansion(p,record,bytes,wire,workers)) return bytes.size();
    }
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
py::bytes expand_tape(const Pieces& p,py::buffer ids,size_t workers) {
    auto buf=ids.request();
    std::string saved;
    auto bytes=stable_ids(buf,ids,saved);
    const size_t tile=grain(bytes.size()/sizeof(Id),workers)*sizeof(Id);
    const size_t runs=(bytes.size()+tile-1)/tile;
    vector<size_t> offsets(runs+1);
    {
        py::gil_scoped_release unlock;
        distribute(runs,workers,[&](size_t j) {
            offsets[j+1]=p.expanded_length(bytes.substr(j*tile,tile));
        });
        for (size_t j=0; j<runs; ++j) {
            if (offsets[j+1]>size_t(PY_SSIZE_T_MAX)-offsets[j])
                throw std::length_error("expanded tape exceeds buffer size");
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
    return result;
}
