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
    template<class Word> void write(char* out) const {
        char* p=out+offset;
        if (controls) widen<Word>(p,input);
        else if (width) trace.visit<false,Word>(p,input,*width);
        else copy_words<Word>(p,ids);
    }
    template<class Word> bool same(const char* tape) const {
        const char* p=tape+offset;
        if (controls) return literal_equal<Word>(p,input);
        if (width) return trace.visit<true,Word>(p,input,*width);
        if constexpr (sizeof(Word)==sizeof(Id))
            return ids.empty() || std::memcmp(p,ids.data(),ids.size()*sizeof(Id))==0;
        for (size_t i=0;i<ids.size();++i)
            if (read_id<Word>(p+i*sizeof(Word))!=ids[i]) return false;
        return true;
    }
};

struct Spelling {
    vector<SegmentJob> jobs;
    size_t total=0;
    size_t lanes=1;

    void divide(const Pieces& p, const enclosure::Session& record,
                const vector<size_t>& text, size_t workers, size_t first,Bytes wire) {
        if (!record.ready() || first>record.octets)
            throw invalid_argument("need the complete publication bytes");
        const size_t tile=grain(record.octets,workers);
        if (tile<record.octets) lanes=concurrency(workers);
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
        record.fragments(wire,[&](size_t j,size_t a,Bytes bytes) {
            if (j==enclosure::Cursor::none)
                cut(bytes.substr(a<first ? std::min(bytes.size(),first-a) : 0),true);
            else {
                if (first>a) throw invalid_argument("prefix includes a body value");
                cut(bytes,false,std::binary_search(text.begin(),text.end(),j));
            }
        });
    }

    template<class Word> void place() {
        for (auto& job : jobs) {
            job.offset=total;
            total+=job.size()*sizeof(Word);
        }
    }
    template<class Word> void prepare(const Pieces& p,const enclosure::Session& record,
                 const vector<size_t>& text,bool caps,size_t workers,size_t first,Bytes wire) {
        divide(p,record,text,workers,first,wire);
        distribute(jobs.size(),lanes,[&](size_t j){ jobs[j].encode(p,caps); });
        place<Word>();
    }
};

template<class Word> inline void require_width(const Pieces& p) {
    if (p.size()-1>std::numeric_limits<Word>::max())
        throw invalid_argument("dictionary does not fit ID storage");
}

template<class Word>
py::bytes spell_tape(const Pieces& p,const enclosure::Session& record,
                     const vector<size_t>& text,bool caps,size_t workers,size_t first,
                     Spelling& result) {
    require_width<Word>(p);
    {
        py::gil_scoped_release unlock;
        result.prepare<Word>(p,record,text,caps,workers,first,record.wire);
    }
    auto b=allocate_result(result.total);
    auto* data=PyBytes_AS_STRING(b.ptr());
    {
        py::gil_scoped_release unlock;
        distribute(result.jobs.size(),result.lanes,[&](size_t j){ result.jobs[j].write<Word>(data); });
    }
    return b;
}

template<class Word>
py::bytes pack_tape(const Pieces& p,const enclosure::Session& record,
                    const vector<size_t>& text,bool caps,size_t workers,size_t first) {
    Spelling result;
    return spell_tape<Word>(p,record,text,caps,workers,first,result);
}

// One ID count per nonempty value span. The writer can cut a large
// span into independent jobs. Fold those jobs back onto its own cuts
// while they are still available, with no expansion or second tiling.
template<class Word>
py::tuple pack_indexed(const Pieces& p,const enclosure::Session& record,
                       const vector<size_t>& text,bool caps,size_t workers) {
    Spelling result;
    auto ids=spell_tape<Word>(p,record,text,caps,workers,0,result);
    vector<size_t> counts;
    auto job=result.jobs.begin();
    record.value_spans([&](size_t,size_t a,size_t b) {
        if (a==b) return;
        while (job!=result.jobs.end() && job->controls) ++job;
        size_t n=0;
        while (a<b) {
            if (job==result.jobs.end() || job->controls || job->input.size()>b-a)
                throw invalid_argument("CCC spelling lost a value boundary");
            a+=job->input.size();
            n+=job->size();
            ++job;
        }
        counts.push_back(n);
    });
    return py::make_tuple(std::move(ids),std::move(counts));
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
    size_t stride;
    vector<size_t> base;
    Replay(const Pieces& p,py::buffer ids,Bytes tape,size_t width=sizeof(Id))
      : model(py::cast(&p,py::return_value_policy::reference)),source(tape),stride(width),
        base((tape.size()/width+step-1)/step+1) {
        auto raw=PyMemoryView_Check(ids.ptr()) ? PyMemoryView_GET_BASE(ids.ptr()) : ids.ptr();
        if (!raw || !PyBytes_Check(raw)) throw invalid_argument("need immutable IDs for a replay index");
        owner=py::reinterpret_borrow<py::object>(raw);
    }
    template<class Word> size_t boundary(const Pieces& p,size_t stop) const {
        const auto it=std::lower_bound(base.begin(),base.end(),stop);
        if (it==base.end()) throw invalid_argument("short CCC value sequence");
        size_t index=it-base.begin();
        if (*it==stop) return std::min(index*step,source.size()/sizeof(Word));
        size_t pos=base[--index],id=index*step;
        const auto& width=p.widths();
        while (pos<stop) pos+=width[read_id<Word>(source.data()+sizeof(Word)*id++)];
        if (pos!=stop) throw invalid_argument("piece crosses a value boundary");
        return id;
    }
    py::object finish(py::bytes value) {
        wire=std::move(value);
        base.back()=PyBytes_GET_SIZE(wire.ptr());
        return py::cast(std::move(*this));
    }
};

template<class Word>
bool check_expansion(const Pieces& p,const enclosure::Session& record,
                     const Replay& proof,Bytes wire,size_t workers) {
    Spelling work;
    work.divide(p,record,{},workers,0,wire);
    const auto& table=p.actions().verifier();
    if (!table.stride) return false;
    size_t pos=0,end=0;
    for (auto& job:work.jobs) {
        job.offset=pos*sizeof(Word);
        end+=job.input.size();
        size_t stop=proof.boundary<Word>(p,end);
        // All words are nonempty. Equal numbers of bytes and IDs
        // force every control to be its unique one-byte atom.
        if (job.controls && stop-pos!=job.input.size())
            throw invalid_argument("compound CCC control");
        pos=stop;
    }
    auto ids=proof.source;
    if (pos*sizeof(Word)!=ids.size()) throw invalid_argument("unused CCC actions");
    distribute(work.jobs.size(),work.lanes,[&](size_t j) {
        auto& job=work.jobs[j];
        if (job.controls) return;
        size_t stop=j+1<work.jobs.size() ? work.jobs[j+1].offset : ids.size();
        if (!table.accepts<Word>(ids.data()+job.offset,(stop-job.offset)/sizeof(Word)))
            throw invalid_argument("noncanonical CCC token sequence");
    });
    return true;
}

template<class Word>
size_t verify_words(const Pieces& p,const enclosure::Session& record,
                   const vector<size_t>& text,bool caps,size_t workers,const py::buffer_info& buf,size_t off,
                   py::object expanded) {
    auto bytes=id_view<Word>(buf);
    Bytes wire=record.wire;
    const Replay* proof=nullptr;
    if (!expanded.is_none()) {
        PyObject* raw=expanded.ptr();
        if (py::isinstance<Replay>(expanded)) {
            proof=expanded.cast<const Replay*>();
            if (proof->model.cast<const Pieces*>()!=&p || proof->source.data()!=bytes.data() ||
                proof->source.size()!=bytes.size() || proof->stride!=sizeof(Word))
                throw invalid_argument("different replay basis or ID slice");
            raw=proof->wire.ptr();
        }
        if (!PyBytes_Check(raw)) throw invalid_argument("expected immutable wire");
        wire={PyBytes_AS_STRING(raw),size_t(PyBytes_GET_SIZE(raw))};
    }
    py::gil_scoped_release unlock;
    if (proof && !off && text.empty() && p.longest_last() &&
        check_expansion<Word>(p,record,*proof,wire,workers)) return bytes.size();
    Spelling result;
    result.prepare<Word>(p,record,text,caps,workers,0,wire);
    if (off>bytes.size() || result.total>bytes.size()-off)
        throw invalid_argument("short CCC token sequence");
    distribute(result.jobs.size(),result.lanes,[&](size_t j) {
        if (!result.jobs[j].same<Word>(bytes.data()+off))
            throw invalid_argument("noncanonical CCC token sequence");
    });
    return off+result.total;
}

size_t verify_tape(const Pieces& p,const enclosure::Session& record,
                   const vector<size_t>& text,bool caps,size_t workers,py::buffer ids,size_t off,
                   py::object expanded) {
    auto buf=ids.request();
    return with_words(buf,[&]<class Word>() {
        return verify_words<Word>(p,record,text,caps,workers,buf,off,expanded);
    });
}

// Use a stable ID source throughout the length scan and the write. Most
// callers already own an immutable packed byte string through a memoryview.
template<class Word=Id>
inline Bytes stable_ids(const py::buffer_info& buf,py::buffer ids,std::string& saved) {
    auto bytes=id_view<Word>(buf);
    if (bytes.size()%sizeof(Word)) throw invalid_argument("partial piece ID");
    const bool stable=PyBytes_Check(ids.ptr()) ||
        (PyMemoryView_Check(ids.ptr()) && PyMemoryView_GET_BASE(ids.ptr()) &&
         PyBytes_Check(PyMemoryView_GET_BASE(ids.ptr())));
    if (!stable) {
        saved.assign(bytes);
        bytes=saved;
    }
    return bytes;
}
template<class Word>
py::object expand_words(const Pieces& p,py::buffer ids,const py::buffer_info& buf,
                        size_t workers,bool indexed) {
    std::string saved;
    auto bytes=stable_ids<Word>(buf,ids,saved);
    std::optional<Replay> proof;
    if (indexed) proof.emplace(p,ids,bytes,sizeof(Word));
    constexpr size_t group=Replay::step*sizeof(Word);
    const size_t tile=((grain(bytes.size()/sizeof(Word),workers)+Replay::step-1)/Replay::step)*group;
    const size_t runs=(bytes.size()+tile-1)/tile;
    vector<size_t> offsets(runs+1);
    {
        py::gil_scoped_release unlock;
        distribute(runs,workers,[&](size_t j) {
            auto src=bytes.substr(j*tile,tile);
            if (!proof) {
                offsets[j+1]=p.expanded_length<Word>(src);
                return;
            }
            size_t total=0;
            for (size_t b=0;b<src.size();b+=group) {
                proof->base[(j*tile+b)/group]=total;
                total+=p.expanded_length<Word>(src.substr(b,group));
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
            p.expand<Word>(dst+offsets[j],bytes.substr(j*tile,tile));
        });
    }
    if (proof) return proof->finish(std::move(result));
    return result;
}

py::object expand_tape(const Pieces& p,py::buffer ids,size_t workers,bool indexed) {
    auto buf=ids.request();
    return with_words(buf,[&]<class Word>() {
        return expand_words<Word>(p,ids,buf,workers,indexed);
    });
}
