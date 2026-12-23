// The native cursor owns the cuts. The only further split permitted here
// is one a dictionary path could never cross. Nothing is put on the wire
// to identify these jobs.
struct SegmentJob {
    Bytes input;
    size_t offset=0,owner=enclosure::Cursor::none;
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
        } else if (marked) {
#ifdef CCC_LAND
            ids=model.encode(land::mark(input,caps),true);
#else
            throw invalid_argument("marked field needs the Land adapter");
#endif
        }
        else ids=model.encode(input);
    }
    template<class Word> void write(char* out) const {
        char* p=out+offset;
        if (controls) widen<Word>(p,input);
        else if (width) trace.visit<false,Word>(p,input,*width);
        else copy_words<Word>(p,ids);
    }
    template<class Word> void window(Word* out,size_t first,size_t n) const {
        if (controls) return widen<Word>(reinterpret_cast<char*>(out),input.substr(first,n));
        if (!width) {
            std::copy_n(ids.data()+first,n,out);
            return;
        }
        const size_t stop=first+n;
        trace.walk(input,*width,first,[&](size_t i,Id k) {
            if (i<stop) out[i-first]=Word(k);
            return true;
        },[&](size_t i,Bytes part) {
            const auto a=std::max(i,first),b=std::min(i+part.size(),stop);
            if (a<b) widen<Word>(reinterpret_cast<char*>(out+(a-first)),part.substr(a-i,b-a));
            return true;
        });
    }
    size_t compounds() const {
        if (!width) return std::count_if(ids.begin(),ids.end(),[](Id k){return k>=256;});
        size_t n=0;
        trace.walk(input,*width,0,[&](size_t,Id k){n+=k>=256;return true;},
                   [](size_t,Bytes){return true;});
        return n;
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
                const auto first_job=jobs.size();
                cut(bytes,false,std::binary_search(text.begin(),text.end(),j));
                for (size_t k=first_job;k<jobs.size();++k) jobs[k].owner=j;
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
