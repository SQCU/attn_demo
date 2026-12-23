// Offline observation of immutable input catalogues. The catalogue owns
// the ranges and the source declarations. This observer has no codecs.
#include "ccc_observations.h"
#include "ccc_catalog.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace observations {

// Independent certificate for any length, using the words from the file,
// without access to the tiler's trie, costs or backpointers. At each
// selected byte boundary compare the ID to the optimum over *all* edges.
// Storage for suffix costs depends only on the longest word.
struct Checker {
    const Lexicon& book;
    vector<Words> pairs;
    size_t width=1;
    static unsigned pair(Bytes s) {return uint8_t(s[0])*256u+uint8_t(s[1]);}
    explicit Checker(const Lexicon& l):book(l),pairs(65536) {
        for (Id i=256;i<l.word.size();++i) {
            pairs[pair(l.word[i])].push_back(i);
            width=std::max(width,l.word[i].size());
        }
    }
    struct Data {
        vector<bool> used;
        size_t positions=0,ids=0,compounds=0,matches=0,ties=0,scores=0,widths=0,errors=0;
        explicit Data(size_t size):used(size) {}
        size_t selected() const {return std::count(used.begin()+256,used.end(),true);}
    };
    void examine(Bytes text,std::span<const Id> ids,Data& m) const {
        struct Value {size_t count;double score;};
        vector<Value> ring(width+1);
        size_t n=ids.size(),stop=text.size();
        m.positions+=stop;
        m.ids+=n;
        for (size_t k=text.size();k;--k) {
            Bytes rest=text.substr(k-1);
            auto edge=[&](Id i) {
                auto v=ring[(k-1+book.word[i].size())%ring.size()];
                return Value{v.count+1,v.score+book.logp[i]};
            };
            Id winner=uint8_t(rest.front());
            Value best=edge(winner);
            size_t shortest=1,top=1;
            if (rest.size()>1) for (Id i:pairs[pair(rest)]) {
                if (!rest.starts_with(book.word[i])) continue;
                ++m.matches;
                const Value v=edge(i);
                if (v.count>best.count) continue;
                if (v.count<best.count) {shortest=top=1;}
                else {
                    ++shortest;
                    if (v.score<best.score) continue;
                    if (v.score>best.score) top=1;
                    else {
                        ++top;
                        if (book.word[i].size()<book.word[winner].size()) continue;
                    }
                }
                winner=i;
                best=v;
            }
            ring[(k-1)%ring.size()]=best;
            if (n && book.word.at(ids[n-1]).size()==stop-(k-1)) {
                const auto got=ids[--n];
                m.used[got]=true;
                m.compounds+=got>=256;
                m.errors+=got!=winner;
                m.ties+=shortest>1;
                m.scores+=shortest>top;
                m.widths+=top>1;
                stop=k-1;
            }
        }
        m.errors+=n!=0 || stop!=0;
    }
};

// Index entries for this report are externally declared, including rows
// that have no typed adapter in the revision under observation.
struct Input {
    string label,kind;
    size_t ordinal;
    U denominator;
};
struct Mapping final : enclosure::ImmutableSource {
    Bytes data;
    explicit Mapping(const fs::path& path) {
        const size_t n=fs::file_size(path);
        const int fd=open(path.c_str(),O_RDONLY);
        if (fd<0) throw std::runtime_error("unavailable catalogue blob");
        void* ptr=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if (ptr==MAP_FAILED) throw std::runtime_error("unavailable catalogue mapping");
        data=Bytes(static_cast<const char*>(ptr),n);
    }
    ~Mapping() {munmap(const_cast<char*>(data.data()),data.size());}
};

template<class Member>
auto parse(const Member& m,const Input& input,Bytes bytes,enclosure::Storage pin) {
    if constexpr (requires {m.parse(bytes,pin);}) return m.parse(bytes,pin);
    else {
        if (input.denominator>1) throw invalid_argument("fractional frame rate unavailable");
        return m.parse(input.kind,bytes,pin);
    }
}

// Compare the order and dimensionality against the declared products.
// The population includes empty sections and roots with no payload.
struct Order {
    U roots=0,edges=0,sections=0,multiaxis=0,empty=0,capacity=0,occupied=0,errors=0;
    explicit Order(const enclosure::Parsed& doc) {
        const auto& table=doc.chart;
        roots=table.roots.size();
        vector<U> last(roots);
        vector<std::tuple<U,U,U,U>> expected;
        for (U j=0;j<roots;++j) {
            const auto& p=table.roots[j];
            U start=0,levels=0,previous=0;
            for (auto parent:p.parents) {
                ++edges;
                start=std::max(start,last.at(parent)+1);
            }
            for (const auto& a:p.axes) levels=std::max<U>(levels,a.ends.size());
            multiaxis+=p.temporal>0 && p.axes.size()>p.temporal;
            for (U d=0;d<levels;++d) {
                U size=p.components.size()*p.channels;
                for (const auto& a:p.axes) {
                    const U top=a.stop?a.stop:a.ends.back();
                    const U n=std::min(top,a.ends[std::min<U>(d,a.ends.size()-1)]);
                    size*=n>a.first?n-a.first:0;
                }
                if (size>previous) {
                    expected.emplace_back(start+d,j,d,size-previous);
                    last[j]=start+d;
                }
                previous=size;
            }
        }
        std::sort(expected.begin(),expected.end());
        sections=expected.size();
        errors+=sections!=table.sections.size();
        for (U j=0;j<sections;++j) {
            auto [d,r,local,width]=expected[j];
            const auto& s=table.sections.at(j);
            errors+=s.depth!=d || s.root!=r || s.local!=local ||
                    std::get<0>(table.shape.at(j))!=width || std::get<4>(table.shape.at(j))!=d;
            auto n=doc.body.at(j)->entries.size();
            empty+=n==0;
            occupied+=n;
            capacity+=width;
        }
    }
};

bool fields_equal(const enclosure::Fields& a,const enclosure::Fields& b) {
    if (a.size()!=b.size()) return false;
    for (size_t i=0;i<a.size();++i) {
        if (enclosure::extent(a[i])!=enclosure::extent(b[i])) return false;
        if (a[i].index()?enclosure::bindings(a[i])!=enclosure::bindings(b[i]):a[i]!=b[i]) return false;
    }
    return true;
}

#include "ccc_questions.h"

struct Publication {
    Words ids,controls;
    vector<U> offsets;
    vector<std::pair<size_t,size_t>> spans;
    U other_leaves(const Publication& original,size_t changed) const {
        U count=0;
        for (size_t j=0;j<spans.size();++j) if (j!=changed) {
            const auto [a,n]=spans[j];
            const auto [b,m]=original.spans[j];
            count+=n!=m || !std::equal(ids.begin()+a,ids.begin()+a+n,original.ids.begin()+b);
        }
        return count;
    }
    U labelErrors=0,inverseErrors=0,replayErrors=0;
    Publication(const Pieces& p,const Session& tx,const Checker& check,
                const enclosure::Declaration& chart,Checker::Data* metrics=nullptr,
                Questions* observed=nullptr) {
        Spelling layout;
        layout.prepare<Id>(p,tx,{},false,1,0,tx.wire);
        ids.resize(layout.total/sizeof(Id));
        size_t offset=0;
        spans.resize(tx.shape.size());
        for (auto& job:layout.jobs) {
            job.write<Id>(reinterpret_cast<char*>(ids.data()));
            auto block=std::span<const Id>(ids).subspan(job.offset/sizeof(Id),job.size());
            if (job.controls) {
                for (size_t k=0;k<block.size();++k) labelErrors+=block[k]!=uint8_t(job.input[k]);
                controls.insert(controls.end(),block.begin(),block.end());
            } else {
                auto& s=spans.at(job.owner);
                if (!s.second) s.first=job.offset/sizeof(Id);
                s.second+=block.size();
                if (metrics) check.examine(job.input,block,*metrics);
            }
            const auto stop=offset+job.input.size();
            while (offsets.size()<tx.stages.size() && tx.stages[offsets.size()][2]<=stop) {
                auto pos=tx.stages[offsets.size()][2];
                auto n=pos==stop?block.size():pos-offset;
                labelErrors+=pos<offset || (!job.controls && pos!=stop && pos!=offset);
                offsets.push_back(job.offset/sizeof(Id)+n);
            }
            offset=stop;
        }
        if (!metrics) return;
        auto raw=expand(p,ids);
        tx.fragments(tx.wire,[&](U,U start,Bytes s){
            inverseErrors+=Bytes(raw).substr(start,s.size())!=s;
        });
        // Only the received declaration can supply the shape to the reader.
        Session rx(false,false);
        rx.run(rx.envelope(true,false));
        auto n=rx.read(bytes(raw));
        inverseErrors+=!rx.ready() || !fields_equal(rx.fields,tx.fields);
        rx.shape=observed->recover(chart,tx,rx.fields,layout,raw);
        rx.run(rx.body());
        raw.append("\x9f\x69");
        inverseErrors+=n+rx.read(bytes(raw).subspan(n))!=raw.size()-2 || !rx.ready();
        for (size_t j=0;j<tx.rows.size();++j)
            inverseErrors+=tx.rows[j]->entries!=rx.rows.at(j)->entries;
        Session write(true,true);
        write.fields=std::move(rx.fields);
        write.run(write.envelope(true,false));
        write.shape=std::move(rx.shape);
        write.rows=std::move(rx.rows);
        write.run(write.body());
        // Decoded relations may have different internal storage.
        // Reapply the ordinary writer at the same public boundary.
        Spelling replay;
        replay.prepare<Id>(p,write,{},false,1,0,write.wire);
        if (replay.total!=ids.size()*sizeof(Id)) ++replayErrors;
        else for (auto& job:replay.jobs)
            replayErrors+=!job.same<Id>(reinterpret_cast<const char*>(ids.data()));
    }
};

struct Intervention {
    string family;
    U root,depth,section,sites,present,before;
    string value,support;
    U aliases=0,leaks=0;
};

struct Change {
    vector<Intervention> sections;
    U value=0,support=0,outer=0,badValue=0,badSupport=0,leaks=0;
    Change(const enclosure::Declaration& chart,const Session& orig,const Publication& base,
           const Checker& check,const Pieces& model) {
        size_t stage=0;
        for (size_t j=0;j<orig.rows.size();++j) {
            while (orig.stages.at(stage)[1]<=j) ++stage;
            const auto& a=orig.rows[j]->entries;
            const auto [n,p,m,mode,d]=orig.shape.at(j);
            const auto r=chart.sections[j].root;
            auto& details=sections.emplace_back(Intervention{
                chart.roots.at(r).family,r,d,j,n,a.size(),base.offsets.at(stage),
                a.empty()?"absent":"forced","unavailable"});
            // Change just the first value where possible. Signed,
            // one-sided, observed-zero and nonzero octet alphabets differ.
            const auto old=a.empty()?0:a[0].value;
            std::optional<enclosure::I> change;
            if (p && (a.empty() || old!=1)) change=1;
            else if (m && (a.empty() || old!=-1)) change=-1;
            else if (mode==1 && (a.empty() || old!=0)) change=0;
            else if (p>=2) change=2;
            else if (m>=2) change=-2;
            for (bool place:{false,true}) {
                if (!n || (!place && (!change || a.empty())) ||
                    (place && a.empty() && !change)) continue;
                Session tx(true,true);
                tx.fields=orig.fields;
                tx.run(tx.envelope(true,false));
                tx.shape=orig.shape;
                tx.rows=orig.rows;
                tx.rows[j]=std::make_shared<enclosure::Relation>();
                auto& changed=tx.rows[j]->entries;
                if (!place) {
                    changed.reserve(a.size());
                    changed.push_back({a[0].site,*change});
                    for (size_t k=1;k<a.size();++k) changed.push_back(a[k]);
                } else if (a.empty()) changed.push_back({0,*change});
                tx.run(tx.body());
                Publication next(model,tx,check,chart);
                const auto collateral=next.other_leaves(base,j);
                details.aliases+=collateral;
                if (place) {
                    ++support;
                    bool bad=next.controls==base.controls || tx.masks[j].size!=U(a.empty()) ||
                             (!a.empty() && next.spans[j].second!=0) || next.labelErrors || collateral;
                    badSupport+=bad;
                    details.support=bad?"error":a.empty()?"insert":"remove";
                } else {
                    ++value;
                    bool bad=next.controls!=base.controls || next.ids==base.ids ||
                             next.labelErrors || collateral;
                    badValue+=bad;
                    details.value=bad?"error":"changed";
                }
                if (stage) {
                    ++outer;
                    size_t prefix=details.before;
                    bool bad=prefix!=next.offsets.at(stage) || next.ids.size()<prefix ||
                             !std::equal(base.ids.begin(),base.ids.begin()+prefix,next.ids.begin());
                    leaks+=bad;
                    details.leaks+=bad;
                }
            }
        }
    }
};

struct Result {
    string role,status,detail;
    Checker::Data cost;
    U inverse=0,controls=0,replay=0;
    std::optional<Order> order;
    std::optional<Change> edit;
    Questions observed;
    Result(size_t n,string kind):role(kind),status("unobserved"),cost(n) {}
    void record(Table& out,Table& pairs,const Input& row,U size) const {
        std::ostringstream data;
        if (status=="observed") {
            data<<cost.positions<<'\t'<<cost.ids<<'\t'<<cost.selected()<<'\t'<<cost.compounds
                <<'\t'<<cost.matches<<'\t'<<cost.ties<<'\t'<<cost.scores<<'\t'<<cost.widths
                <<'\t'<<cost.errors<<'\t'<<inverse;
        } else for (int j=0;j<10;++j) data<<(j?"\t-":"-");
        if (order && edit) {
            auto& a=*order;
            auto& b=*edit;
            data<<'\t'<<a.roots<<'\t'<<a.edges<<'\t'<<a.sections<<'\t'<<a.multiaxis<<'\t'
                <<a.empty<<'\t'<<a.capacity<<'\t'<<a.occupied<<'\t'<<a.errors<<'\t'<<controls<<'\t'
                <<b.sections.size()<<'\t'<<b.value<<'\t'<<b.support<<'\t'<<b.outer<<'\t'<<b.badValue
                <<'\t'<<b.badSupport<<'\t'<<b.leaks;
            for (auto& z:b.sections)
                pairs(row.label,row.ordinal,row.kind,z.family,z.root,z.depth,z.section,z.sites,z.present,
                      z.before,z.value,z.support,z.aliases,z.leaks);
        } else for (int j=0;j<16;++j) data<<"\t-";
        out(row.label,row.ordinal,row.kind,size,role,status,detail.empty()?"-":detail,data.str(),
            order && edit?std::to_string(replay):"-");
    }
};

void measure(const fs::path& root,const fs::path& vocab,const fs::path& dir) {
    fs::create_directories(dir);
    Table rows(dir/"sources.tsv","source\tordinal\tkind\tbytes\tpath\tstatus\tnote\tleaf_bytes\tleaf_ids\tcompound_types\tcompound_uses\tmatching_compounds\tcount_ties\tscore_matters\twidth_matters\tlocal_errors\tinverse_errors\troots\tprerequisites\tsections\tjoint_roots\tempty_sections\tsites\tpresent\tstage_errors\tliteral_errors\tassessed_sections\tvalue_edits\tplacement_edits\tprefix_pairs\tvalue_errors\tsupport_errors\tprefix_errors\treplay_errors");
    Table pairs(dir/"sections.tsv","source\tordinal\tkind\tfamily\troot\tdepth\tsection\tsites\toccupied\tprior_ids\tvalue\tplacement\tchanged_other_leaves\tprefix_errors");
    Table usage(dir/"vocabulary.tsv","source\tpath\toffered\tobserved\tused_literals\tused_compounds\tcompounds");
    Table wire(dir/"questions.tsv","source\tordinal\tkind\trole\tscopes\tsites\tpresent\truns\tsilent_counts\tsilent_gaps\tsilent_lengths\tsilent_ranks\tbounded_integers\timplied_tails\trequired_octets\tdifferent_octets\tfirst_difference");
    Table charts(dir/"declarations.tsv","source\tordinal\tkind\troots\tproduct_overrides\tproduct_defaults\taxis_overrides\taxis_defaults\tstages\texpanded_octets\tchart_errors\tboundary_errors");
    Table coverage(dir/"population.tsv","source\tordinal\tkind\tbytes\tsame_physical_as\tflat\tccc");
    // Group by exact content only for the distinct-input denominator.
    // Identical ranges may have different declarations and remain separate
    // observations. Views refer to mapped immutable files throughout.
    vector<std::shared_ptr<Mapping>> mappings;
    std::map<Bytes,string> physical;
    Lexicon lex("mingram",vocab);
    Pieces p(lex.word,lex.logp,false);
    Checker checker(lex);
    enclosure::configure_spectral_workers();
    std::ifstream input(root/"sources.tsv");
    string line;
    if (!std::getline(input,line)) throw invalid_argument("missing source population");
    while (std::getline(input,line)) {
        auto file=ccc::split(line);
        const string label(file.at(0)),kind(file.at(1));
        fs::path index=root/file.at(2),blob=root/file.at(3);
        // Each frozen single-source catalogue is consumed as received.
        // The independent list supplies untried rows and the rational clock.
        vector<Input> all;
        std::ifstream in(index);
        string header,record;
        if (!std::getline(in,header)) throw invalid_argument("unavailable source population");
        auto keys=ccc::split(header);
        while (std::getline(in,record)) {
            auto fields=ccc::split(record);
            auto get=[&](Bytes name,Bytes fallback)->Bytes {
                auto i=std::find(keys.begin(),keys.end(),name);
                if (i==keys.end() || fields.at(i-keys.begin()).empty()) return fallback;
                return fields.at(i-keys.begin());
            };
            all.push_back({label,kind=="declared"?string(get("kind",kind)):kind,
                           ccc::natural(get("origin_ordinal","0")),ccc::natural(get("fps_den","1"))});
        }
        ccc::Catalog catalog(ccc::FileSet{kind,index.string(),blob.string()});
        auto data=std::make_shared<Mapping>(blob);
        mappings.push_back(data);
        vector<array<Result,2>> result(all.size(),{Result(p.size(),"flat"),Result(p.size(),"ccc")});
        distribute(all.size(),4,[&](size_t k) {
            for (auto& r:result[k]) {
                try {
                    const auto& doc=catalog.items.at(k);
                    Bytes raw=data->data.substr(doc.offset,doc.size);
                    if (raw.size()!=doc.size) throw invalid_argument("incomplete source range");
                    if (r.role=="flat") {
                        auto ids=p.encode(raw);
                        checker.examine(raw,ids,r.cost);
                        r.inverse=expand(p,ids)!=raw;
                    } else {
                        auto source=parse(doc,all[k],raw,data);
                        r.order.emplace(source);
                        Session tx(true,true);
                        source.encode(tx);
                        Publication pub(p,tx,checker,source.chart,&r.cost,&r.observed);
                        r.inverse=pub.inverseErrors;
                        r.controls=pub.labelErrors;
                        r.replay=pub.replayErrors;
                        r.edit.emplace(source.chart,tx,pub,checker,p);
                    }
                    r.status="observed";
                } catch (const std::exception& e) {
                    r.detail=e.what();
                }
            }
        });
        for (size_t k=0;k<all.size();++k) {
            auto& m=all[k];
            string prior="-";
            U size=0;
            if (k<catalog.items.size()) {
                auto& member=catalog.items[k];
                size=member.size;
                if (member.offset<=data->data.size() && size<=data->data.size()-member.offset) {
                    auto key=data->data.substr(member.offset,size);
                    auto [first,fresh]=physical.emplace(key,m.label+"/"+std::to_string(m.ordinal));
                    if (!fresh) prior=first->second;
                }
            }
            coverage(m.label,m.ordinal,m.kind,size,prior,result[k][0].status,result[k][1].status);
        }
        for (unsigned j=0;j<2;++j) {
            vector<bool> selected(p.size());
            U count=0;
            for (size_t k=0;k<all.size();++k) {
                auto& r=result[k][j];
                r.record(rows,pairs,all[k],k<catalog.items.size()?catalog.items[k].size:0);
                if (r.status!="observed") continue;
                if (j) r.observed.record(wire,charts,all[k]);
                ++count;
                for (Id i=0;i<p.size();++i) selected[i]=selected[i]||r.cost.used[i];
            }
            Words compounds;
            for (Id i=256;i<p.size();++i) if (selected[i]) compounds.push_back(i);
            usage(label,j?"ccc":"flat",all.size(),count,
                  std::count(selected.begin(),selected.begin()+256,true),compounds.size(),show(compounds));
        }
    }
}
} // namespace observations

int main(int argc,char** argv) {
    if (argc!=4) {
        std::cerr<<"usage: ccc_source_observations INPUT_DIRECTORY MINGRAM.CCV OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {observations::measure(argv[1],argv[2],argv[3]);}
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
