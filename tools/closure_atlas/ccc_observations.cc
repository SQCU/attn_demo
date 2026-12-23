// Observe the published, finite languages in formal/closure/Atlas.lean.
// The declarations and the population come from the atlas, never from
// accepted input. The production cursor, tiler and inverse are unmodified.
#include "piece_engine.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <set>

namespace observations {
namespace fs = std::filesystem;
using std::string;
using std::array;
using enclosure::Session;
using enclosure::Shape;
using enclosure::U;
using Words = vector<Id>;
using Prefix = std::optional<Words>;
using Bodies = std::map<unsigned,string>;
constexpr Id end = UINT32_MAX; // observation in the table, never sent
constexpr U gap = enclosure::Cursor::none;

struct Table {
    std::ofstream file;
    Table(const fs::path& path, const char* fields):file(path) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file<<fields<<'\n';
    }
    template<class T,class... Ts> void operator()(const T& head,const Ts&... tail) {
        file<<head;
        ((file<<'\t'<<tail),...);
        file<<'\n';
    }
};
template<class Range> string show(const Range& data) {
    string text;
    for (auto v:data) {
        if (!text.empty()) text+=',';
        text+=std::to_string(v);
    }
    return text.empty()?"-":text;
}

struct Chart {
    string name;
    unsigned radix;
    Shape shape;
    array<unsigned,3> stop;
    unsigned power(unsigned k) const {
        unsigned n=1;
        while (k--) n*=radix;
        return n;
    }
    unsigned domain() const {return power(7);}
    unsigned sites(unsigned section) const {
        unsigned n=0;
        for (unsigned j=0;j<section;++j) n+=std::get<0>(shape[j]);
        return n;
    }
    unsigned digit(unsigned x,unsigned pos) const {return x/power(pos)%radix;}
    unsigned active(unsigned x,unsigned first,unsigned limit) const {
        unsigned n=0;
        for (unsigned i=first;i<limit;++i) n+=digit(x,i)!=0;
        return n;
    }
    unsigned occupied(unsigned x,unsigned first,unsigned limit) const {
        unsigned bits=0;
        for (unsigned i=first;i<limit;++i) bits|=(digit(x,i)!=0)<<i;
        return bits;
    }
    // Source side only. 0 means absence. In the ternary chart the
    // other two digits mean present with value 0 or present with +1.
    void start(Session& s,bool staged,unsigned ordinal=0) const {
        s.shape=shape;
        s.staged=staged;
        if (s.writing) {
            for (const auto& section:shape) {
                auto row=std::make_shared<enclosure::Relation>();
                for (unsigned k=0;k<std::get<0>(section);++k,ordinal/=radix)
                    if (auto d=ordinal%radix) row->entries.push_back({k,radix==2?1:d-1});
                s.rows.push_back(std::move(row));
            }
        }
        s.run(s.body());
    }
    bool recovered(const Session& s,unsigned x) const {
        if (!s.ready() || s.rows.size()!=shape.size()) return false;
        for (size_t j=0;j<shape.size();++j) {
            auto& row=s.rows[j]->entries;
            size_t read=0;
            for (U k=0;k<std::get<0>(shape[j]);++k,x/=radix) {
                if (auto d=x%radix) {
                    enclosure::Entry expected{k,radix==2?1:d-1};
                    if (read==row.size() || enclosure::Entry(row[read++])!=expected) return false;
                }
            }
            if (read!=row.size()) return false;
        }
        return true;
    }
};

struct Reference {
    string body;
    array<size_t,3> cut{};
    vector<U> owner;
    // No cursor offsets are consulted. Staged words with all future
    // sites empty end with one empty count per remaining group. Under
    // whole disclosure the remaining bytes are just future value ranks.
    Reference(const Chart& c,const Bodies& words,bool staged,unsigned x)
        :body(words.at(x)),owner(body.size(),gap) {
        for (unsigned d=0;d<3;++d) {
            const unsigned k=c.sites(c.stop[d]);
            const size_t future=c.radix==3?c.active(x,k,7):0;
            size_t at=staged?words.at(x%c.power(k)).size()-(2-d):body.size()-future;
            cut[d]=at;
            if (c.radix==3)
                for (unsigned j=c.stop[d];j>(d?c.stop[d-1]:0);--j) {
                    unsigned n=c.active(x,c.sites(j-1),c.sites(j));
                    while (n--) owner.at(--at)=j-1;
                }
        }
    }
};

// Each edge is recorded with its exact ID label. Terminal membership
// lives in a separate column of the language, outside the vocabulary.
using Set = std::set<Id>;
using Language = std::map<Words,Set>;
void enter(Language& language,const Words& path) {
    Words prefix;
    for (auto i:path) {
        language[prefix].insert(i);
        prefix.push_back(i);
    }
    language[prefix].insert(end);
}
std::span<const uint8_t> bytes(Bytes s) {
    return {reinterpret_cast<const uint8_t*>(s.data()),s.size()};
}

struct Lexicon {
    string name;
    vector<string> word;
    vector<double> logp;
    array<vector<Id>,256> first;
    explicit Lexicon(string method,const fs::path& file):name(method) {
        if (method=="mingram") {
            std::ifstream in(file,std::ios::binary);
            in.exceptions(std::ios::badbit|std::ios::failbit);
            auto get=[&]<class T>() {
                T x;
                in.read(reinterpret_cast<char*>(&x),sizeof(x));
                return x;
            };
            if (get.operator()<array<char,5>>()!=array<char,5>{'C','C','V','1',2})
                throw invalid_argument("expected a CCV1 MinGram table");
            auto n=get.operator()<Id>();
            while (n--) {
                auto len=get.operator()<Id>();
                logp.push_back(get.operator()<double>());
                word.emplace_back(len,0);
                in.read(word.back().data(),len);
            }
        } else {
            for (unsigned i=0;i<256;++i) word.emplace_back(1,char(i));
            if (method!="literal") for (unsigned i=0;i<4;++i)
                word.push_back({char(i>>1),char(i&1)});
            logp.resize(word.size());
            if (method=="scored-pairs") for (int i=0;i<4;++i) logp[256+i]=-i;
        }
        for (Id j=0;j<word.size();++j) first[uint8_t(word[j].at(0))].push_back(j);
    }
};

struct Alternatives {
    size_t leaves=0,covered=0,tied=0,scored=0,longest=0;
    // Enumerate every tiling of this finite string. No native trie,
    // dynamic programming backpointers or native cuts enter the ranking.
    Words best(const Lexicon& l, Bytes input) {
        ++leaves;
        Words path,winner;
        size_t fewest=input.size()+1,nshort=0,nscore=0;
        double high=0,low=0;
        auto lead=[&](Id a,Id b){return l.word[a].size()>l.word[b].size();};
        auto visit=[&](auto&& descend,Bytes rest)->void {
            if (!rest.empty()) {
                for (auto i:l.first[uint8_t(rest[0])]) if (rest.starts_with(l.word[i])) {
                    path.push_back(i);
                    descend(descend,rest.substr(l.word[i].size()));
                    path.pop_back();
                }
                return;
            }
            if (path.size()>fewest) return;
            double score=0;
            for (auto i=path.rbegin();i!=path.rend();++i) score+=l.logp[*i];
            if (path.size()<fewest) {
                fewest=path.size(); nshort=0; nscore=0;
                low=high=score;
            }
            ++nshort;
            low=std::min(score,low);
            if (score>high) {high=score; nscore=0;}
            if (score==high && (!nscore++ ||
                std::lexicographical_compare(path.begin(),path.end(),winner.begin(),winner.end(),lead)))
                winner=path;
        };
        visit(visit,input);
        covered+=fewest<input.size();
        tied+=nshort>1;
        scored+=high>low;
        longest+=nscore>1;
        return winner;
    }
    Words spell(const Lexicon& l,const Reference& r,bool flat) {
        if (flat) return best(l,r.body);
        Words result;
        for (size_t a=0;a<r.body.size();) {
            if (r.owner[a]==gap) {result.push_back(uint8_t(r.body[a++]));continue;}
            size_t b=a+1;
            while (b<r.body.size() && r.owner[b]==r.owner[a]) ++b;
            auto path=best(l,Bytes(r.body).substr(a,b-a));
            result.insert(result.end(),path.begin(),path.end());
            a=b;
        }
        return result;
    }
};

struct Report {
    Table forms,choices,cuts,edits,examples,events,headers;
    explicit Report(const fs::path& out)
        :forms(out/"spelling.tsv","chart\tmode\tpath\tdomain\tobserved\twire_errors\trole_errors\tcut_errors\tid_errors\texpansion_errors\tinverse_errors\treference_inverse_errors\tstrings\tcompound\tmultiple_shortest\tscore_matters\tleading_width_matters"),
         choices(out/"choices.tsv","chart\tmode\tpath\tevidence\treference_rows\tobserved_reference_rows\textra_rows\tpositive_ids\tnegative_ids\tstops\tmissing_ids\textra_ids\tmissing_stop\textra_stop"),
         cuts(out/"views.tsv","chart\tmode\tpath\tdepth\tpromise\tdomain\tobserved\tviews\tobserved_views\tprefixes\tsplit_views\tmerged_prefixes\tfirst_split\tfirst_merge"),
         edits(out/"interventions.tsv","chart\tmode\tpath\tdepth\tside\tchange\tpossible_pairs\tobserved_pairs\tdifferent_prefixes\tdifferent_controls\tfirst_difference"),
         examples(out/"pairs.tsv","chart\tmode\tpath\tdepth\tside\tchange\tx\ty\tprefix_x\tprefix_y"),
         events(out/"exceptions.tsv","chart\tmode\tpath\tordinal\tsubject\texpected\tobserved"),
         headers(out/"metadata.tsv","field\tprior_values\tnew_values\topportunities\tobserved\tspelling_errors\tplacement_errors\tinverse_errors\tunused_suffix_errors") {}
};

string expand(const Pieces& p,const Words& v) {
    Bytes text(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(Id));
    string result(p.expanded_length(text),0);
    p.expand(result.data(),text);
    return result;
}

struct Case {
    array<Prefix,3> prefix,control;
};

struct Series {
    const Chart& c;
    const Bodies& words;
    bool staged,flat;
    const Lexicon& l;
    const Pieces& model;
    Report& out;
    string key;
    vector<Case> cases;
    Language reference,produced;
    Alternatives paths;
    size_t observed=0,wireErrors=0,roleErrors=0,cutErrors=0,idErrors=0;
    size_t expansionErrors=0,inverseErrors=0,formalErrors=0;

    Series(const Chart& chart,const Bodies& data,bool group,bool plain,
           const Lexicon& lex,const Pieces& pieces,Report& tables)
        :c(chart),words(data),staged(group),flat(plain),l(lex),model(pieces),out(tables),
         key(c.name+"\t"+(staged?"staged":"whole")+"\t"+(flat?"flat-":"ccc-")+l.name),
         cases(c.domain()) {}

    bool inverse(const string& body,unsigned ordinal) const {
        Session read(false,true);
        c.start(read,staged);
        const string input=body+"\x93\x01";
        const auto used=read.read(bytes(input));
        return used==body.size() && c.recovered(read,ordinal);
    }

    void observe(unsigned x,const Reference& ref,const Words& expected) {
        Session s(true,true);
        c.start(s,staged,x);
        wireErrors+=s.wire!=ref.body;
        Words ids;
        if (flat) ids=model.encode(s.wire);
        else {
            Spelling layout;
            layout.prepare<Id>(model,s,{},false,1,0,s.wire);
            ids.resize(layout.total/sizeof(Id));
            vector<U> roles;
            for (auto& job:layout.jobs) {
                job.write<Id>(reinterpret_cast<char*>(ids.data()));
                roles.insert(roles.end(),job.input.size(),job.controls?gap:job.owner);
            }
            roleErrors+=roles!=ref.owner;
            std::map<size_t,size_t> boundaries{{0,0}};
            size_t n=0;
            for (size_t k=0;k<ids.size();++k) boundaries[n+=model.word(ids[k]).size()]=k+1;
            array<size_t,3> positions{};
            for (auto [j,stop]:s.published)
                for (unsigned d=0;d<3;++d) if (j+1==c.stop[d]) positions[d]=stop;
            for (unsigned d=0;d<3;++d) {
                auto it=boundaries.find(positions[d]);
                cutErrors+=positions[d]!=ref.cut[d] || it==boundaries.end();
                if (it==boundaries.end()) continue;
                cases[x].prefix[d]=Words(ids.begin(),ids.begin()+it->second);
                Words controls;
                for (size_t k=0;k<positions[d];++k)
                    if (roles.at(k)==gap) controls.push_back(uint8_t(s.wire.at(k)));
                cases[x].control[d]=std::move(controls);
            }
        }
        if (ids!=expected) {
            ++idErrors;
            out.events(key,x,"ids",show(expected),show(ids));
        }
        enter(produced,ids);
        const auto recovered=expand(model,ids);
        expansionErrors+=recovered!=ref.body;
        inverseErrors+=!inverse(recovered,x);
        formalErrors+=!inverse(expand(model,expected),x);
        ++observed;
    }

    // Empirical encoder languages and an actual suspended cursor
    // have different evidence. Ask that cursor only for literal CL3.
    void branches(bool live) const {
        size_t seen=0,positive=0,stops=0,lost=0,extra=0,missStop=0,plusStop=0;
        for (const auto& [prefix,wanted]:reference) {
            Set actual;
            if (live) {
                Session read(false,true);
                c.start(read,staged);
                const auto raw=expand(model,prefix);
                try {
                    if (read.read(bytes(raw))!=raw.size()) continue;
                } catch (const invalid_argument&) {continue;}
                ++seen;
                if (read.ready()) actual.insert(end);
                for (uint8_t b:read.choices()) actual.insert(b);
            } else {
                auto found=produced.find(prefix);
                if (found==produced.end()) continue;
                ++seen;
                actual=found->second;
            }
            for (Id v:wanted) {
                if (v==end) {++stops;missStop+=!actual.count(v);}
                else {++positive;lost+=!actual.count(v);}
            }
            for (Id v:actual) if (!wanted.count(v)) {
                if (v==end) ++plusStop;
                else ++extra;
            }
            if (wanted!=actual)
                out.events(key,show(prefix),live?"cursor":"image",show(wanted),show(actual));
        }
        out.choices(key,live?"suspended-reader":"encoder-image",reference.size(),seen,
                    live?"-":std::to_string(produced.size()-seen),positive,
                    seen*l.word.size()-positive,stops,lost,extra,missStop,plusStop);
    }

    // Compute both maps on actual sequences. A collision or split
    // records two source ordinals witnessing the failure.
    void view(unsigned d,bool declared) const {
        std::map<unsigned,unsigned> representatives;
        std::map<Words,unsigned> inverse;
        std::set<unsigned> splits,all;
        std::set<Words> merges;
        string split="-",merge="-";
        unsigned seen=0;
        auto label=[&](unsigned x) {
            const unsigned k=c.sites(c.stop[d]);
            return (x%c.power(k))*128+(declared&&!staged?c.occupied(x,k,7):0);
        };
        for (unsigned x=0;x<c.domain();++x) {
            const auto u=label(x);
            all.insert(u);
            const auto& visible=cases[x].prefix[d];
            if (!visible) continue;
            ++seen;
            auto [a,newView]=representatives.emplace(u,x);
            if (!newView && cases[a->second].prefix[d]!=visible) {
                splits.insert(u);
                if (split=="-") split=std::to_string(a->second)+","+std::to_string(x);
            }
            auto [b,newPrefix]=inverse.emplace(*visible,x);
            if (!newPrefix && label(b->second)!=u) {
                merges.insert(*visible);
                if (merge=="-") merge=std::to_string(b->second)+","+std::to_string(x);
            }
        }
        out.cuts(key,d,declared?"declared":"coarse",c.domain(),seen,all.size(),
                 representatives.size(),inverse.size(),splits.size(),merges.size(),split,merge);
    }

    void interventions(unsigned d) const {
        struct Counts {size_t possible=0,observed=0,visible=0,controls=0;string pair="-";};
        Counts bins[2][2];
        const unsigned k=c.sites(c.stop[d]);
        for (unsigned i=0;i<7;++i) for (unsigned x=0;x<c.domain();++x) {
            unsigned a=c.digit(x,i);
            for (unsigned b=a+1;b<c.radix;++b) {
                unsigned y=x+c.power(i)*(b-a);
                auto& n=bins[i>=k][a!=0];
                ++n.possible;
                const auto& p=cases[x].prefix[d];
                const auto& q=cases[y].prefix[d];
                if (!p || !q) continue;
                ++n.observed;
                n.controls+=cases[x].control[d]!=cases[y].control[d];
                if (p==q) continue;
                ++n.visible;
                if (n.pair=="-") {
                    n.pair=std::to_string(x)+","+std::to_string(y);
                    out.examples(key,d,i>=k?"future":"admitted",a?"value":"support",
                                 x,y,show(*p),show(*q));
                }
            }
        }
        for (unsigned i:{0,1}) for (unsigned j:{0,1}) {
            auto& n=bins[i][j];
            out.edits(key,d,i?"future":"admitted",j?"value":"support",
                      n.possible,n.observed,n.visible,n.controls,n.pair);
        }
    }
    void report() {
        for (unsigned x=0;x<c.domain();++x) {
            Reference ref(c,words,staged,x);
            auto expected=paths.spell(l,ref,flat);
            enter(reference,expected);
            try {observe(x,ref,expected);}
            catch (const std::exception& e) {
                cases[x]={};
                out.events(key,x,"exception",show(expected),e.what());
            }
        }
        auto value=[&](size_t n){return flat?"-":std::to_string(n);};
        out.forms(key,c.domain(),observed,wireErrors,value(roleErrors),value(cutErrors),idErrors,
                  expansionErrors,inverseErrors,formalErrors,paths.leaves,paths.covered,
                  paths.tied,paths.scored,paths.longest);
        branches(false);
        if (flat) return;
        if (l.name=="literal") branches(true);
        for (unsigned d=0;d<3;++d) {
            view(d,false);
            view(d,true);
            interventions(d);
        }
    }
};

// The original meter supplies a six-field prior. Vary only the
// one-octet unit at ordinal 4. Equal octets inherit. At unequal octets
// the proved support is 06 01 04 01 and exactly one XOR byte is owed.
void metadata(const fs::path& source,Report& out) {
    std::ifstream input(source,std::ios::binary);
    const string raw((std::istreambuf_iterator<char>(input)),{});
    Session first(false,true);
    first.run(first.envelope(true,false));
    first.read(bytes(raw));
    auto prior=first.fields;
    struct Counts {U observed=0,bad=0,role=0,replay=0,suffix=0;};
    Counts count[3];
    for (unsigned old=0;old<256;++old) for (unsigned now=0;now<256;++now) {
        auto& n=count[old==now?0:now?1:2];
        prior[4]=string(1,char(old));
        auto expected=old==now?string("\x02\x06\0",3):
                      string("\x02\x06\x01\x04\x01",5)+char(old^now);
        try {
            Session write(true,true);
            write.base=write.fields=prior;
            write.fields[4]=string(1,char(now));
            write.run(write.envelope(false,false));
            n.bad+=write.wire!=expected;
            n.role+=write.meta_end!=expected.size()-(old!=now);
            Session read(false,true);
            read.base=prior;
            read.run(read.envelope(false,false));
            n.suffix+=read.read(bytes(expected+"\x9a\x72"))!=expected.size();
            bool ok=read.ready() && read.fields.size()==write.fields.size();
            for (size_t j=0;ok && j<read.fields.size();++j)
                ok=enclosure::extent(read.fields[j])==enclosure::extent(write.fields[j]) &&
                   (read.fields[j].index()?
                      enclosure::bindings(read.fields[j])==enclosure::bindings(write.fields[j]):
                      read.fields[j]==write.fields[j]);
            n.replay+=!ok;
            ++n.observed;
        } catch (const std::exception& e) {
            out.events("meter","staged","header",old*256+now,"exception","-",e.what());
        }
    }
    for (unsigned i:{0,1,2}) {
        auto& n=count[i];
        out.headers(i==0?"inherit":i==1?"change-nonzero":"clear",i==2?255:256,
                    i==0?256:i==1?255:1,i==0?256:i==1?255*255:255,
                    n.observed,n.bad,n.role,n.replay,n.suffix);
    }
}

#include "ccc_word_pairs.h"

void run(const fs::path& atlas,const fs::path& vocab,const fs::path& reference,const fs::path& dir) {
    fs::create_directories(dir);
    Report out(dir);
    metadata(atlas/"unit-staged.cl",out);
    std::map<string,array<Bodies,2>> all;
    std::ifstream input(atlas/"atlas.tsv");
    string line;
    std::getline(input,line);
    while (std::getline(input,line)) {
        std::istringstream row(line);
        string name;
        unsigned ordinal;
        row>>name>>ordinal;
        if (name!="joint" && name!="presence" && name!="measured") continue;
        for (auto& group:all[name]) {
            string data,number;
            row>>data;
            std::istringstream encoded(data);
            auto& raw=group[ordinal];
            while (std::getline(encoded,number,',')) raw+=char(std::stoul(number));
        }
    }
    const Chart charts[]={
        {"presence",2,{{1,1,0,0,0},{2,1,0,0,1},{4,1,0,0,2}},{1,2,3}},
        {"measured",3,{{1,1,0,1,0},{2,1,0,1,1},{4,1,0,1,2}},{1,2,3}},
        {"joint",3,{{1,1,0,1,0},{1,1,0,1,0},{2,1,0,1,1},{1,1,0,1,1},{2,1,0,1,2}},{2,4,5}}
    };
    for (auto mode:{"literal","mingram","equal-pairs","scored-pairs"}) {
        Lexicon dict(mode,vocab);
        Pieces model(dict.word,dict.logp,false);
        if (dict.name=="mingram") WordPairs(dict,model,reference).report(dir);
        for (auto& c:charts) for (bool staged:{true,false})
            for (bool flat:{false,true}) {
                if (flat && dict.name=="literal") continue;
                Series(c,all.at(c.name)[staged],staged,flat,dict,model,out).report();
            }
    }
}
} // namespace observations

int main(int argc,char** argv) {
    if (argc!=5) {
        std::cerr<<"usage: ccc_observations CL3_ATLAS_DIRECTORY MINGRAM.CCV OCTET_VIEWS.TSV OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {observations::run(argv[1],argv[2],argv[3],argv[4]);}
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
