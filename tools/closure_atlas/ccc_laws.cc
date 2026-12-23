// One original document, one public dictionary, one actual CCC ID tape.
// No decisions below rely on digests, token counts as identity, or an
// inverse which receives a member, an address table or a source hint.
#include "ccc_files.h"
#include "ccc_tokenizer.h"
#include <random>
#include "ccc_releases.h"
#include "ccc_neighborhood.h"
#include "enclosure_restore.h"
#include "ccc_observations.h"

namespace observations {
using ccc::Codec;
using ccc::Receiver;
using ccc::Ids;
using ccc::Word;
using ccc::Tape;
using ccc::Accounting;
using enclosure::Parsed;
struct Input {string label,kind; U ordinal;};
#include "ccc_questions.h"

struct Difference {
    U length=0,examined=0,changed=0,lost=0,extra=0,first=gap;
    void compare(Bytes input,Bytes result) {
        length=result.size();
        examined=std::min<U>(input.size(),length);
        lost=input.size()-examined;
        extra=length-examined;
        for (U i=0;i<examined;++i) if (input[i]!=result[i]) {
            if (!changed++) first=i;
        }
        if (first==gap && (lost || extra)) first=examined;
    }
    bool exact() const {return !lost && !extra && !changed;}
    void write(Table& table,const Input& x,const string& way) const {
        table(x.label,x.ordinal,x.kind,way,examined+lost,length,examined,changed,lost,
              extra,first==gap?"-":std::to_string(first));
    }
};

U different_facts(const Parsed& a,const Parsed& b) {
    U diffs=a.chart.roots!=b.chart.roots;
    diffs+=a.fields.size()!=b.fields.size();
    for (U j=0;j<std::min(a.fields.size(),b.fields.size());++j) {
        const auto& x=a.fields[j]; const auto& y=b.fields[j];
        if (enclosure::extent(x)!=enclosure::extent(y)) ++diffs;
        else if (x.index()) diffs+=enclosure::bindings(x)!=enclosure::bindings(y);
        else diffs+=x!=y;
    }
    diffs+=a.body.size()!=b.body.size();
    for (U j=0;j<std::min(a.body.size(),b.body.size());++j)
        diffs+=a.body[j]->entries!=b.body[j]->entries;
    return diffs;
}

// The model would see ID i and its inherited scope to predict i+1.
// Compare that scope BEFORE supplying i. Compare the key AFTER supplying i.
// No publication offsets, run ends or suffix features go into the receiver.
struct Causality {
    U actions=0,shifted=0,controls=0,anchors=0,continuations=0,compounds=0;
    U windows=0,states=0,role=0,owner=0,side=0,window=0,keys=0,pre=0,overlap=0,stops=0;
    U first=gap;
    void error(U& kind,U n) {++kind;first=std::min(first,n);}
    U errors() const {return role+owner+side+window+keys+pre+overlap+stops;}
    void write(Table& out,const Input& x) const {
        out(x.label,x.ordinal,x.kind,actions,shifted,controls,anchors,continuations,
            compounds,windows,states,role,owner,side,window,keys,pre,overlap,stops,
            first==gap?"-":std::to_string(first));
    }
};

struct Walk : Questions::Consumer {
    const Codec& codec;
    const Tape& tape;
    const Parsed& admitted;
    Causality& c;
    Receiver next,batch;
    ccc::Suffix prefix,prefill;
    ccc::Words page;
    U index=0,run=0,start=0,predictions=0,expansion=0,leaf=gap;
    Walk(const Codec& dictionary,const Tape& whole,const Parsed& input,Causality& counter)
      :codec(dictionary),tape(whole),admitted(input),c(counter),next(codec),batch(codec) {}

    void resume() {
        if (start==index) return;
        batch.feed(Ids(tape.ids).subspan(start,index-start));
        ++c.states;
        if (batch.done()!=next.done() || batch.bytes()!=next.bytes() ||
            batch.layers()!=next.layers() || batch.completed()!=next.completed() ||
            (!next.done() && (batch.scope()!=next.scope() || batch.anchor()!=next.anchor())))
            c.error(c.pre,index);
        start=index;
    }
    void before(U pos,Questions::Role role,U section,U site,U digit) override {
        bool value=role==Questions::ranks || role==Questions::octets;
        if (pos<expansion) {
            if (!value || section!=leaf) c.error(c.overlap,index-1);
            return;
        }
        if (index>=tape.ids.size() || next.done()) throw invalid_argument("early tape stop");
        if (index==start+predictions) {
            resume();
            // Contiguous shifted prefill, partitioned independently of the
            // grammar. Never expose the last target to either cursor early.
            predictions=std::min<U>(1024,tape.ids.size()-1-index);
            if (predictions) {
                page.resize(ccc::stride(predictions));
                tape.read(index,page);
                ++c.windows;
            }
        }
        auto scope=next.scope();
        auto anchor=next.anchor();
        const Word expected=value?admitted.section(section).scope:
            role==Questions::xors?1:role==Questions::sections || role==Questions::sites?2:0;
        if (scope!=expected) c.error(c.role,index);
        if (value) {
            ++c.anchors;
            c.continuations+=digit!=0;
            if (!anchor || *anchor!=Receiver::Anchor{section,site,digit}) c.error(c.owner,index);
        } else {
            ++c.controls;
            if (anchor) c.error(c.owner,index);
        }
        while (run<tape.runs.size() && index>=tape.runs[run].stop) ++run;
        if (run==tape.runs.size() || tape.runs[run].scope!=scope) c.error(c.side,index);
        auto id=tape.ids[index];
        leaf=value?section:gap;
        expansion=pos+codec.word(id).size();
        c.compounds+=id>=256;
        if (!value && id>=256) c.error(c.overlap,index);
        next.push(id);
        auto k=prefix.receive(scope,id);
        if (predictions) {
            auto local=index-start;
            ++c.shifted;
            auto tag=page[predictions+1+local];
            if (page[local]!=id || page[local+1]!=tape.ids[index+1] || tag!=scope)
                c.error(c.window,index);
            auto other=prefill.receive(tag,page[local]);
            if (other.serial!=k.serial || other.enclosure!=k.enclosure || other.mixed!=k.mixed)
                c.error(c.keys,index);
        }
        ++c.actions;
        ++index;
        if (next.done()!=(index==tape.ids.size())) c.error(c.stops,index);
    }
    void finish(U bytes) {
        resume();
        if (index!=tape.ids.size() || expansion!=bytes || !next.done() || !batch.done() ||
            c.shifted+1!=index || tape.runs.empty() || tape.runs.back().stop!=index)
            c.error(c.stops,index);
    }
};

// Independent of an allocation trace, require exact agreement with the
// prescribed sparse wire, including all zero-cost choices before MinGram.
struct Omission {
    U fields=0,edits=0,extents=0,xors=0,all=0,active=0,rows=0,runs=0;
    U absent_sections=0,unasked=0,forced=0,tails=0,obligations=0,wire=0;
    U errors=0,boundaries=0,final_digit=gap;
    void measure(const Parsed& doc,const Questions& q,const Accounting& account) {
        for (const auto& v:q.count) {
            errors+=v.different;
            final_digit=std::min(v.first,final_digit);
            forced+=v.silent_count+v.silent_gap+v.silent_length+v.silent_rank;
            tails+=v.implied_tail;
            obligations+=v.integers;
        }
        fields=q.count[Questions::fields].domain;
        edits=q.count[Questions::fields].placed;
        extents=q.count[Questions::edits].domain;
        xors=q.count[Questions::edits].placed;
        auto& s=q.count[Questions::sites];
        for (auto& a:doc.chart.shape) all+=std::get<0>(a);
        active=s.domain;
        rows=s.placed;
        runs=s.runs;
        absent_sections=doc.body.size()-s.scopes;
        unasked=all-active;
        wire=q.pos;
        boundaries+=q.boundary_errors+(wire!=account.expanded)+(q.stages.size()!=account.layers.size());
        boundaries+=account.header_support!=q.header_limit;
        boundaries+=account.header_values!=xors;
        for (U i=0;i<std::min(q.stages.size(),account.layers.size());++i) {
            const auto& layer=account.layers[i];
            auto [a,b,start,after,end]=q.stages[i];
            boundaries+=layer.first!=a || layer.stop!=b || layer.values-layer.start!=after-start;
        }
    }
    void write(Table& out,const Input& x) const {
        out(x.label,x.ordinal,x.kind,fields,edits,extents,xors,all,active,rows,runs,
            absent_sections,unasked,forced,tails,obligations,wire,errors,boundaries,
            final_digit==gap?"-":std::to_string(final_digit));
    }
};

struct Claim {
    string status="not observed",phase="parse",why;
    U original=0,ids=0,order=0,facts=0;
    Omission sparse;
    Causality causal;
    Difference online,bulk,observed;
    void consume(const Codec& codec,const Parsed& source,const Tape& tape,
                 const Accounting& info,Bytes input) {
        Questions q;
        Walk walk(codec,tape,source,causal);
        {
            auto expanded=codec.expand(tape.ids);
            q.tape=expanded;
            q.consumer=&walk;
            q.envelope(source.fields);
            q.body(source.chart.shape,source.body);
            walk.finish(q.pos);
            sparse.measure(source,q,info);
            q.tape={};
            phase="byte inverse";
            auto read=enclosure::detokenize(expanded);
            auto decoded=read.records.at(0).project(UINT64_MAX);
            facts+=different_facts(source,decoded);
            observed.compare(input,enclosure::restore_source(decoded));
        }
        // finish re-encodes the received facts and compares the complete
        // canonical ID path. Only its returned object reaches the inverse.
        phase="incremental inverse";
        {
            auto decoded=walk.next.finish();
            auto output=enclosure::restore_source(decoded);
            online.compare(input,output);
            facts+=different_facts(source,decoded);
        }
        phase="prefill inverse";
        {
            auto decoded=walk.batch.finish();
            auto output=enclosure::restore_source(decoded);
            bulk.compare(input,output);
            facts+=different_facts(source,decoded);
        }
        status=online.exact() && bulk.exact() && observed.exact() && !facts && !sparse.errors && !sparse.boundaries
               && !order && !causal.errors()?"equal":"different";
        phase="complete";
    }
    void observe(const Codec& codec,const ccc::Member& member,Bytes bytes) {
        original=bytes.size();
        try {
            auto doc=member.parse(bytes,{});
            phase="encode";
            order=Order(doc).errors;
            Accounting info;
            auto tape=codec.encode(doc,&info);
            ids=tape.ids.size();
            phase="choices";
            consume(codec,doc,tape,info,bytes);
        } catch(const std::exception& e) {why=e.what();}
    }
    void write(const Input& x,Table& population,Table& files,Table& omissions,Table& choices) const {
        population(x.label,x.ordinal,x.kind,original,ids,status,phase,why.empty()?"-":why,
            phase=="complete"?std::to_string(order):"-",phase=="complete"?std::to_string(facts):"-");
        if (phase=="complete") {
            online.write(files,x,"one-id");
            bulk.write(files,x,"prefill");
            observed.write(files,x,"detokenize");
        } else if (phase=="prefill inverse") online.write(files,x,"one-id");
        if (phase=="complete" || phase=="incremental inverse" || phase=="prefill inverse") {
            sparse.write(omissions,x);
            causal.write(choices,x);
        }
    }
};

void survey(const Codec& codec,const ccc::files::Ranges& panel,const fs::path& out,U workers) {
    Table population(out/"documents.tsv","source\tordinal\tkind\toriginal_bytes\tids\tstatus\tphase\treason\torder_differences\tfact_differences");
    Table files(out/"files.tsv","source\tordinal\tkind\troute\tinput\toutput\tcompared\tchanged\tlost\textra\tfirst_difference");
    Table sparse(out/"omission.tsv","source\tordinal\tkind\tfields\tchanged_fields\tmetadata_extent\txor_sites\tall_sites\tasked_sites\toccupied\truns\tunasked_sections\tunasked_sites\tforced_whole\tforced_tail\tintegers\texpanded_bytes\twrong_bytes\twrong_boundaries\tfirst_wrong_byte");
    Table causal(out/"causality.tsv","source\tordinal\tkind\tdecisions\tshifted\tliteral_controls\tvalue_starts\tcontinuation_starts\tcompounds\twindows\tprefill_cuts\twrong_role\twrong_anchor\twrong_tape_scope\twrong_shifted\twrong_history\twrong_state\tcrossings\twrong_stop\tfirst_wrong_id");
    vector<Claim> observations(panel.size());
    ccc::files::visit(workers,panel.size(),[&](U i) {
        observations[i].observe(codec,panel.index.items[i],panel[i]);
    });
    for (U i=0;i<panel.size();++i) {
        const auto& m=panel.index.items[i];
        observations[i].write({panel.index.blobs[m.set].label,m.source_kind,m.ordinal},
                              population,files,sparse,causal);
    }
}
// > "I’m changing the byte reader in attn_demo. It reads CCC bytes and returns the data and the closure information it can establish."
// > define the tokenize function and detokenize funciton in the same header. call them tokenize nad detokenize. write a simple e2e tester which puts random bytes into tokenize then detokenizes them. random bytes must autoencode through ccc tokenizer.
// > e2e test generating random bites, slicing them at the middle, adding or deleting a 0-16 number of random bytes, concatenating, then detokenizing. we expect partial matching instead of 0% matching of bytes in -> corrupting ccc bytes -> bytes out.
void random_bytes(const fs::path& dir,U docs,U n,U seed,U workers) {
    using namespace enclosure;
    fs::create_directories(dir);
    struct Counts {
        U documents=0,source=0,output=0,exact=0,partial=0,same=0,prefix=0,suffix=0,aligned=0,missing=0;
        void measure(View src,View dst,I shift) {
            ++documents;
            source+=src.size();
            output+=dst.size();
            exact+=src==dst;
            U a=0,b=0,n=std::min(src.size(),dst.size());
            while (a<n && src[a]==dst[a]) ++a;
            while (a+b<n && src[src.size()-1-b]==dst[dst.size()-1-b]) ++b;
            prefix+=a;
            suffix+=b;
            partial+=src!=dst && a+b>0;
            for (U i=0;i<n;++i) same+=src[i]==dst[i];
            // Fixed comparison in the two halves of the original source.
            // Only the scorer has the sign and size of the edit.
            for (U i=0;i<src.size();++i) {
                I j=I(i)+(i>=src.size()/2?shift:0);
                aligned+=j>=0 && U(j)<dst.size() && src[i]==dst[j];
            }
        }
    };
    vector<array<Counts,35>> totals(docs);
    auto save=[&](string name,View bytes) {
        std::ofstream file(dir/name,std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.write(bytes.data(),bytes.size());
    };
    ccc::files::visit(workers,docs,[&](U i) {
        std::mt19937_64 rng(seed+i);
        auto draw=[&](U length) {
            string s(length,0);
            for (char& byte:s) byte=char(rng()&255);
            return s;
        };
        auto source=draw(n);
        auto wire=tokenize(source);
        U middle=wire.size()/2;
        if (!i) {save("original.bin",source);save("clean.ccc",wire);}
        for (U j=0;j<35;++j) {
            bool add=j && j<=17;
            U k=j?(j-1)%17:0;
            auto edited=wire;
            if (add) edited.insert(middle,draw(k));
            else if (j) edited.erase(middle,k);
            auto bytes=outer_bytes(detokenize(edited));
            auto& c=totals[i][j];
            c.missing+=!bytes;
            View result=bytes?View(bytes->bytes):View{};
            c.measure(source,result,I(edited.size())-I(wire.size()));
            if (!i && (!j || k==16)) {
                string name=!j?"clean":add?"insert16":"delete16";
                if (j) save(name+".ccc",edited);
                save(name+".bin",result);
            }
        }
    });
    Table report(dir/"random-bytes.tsv","edit\tlength\tseed\tdocuments\tinput_bytes\toutput_bytes\texact_documents\tpartial_documents\tunprojected\tsame_offset_bytes\tprefix_bytes\tdisjoint_suffix_bytes\taligned_bytes");
    for (U j=0;j<35;++j) {
        Counts c;
        for (auto& record:totals) {
            auto& d=record[j];
            c.documents+=d.documents;c.source+=d.source;c.output+=d.output;
            c.exact+=d.exact;c.partial+=d.partial;c.missing+=d.missing;
            c.same+=d.same;c.prefix+=d.prefix;c.suffix+=d.suffix;c.aligned+=d.aligned;
        }
        report(!j?"clean":j<=17?"insert":"delete",j?(j-1)%17:0,seed,c.documents,c.source,c.output,
               c.exact,c.partial,c.missing,c.same,c.prefix,c.suffix,c.aligned);
    }
}

#include "ccc_contrasts.h"
} // namespace observations

int main(int argc,char** argv) {
    if (argc>=3 && argc<=7 && std::string_view(argv[1])=="--random-bytes") {
        try {
            auto arg=[&](int i,enclosure::U fallback){return argc>i?ccc::natural(argv[i]):fallback;};
            observations::random_bytes(argv[2],arg(3,1024),arg(4,4096),arg(5,20261222),arg(6,4));
        } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
        return 0;
    }
    bool pairs=argc==6 && std::string_view(argv[5])=="--contrasts";
    if (argc!=5 && !pairs) {
        std::cerr<<"usage: ccc_laws --random-bytes OUT [DOCUMENTS [BYTES [SEED [WORKERS]]]]\n       ccc_laws MINGRAM.CCV|- SOURCES.TSV OUT WORKERS [--contrasts]\n";
        return 2;
    }
    try {
        enclosure::configure_spectral_workers();
        const ccc::Codec codec(argv[1]);
        const ccc::files::Ranges inputs(argv[2],"-","collection");
        std::filesystem::create_directories(argv[3]);
        auto workers=ccc::natural(argv[4]);
        if (!workers) throw std::invalid_argument("provide workers");
        if (pairs) observations::contrasts(codec,inputs,argv[3],workers);
        else observations::survey(codec,inputs,argv[3],workers);
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
