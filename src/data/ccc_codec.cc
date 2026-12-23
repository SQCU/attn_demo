#include "ccc_codec.h"
#include "ccc_spelling.h"

namespace ccc {
struct Codec::Model {
    std::unique_ptr<Pieces> pieces;
    explicit Model(const Bytes& file):pieces(dictionary(file)) {}
};
Codec::Codec(const Bytes& ccv):model(std::make_shared<Model>(ccv)) {}
bool Codec::longest_last() const {return model->pieces->longest_last();}
U Codec::size() const {return model->pieces->size();}
View Codec::word(Word id) const {return model->pieces->word(id);}

Words Codec::flat(View raw) const {
    auto ids=model->pieces->encode(raw);
    return {ids.begin(),ids.end()};
}
Bytes Codec::expand(Ids ids) const {
    if (ids.empty()) return {};
    View src(reinterpret_cast<const char*>(ids.data()),ids.size_bytes());
    Bytes result(model->pieces->expanded_length<Word>(src),0);
    model->pieces->expand<Word>(result.data(),src);
    return result;
}
namespace {
// The offsets of sealed fragments address the complete ID tape. Copy
// just the fragments overlapping a draw, even for many disjoint draws.
void gather(const Spelling& spelling,size_t first,std::span<Word> window) {
    const auto stop=first+window.size()/2+1;
    auto& jobs=spelling.jobs;
    auto it=std::lower_bound(jobs.begin(),jobs.end(),first+1,[](auto& job,size_t at) {
        return job.offset/sizeof(Word)+job.size()<at;
    });
    for (;it!=jobs.end();++it) {
        auto at=it->offset/sizeof(Word);
        if (at>=stop) break;
        auto a=std::max(first,at),b=std::min(stop,at+it->size());
        if (a==b) continue;
        auto* dst=window.data()+(a-first);
        it->window<Word>(dst,a-at,b-a);
    }
}
void count_layers(const Parsed& doc,const Session& io,const Spelling& jobs,U controls,Accounting& out) {
    out={io.octets,controls,io.meta_end,io.stages.front()[2]-io.meta_end};
    U saved=0;
    auto next=jobs.jobs.begin();
    for (auto [a,b,start,values,end]:io.stages) {
        Layer layer{a<b?doc.section(a).depth:0,a,b,start-saved,values-saved};
        for (U j=a;j<b;++j) {
            auto [n,p,m,kind,depth]=io.shape[j];
            layer.sites+=n;
            layer.occupied+=io.masks[j].size;
            if (!kind && p+m==1) layer.forced+=io.masks[j].size;
        }
        for (;next!=jobs.jobs.end();++next) {
            if (next->controls) continue;
            if (next->owner>=b) break;
            saved+=next->input.size()-next->size();
            out.compounds+=next->compounds();
        }
        layer.end=end-saved;
        out.layers.push_back(layer);
    }
}
} // namespace
Tape Codec::close(bool first) const {
    Session io(true,true);
    io.closed=true;
    io.run(io.envelope(first,true));
    Tape result;
    for (unsigned char b:io.wire) result.ids.push_back(b);
    result.mark(result.ids.size(),0);
    return result;
}
void Codec::write(Parsed doc,Output out,bool staged,const Fields& prior) const {
    Session io(true,true);
    io.base=prior;
    io.staged=staged;
    doc.encode(io);
    auto* obs=out.receipt;
    if (obs) obs->canonical=clock_ns();
    Spelling jobs;
    jobs.prepare<Word>(*model->pieces,io,{},false,1,0,io.wire);
    auto& tape=out.tape;
    auto [controls,motion]=place(jobs,io,doc,tape,out.whole);
    const U length=jobs.total/sizeof(Word);
    if (obs) {
        obs->spelled=clock_ns();
        obs->wire=io.octets;
        obs->ids=length;
        obs->controls=controls;
        obs->motion=motion;
        obs->first=0;
    }
    select_windows(out.windows,length,obs,[&](size_t start,std::span<Word> window) {
        if (out.whole) return tape.read(start,window);
        gather(jobs,start,window);
        return tape.describe(start,window);
    });
    if (out.account) count_layers(doc,io,jobs,controls,*out.account);
}
Tape Codec::encode(Parsed doc,Accounting* account,bool staged,const Fields& prior) const {
    Tape tape;
    write(std::move(doc),{tape,account},staged,prior);
    return tape;
}
Parsed Codec::decode(Ids ids) const {
    Receiver cursor(*this);
    cursor.feed(ids);
    return cursor.finish();
}
struct Receiver::Live {
    Actions actions;
    Live(const Pieces& pieces,Session& io):actions(pieces,io) {}
};
Receiver::~Receiver()=default;
Receiver::Live& Receiver::field() {
    if (!live) live=std::make_unique<Live>(*codec.model->pieces,io);
    return *live;
}
std::span<const U> Receiver::value_choices() {
    if (!codec.longest_last() || !anchor()) return {};
    return field().actions.row().bits;
}
Receiver::Receiver(const Codec& model,Fields previous,bool can_close)
    :codec(model),prior(std::move(previous)) {
    io.base=prior;
    io.run(io.envelope(prior.empty(),can_close));
}
void Receiver::start_body() {
    if (io.version!=3) throw std::invalid_argument("expected CL3");
    doc.emplace(std::move(io.fields));
    io.shape=doc->schedule();
    io.run(io.body());
}
Word Receiver::scope() const {
    if (released || done()) throw std::invalid_argument("no remaining question");
    View role(io.scope);
    if (!doc) return role=="header" && io.owner!=Session::none ? 1:0;
    if (role!="value") return 2;
    return doc->section(io.owner).scope;
}
void Receiver::advance(View bytes) {
    auto rest=enclosure::octet_view(bytes);
    if (!doc) {
        rest=rest.subspan(io.read(rest));
        if (!io.ready()) return;
        if (io.closed) {
            if (io.version!=3 || !rest.empty()) throw std::invalid_argument("invalid stream close");
            return;
        }
        start_body();
    }
    if (io.read(rest)!=rest.size()) throw std::invalid_argument("extra data after publication");
}
void Receiver::push(Word id) {
    if (released || done()) throw std::invalid_argument("ID after publication");
    if (codec.longest_last() && anchor()) {
        // Check the word and the residual grammar before advancing either
        // the suspended CL3 reader or the committed ID history.
        auto& actions=field().actions;
        actions.take(id);
        if (!actions.remaining) live.reset();
        history.push_back(id);
        return;
    }
    auto piece=codec.word(id);
    if (id<256) advance(piece);
    else {
        if (!doc || View(io.scope)!="value") throw std::invalid_argument("compound in control");
        auto next=io.published.size();
        advance(piece);
        if (io.published.size()>next && io.published[next].second!=io.octets)
            throw std::invalid_argument("compound crossed a section");
    }
    history.push_back(id);
}
void Receiver::feed(Ids ids) {
    if (released) throw std::invalid_argument("closed receiver");
    if (codec.longest_last()) {
        // A transport split can occur in the middle of a rank or a leaf.
        // Leave every accepted ID committed up to the first bad action.
        for (Word id:ids) push(id);
        return;
    }
    advance(codec.expand(ids));
    history.insert(history.end(),ids.begin(),ids.end());
}
U Receiver::layers() const {
    return io.stages.size()-(!io.stages.empty() && !io.stages.back()[4]);
}
bool Receiver::at_layer() const {
    auto n=layers();
    return !released && n && io.stages[n-1][4]==io.octets;
}
Parsed Receiver::view() const {
    if (!at_layer() || (!io.staged && !done())) throw std::invalid_argument("cut inside a layer");
    auto projection=*doc;
    auto stop=io.stages[layers()-1][1];
    projection.body.assign(io.rows.begin(),io.rows.begin()+stop);
    projection.body.resize(io.shape.size(),std::make_shared<enclosure::Relation>());
    // A byte prefix can have several ID spellings. A submitted cut must
    // agree with the actual canonical spelling up to this very layer.
    Accounting a;
    auto proof=codec.encode(projection,&a,io.staged,prior);
    auto end=a.layers.at(layers()-1).end;
    if (end!=history.size() || end>proof.ids.size() ||
        !std::equal(history.begin(),history.end(),proof.ids.begin()))
        throw std::invalid_argument("noncanonical CCC prefix");
    return projection;
}
Parsed Receiver::finish(Accounting* account,Tape* canonical) {
    if (released || !done() || closed()) throw std::invalid_argument("need a complete publication");
    released=true;
    doc->body=std::move(io.rows);
    // Compare all controls and all IDs, including the tie-breaking choice.
    // Never substitute the canonical IDs for the sampled sequence.
    auto proof=codec.encode(*doc,account,io.staged,prior);
    if (proof.ids!=history) throw std::invalid_argument("noncanonical CCC spelling");
    if (canonical) *canonical=std::move(proof);
    return std::move(*doc);
}
} // namespace ccc
