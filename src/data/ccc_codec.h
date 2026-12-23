#pragma once
#include "ccc_reader.h"
#include "enclosure_declaration.h"

namespace ccc {
using Ids=std::span<const Word>;
using enclosure::Bytes;
using enclosure::View;
using enclosure::Parsed;
using enclosure::Session;
using enclosure::Fields;
using enclosure::U;

// All offsets are exclusive token positions. A cut after a layer is a
// prefix of the original spelling, not a new complete publication.
struct Layer {
    U depth,first,stop,start,values,end,sites,occupied,forced;
};
struct Accounting {
    U expanded=0,controls=0,header_support=0,header_values=0,compounds=0;
    std::vector<Layer> layers;
};

// One canonical spelling. A whole tape and selected windows can be
// requested together or separately. No full tape is built for a gather.
struct Output {
    Tape& tape;
    Accounting* account=nullptr;
    Receipt* receipt=nullptr;
    const Window* windows=nullptr;
    bool whole=true;
};

class Codec {
    friend class Receiver;
    struct Model;
    std::shared_ptr<const Model> model;
public:
    // "-" is the same alphabet restricted to the 256 byte atoms.
    explicit Codec(const Bytes& ccv);
    bool longest_last() const;
    U size() const;
    View word(Word id) const;
    Words flat(View raw) const;
    Bytes expand(Ids ids) const;
    // Consume the acquisition product, including the header it declares.
    void write(Parsed doc,Output out,bool staged=true,const Fields& prior={}) const;
    Tape encode(Parsed doc,Accounting* account=nullptr,bool staged=true,const Fields& prior={}) const;
    Tape close(bool first) const;
    Parsed decode(Ids ids) const;
};

struct Member;
// Invoked on the owning worker after publication, or with input alone on
// Route::receive. Views are borrowed and cannot escape the callback.
struct PublicationConsumer {
    virtual void accept(const Codec&,const Member&,View input,const Tape&,Accounting&)=0;
    virtual ~PublicationConsumer()=default;
};

// The unmarked CCV1 receiver. Push needs neither the kind nor a cue
// announcing a leaf. The only persistent input is the shared dictionary.
// Object identity matters because the suspended coroutine refers to io.
class Receiver {
    struct Live;
    const Codec& codec;
    Fields prior;
    Session io{false,false};
    std::optional<Parsed> doc;
    Words history;
    std::unique_ptr<Live> live;
    Live& field();
    bool released=false;
    void advance(View wire);
    void start_body();
public:
    explicit Receiver(const Codec& model,Fields prior={},bool can_close=false);
    ~Receiver();
    Receiver(Receiver&&)=delete;
    Receiver(const Receiver&)=delete;
    bool done() const {return (doc.has_value() || io.closed) && io.ready();}
    bool closed() const {return io.closed && done();}
    U bytes() const {return io.octets;}
    Word scope() const;
    // First unresolved value digit at the start of an ID expansion.
    // The addressed site comes from placement, including omitted gaps.
    struct Anchor {
        U section,site,digit;
        auto operator<=>(const Anchor&) const=default;
    };
    std::optional<Anchor> anchor() const {
        if (!doc || done() || View(io.scope)!="value") return {};
        return Anchor{doc->first+io.owner,io.anchor,io.shift/7};
    }
    // Exact next IDs for a declared free value in a longest-last book.
    // Bit i%64 of word i/64 names i. Borrow until the next receiver call.
    // Controls, completed records and scored books have no such row.
    std::span<const U> value_choices();
    void push(Word id);
    void feed(Ids ids);
    // A numerical view of completed layers. Unread sections have their
    // inherited baseline only in this view. The open receiver stays open.
    Parsed view() const;
    bool at_layer() const;
    U layers() const;
    U completed() const {return layers()?io.stages[layers()-1][1]:0;}
    // A borrowed observation of received facts. It includes no unfilled
    // relation. Canonical spelling is certified by view() or finish().
    const Parsed& declaration() const {return doc.value();}
    std::span<const enclosure::Rows> visible() const {
        if (released) throw std::invalid_argument("closed receiver");
        return std::span(io.rows).first(completed());
    }
    // Strict close verifies the actual ID path against the parsed product.
    Parsed finish(Accounting* account=nullptr,Tape* canonical=nullptr);
};
} // namespace ccc
