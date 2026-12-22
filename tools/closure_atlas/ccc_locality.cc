// Pair two sparse ID streams at the first addressed site of each
// value token. No occupancy bitmap or stored vector of addresses.
#include "ccc_files.h"
#include "ccc_contact.h"
#include "enclosure_region.h"
#include <iostream>

namespace {
using namespace ccc;
using Anchor=Receiver::Anchor;
struct Position {
    Anchor a;
    Word id;
    Neighbors k;
};
struct Scan {
    Receiver rx;
    Ids ids;
    Suffix suffix;
    U values=0;
    Scan(const Codec& codec,Ids input):rx(codec),ids(input) {}
    std::optional<Position> next() {
        while (!ids.empty()) {
            Word id=ids.front();
            auto a=rx.anchor();
            auto keys=Contact::receive(suffix,rx,id);
            ids=ids.subspan(1);
            rx.push(id);
            if (a) {
                ++values;
                return Position{*a,id,keys};
            }
        }
        rx.finish();
        return {};
    }
};

void pair(const Codec& codec,Ids left,Ids right) {
    Scan x(codec,left),y(codec,right);
    auto a=x.next(),b=y.next();
    U matched=0,same=0,s=0,e=0,m=0,e_only=0,m_only=0;
    while (a || b) {
        if (!a || (b && b->a<a->a)) b=y.next();
        else if (!b || a->a<b->a) a=x.next();
        else {
            ++matched;
            if (a->id==b->id) {
                ++same;
                bool serial=a->k.serial==b->k.serial;
                bool enclosure=a->k.enclosure==b->k.enclosure;
                bool mixed=a->k.mixed==b->k.mixed;
                s+=serial; e+=enclosure; m+=mixed;
                e_only+=enclosure && !serial;
                m_only+=mixed && !serial;
            }
            a=x.next();
            b=y.next();
        }
    }
    std::cout<<'\t'<<right.size()<<'\t'<<x.values<<'\t'<<y.values<<'\t'<<matched<<'\t'<<same
             <<'\t'<<s<<'\t'<<e<<'\t'<<m<<'\t'<<e_only<<'\t'<<m_only;
}

void support(const Codec& codec,const Parsed& doc,Ids ids,const Accounting& a) {
    auto flags=doc.presence();
    Accounting b;
    auto tape=codec.encode(flags,&b);
    auto got=codec.decode(tape.ids);
    U occupied=0,forced=0,sites=0,same=0;
    for (U j=0;j<a.layers.size();++j) {
        const auto& u=a.layers[j];
        const auto& v=b.layers.at(j);
        occupied+=u.occupied;
        forced+=v.forced;
        sites+=u.sites;
        same+=std::equal(ids.begin()+u.start,ids.begin()+u.values,
                         tape.ids.begin()+v.start,tape.ids.begin()+v.values);
    }
    bool exact=flags.chart.roots==got.chart.roots && flags.body.size()==got.body.size();
    for (U j=0;exact && j<got.body.size();++j)
        exact=flags.body[j]->entries==got.body[j]->entries;
    std::cout<<'\t'<<sites<<'\t'<<occupied<<'\t'<<forced<<'\t'<<tape.ids.size()
             <<'\t'<<tape.ids.size()-b.controls<<'\t'<<exact<<'\t'<<a.layers.size()<<'\t'<<same;
}

void examine(const Codec& codec,const std::filesystem::path& path) {
    files::Map map(path);
    if (map.size%2) throw std::invalid_argument("partial ID");
    Ids ids{reinterpret_cast<const Word*>(map.p),map.size/2};
    Receiver input(codec);
    input.feed(ids);
    Accounting a;
    auto doc=input.finish(&a);
    if (doc.partial()) throw std::invalid_argument("need a standalone publication");
    std::cout<<path.filename().string()<<'\t'<<doc.kind()<<'\t'<<ids.size();
    support(codec,doc,ids,a);
    // A real alternative release policy. When all support is given up
    // front the leaves are identical and their earlier neighbors can move.
    pair(codec,ids,codec.encode(doc,nullptr,false).ids);
    if (doc.kind()=="image" || doc.kind()=="video") {
        U j=doc.kind()=="video";
        U h=enclosure::word(doc.layout(j),0,4),w=enclosure::word(doc.layout(j+1),0,4);
        enclosure::retain_region(doc,2,{h/4,w/4,3*h/4,3*w/4});
        pair(codec,ids,codec.encode(doc).ids);
    } else for (unsigned j=0;j<10;++j) std::cout<<"\t-";
    std::cout<<'\n';
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<3) throw std::invalid_argument("ccc_locality DICT|- TAPE.u16 [TAPES...]");
    ccc::Codec codec(argv[1]);
    std::cout<<"file\tkind\tids\tsites\toccupied\tforced\tflags_ids\tflags_payload_ids\tflags_exact"
                "\tstages\tsame_placement";
    for (auto p:{"early","beam"})
        for (auto c:{"ids","left_values","right_values","matched","same_id","serial","enclosure",
                    "mixed","enclosure_without_serial","mixed_without_serial"})
            std::cout<<'\t'<<p<<'_'<<c;
    std::cout<<'\n';
    for (int j=2;j<argc;++j) examine(codec,argv[j]);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
