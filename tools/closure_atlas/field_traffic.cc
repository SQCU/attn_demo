// Track the exact logical objects crossing the field operators. This
// traversal runs separately from the timed pipeline. It observes the
// production layouts, supports and spelling intervals without tracing
// individual machine instructions or claiming physical cache misses.
#include "homestuck_tape.h"
#include "cca/gif_field.h"
#include <bitset>
#include <numeric>
#include <string_view>

namespace {
using namespace hs;
using namespace cca::field;
struct Meter {
    const char* name;
    void add(std::string_view group,std::string_view key,U value) const {
        std::cout<<name<<'\t'<<group<<'\t'<<key<<'\t'<<value<<'\n';
    }
    void dictionary(const program::Publication& pub,const Vocab& v) const {
        U n=0,total=0,longest=0,marked=0,body=0,support=0,pairs=0,dp=0;
        std::bitset<2048> live;
        pub.visit([&](U,const program::Role& role) {
            auto x=role.piece.input;
            if(role.kind==SPAN_VALUES) body+=x.size();
            if(role.kind==SPAN_SUPPORT) support+=x.size();
            ++n;total+=x.size();longest=std::max<U>(longest,x.size());
            if(x.size()<2 || !v.method || v.size<=256) return;
            dp+=x.size();pairs+=x.size()-1;
            for(U i=1;i<x.size();++i) {
                auto key=v.method==1?Vocab::pair_key(x[i],x[i-1]):Vocab::pair_key(x[i-1],x[i]);
                live.set(key/32);
            }
        });
        U maxlen=0;
        pub.ids([&](auto view) {
            for(auto id:view.items) maxlen=std::max<U>(maxlen,v.word(id).size());
        });
        const auto g="dictionary";
        add(g,"wire",pub.wire_bytes);add(g,"body",body);add(g,"support",support);
        add(g,"metadata",pub.wire_bytes-body-support);add(g,"intervals",n);
        add(g,"atoms",total);add(g,"marked",marked);add(g,"dp",dp);
        add(g,"longest",longest);add(g,"longest_id",maxlen);
        add(g,"ids",pub.id_count);add(g,"pair_queries",pairs);
        add(g,"distinct_aligned_pair_lines",live.count());add(g,"pair_bytes",4*v.pairs.size());
        add(g,"edge_bytes",sizeof(Vocab::Edge)*v.arcs.size());
        add(g,"pool_bytes",v.pool.size());add(g,"window_bytes",sizeof(Vocab::State)*v.window());
        add(g,"vocabulary",v.size);add(g,"maxlen",v.max_len);
    }
    void run(const Vocab& v) const {
        auto bytes=read(name);
        const auto& graph=program::encode(bytes,&v);
        auto tally=graph.report();
        const auto& g=graph.g;
        add("source","octets",bytes.size());add("source","width",graph.source.width);
        add("source","height",graph.source.height);add("source","releases",g.n);
        add("source","clock_bytes",graph.clock_size);add("source","painted",tally.painted);
        add("source","visited_quads",tally.lifted);add("changes","digits",tally.changes);
        add("time","nonzero_products",tally.products);
        add("time","weight_count",g.filter_words);add("time","depths",g.height+1);
        U links=0,edges=0;
        for(U i=0;i<g.n;++i) for(auto* e=g.incoming[i];e;e=e->next) {
            ++links;edges+=std::popcount(e->mask);
        }
        add("time","links",links);add("time","edges",edges);
        add("projection","records",tally.packets);
        U terms=0,extra=0,aligned=0;
        for(U d=0;d<=g.depth;++d) for(U t=0;t<g.n;++t)
            if(auto* part=graph.shells[d].parts[t])
                for(auto* p=part->samples.first;p;p=p->next) {
                    U n=sizeof(*p);
                    for(U i=0;i<4;++i) {
                        terms+=std::popcount(p->mask[i]);extra+=p->more[i];
                        n+=std::popcount(p->mask[i])+p->more[i];
                    }
                    aligned+=tiles::align(n,alignof(program::Packet));
                }
        add("projection","digits",terms);add("projection","excess",extra);
        add("projection","aligned_bytes",aligned);
        add("all","assigned_page_bytes",tiles::Team::local().used());
        dictionary(graph.publication,v);
    }
};
}
int main(int argc,char** argv) {
    if(argc<3) {std::cerr<<"field-traffic BOOK SOURCE ...\n";return 2;}
    Vocab v;
    if(!v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    std::cout<<"input\toperator\tquantity\tvalue\n";
    for(int i=2;i<argc;++i) Meter{argv[i]}.run(v);
}
