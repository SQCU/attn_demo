// Track the exact logical objects crossing the field operators. This
// traversal runs separately from the timed pipeline. It observes the
// production layouts, supports and spelling intervals without tracing
// individual machine instructions or claiming physical cache misses.
#include "homestuck_tape.h"
#include "tile_cost.h"
#include "field_counters.h"
#include "cca/gif_field.h"
#include <bitset>
#include <numeric>
#include <string_view>

namespace {
using namespace hs;
using namespace cca::field;
using Size=tiles::Size;
struct Meter {
    const char* name;
    void add(std::string_view group,std::string_view key,U value) const {
        std::cout<<name<<'\t'<<group<<'\t'<<key<<'\t'<<value<<'\n';
    }
    void dictionary(const program::Publication& pub,const Vocab& v) const {
        U n=0,total=0,longest=0,marked=0,body=0,support=0,pairs=0,dp=0;
        const auto entries=tiles::hardware().line/sizeof(v.pairs[0]);
        std::bitset<65536> live;
        pub.visit([&](U,const program::Role& role) {
            auto size=role.source.size;
            if(role.kind==SPAN_VALUES) body+=size;
            if(role.kind==SPAN_SUPPORT) support+=size;
            ++n;total+=size;longest=std::max<U>(longest,size);
            if(size<2 || !v.method || v.size<=256) return;
            dp+=size;pairs+=size-1;
            bool first=true;U8 prev=0;
            role.bytes([&](auto view) {
                for(auto b:view.items) {
                    if(!first) live.set((v.method==1?Vocab::pair_key(b,prev):Vocab::pair_key(prev,b))/entries);
                    first=false;prev=b;
                }
            });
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
        add(g,"distinct_aligned_pair_lines",live.count());add(g,"pair_bytes",sizeof(v.pairs[0])*v.pairs.size());
        add(g,"edge_bytes",sizeof(Vocab::Edge)*v.arcs.size()+sizeof(tiles::Successors)*v.children.size());
        add(g,"pool_bytes",v.pool.size());add(g,"word_bytes",sizeof(clodtok::Word));
        add(g,"tile_node_bytes",sizeof(clodtok::Node));add(g,"path_bytes",sizeof(clodtok::Path));
        add(g,"vocabulary",v.size);add(g,"maxlen",v.max_len);
    }
    void run(const Vocab& v) const {
        tape::Mapping input(name);
        input.prefetch();
        auto bytes=input.bytes();
        const auto& graph=program::encode({bytes,&v},{program::Sink::Paired});
        auto tally=graph.report();
        const auto& g=graph.g;
        add("source","octets",bytes.size());add("source","width",graph.source.width);
        add("source","height",graph.source.height);add("source","releases",g.n);
        add("source","clock_bytes",graph.clock_size);add("source","painted",tally.painted);
        add("source","visited_quads",tally.lifted);add("changes","digits",tally.changes);
        add("time","nonzero_products",tally.products);
        add("time","weight_count",g.filter_words);add("time","depths",g.height+1);
        U links=0,edges=0;
        for(U i=0;i<g.n;++i) {
            links+=!g.incoming[i].empty();
            edges+=g.incoming[i].size();
        }
        add("time","links",links);add("time","edges",edges);
        add("projection","records",tally.packets);
        U terms=0,extra=0;
        for(U i=0;i<graph.publication.n;++i) {
            terms+=graph.publication.layer[i].values;
            extra+=graph.publication.layer[i].carry;
        }
        add("projection","digits",terms);add("projection","excess",extra);
        auto& m=tally.device;
        add("engines","cpu_colour",m.cpu_color);add("engines","ane_colour",m.ane_color);
        add("engines","ane_rows",m.ane_lanes);add("engines","ane_requests",m.ane_calls);
        add("engines","cpu_terms",m.cpu_products);add("engines","gpu_terms",m.gpu_products);
        add("engines","i128_lanes",m.cpu_wide_lanes);add("engines","i64_lanes",m.gpu_lanes);
        add("engines","gpu_requests",m.gpu_calls);
        add("all","retired_bytes",tiles::Team::local().retired());
        add("all","reused_bytes",tiles::Team::local().reused());
        add("all","assigned_page_bytes",tiles::Team::local().used());
        dictionary(graph.publication,v);
    }
};
// One real value interval, including every interior physical boundary.
// The source mapping, interval acquisition, observation counters and
// byte-for-byte comparisons are outside the timed production operation.
void sequence(const Vocab& v,const char* path,const char* reference,U32 rounds,
              Size requested=0) {
    tape::Mapping input(path);
    auto& graph=program::encode({input.bytes(),&v},{program::Sink::BytesOnly});
    const program::Role* longest=nullptr;
    graph.publication.visit([&](U,const program::Role& r){
        if(r.kind==SPAN_VALUES && (!longest || longest->source.size<r.source.size)) longest=&r;
    });
    if(!longest) return;
    const auto n=longest->source.size;
    Buffer data(n);
    longest->bytes([&](auto x){tiles::copy_bytes(data.data()+x.rank-longest->wire_offset,x.items.data(),x.items.size());});
    IDs recorded;
    if(std::string_view(reference)!="-") {
        auto all=recover(reference);
        U pos=0;
        for(auto id:all) {
            if(pos>=longest->wire_offset+n) break;
            if(pos>=longest->wire_offset) recorded.push_back(id);
            pos+=v.word(id).size();
        }
    }
    const auto& hw=tiles::hardware();
    tile_cost::Controller bus;
    const Size mib=1u<<20;
    std::cout<<"workers\tbytes\tgrain\tids\toutput_bytes\titerations\tns\tcycles\tinstructions"
        "\tinput_GBs\tendpoint_GBs\tGIPS\tleaf_tiles\ttree_levels\tlocal_evaluations\tword_evaluations"
        "\tstart_evaluations\thalo_starts\tjoins\tstate_triples\tcomplex_words\tpermanent_nodes"
        "\tpermanent_cells\tpermanent_bytes\tmax_local_cells_computed\tpage_bytes"
        "\tdecoded_bytes\tbyte_differences\treference_ids\tid_differences\tair_match_ns\tair_select_ns\texpand_ns\tair_expand_ns\texpand_differences"
        "\tencode_controller_GBs_low\tencode_controller_GBs_high\texpand_controller_GBs_low\texpand_controller_GBs_high"
        "\tencode_gpu_active\texpand_gpu_active\tencode_tokens_s\texpand_tokens_s\texpand_endpoint_GBs\tcrossings\tresolved_crossings\n";
    for(Size workers:{Size(1),Size(2),Size(4),Size(6),hw.workers}) {
        if(workers>hw.workers || (requested && requested!=workers)) continue;
        tiles::Team team(workers);
        std::vector<clodtok::Traffic> counters(workers);
        IDs dst(n);
        for(Size width=requested?n:mib;width<=n && width>=mib;width=std::min(n,width*2)) {
            U map_ns=0,select_ns=0;
            auto run=[&](clodtok::Traffic* meter) {
                clodtok::Input x{{data.data(),width},width,nullptr,nullptr,meter};
                clodtok::Interval interval{x.linear};
                interval.indexed=&x;
                auto size=clodtok::assign(v,{&interval,1},0,[&](Size){return dst.data();},
                                       [](tiles::Worker&,clodtok::Intervals){},team);
                map_ns=interval.grid->map_ns;select_ns=interval.grid->store_ns;
                return size;
            };
            std::fill(counters.begin(),counters.end(),clodtok::Traffic{});
            const auto count=run(counters.data());
            run(nullptr);
            bus.begin();
            auto start=tile_cost::Sample::now();
            for(U32 i=0;i<rounds;++i) run(nullptr);
            auto stop=tile_cost::Sample::now();
            auto forward=bus.end();
            double ns=std::chrono::duration<double,std::nano>(stop.at-start.at).count()/rounds;
            double retired=double(stop.instructions-start.instructions)/rounds;
            auto sum=[&](auto member) {
                U64 k=0;for(auto& c:counters) k+=c.*member;
                return k;
            };
            using T=clodtok::Traffic;
            U64 cells=0;
            for(auto& c:counters) cells=std::max(cells,c.max_cells);
            const auto nodes=sum(&T::tree_nodes),ports=sum(&T::tree_cells);
            Size pos=0,delta=0,bad=0;
            const bool saved=width==n && !recorded.empty();
            for(Size i=0;i<count;++i) {
                if(saved && (i>=recorded.size() || dst[i]!=recorded[i])) ++bad;
                for(auto c:v.word(dst[i])) {
                    if(pos>=width || data[pos]!=c) ++delta;
                    ++pos;
                }
            }
            if(pos<width) delta+=width-pos;
            if(saved && count<recorded.size()) bad+=recorded.size()-count;
            const auto leaves=tiles::ceil_div(width,v.grain);
            std::cout<<workers;
            auto field=[](auto x){std::cout<<'\t'<<x;};
            field(width);field(v.grain);field(count);field(2*count);field(rounds);field(ns);
            field(double(stop.cycles-start.cycles)/rounds);field(retired);
            field(width/ns);field((width+2*count)/ns);field(retired/ns);
            field(leaves);field(std::bit_width(leaves-1));field(sum(&T::tiles));field(sum(&T::blocks));
            field(sum(&T::starts));field(sum(&T::lookbehind));field(sum(&T::joins));
            field(sum(&T::triples));field(sum(&T::unresolved));field(nodes);field(ports);
            field(nodes*sizeof(clodtok::Node)+ports*sizeof(clodtok::Path));
            field(cells);field(team.used());field(pos);field(delta);
            field(saved?recorded.size():0);field(bad);
            clodtok::Expansion decoded{std::span(dst).first(count),&v};
            clodtok::Expansion::Directory directory;
            Buffer recovered;
            decoded.apply(directory,recovered);
            bus.begin();
            auto t=tile_cost::Sample::now();
            for(U32 j=0;j<rounds;++j) decoded.apply(directory,recovered);
            auto u=tile_cost::Sample::now();
            auto inverse=bus.end();
            const auto k=std::min(recovered.size(),width);
            U differences=std::max(recovered.size(),width)-k;
            for(Size i=0;i<k;++i) differences+=data[i]!=recovered[i];
            field(map_ns);field(select_ns);
            auto expand=std::chrono::duration<double,std::nano>(u.at-t.at).count()/rounds;
            field(expand);field(directory.device_ns);field(differences);
            for(auto t:{&forward,&inverse}) {
                auto b=t->bw[tile_cost::Traffic::Total];field(b.low);field(b.high);
            }
            field(forward.gpu_active);field(inverse.gpu_active);
            field(count*1e9/ns);field(count*1e9/expand);field((width+2*count)/expand);
            field(sum(&T::crossings));field(sum(&T::resolved));
            std::cout<<std::endl;
            if(width==n) break;
        }
    }
}

}
int main(int argc,char** argv) {
    if(argc<3) {std::cerr<<"field-traffic BOOK SOURCE ...\n";return 2;}
    Vocab v;
    if(!v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    if(argc>=6 && std::string_view(argv[2])=="--sequence") {
        sequence(v,argv[3],argv[4],std::max(1,std::atoi(argv[5])),argc>6?std::atoi(argv[6]):0);
        return 0;
    }
    std::cout<<"input\toperator\tquantity\tvalue\n";
    for(int i=2;i<argc;++i) Meter{argv[i]}.run(v);
}
