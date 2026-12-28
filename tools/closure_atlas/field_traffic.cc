// Track the exact logical objects crossing the field operators. This
// traversal runs separately from the timed pipeline. It observes the
// production layouts, supports and spelling intervals without tracing
// individual machine instructions or claiming physical cache misses.
#define HS_ARCHIVE_TAPE
#include "hs_archive.h"
#include "field_counters.h"
#include "cca/field_wire.h"
#include <bitset>
#include <numeric>
#include <sstream>
#include <string_view>

namespace {
using namespace hs;
using namespace cca::field;
using Size=tiles::Size;
struct Meter {
    const char* name;
    std::ostream& out=std::cout;
    void add(std::string_view group,std::string_view key,U value) const {
        out<<name<<'\t'<<group<<'\t'<<key<<'\t'<<value<<'\n';
    }
    void dictionary(const program::ClosureTable& pub,const Vocab& v) const {
        U n=0,total=0,longest=0,marked=0,body=0,support=0,pairs=0,dp=0;
        const auto entries=tiles::hardware().line/sizeof(v.pairs[0]);
        std::bitset<65536> live;
        pub.visit([&](U,const program::SpanSlice& role) {
            auto size=role.byte_size();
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
        add("projection","digits",graph.closure.total_values());
        add("projection","excess",graph.closure.carry_bytes);
        auto& m=tally.device;
        add("engines","cpu_colour",m.cpu_color);add("engines","ane_colour",m.ane_color);
        add("engines","ane_rows",m.ane_lanes);add("engines","ane_requests",m.ane_calls);
        add("engines","cpu_terms",m.cpu_products);add("engines","gpu_terms",m.gpu_products);
        add("engines","i128_lanes",m.cpu_wide_lanes);add("engines","i64_lanes",m.gpu_lanes);
        add("engines","gpu_requests",m.gpu_calls);
        add("all","retired_bytes",tiles::Team::local().retired());
        add("all","reused_bytes",tiles::Team::local().reused());
        add("all","assigned_page_bytes",tiles::Team::local().used());
        dictionary(graph.closure,v);
    }
};
// A shape-specific ANE saturation curve. Every surface was filled by
// a complete spatial lift from the chosen document. Only the contraction
// is repeated, with its real prebound inputs and outputs.
void spatial(const Vocab& v,const char* path,U32 requests) {
    tape::Mapping input(path);
    program::encode({input.bytes(),&v},{program::Sink::BytesOnly});
    auto& dev=tiles::devices();
    std::vector<Size> planes;
    for(Size i=0;i<dev.ane.depth;++i) {
        auto tile=dev.ane.plane[i].resident_input;
        if(!tile.sizes[0]) continue;
        planes.push_back(i);
    }
    tiles::Team team;
    field_counters::Controller bus;
    std::cout<<"sites\tplanes\trequests\tseconds\tnominal_GFLOP_s\tnonzero_GFLOP_s"
             <<"\tinput_output_GB_s\tsubmit_s_sum\tcontroller_GB_s_low\tcontroller_GB_s_high\n";
    for(Size depth=1;depth<=planes.size();depth=std::min(depth*2,planes.size())) {
        auto& first=team.begin();
        auto* issue=program::zeros<Size>(first.output,depth);
        const auto n=tiles::ceil_div(requests,depth);
        for(Size i=0;i<depth;++i) {
            first.submit(i,[&,i](tiles::Worker& lane){
                for(Size j=0;j<n;++j) {
                    auto plane=dev.ane.plane[planes[i]].resident_input;
                    dev.apply(lane,plane,{}, {tiles::Kernel::Basis,nullptr,planes[i],dev.spatial},
                        [&,i](tiles::Worker&,const tiles::Operation& k){
                            std::atomic_ref<Size>(issue[i]).fetch_add(k.submit_ns,std::memory_order_relaxed);
                        });
                }
            });
        }
        bus.begin();
        auto a=field_counters::Sample::now();
        team.finish();
        auto b=field_counters::Sample::now();
        auto device=bus.end();
        auto bw=device.bw[field_counters::Traffic::Total];
        double s=std::chrono::duration<double>(b.at-a.at).count();
        const double sites=double(n*depth)*dev.spatial*1e-9/s;
        std::cout<<dev.spatial<<'\t'<<depth<<'\t'<<n*depth<<'\t'<<s<<'\t'<<1024*sites<<'\t'
                 <<4*tiles::lift_nonzeros()*sites<<'\t'<<128*sites<<'\t'
                 <<std::accumulate(issue,issue+depth,Size(0))*1e-9<<'\t'<<bw.low<<'\t'<<bw.high<<std::endl;
        if(depth==planes.size()) break;
    }
}

// The GPU reference uses the same signed four-channel MAC as the
// sparse projection. Sweep a periodic support over a power-of-two
// prefix of one released value body, interpreted as packed lanes. This
// measures arithmetic and transport alone. It never produces corpus IDs.
struct Periodic {
    tiles::BufferView x,y;
    Size weights,taps;
    void offer(tiles::Worker& w,U32 remaining) const {
        tiles::devices().apply(w,x,y,{tiles::Kernel::Periodic,nullptr,weights,x.sizes[0]*taps},
            [this,remaining](tiles::Worker& lane,const tiles::Operation&) {
                if(remaining>1) offer(lane,remaining-1);
            });
    }
};
void ridge(const Vocab& v,const char* path,U32 rounds) {
    tape::Mapping input(path);
    auto& graph=program::encode({input.bytes(),&v},{program::Sink::BytesOnly});
    const program::SpanSlice* body=nullptr;
    graph.closure.visit([&](U,const program::SpanSlice& r){
        if(r.kind==SPAN_VALUES && (!body || body->byte_size()<r.byte_size())) body=&r;
    });
    auto ports=tiles::devices().air.depth;
    if(!body || !ports) return;
    tiles::Team team;
    auto& first=team.begin();
    auto& page=team.pages();
    const Size n=std::bit_floor(std::min<Size>(body->byte_size()/8,page.reserved()/(64*ports)));
    if(!n) return;
    auto* data=first.output.array<U64>(n);
    body->bytes([&](auto x) {
        Size index=x.rank-body->wire_offset;
        if(index<n*8) tiles::copy_bytes(reinterpret_cast<U8*>(data)+index,x.items.data(),
                                        std::min(n*8-index,x.items.size()));
    });
    auto x=tiles::borrow(page,data,n,4,2);
    auto* requests=first.output.array<Periodic>(ports);
    program::Geometry g{};
    for(Size i=0;i<ports;++i) {
        auto* dest=first.output.array<U64>(4*n);
        requests[i].x=x;
        requests[i].y=tiles::strided(0,tiles::byte_offset(page,dest),n,4,8,8*n);
    }
    field_counters::Controller bus;
    std::cout<<"rows\tstreams\ttaps\trepeats\telapsed_s\tlogical_GB_s\tsigned_Gop_s"
             <<"\tlogical_ops_B\tcontroller_GB_s_low\tcontroller_GB_s_high\tgpu_active\tgpu_top\n";
    for(U32 k=1;k<=512;k*=2) {
        auto* w=g.sample(first.output,nullptr,k,false)->coefficient;
        for(Size i=0;i<ports;++i) {
            requests[i].weights=tiles::byte_offset(page,w);
            requests[i].taps=k;
        }
        auto stream=[&](U32 count) {
            for(Size i=0;i<ports;++i)
                first.submit(i,[&,i,count](tiles::Worker& p){requests[i].offer(p,count);});
            team.finish();
        };
        if(k==1) stream(1);
        auto count=U32(tiles::ceil_div(rounds,std::max(1u,k/16)));
        bus.begin();
        auto a=field_counters::Sample::now();
        stream(count);
        auto b=field_counters::Sample::now();
        auto device=bus.end();
        auto bw=device.bw[field_counters::Traffic::Total];
        double s=std::chrono::duration<double>(b.at-a.at).count();
        double work=double(ports)*count*8*n*k, volume=double(ports)*count*(40*n+8*k);
        std::cout<<n<<'\t'<<ports<<'\t'<<k<<'\t'<<count<<'\t'<<s<<'\t'<<volume/s*1e-9
                 <<'\t'<<work/s*1e-9<<'\t'<<work/volume<<'\t'<<bw.low<<'\t'<<bw.high
                 <<'\t'<<device.gpu_active<<'\t'<<device.gpu_top<<std::endl;
    }
}

// One real value interval, including every interior physical boundary.
// The source mapping, interval acquisition, observation counters and
// byte-for-byte comparisons are outside the timed production operation.
void sequence(const Vocab& v,const char* path,const char* reference,U32 rounds,
              Size requested=0) {
    tape::Mapping input(path);
    auto& graph=program::encode({input.bytes(),&v},{program::Sink::BytesOnly});
    const program::SpanSlice* longest=nullptr;
    graph.closure.visit([&](U,const program::SpanSlice& r){
        if(r.kind==SPAN_VALUES && (!longest || longest->byte_size()<r.byte_size())) longest=&r;
    });
    if(!longest) return;
    const auto n=longest->byte_size();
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
    field_counters::Controller bus;
    const Size mib=1u<<20;
    std::cout<<"workers\tbytes\tgrain\tids\toutput_bytes\titerations\tns\tcycles\tinstructions"
        "\tinput_GBs\tendpoint_GBs\tGIPS\tleaf_tiles\ttree_levels\tlocal_evaluations\tword_evaluations"
        "\tstart_evaluations\thalo_starts\tjoins\tstate_triples\tcomplex_words\tpermanent_nodes"
        "\tpermanent_cells\tpermanent_bytes\tmax_local_cells_computed\tpage_bytes"
        "\tdecoded_bytes\tbyte_differences\treference_ids\tid_differences\tair_match_ns\tair_select_ns\texpand_ns\tair_expand_ns\texpand_differences"
        "\tencode_controller_GBs_low\tencode_controller_GBs_high\texpand_controller_GBs_low\texpand_controller_GBs_high"
        "\tencode_gpu_active\texpand_gpu_active\tencode_tokens_s\texpand_tokens_s\texpand_endpoint_GBs\tcrossings\tresolved_crossings\tcomponents\tpair_products\treused_products\tair_closed_eliminations\tair_physical_leaves\tair_proven_products\n";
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
            auto start=field_counters::Sample::now();
            for(U32 i=0;i<rounds;++i) run(nullptr);
            auto stop=field_counters::Sample::now();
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
            auto t=field_counters::Sample::now();
            for(U32 j=0;j<rounds;++j) decoded.apply(directory,recovered);
            auto u=field_counters::Sample::now();
            auto inverse=bus.end();
            const auto k=std::min(recovered.size(),width);
            U differences=std::max(recovered.size(),width)-k;
            for(Size i=0;i<k;++i) differences+=data[i]!=recovered[i];
            field(map_ns);field(select_ns);
            auto expand=std::chrono::duration<double,std::nano>(u.at-t.at).count()/rounds;
            field(expand);field(directory.device_ns);field(differences);
            for(auto t:{&forward,&inverse}) {
                auto b=t->bw[field_counters::Traffic::Total];field(b.low);field(b.high);
            }
            field(forward.gpu_active);field(inverse.gpu_active);
            field(count*1e9/ns);field(count*1e9/expand);field((width+2*count)/expand);
            field(sum(&T::crossings));field(sum(&T::resolved));
            field(sum(&T::components));field(sum(&T::paired));field(sum(&T::reused));field(sum(&T::pruned));
            field(sum(&T::air_leaves));field(sum(&T::contracted));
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
    if(argc>=5 && std::string_view(argv[2])=="--spatial") {
        spatial(v,argv[3],std::max(1,std::atoi(argv[4])));
        return 0;
    }
    if(argc>=5 && std::string_view(argv[2])=="--ridge") {
        ridge(v,argv[3],std::max(1,std::atoi(argv[4])));
        return 0;
    }
    if(argc>=6 && std::string_view(argv[2])=="--sequence") {
        sequence(v,argv[3],argv[4],std::max(1,std::atoi(argv[5])),argc>6?std::atoi(argv[6]):0);
        return 0;
    }
    std::cout<<"input\toperator\tquantity\tvalue\n";
    const tiles::Size count=tiles::Size(argc-2);
    if(count==1) {Meter{argv[2]}.run(v);return 0;}
    std::vector<std::string> lines(count);
    tiles::Requests pool(std::min<tiles::Size>(count,tiles::hardware().workers));
    pool.prepare(count,[&](size_t idx) {
        std::ostringstream buf;
        Meter{argv[idx+2],buf}.run(v);
        lines[idx]=std::move(buf).str();
    }).finish();
    for(const auto& s:lines) std::cout<<s;
}
