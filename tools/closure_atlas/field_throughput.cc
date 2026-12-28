// One measurement spans first descriptor read to published dictionary
// views. The optional reference mode includes comparisons in that period.
#define HS_ARCHIVE_TAPE
#include "hs_archive.h"
#include "cca/field_program.h"
#include "field_counters.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/resource.h>

namespace {
using namespace hs;
namespace pipe=cca::field::program;
using U=U64;
using std::invalid_argument;
using Timer=std::chrono::steady_clock;
using Stamp=field_counters::Sample;
double ms(Timer::time_point a,Timer::time_point b) {return std::chrono::duration<double,std::milli>(b-a).count();}
double ms(Stamp a,Stamp b) {return ms(a.at,b.at);}

// Only the evaluation harness requests a reference recording. Size a
// caller-owned destination before entering the producer. All six choices
// are sinks of the same entry point.
struct Output {
    std::optional<ActionViews> live;
    Buffer wire;
    IDs ids,scopes;
    pipe::Sink sink;
    Output(std::string_view mode,const Vocab& book,std::span<const U16> saved) {
        using S=pipe::Sink;
        if(mode=="ids") sink={S::DictionaryIDs};
        else if(mode=="bytes") sink={S::BytesOnly};
        else if(mode=="paired") sink={S::Replay};
        else if(mode=="window") sink={S::TrainingWindow,&live.emplace()};
        else if(mode=="id-dst" && !saved.empty()) {
            ids.resize(saved.size());scopes.resize(ids.size());
            sink={S::IDDestination,nullptr,{},ids,scopes};
        } else if(mode=="byte-dst" && !saved.empty()) {
            size_t n=0;
            for(auto id:saved) n+=book.word(id).size();
            wire.resize(n);
            sink={S::ByteDestination,nullptr,wire};
        } else throw invalid_argument("unknown sink or no reference extent for destination");
    }
};

struct Cost {
    Stamp start,read,done;
    U source,indices,displays,quads,changes,products,terms,wire,ids,reference,errors;
    U wire_errors,first,wire_first,working,packets;
    U retired,reused;
    U ids_read,bytes_read,scopes_read,scope_errors,pair_errors,mask_errors,coverage_errors;
    U expanded,expansion_errors,affected_roles,changed_roles;
    tiles::RunStats device;
    U representatives=0,mapped=0,placed=0,match_ns=0,select_ns=0,bit_tiles=0;
    void print(std::ostream& out) const {
        for(auto v:{source,indices,displays,quads,changes,products,terms,wire,ids,reference,errors,
                    wire_errors,first,wire_first,working,packets}) out<<'\t'<<v;
        out<<'\t'<<ms(start,read)<<'\t'<<ms(read,done)
           <<'\t'<<done.cycles-read.cycles<<'\t'<<done.instructions-read.instructions;
        const auto& d=device;
        for(U v:{d.cpu_color,d.ane_color,d.ane_calls,d.ane_lanes,d.ane_ns,d.cpu_products,
                 d.cpu_wide_lanes,d.gpu_products,d.gpu_lanes,d.gpu_calls,d.gpu_ns,retired,reused,
                 ids_read,bytes_read,scopes_read,scope_errors,pair_errors,mask_errors,coverage_errors,expanded,expansion_errors,affected_roles,changed_roles,mapped,placed,match_ns,select_ns,bit_tiles,d.air_color,d.ane_submit_ns,d.q32_slots,d.q32_rows,d.q32_inputs,d.q32_outputs,representatives}) out<<'\t'<<v;
    }
    void compare(const pipe::ClosureTable& pub,const Vocab& v,Output& out,std::span<const U16> saved) {
        using S=pipe::Sink;
        reference=saved.size();
        const auto delta=[](U a,U b){return a>b?a-b:b-a;};
        if(out.sink.spelling()) {
            errors=delta(ids,reference);
            first=std::min(ids,reference);
            auto check=[&](U i,std::span<const U16> part) {
                coverage_errors+=delta(i,ids_read);
                ids_read+=part.size();
                for(auto id:part) {
                    if(i>=reference) break;
                    if(id!=saved[i]) {first=std::min(first,i);++errors;}
                    ++i;
                }
            };
            if(out.live || out.sink.kind==S::IDDestination) {
                if(out.live) {
                    const auto prompt=tape::Entry::release(pub,.5,true);
                    const auto cut=tape::Entry::release(pub,.5,false);
                    tape::Window window(std::move(*out.live),ids,source,prompt);
                    auto size=std::max<U>(1,tiles::hardware().l1/(4*sizeof(U16)+sizeof(float)));
                    if(ids==saved.size()) {
                        WindowMetric metric;
                        auto cursor=std::span<const U16>(saved);
                        metric.observe(window,v,size,{0,cut,prompt},wire,[&](auto dst){
                            std::copy_n(cursor.begin(),dst.size(),dst.begin());
                            cursor=cursor.subspan(dst.size());
                        });
                        ids_read=metric.ids;scopes_read=window.pairs;first=metric.prefix;
                        errors+=metric.x+metric.last;
                        scope_errors=metric.scope;pair_errors=metric.y;mask_errors=metric.mask;
                        coverage_errors+=metric.cut+metric.wire;
                    }
                } else {
                    check(0,out.ids);
                    IDTransducer reader(&v,false);
                    reader.push_spans(out.ids,[&](U first,U n,U16 key,U,bool) {
                        for(U i=first;i<first+n;++i) scope_errors+=key!=out.scopes[i];
                        scopes_read+=n;
                    });
                }
            } else pub.ids([&](auto z){check(z.rank,z.items);});
            coverage_errors+=delta(ids_read,ids);
        }
        if(!out.sink.keep_wire() && out.sink.kind!=S::ByteDestination) return;
        U k=0;
        Bytes pending;
        wire_first=wire;
        auto check=[&](U rank,Bytes b) {
            coverage_errors+=delta(rank,bytes_read);
            for(auto c:b) {
                if(pending.empty() && k<reference) pending=v.word(saved[k++]);
                if(pending.empty() || c!=pending[0]) {wire_first=std::min(wire_first,bytes_read);++wire_errors;}
                if(!pending.empty()) pending=pending.subspan(1);
                ++bytes_read;
            }
        };
        if(out.sink.kind==S::ByteDestination) check(0,out.wire);
        else if(out.sink.kind==S::Replay) {
            pub.visit([&](U layer,const pipe::SpanSlice& r) {
                const auto actual=r.words.encoded;
                const auto ref_lo=k;
                const auto before=expansion_errors;
                // The literal reference expansion above remains independent.
                // The bytes here came from the scheduled dictionary inverse.
                auto rest=r.decoded;
                expanded+=rest.size();
                r.bytes([&](auto z) {
                    check(z.rank,z.items);
                    const auto n=std::min(z.items.size(),rest.size());
                    expansion_errors+=z.items.size()-n;
                    for(size_t i=0;i<n;++i) expansion_errors+=z.items[i]!=rest[i];
                    rest=rest.subspan(n);
                });
                expansion_errors+=rest.size();
                affected_roles+=before!=expansion_errors;
                auto ref=std::span<const U16>(saved).subspan(ref_lo,k-ref_lo);
                auto first=std::mismatch(actual.begin(),actual.end(),ref.begin(),ref.end());
                const U j=first.first-actual.begin();
                if(j==actual.size() && j==ref.size()) return;
                ++changed_roles;
                if(changed_roles>1) return;
                std::ostringstream s;
                s<<"role "<<layer<<' '<<U(r.kind)<<" starting at "<<r.wire_offset
                    <<" width "<<r.byte_size()<<" actions "<<actual.size()<<'/'<<ref.size()
                    <<" first at "<<j<<" altered bytes "<<expansion_errors-before;
                U byte=0;
                for(auto id:ref.first(j)) byte+=v.word(id).size();
                s<<" byte "<<byte<<" block offset "<<byte%v.grain<<" lane "<<byte%64;
                for(auto t:{ref,actual}) {
                    s<<'\n';
                    for(U i=j>8?j-8:0;i<std::min<U>(t.size(),j+10);++i) {
                        if(i==j) s<<" |";
                        s<<" "<<t[i]<<"[";
                        for(U b:v.word(t[i])) s<<std::setfill('0')<<std::hex<<std::setw(2)<<b;
                        s<<std::dec<<"]";
                    }
                }
                s<<'\n';std::cerr<<s.str();
            });
        } else pub.bytes([&](auto z){check(z.rank,z.items);});
        coverage_errors+=delta(bytes_read,wire);
        wire_errors+=pending.size();
        while(k<reference) wire_errors+=v.word(saved[k++]).size();
    }
};
struct Active {
    std::span<const U16> saved;
    tiles::Bytes raw;
    std::optional<Output> output;
    const pipe::Graph* graph;
    void issue(tiles::Team& team,Cost& c,const Vocab& v,tiles::Bytes bytes,
               std::span<const U16> ref,std::string_view mode) {
        saved=ref;
        output.emplace(mode,v,saved);
        c={};
        c.start=Stamp::now();
        raw=bytes;
        c.read=c.start;
        graph=&pipe::issue({raw,&v},output->sink,team);
    }
};
void observe(Cost& c,const Vocab& v,tiles::Team& workers,Active& active,bool verify) {
    const auto& graph=*active.graph;
    c.done=Stamp::now();
    c.source=active.raw.size();
    c.indices=graph.source.indices;
    c.displays=4*U(graph.source.width)*graph.source.height*graph.source.size;
    auto metrics=graph.report();
    c.device=metrics.device;
    c.quads=metrics.lifted;
    c.representatives=metrics.representatives;
    c.changes=metrics.changes;
    c.products=metrics.products;
    c.packets=metrics.packets;
    const auto& p=graph.closure;
    c.terms=p.total_values();
    c.wire=p.wire_bytes;c.ids=p.id_count;
    p.visit([&](U,const pipe::SpanSlice& r){
        if(auto* t=r.words.grid) {
            c.bit_tiles+=tiles::ceil_div(t->size,64);
            if(t->map_ns) c.mapped+=t->size;
            if(t->store_ns) c.placed+=t->words;
            c.match_ns+=t->map_ns;
            c.select_ns+=t->store_ns;
        }
    });
    c.working=workers.used();
    c.retired=workers.retired();c.reused=workers.reused();
    if(verify) c.compare(p,v,*active.output,active.saved);
}
double cpu() {
    rusage u{}; getrusage(RUSAGE_SELF,&u);
    return u.ru_utime.tv_sec+u.ru_stime.tv_sec+(u.ru_utime.tv_usec+u.ru_stime.tv_usec)/1e6;
}

struct Run {
    Vocab v;
    std::vector<std::string> names;
    fs::path tapes;
    std::string_view mode;
    std::vector<Cost> results;
    tiles::Requests requests;
    std::unique_ptr<Active[]> active;
    std::vector<tape::Mapping> source;
    std::vector<IDs> saved;
    field_counters::Controller bus;
    Timer::time_point cold,acquisition;
    double mapped,before;
    Stamp start;

    explicit Run(size_t depth):requests(depth),active(new Active[requests.capacity()]) {}
    static void check(std::exception_ptr failure) {
        if(failure) try {std::rethrow_exception(failure);}
        catch(const std::exception& e) {std::cerr<<e.what()<<'\n';std::exit(1);}
    }
    void admit() {
        mapped=ms(acquisition,Timer::now());
        bus.begin();
        before=cpu();
        start=Stamp::now();
        // The list can wrap while older requests still occupy their
        // pages. No drain or output formatting between wraps.
        requests.feed(results.size(),[this](tiles::Team& team,size_t slot,size_t j) {
            const auto doc=j%names.size();
            const std::span<const U16> ref=tapes=="-"?std::span<const U16>{}:std::span<const U16>(saved[doc]);
            active[slot].issue(team,results[j],v,source[doc].bytes(),ref,mode);
        },[this](tiles::Team& team,size_t slot,size_t j,std::exception_ptr failure) {
            if(failure) std::rethrow_exception(failure);
            observe(results[j],v,team,active[slot],tapes!="-");
        }).notify([this](std::exception_ptr error) {
            check(error);
            report();
            std::exit(0);
        });
    }
    void report() {
        const auto stop=Stamp::now();
        const double wall=ms(start,stop)/1000,used=cpu()-before;
        auto traffic=bus.end();
        U tokens=0,input=0,wire=0,quads=0,classes=0;
        tiles::RunStats d;
        for(auto& r:results) {d+=r.device;tokens+=r.ids;input+=r.source;wire+=r.wire;quads+=r.quads;classes+=r.representatives;}
        std::cerr<<std::setprecision(12);
        auto field=[](std::string_view name,auto value){std::cerr<<name<<'\t'<<value<<'\n';};
        field("mode",tapes=="-"?"stream":"stream_with_reference_comparison");
        field("document_count",results.size());field("distinct_list_entries",names.size());
        field("workspace_pool_bytes",requests.reserved());field("workspace_peak_bytes",requests.peak());
        field("page_sets",requests.capacity());field("request_workers",requests.width());
        auto& air=tiles::devices().air;
        field("air_streams",air.depth);field("ane_surfaces",tiles::devices().ane.depth);
        field("ane_prefix_surfaces",tiles::devices().prefix.depth);
        field("ane_prefix_columns",tiles::devices().pool.columns);
        field("ane_width_ids",tiles::devices().pool.capacity({tiles::Kernel::Measure}));
        U commands=0,operations=0,mixed=0,live=0,gpu=0,shared=0;
        for(size_t i=0;i<air.depth;++i) {
            commands+=air.plane[i].commands;
            operations+=air.plane[i].operations;
            mixed+=air.plane[i].mixed;live+=air.plane[i].active_ns;
            gpu+=air.plane[i].gpu_ns;shared+=air.plane[i].mixed_ns;
        }
        field("air_commands",commands);field("air_operations",operations);
        U edges=0,boundaries=0;
        for(auto* fleet:{&air,&tiles::devices().prefix}) for(size_t i=0;i<fleet->depth;++i) {
            edges+=fleet->plane[i].edges;boundaries+=fleet->plane[i].boundaries;
        }
        field("air_dependent_dispatches",edges);field("air_dependency_boundaries",boundaries);
        field("air_mixed_commands",mixed);field("air_mean_outstanding",live*1e-9/wall);
        field("air_gpu_s_sum",gpu*1e-9);field("air_mixed_gpu_s_sum",shared*1e-9);
        if(commands) {
            field("air_issue_to_finish_us",live*1e-3/commands);
            field("air_dispatch_gpu_us",gpu*1e-3/commands);
        }
        field("ane_sites_per_surface",tiles::devices().spatial);
        tiles::devices().pool.report(field);
        field("air_strip_bytes",cca::clodtok::Sequence::band(v.grain)*v.grain);
        field("acquisition_and_binding_ms",mapped);
        const double total=ms(cold,stop.at)/1000;
        field("cold_elapsed_s",total);field("cold_tokens_s",tokens/total);
        field("elapsed_s",wall);field("cpu_core_seconds",used);field("mean_cpu_cores",used/wall);
        field("cpu_instructions_s",(stop.instructions-start.instructions)/wall);
        field("input_bytes",input);field("ccc_bytes",wire);field("tokens",tokens);
        field("tokens_s",tokens/wall);field("input_GB_s",input/wall*1e-9);
        field("ccc_GB_s",wire/wall*1e-9);field("id_GB_s",2*tokens/wall*1e-9);
        field("cpu_cycles_s",(stop.cycles-start.cycles)/wall);
        if(tokens) {
            field("cpu_instructions_token",double(stop.instructions-start.instructions)/tokens);
            field("cpu_cycles_token",double(stop.cycles-start.cycles)/tokens);
        }
        traffic.report(field);
        // Two endpoint vectors, 16 inputs and 16 outputs. Report the
        // complete dense instruction convention and the nonzero terms
        // independently. An endpoint in either direction uses fp16.
        const auto plane_flops=2.*2*16*16*d.ane_lanes/wall;
        const auto interface_gbs=2.*2*16*2*d.ane_lanes/wall*1e-9;
        field_counters::Roof::profile().report(field,traffic,plane_flops,interface_gbs,tokens/wall);
        field("spatial_quads",quads);field("spatial_evaluations",classes);
        field("cpu_basis_sites",d.cpu_color);field("air_basis_sites",d.air_color);
        field("ane_basis_sites",d.ane_color);field("ane_plane_sites",d.ane_lanes);
        field("air_projection_requests",d.gpu_calls);
        field("air_projection_only_gpu_s_sum",d.gpu_ns*1e-9);
        field("ane_requests",d.ane_calls);field("ane_submit_s_sum",d.ane_submit_ns*1e-9);
        field("ane_chain_s_sum",d.ane_ns*1e-9);
        field("ane_mean_chains",d.ane_ns*1e-9/wall);
        if(d.ane_calls) {
            const auto per=1e-3/d.ane_calls;
            field("spatial_gather_gpu_us",d.gather_ns*per);
            field("spatial_issue_to_ready_us",d.ready_ns*per);
            field("spatial_ready_to_submit_us",d.queue_ns*per);
            field("spatial_submit_host_us",d.ane_submit_ns*per);
            field("spatial_submit_to_reply_us",d.reply_ns*per);
            field("spatial_reply_to_finish_us",(double(d.ane_ns)-d.ready_ns-d.queue_ns-d.reply_ns)*per);
            field("spatial_scatter_gpu_us",d.scatter_ns*per);
            field("spatial_chain_us",d.ane_ns*per);
            field("spatial_issue_interval_us",wall*1e6/d.ane_calls);
        }
        field("ane_requests_s",d.ane_calls/wall);
        field("ane_basis_sites_s",d.ane_color/wall);
        field("ane_surface_fill",d.ane_lanes?double(d.ane_color)/d.ane_lanes:0.);
        field("ane_fraction_of_sites",classes?double(d.ane_color)/classes:0.);
        field("spatial_evaluations_s",classes/wall);
        field("q32_rectangular_slots",d.q32_slots);
        field("air_q32_occupancy",d.q32_slots?double(d.gpu_lanes)/d.q32_slots:0.);
        field("air_q32_intops_s",2*d.gpu_lanes/wall);
        field("isolated_rows",d.identity_rows);
        field("air_q32_rows",d.q32_rows);
        auto extent=d.q32_inputs+d.q32_outputs;
        field("air_q32_logical_bytes",extent);
        field_counters::Roof::profile().integer(field,2*d.gpu_lanes,extent,wall,tokens/wall);
        field("active_q32_intops_s",2*(d.gpu_lanes+d.cpu_wide_lanes)/wall);
        field("ane_basis_interface_GB_s",interface_gbs);
        field("ane_conv_nonzero_flops_s",4.*tiles::lift_nonzeros()*d.ane_color/wall);
        field("ane_conv_active_flops_s",4.*16*16*d.ane_color/wall);
        field("ane_conv_plane_flops_s",plane_flops);
        // The rank surface has the same physical pitch in channels and
        // the same fp16 interface as the spatial surface. A triangular
        // matrix has 136 nonzero weights. Charge every issued plane,
        // including explicitly unused columns, once for its traffic.
        const auto prefix=tiles::devices().pool.contractions();
        const auto columns=prefix.issued+2*d.ane_lanes;
        const auto live_columns=prefix.occupied+2*d.ane_color;
        const auto nonzero=4.*tiles::lift_nonzeros()*d.ane_color+2.*136*prefix.occupied;
        field("ane_prefix_columns_occupied",prefix.occupied);
        field("ane_prefix_columns_issued",prefix.issued);
        field("ane_prefix_interface_GB_s",64.*prefix.issued/wall*1e-9);
        field("ane_prefix_active_flops_s",512.*prefix.occupied/wall);
        field("ane_prefix_nonzero_flops_s",272.*prefix.occupied/wall);
        field("ane_total_issued_flops_s",512.*columns/wall);
        field("ane_total_active_flops_s",512.*live_columns/wall);
        field("ane_total_nonzero_flops_s",nonzero/wall);
        field("ane_total_interface_GB_s",64.*columns/wall*1e-9);
        if(columns) {
            field("ane_total_fill",double(live_columns)/columns);
            field("ane_total_active_FLOP_B",8.*live_columns/columns);
            field("ane_total_nonzero_FLOP_B",nonzero/(64.*columns));
            const auto roof=field_counters::Roof::profile();
            if(roof.ane_bw>0 && roof.ane_t>0) {
                const double bound=std::min(roof.ane_t*1000.,8.*roof.ane_bw);
                field("ane_total_GFlop_s_roof",bound);
                field("ane_total_plane_roof_fraction",512.e-9*columns/(wall*bound));
                field("ane_total_active_fraction_of_plane_roof",512.e-9*live_columns/(wall*bound));
            }
        }
        for(size_t j=0;j<results.size();++j) {
            std::cout<<j/names.size()<<'\t'<<names[j%names.size()];
            results[j].print(std::cout);
            std::cout<<'\n';
        }
    }
    void run(U rounds) {
        results.resize(names.size()*rounds);
        source.resize(names.size());
        if(tapes!="-") saved.resize(names.size());
        acquisition=Timer::now();
        requests.prepare(names.size(),[this](size_t j) {
            source[j].open(names[j]);
            source[j].prefetch();
            if(tapes!="-") saved[j]=recover(tapes/(names[j]+".u16.zst"));
        }).notify([this](std::exception_ptr error){check(error);admit();});
    }
};
}
int main(int argc,char** argv) {
    if (argc!=6 && argc!=7) {
        std::cerr<<"field-throughput BOOK ROSTER DOCUMENT_WORKERS ROUNDS TAPE_ROOT|- [paired|bytes|ids|window|id-dst|byte-dst]\n";
        return 2;
    }
    auto setup=Timer::now();
    auto& engines=tiles::devices();
    std::cerr<<"gpu_slots\t"<<engines.air.depth<<"\tane_slots\t"<<engines.ane.depth
             <<"\tstartup_ms\t"<<ms(setup,Timer::now())<<'\n';
    static Run run(std::stoull(argv[3]));
    run.cold=setup;
    if(!run.v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    std::ifstream roster(argv[2]);
    auto& names=run.names;
    std::string line;
    while(std::getline(roster,line)) if (!line.empty()) names.push_back("pack/"+line);
    if(names.empty()) throw invalid_argument("no input files");
    run.tapes=argv[5];
    run.mode=argc==7?argv[6]:run.tapes=="-"?"ids":"paired";
    std::cerr<<"sink\t"<<run.mode<<'\n';
    std::cout<<"round\tpath\tgif_bytes\tindices\tbgra_bytes\tquads\tevents\tq32_terms\tcoefficients"
      "\tccc_bytes\tids\treference_ids\tunequal_ids\tunequal_bytes\tid_match_prefix\tbyte_match_prefix"
      "\tworkspace\tpackets\tread_ms\tencode_ms\tcycles\tinstructions"
      "\tcpu_colour\tane_colour\tane_calls\tane_capacity\tane_ns\tcpu_terms\tcpu_i128_lanes"
      "\tgpu_terms\tgpu_i64_lanes\tgpu_calls\tgpu_ns\tretired_bytes\treused_bytes"
      "\tids_read\tbytes_read\tscopes_read\tunequal_scopes\tunequal_targets\tunequal_masks\trank_errors\texpanded_bytes\texpansion_errors\troles_with_changed_bytes\troles_with_changed_ids\tair_map_bytes\tair_selected_ids\tmap_ns\tselect_ns\tpacked_words\tair_colour\tane_submit_ns\tq32_rectangular_slots\tq32_rows\tq32_inputs\tq32_results\tlift_evaluations\n"
      <<std::fixed<<std::setprecision(6);
    run.run(std::stoull(argv[4]));
#ifdef __APPLE__
    dispatch_main();
#endif
}
