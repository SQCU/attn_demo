// One measurement spans first descriptor read to published dictionary
// views. Input acquisition and exact comparisons are outside that period.
#include "homestuck_tape.h"
#include "cca/field_program.h"
#include "tile_cost.h"
#include <chrono>
#include <iomanip>
#include <sys/resource.h>

namespace {
using namespace hs;
namespace pipe=cca::field::program;
using U=U64;
using std::invalid_argument;
using Timer=std::chrono::steady_clock;
using Stamp=tile_cost::Sample;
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
        else if(mode=="paired") sink={S::Paired};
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
    tiles::RunStats device;
    void print(std::ostream& out) const {
        for(auto v:{source,indices,displays,quads,changes,products,terms,wire,ids,reference,errors,
                    wire_errors,first,wire_first,working,packets}) out<<'\t'<<v;
        out<<'\t'<<ms(start,read)<<'\t'<<ms(read,done)
           <<'\t'<<done.cycles-read.cycles<<'\t'<<done.instructions-read.instructions;
        const auto& d=device;
        for(U v:{d.cpu_color,d.ane_color,d.ane_calls,d.ane_lanes,d.ane_ns,d.cpu_products,
                 d.cpu_fma_lanes,d.gpu_products,d.gpu_lanes,d.gpu_calls,d.gpu_ns,retired,reused,
                 ids_read,bytes_read,scopes_read,scope_errors,pair_errors,mask_errors,coverage_errors}) out<<'\t'<<v;
    }
    void compare(const pipe::Publication& pub,const Vocab& v,Output& out,const IDs& saved) {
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
                    for(size_t i=0;i<out.ids.size();++i) {
                        scope_errors+=reader.current_scope_u16()!=out.scopes[i];
                        ++scopes_read;
                        reader.push_id(out.ids[i]);
                    }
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
        else pub.bytes([&](auto z){check(z.rank,z.items);});
        coverage_errors+=delta(bytes_read,wire);
        wire_errors+=pending.size();
        while(k<reference) wire_errors+=v.word(saved[k++]).size();
    }
};
Cost observe(const Vocab& v,const std::string& path,const fs::path& tapes,std::string_view mode) {
    Cost c{};
    auto& workers=tiles::Team::local();
    IDs saved;
    if(tapes!="-") saved=recover(tapes/(path+".u16.zst"));
    Output output(mode,v,saved);
    c.start=Stamp::now();
    tape::Mapping input(path);
    input.prefetch();
    auto raw=input.bytes();
    c.read=Stamp::now();
    const auto& graph=pipe::encode({raw,&v},output.sink,workers);
    c.done=Stamp::now();
    c.source=raw.size();
    c.indices=graph.source.indices;
    c.displays=4*U(graph.source.width)*graph.source.height*graph.source.size;
    auto metrics=graph.report();
    c.device=metrics.device;
    c.quads=metrics.lifted;
    c.changes=metrics.changes;
    c.products=metrics.products;
    c.packets=metrics.packets;
    const auto& p=graph.publication;
    for(U i=0;i<p.n;++i) c.terms+=p.layer[i].values;
    c.wire=p.wire_bytes;c.ids=p.id_count;
    c.working=workers.used();
    c.retired=workers.retired();c.reused=workers.reused();
    if(tapes!="-") c.compare(p,v,output,saved);
    return c;
}
double cpu() {
    rusage u{}; getrusage(RUSAGE_SELF,&u);
    return u.ru_utime.tv_sec+u.ru_stime.tv_sec+(u.ru_utime.tv_usec+u.ru_stime.tv_usec)/1e6;
}
}
int main(int argc,char** argv) {
    if (argc!=6 && argc!=7) {
        std::cerr<<"field-throughput BOOK ROSTER DOCUMENT_WORKERS ROUNDS TAPE_ROOT|- [paired|bytes|ids|window|id-dst|byte-dst]\n";
        return 2;
    }
    auto setup=Timer::now();
    auto& engines=tiles::devices();
    std::cerr<<"gpu_slots\t"<<engines.projection_count<<"\tane_slots\t"<<engines.color_count
             <<"\tstartup_ms\t"<<ms(setup,Timer::now())<<'\n';
    Vocab v;
    if(!v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    std::ifstream input(argv[2]);
    std::vector<std::string> names;
    std::string line;
    while(std::getline(input,line)) if (!line.empty()) names.push_back("pack/"+line);
    if(names.empty()) throw invalid_argument("no input files");
    const U workers=std::stoull(argv[3]),rounds=std::stoull(argv[4]);
    const fs::path tapes=argv[5];
    const std::string_view mode=argc==7?argv[6]:tapes=="-"?"ids":"paired";
    std::cerr<<"sink\t"<<mode<<'\n';
    std::cout<<"round\tpath\tgif_bytes\tindices\tbgra_bytes\tquads\tevents\tq32_terms\tcoefficients"
      "\tccc_bytes\tids\treference_ids\tunequal_ids\tunequal_bytes\tid_match_prefix\tbyte_match_prefix"
      "\tworkspace\tpackets\tread_ms\tencode_ms\tcycles\tinstructions"
      "\tcpu_colour\tane_colour\tane_calls\tane_capacity\tane_ns\tcpu_terms\tcpu_fp64_lanes"
      "\tgpu_terms\tgpu_i64_lanes\tgpu_calls\tgpu_ns\tretired_bytes\treused_bytes"
      "\tids_read\tbytes_read\tscopes_read\tunequal_scopes\tunequal_targets\tunequal_masks\trank_errors\n"
      <<std::fixed<<std::setprecision(6);
    std::vector<Cost> results(names.size());
    tiles::Requests requests(workers);
    for(U round=0;round<rounds;++round) {
        const double before=cpu();
        const auto start=Timer::now();
        requests.map(names.size(),[&](size_t j) {
            results[j]=observe(v,names[j],tapes,mode);
        });
        const double wall=ms(start,Timer::now())/1000,used=cpu()-before;
        std::cerr<<round<<'\t'<<names.size()<<'\t'<<wall<<'\t'<<used<<'\t'<<used/wall<<'\n';
        for(size_t i=0;i<names.size();++i) {
            std::cout<<round<<'\t'<<names[i];
            results[i].print(std::cout);
            std::cout<<'\n';
        }
        std::cout.flush();
    }
}
