// Stage costs and exact action distance for the native GIF -> field ->
// ccctok -> clodtok pipeline. File reads and comparison to stored tapes
// are outside the encoder interval. No training or model timings.
#include "homestuck_tape.h"
#include "tile_cost.h"
#include "cca/gif_field.h"
#include <atomic>
#include <chrono>
#include <iomanip>
#include <mutex>
#include <thread>
#include <sys/resource.h>
#if __has_include("cca/tile.h")
#include "cca/tile.h"
#endif

namespace {
using namespace hs;
using namespace cca::field;
using Timer=std::chrono::steady_clock;
using Stamp=tile_cost::Sample;

double ms(Timer::time_point a,Timer::time_point b) {return std::chrono::duration<double,std::milli>(b-a).count();}
double ms(Stamp a,Stamp b) {return ms(a.at,b.at);}
struct Cost {
    Stamp start,after_read,after_source,after_time,after_write,after_parse,after_ids;
    U source=0,indices=0,displays=0,events=0,quads=0,mac=0,terms=0,wire=0,ids=0;
    U live=0,peak=0,claims=0,reference=0,errors=0;
    void print(std::ostream& out) const {
        for(auto v:{source,indices,displays,quads,events,mac,terms,wire,ids,reference,errors,live,peak,claims})
            out<<'\t'<<v;
        out<<'\t'<<ms(start,after_read)<<'\t'<<ms(after_read,after_source)
           <<'\t'<<ms(after_source,after_time)<<'\t'<<ms(after_time,after_write)
           <<'\t'<<ms(after_write,after_parse)<<'\t'<<ms(after_parse,after_ids)
           <<'\t'<<ms(after_read,after_ids);
        auto prev=after_read;
        for (auto now:{after_source,after_time,after_write,after_parse,after_ids}) {
            out<<'\t'<<now.cycles-prev.cycles<<'\t'<<now.instructions-prev.instructions;
            prev=now;
        }
        out<<'\t'<<after_ids.cycles-after_read.cycles<<'\t'<<after_ids.instructions-after_read.instructions;
    }
};
Cost observe(const Vocab& v,const std::string& path,const fs::path& tapes) {
    Cost c;
#if __has_include("cca/tile.h")
    auto& table=*tile::local();
    table.reset_meter();
#endif
    c.start=Stamp::now();
    auto raw=read(path);
    c.after_read=Stamp::now();
    auto a=GifReader(raw).analyze();
    c.after_source=Stamp::now();
    const Layout layout(a.clock.shape());
    Count count;
    auto wire=[&]{
        auto projected=layout.transform<false>(std::move(a.events));
        c.after_time=Stamp::now();
#if __has_include("cca/tile.h")
        c.mac=projected.products;
#endif
        return serialize(a.clock,layout,std::move(projected),count);
    }();
    c.after_write=Stamp::now();
    auto forest=Transducer::take_wire(std::move(wire),false);
    c.after_parse=Stamp::now();
    auto ids=encode_ids(forest,v);
    c.after_ids=Stamp::now();
    c.source=raw.size();
    c.indices=a.decoded;
    c.displays=layout.g.n*layout.g.row_size();
    c.quads=a.work.lifted;
    c.events=a.work.events;
    c.terms=count.image+count.motion;
    c.wire=forest.wire.size();
    c.ids=ids.size();
#if __has_include("cca/tile.h")
    const auto u=table.usage();
    c.peak=u.peak; c.live=u.live; c.claims=u.claims;
#endif
    if (tapes!="-") {
        tape::Reader input(tapes/(path+".u16.zst"));
        c.reference=input.left();
        c.errors=std::max(c.reference,c.ids)-std::min(c.reference,c.ids);
        IDs reference(std::min<U>(65536,c.reference));
        for(U i=0;input.left();) {
            auto chunk=std::span(reference).first(std::min<U>(input.left(),reference.size()));
            input.read(chunk);
            const auto n=std::min<U>(chunk.size(),c.ids-std::min<U>(c.ids,i));
            for (U j=0;j<n;++j) c.errors+=chunk[j]!=ids[i+j];
            i+=chunk.size();
        }
    }
    return c;
}
double cpu() {
    rusage u{}; getrusage(RUSAGE_SELF,&u);
    return u.ru_utime.tv_sec+u.ru_stime.tv_sec+(u.ru_utime.tv_usec+u.ru_stime.tv_usec)/1e6;
}
}
int main(int argc,char** argv) {
    if (argc!=6) {
        std::cerr<<"field-throughput BOOK ROSTER DOCUMENT_WORKERS ROUNDS TAPE_ROOT|-\n";
        return 2;
    }
    Vocab v;
    if(!v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    std::ifstream input(argv[2]);
    std::vector<std::string> names;
    std::string line;
    while(std::getline(input,line)) if (!line.empty()) names.push_back("pack/"+line);
    if(names.empty()) throw invalid_argument("no input files");
    const U workers=std::stoull(argv[3]),rounds=std::stoull(argv[4]);
    const fs::path tapes=argv[5];
    std::cout<<"round\tpath\tgif_bytes\tindices\tbgra_bytes\tquads\tevents\tq32_terms\tcoefficients"
      "\tccc_bytes\tids\treference_ids\tunequal_ids\tlive_bytes\tpeak_bytes\tclaims"
      "\tread_ms\tspatial_ms\ttemporal_ms\tserialize_ms\tparse_ms\tdictionary_ms\tencode_ms"
      "\tspatial_cycles\tspatial_insn\ttemporal_cycles\ttemporal_insn\tserialize_cycles\tserialize_insn"
      "\tparse_cycles\tparse_insn\tdictionary_cycles\tdictionary_insn\tcycles\tinstructions\n"
      <<std::fixed<<std::setprecision(6);
    std::mutex output;
    for(U round=0;round<rounds;++round) {
        const double before=cpu();
        const auto start=Timer::now();
        std::atomic<U> cursor=0;
        std::vector<std::jthread> team;
        for(U i=0;i<workers;++i) team.emplace_back([&]{
            for(U j;(j=cursor.fetch_add(1))<names.size();) {
                const auto& name=names[j];
                const auto c=observe(v,name,tapes);
                std::lock_guard lock(output);
                std::cout<<round<<'\t'<<name;
                c.print(std::cout);
                std::cout<<'\n';
            }
        });
        team.clear();
        const double wall=ms(start,Timer::now())/1000,used=cpu()-before;
        std::cerr<<round<<'\t'<<names.size()<<'\t'<<wall<<'\t'<<used<<'\t'<<used/wall<<'\n';
        std::cout.flush();
    }
}
