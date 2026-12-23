// Wall clocks for a persistent training source. An audit pass, one Metal
// load, repeated sustained supply and closed batches share the same engine.
#include "ccc_stream.h"
#include "ccc_integrity.h"
#include <zlib.h>
#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <sys/resource.h>

namespace {
using namespace ccc;
struct Series {
    std::string kind,folder;
    Service& service;
    size_t lanes,depth,n,targets,warm,batch;
    std::vector<Receipt> rows;
    Words windows;
    std::ofstream log;
    std::ofstream arrivals;
    std::vector<uint32_t> crc;

    Series(std::string name,std::string path,Service& pool,size_t width,size_t slots,
           size_t length,size_t omit,size_t count)
        :kind(std::move(name)),folder(std::move(path)),service(pool),lanes(width),
         depth(slots),n(service.size(0)),targets(length),warm(omit),batch(count),
         rows(n),windows(n*stride(length)),log(folder+"/"+kind+"-service.tsv") {
        log<<"kind\troute\ttrial\tbatch\tlanes\tdocs\ttargets\tbytes\tids\twall_ns\tcpu_ns"
           <<"\tfirst_ns\tio_ns\tqueue_ns\tparse_ns\tcanonical_ns\tspell_ns\tselect_ns"
           <<"\tpeak_bytes\tbatch_sha256\trecovered\tcrc_match\tscope_crc_sum\tlast_worker_ns\tretire_ns\n";
    }
    static Count cpu() {
        timespec ts;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts);
        return Count(ts.tv_sec)*1000000000+ts.tv_nsec;
    }
    std::span<Word> slice(size_t i,size_t count=1) {
        return std::span<Word>(windows).subspan(i*stride(targets),count*stride(targets));
    }
    void measure(Route route,const std::string& label,int trial,int ordinal,size_t first,size_t count) {
        size_t size=std::min(count,depth);
        Count free=size==64 ? ~Count(0):(Count(1)<<size)-1;
        for (size_t i=first;i<first+count;++i) rows[i]={};
        Count served=0,seen=0,requested=0;
        auto processor=cpu(),start=clock_ns();
        while (served<count) {
            while (requested<count && free) {
                auto index=first+requested++;
                auto slot=std::countr_zero(free);
                free&=free-1;
                bool header=index==0 || (index>=warm && (index-warm)%batch==0);
                service.submit(slot,{0,index,{20261222+index,slice(index),header?1u:0u},&rows[index]},route);
            }
            Count work=(size==64?~Count(0):(Count(1)<<size)-1)&~free;
            bool any=false;
            while (work) {
                auto slot=std::countr_zero(work);
                work&=work-1;
                if (service.take(slot)) {
                    if (!served) seen=clock_ns()-start;
                    ++served;
                    free|=Count(1)<<slot;
                    any=true;
                }
            }
            if (!any) {
#if defined(__aarch64__)
                // Preserve the consumer's scheduling quantum.
                __asm__ volatile("yield" ::: "memory");
#else
                std::this_thread::yield();
#endif
            }
        }
        auto wall=clock_ns()-start;
        processor=cpu()-processor;
        Count recovered=0,agrees=0,scopes=0,last=0,selected=0;
        Count bytes=0,ids=0,io=0,queue=0,parse=0,canon=0,spell=0,pick=0;
        for (size_t i=first;i<first+count;++i) {
            auto& r=rows[i];
            last=std::max(last,r.finished-start);
            if (route==Route::drain) {
                recovered+=r.recovered;
                agrees+=r.ids_crc==crc.at(i);
                scopes+=r.scope_crc;
            }
            if (arrivals.is_open() && (route==Route::window || route==Route::drain))
                arrivals<<label<<'\t'<<trial<<'\t'<<i<<'\t'<<r.bytes<<'\t'<<r.ids<<'\t'
                        <<(route==Route::window?r.targets:r.recovered)<<'\t'
                        <<r.offered-start<<'\t'<<r.loaded-start<<'\t'<<r.started-start<<'\t'
                        <<r.parsed-start<<'\t'<<r.canonical-start<<'\t'<<r.spelled-start<<'\t'
                        <<r.finished-start<<'\t'<<wall<<'\n';
            ids+=r.ids;bytes+=r.bytes;selected+=r.targets;
            io+=r.loaded-r.offered;
            if (r.started) {
                queue+=r.started-r.loaded;
                parse+=r.parsed-r.started;
                canon+=r.canonical-r.parsed;
                spell+=r.spelled-r.canonical;
                pick+=r.selected-r.spelled;
            }
        }
        if (route!=Route::audit) {
            rusage usage{};
            getrusage(RUSAGE_SELF,&usage);
            Digest sum;
            if (ids) for (size_t i=first;i<first+count;++i) {
                auto w=slice(i).first(stride(std::min<Count>(targets,rows[i].ids-1)));
                sum.append(w.data(),w.size_bytes());
            }
            log<<kind<<'\t'<<label<<'\t'<<trial<<'\t'<<ordinal<<'\t'<<lanes<<'\t'<<count<<'\t'
               <<selected<<'\t'<<bytes<<'\t'<<ids<<'\t'<<wall<<'\t'<<processor<<'\t'
               <<seen<<'\t'<<io<<'\t'<<queue<<'\t'<<parse<<'\t'<<canon<<'\t'<<spell<<'\t'<<pick<<'\t'
               <<usage.ru_maxrss<<'\t'<<(ids ? sum.finish():"")<<'\t'
               <<recovered<<'\t'<<agrees<<'\t'<<scopes<<'\t'<<last<<'\t'<<wall-last<<'\n';
        }
    }
    void audit() {
        measure(Route::audit,"audit",0,0,0,n);
        std::ofstream out(folder+"/"+kind+".windows",std::ios::binary);
        std::ofstream receipts(folder+"/"+kind+"-native.tsv");
        receipts<<"file\tbytes\tcl3\tids\tcontrols\tmotion\tstart\ttargets\tmotion_targets"
                <<"\twindow_sha256\tsource_sha256\ttape_sha256\tsource\tset\tordinal\tlabel\tkind\tsplit\tpublished\tidentity_match\n";
        for (size_t i=0;i<n;++i) {
            auto& r=rows[i];
            auto w=slice(i).first(stride(r.targets));
            out.write(reinterpret_cast<const char*>(w.data()),w.size_bytes());
            crc.push_back(r.ids_crc);
            auto origin=service.origin(0,i);
            receipts<<origin.name<<'\t'<<r.bytes<<'\t'<<r.wire<<'\t'<<r.ids<<'\t'
                    <<r.controls<<'\t'<<r.motion<<'\t'<<r.first<<'\t'<<r.targets<<'\t'
                    <<r.motion_targets<<'\t'<<digest(w.data(),w.size_bytes())<<'\t'
                    <<r.source<<'\t'<<r.hash<<'\t'<<(origin.published?"":(r.source==r.original?"1":"0"))
                    <<'\t'<<origin.set<<'\t'<<origin.ordinal<<'\t'<<origin.label<<'\t'
                    <<origin.kind<<'\t'<<origin.split<<'\t'<<origin.published<<'\t'
                    <<((origin.published?r.hash:r.source)==r.original)<<'\n';
        }
        if (!out || !receipts) throw std::runtime_error("could not publish native contexts");
    }
    // Hand actual shifted contexts to a separate consumer. The consumer
    // hashes each interval immediately, releasing the output page. Update
    // boundaries only record clocks and limit the next interval's length.
    void deliver(unsigned trials,Count budget) {
        std::ofstream updates(folder+"/"+kind+"-updates.tsv");
        updates<<"kind\ttrial\tupdate\tbudget\ttargets\twindows\tshort_windows\tready_ns\n";
        std::ofstream delivered(folder+"/"+kind+"-output.tsv");
        delivered<<"route\ttrial\tdoc\tbytes\tids\ttargets\toffered_ns\tworker_ns\tready_ns"
                   "\twall_ns\tcpu_ns\tpeak_bytes\tcrc_match\tscope_crc\n";
        std::vector<Document> order;
        Count total=0;
        for (size_t i=0;i<n;++i) {
            order.push_back({0,i});
            total+=rows[i].ids-1;
        }
        struct Group {Count targets=0,windows=0,short_windows=0,ready=0;};
        std::vector<Group> groups((total+budget-1)/budget);
        auto fold=[](uint32_t prior,const Word* data,size_t width) {
            return uint32_t(crc32_z(prior,reinterpret_cast<const Bytef*>(data),width*sizeof(Word)));
        };
        Words output(stride(targets));
        Stream reader(service,0,depth);
        for (unsigned trial=0;trial<trials;++trial) {
            std::fill(rows.begin(),rows.end(),Receipt{});
            std::fill(groups.begin(),groups.end(),Group{});
            size_t index=0;
            Count processor=cpu(),start=clock_ns();
            reader.start(order,rows);
            while (!reader.done()) {
                auto& g=groups[index];
                auto width=std::min<Count>(targets,budget-g.targets);
                auto w=reader.poll(std::span(output).first(stride(width)));
                if (!w.targets) {
#if defined(__aarch64__)
                    __asm__ volatile("yield" ::: "memory");
#else
                    std::this_thread::yield();
#endif
                    continue;
                }
                auto& r=rows[w.occurrence];
                if (!w.first) r.ids_crc=fold(0,output.data(),1);
                r.ids_crc=fold(r.ids_crc,output.data()+1,w.targets);
                r.scope_crc=fold(r.scope_crc,output.data()+w.targets+1,w.targets);
                r.recovered+=w.targets;
                if (w.last) r.selected=clock_ns();
                ++g.windows;
                g.short_windows+=w.targets<targets;
                g.targets+=w.targets;
                if (g.targets==budget || reader.done()) {
                    g.ready=clock_ns()-start;
                    ++index;
                }
            }
            Count wall=clock_ns()-start;
            processor=cpu()-processor;
            rusage usage{};
            getrusage(RUSAGE_SELF,&usage);
            for (size_t i=0;i<index;++i) {
                auto& g=groups[i];
                updates<<kind<<'\t'<<trial<<'\t'<<i<<'\t'<<budget<<'\t'<<g.targets<<'\t'
                       <<g.windows<<'\t'<<g.short_windows<<'\t'<<g.ready<<'\n';
            }
            for (size_t i=0;i<n;++i) {
                auto& r=rows[i];
                delivered<<"drain\t"<<trial<<'\t'<<i<<'\t'<<r.bytes<<'\t'<<r.ids<<'\t'
                         <<r.recovered<<'\t'<<r.offered-start<<'\t'<<r.finished-start
                         <<'\t'<<r.selected-start<<'\t'<<wall<<'\t'<<processor<<'\t'
                         <<usage.ru_maxrss<<'\t'<<(r.ids_crc==crc[i])<<'\t'<<r.scope_crc<<'\n';
            }
        }
    }
    void run(unsigned trials,const std::vector<size_t>& widths,bool trace,Count budget) {
        audit();
        if (!trials) return;
        if (budget) return deliver(trials,budget);
        if (trace) {
            arrivals.open(folder+"/"+kind+"-arrivals.tsv");
            arrivals<<"route\ttrial\tdoc\tbytes\tids\ttargets\toffered_ns\tloaded_ns\tstart_ns"
                      "\tparsed_ns\tcanonical_ns\tspelled_ns\tready_ns\twall_ns\n";
            for (unsigned trial=0;trial<trials;++trial) {
                for (unsigned j=0;j<2;++j) {
                    if ((j+trial)%2) measure(Route::window,"sample",trial,-1,0,n);
                    else measure(Route::drain,"drain",trial,-1,0,n);
                }
                arrivals.flush();
                log.flush();
            }
            return;
        }
        measure(Route::load,"ingress",0,-1,0,n);
        for (unsigned trial=0;trial<trials;++trial) {
            measure(Route::drain,"drain",trial,-1,0,n);
            measure(Route::window,"sample",trial,-1,0,n);
            for (unsigned j=0;j<2;++j) {
                bool hot=(trial+j)%2;
                auto route=hot?Route::resident:Route::stream;
                measure(route,hot?"resident":"stream",trial,-1,0,n);
                for (auto width:widths) {
                    int ordinal=0;
                    for (size_t i=warm;i+width<=n;i+=width)
                        measure(hot?route:Route::window,hot?"ready":"fresh",trial,ordinal++,i,width);
                }
                log.flush();
            }
        }
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc<12) throw std::invalid_argument(
        "ccc_service kind manifest source dictionary folder lanes depth targets warm contexts repeats [widths... | --arrivals | --deliver targets_per_update]");
    ccc::FileSet files{argv[1],argv[2],argv[3]};
    unsigned lanes=std::stoul(argv[6]),depth=std::stoul(argv[7]),trials=std::stoul(argv[11]);
    unsigned length=std::stoul(argv[8]),warm=std::stoul(argv[9]),count=std::stoul(argv[10]);
    if (!length || !count) throw std::invalid_argument("empty context or header period");
    std::vector<size_t> widths;
    bool trace=argc==13 && std::string_view(argv[12])=="--arrivals";
    ccc::Count budget=argc==14 && std::string_view(argv[12])=="--deliver" ? std::stoull(argv[13]) : 0;
    if (!trace && !budget) for (int i=12;i<argc;++i) {
        if (auto width=std::stoul(argv[i])) widths.push_back(width);
        else throw std::invalid_argument("empty request");
    }
    auto begin=ccc::clock_ns();
    ccc::Service pool({files},argv[4],lanes,depth,trials>0 && !trace && !budget);
    std::cout<<files.kind<<" start_ns "<<ccc::clock_ns()-begin<<" vocabulary "<<pool.vocabulary()<<std::endl;
    Series s(files.kind,argv[5],pool,lanes,depth,length,warm,count);
    s.run(trials,widths,trace,budget);
    std::cout<<files.kind<<" done "<<s.n<<std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
