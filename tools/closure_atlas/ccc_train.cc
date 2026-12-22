// Native CCC decoder measurements over one M6 tensor grid.
#include "ccc_decoder.h"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sys/resource.h>

namespace {
using namespace training;
using ccc::Words;
using ccc::Word;
using ccc::clock_ns;
using ccc::stride;
using ccc::Count;
using Path=std::filesystem::path;

struct Run {
    Config cfg;
    std::string home,folder,mode,kind;
    int rank,count,start;

    Run(int argc,char** argv) {
        if (argc!=13) throw std::invalid_argument(
            "ccc_train config work links rank output mode contexts length layers count source start");
        cfg=configure(argv[1]);
        home=argv[2];
        rank=std::stoi(argv[4]);
        folder=argv[5];
        mode=argv[6];
        cfg.contexts=std::stoi(argv[7]);
        cfg.length=std::stoi(argv[8]);
        cfg.model.depth=std::stoi(argv[9]);
        count=std::stoi(argv[10]);
        kind=argv[11];
        start=std::stoi(argv[12]);
        std::filesystem::create_directories(folder);
        mx::set_memory_limit(size_t(cfg.memory)<<20);
        mx::set_cache_limit(size_t(cfg.cache)<<20);
        mx::set_default_device(mx::Device::gpu);
    }
    std::string file(std::string suffix) const {return folder+"/"+std::to_string(rank)+suffix;}
};

// Timing uses a matched archive. Ship once, before the first clock, via
// the existing scatter trees. The streamed run has no archive reader.
struct Archive {
    const Run& run;
    const Grid& grid;
    int length;
    std::vector<std::pair<std::string,Words>> files;
    Archive(const Run& r,const Grid& g,int original):run(r),grid(g),length(original) {
        if (run.cfg.length>length || run.cfg.contexts%grid.rows())
            throw std::invalid_argument("need equal groups of complete source windows");
        const size_t bytes=run.cfg.documents*stride(length)*sizeof(Word);
        for (auto& source:r.cfg.sources) {
            if (r.kind!="all" && r.kind!=source.kind) continue;
            auto& w=files.emplace_back(source.kind,Words(bytes/sizeof(Word))).second;
            auto* data=reinterpret_cast<char*>(w.data());
            bool owner=grid.rank==source.owner;
            if (owner) {
                std::ifstream in(r.home+"/curve/"+source.kind+".windows",std::ios::binary);
                if (!in.read(data,bytes)) throw std::runtime_error("missing "+source.kind+" archive");
            }
            for (size_t i=0;i<bytes;) {
                size_t n=std::min(bytes-i,size_t(1<<18));
                auto all=transport(grid.all).distribute(data+i,owner?n:0,n);
                std::memcpy(data+i,reinterpret_cast<char*>(all.data())+source.owner*n,n);
                i+=n;
            }
        }
        if (files.empty()) throw std::invalid_argument("no selected source");
    }
    Words batch(size_t index,int sample) const {
        auto& c=run.cfg;
        Words w(c.contexts*stride(c.length));
        std::mt19937_64 rng(c.seed+sample*files.size()+index);
        std::uniform_int_distribution<int> draw(c.warm,c.documents-1);
        for (int i=0;i<c.contexts;++i) {
            auto doc=run.mode=="noise" ? draw(rng) :
                     c.warm+(sample*c.contexts+i)%(c.documents-c.warm);
            auto* src=files[index].second.data()+stride(length)*doc;
            auto* dst=w.data()+stride(c.length)*i;
            std::copy_n(src,c.length+1,dst);
            std::copy_n(src+length+1,c.length,dst+c.length+1);
        }
        return w;
    }
};
size_t rss() {
    rusage r{};
    getrusage(RUSAGE_SELF,&r);
    return r.ru_maxrss;
}
std::string sha(std::span<const Word> w) {return ccc::digest(w.data(),w.size_bytes());}

void measure(const Run& run,const Grid& grid,const Decoder& net,const Arrays& p,int length) {
    auto& c=run.cfg;
    Archive archive(run,grid,length);
    const bool infer=run.mode=="prefill",noise=run.mode=="noise";
    int n=c.contexts/grid.rows();
    std::ofstream out(run.file(".tsv"));
    out<<"rank\trow\tcolumn\tmode\tkind\tsample\tcontexts\tlength\tlayers\tparameters\t"
          "prefill_ns\tgraph_ns\tforward_ns\tbackward_ns\tnoise_ns\tce\tlocal2\tmean2\t"
          "tp_ns\ttp_bytes\tdp_ns\tdp_bytes\tpeak\trss\tsha256\n";
    out<<std::setprecision(10);
    auto one=[&](size_t k,int sample,bool warm) {
        mx::reset_peak_memory();
        auto w=archive.batch(k,sample);
        auto local=std::span<const Word>(w).subspan(n*grid.row*stride(c.length),n*stride(c.length));
        Batch b(local,n,c.length);
        auto t0=transport(grid.features).metrics(),r0=transport(grid.replicas).metrics();
        Count pre=0,graph=0,fwd=0,bwd=0,stats=0;
        float loss=0,local2=0,mean2=0;
        if (!noise) {
            grid.align();
            auto before=clock_ns();
            auto kv=net.prefill(b,p);
            mx::eval(kv);
            pre=clock_ns()-before;
        }
        if (!infer) {
            grid.align();
            auto before=clock_ns();
            auto [value,grads]=net.backward(b,p);
            auto built=clock_ns();
            mx::eval(value);
            auto middle=clock_ns();
            mx::eval(grads);
            auto end=clock_ns();
            graph=built-before;
            fwd=middle-built;
            bwd=end-middle;
            loss=value[0].item<float>();
            if (noise) {
                auto a=net.power(grads);
                auto g=net.power(net.average(grads));
                mx::eval(a,g);
                local2=a.item<float>();
                mean2=g.item<float>();
                stats=clock_ns()-end;
            }
        }
        auto t=transport(grid.features).metrics(),r=transport(grid.replicas).metrics();
        out<<grid.rank<<'\t'<<grid.row<<'\t'<<grid.column()<<'\t'<<run.mode<<'\t'
           <<archive.files[k].first<<'\t'<<(warm?-1:sample)<<'\t'<<c.contexts<<'\t'
           <<c.length<<'\t'<<c.model.depth<<'\t'<<net.parameters()<<'\t'<<pre<<'\t'<<graph<<'\t'
           <<fwd<<'\t'<<bwd<<'\t'<<stats<<'\t'<<loss<<'\t'<<local2<<'\t'<<mean2<<'\t'
           <<t[2]-t0[2]<<'\t'<<t[1]-t0[1]<<'\t'<<r[2]-r0[2]<<'\t'<<r[1]-r0[1]<<'\t'
           <<mx::get_peak_memory()<<'\t'<<rss()<<'\t'<<sha(w)<<std::endl;
        if (!grid.rank) std::cout<<archive.files[k].first<<' '<<(warm?-1:sample)<<" ce "<<loss
            <<" ms "<<pre*1e-6<<' '<<fwd*1e-6<<' '<<bwd*1e-6<<' '<<stats*1e-6<<std::endl;
    };
    one(0,(c.documents-c.warm)/c.contexts-1,true);
    for (int s=run.start;s<run.start+run.count;++s)
        for (size_t j=0;j<archive.files.size();++j)
            one((s+j)%archive.files.size(),s,false);
}
} // namespace

int main(int argc,char** argv) try {
    Run run(argc,argv);
    auto& cfg=run.cfg;
    Grid grid(cfg,argv[3],run.rank);
    Decoder net(grid,cfg.model);
    auto p=net.initialize();
    std::cout<<"rank "<<run.rank<<" row "<<grid.row<<" shard "<<grid.column()<<" parameters "
             <<net.parameters()<<" memory "<<mx::get_active_memory()<<std::endl;
    measure(run,grid,net,p,configure(argv[1]).length);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
