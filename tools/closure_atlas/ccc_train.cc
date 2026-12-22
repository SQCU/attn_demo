// Native CCC decoder measurements over one M6 tensor grid.
#include "ccc_decoder.h"
#include "ccc_exchange.h"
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
    int rank,count,start,base,length;

    Run(int argc,char** argv) {
        if (argc!=13 && argc!=15) throw std::invalid_argument(
            "ccc_train config work links rank output mode contexts length layers count source start"
            " [post_draws archive_root]");
        cfg=configure(argv[1]);
        base=cfg.contexts;
        length=cfg.length;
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
            if (r.kind!="all" && r.kind!="mixed" && r.kind!=source.kind) continue;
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
        bool mixed=index==files.size();
        std::mt19937_64 rng(mixed ? c.seed+0x100000000ULL+sample :
                                    c.seed+sample*files.size()+index);
        std::uniform_int_distribution<int> draw(c.warm,c.documents-1);
        std::uniform_int_distribution<size_t> origin(0,files.size()-1);
        for (int i=0;i<c.contexts;++i) {
            auto k=mixed?origin(rng):index;
            auto doc=run.mode=="noise" ? draw(rng) :
                     c.warm+(sample*c.contexts+i)%(c.documents-c.warm);
            auto* src=files[k].second.data()+stride(length)*doc;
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
          "tp_ns\ttp_bytes\tdp_ns\tdp_bytes\tpeak\trss\tsha256\ttp_sent\tdp_sent\tshared_sent\n";
    out<<std::setprecision(10);
    auto one=[&](size_t k,int sample,bool warm) {
        mx::reset_peak_memory();
        auto w=archive.batch(k,sample);
        std::string kind=k==archive.files.size()?"mixed":archive.files[k].first;
        auto local=std::span<const Word>(w).subspan(n*grid.row*stride(c.length),n*stride(c.length));
        Batch b(local,n,c.length);
        auto st=transport(grid.features).sent(),sr=transport(grid.replicas).sent(),
             sa=transport(grid.all).sent();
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
           <<kind<<'\t'<<(warm?-1:sample)<<'\t'<<c.contexts<<'\t'
           <<c.length<<'\t'<<c.model.depth<<'\t'<<net.parameters()<<'\t'<<pre<<'\t'<<graph<<'\t'
           <<fwd<<'\t'<<bwd<<'\t'<<stats<<'\t'<<loss<<'\t'<<local2<<'\t'<<mean2<<'\t'
           <<t[2]-t0[2]<<'\t'<<t[1]-t0[1]<<'\t'<<r[2]-r0[2]<<'\t'<<r[1]-r0[1]<<'\t'
           <<mx::get_peak_memory()<<'\t'<<rss()<<'\t'<<sha(w)<<'\t'<<transport(grid.features).sent()-st<<'\t'
           <<transport(grid.replicas).sent()-sr<<'\t'<<transport(grid.all).sent()-sa<<std::endl;
        if (!grid.rank) std::cout<<kind<<' '<<(warm?-1:sample)<<" ce "<<loss
            <<" ms "<<pre*1e-6<<' '<<fwd*1e-6<<' '<<bwd*1e-6<<' '<<stats*1e-6<<std::endl;
    };
    one(0,(c.documents-c.warm)/c.contexts-1,true);
    for (int s=run.start;s<run.start+run.count;++s) {
        if (run.kind!="mixed")
            for (size_t j=0;j<archive.files.size();++j)
                one((s+j)%archive.files.size(),s,false);
        if (noise && (run.kind=="all" || run.kind=="mixed")) one(archive.files.size(),s,false);
    }
}

struct Step {
    Count entered=0,credit=0,ready=0,published=0,encoded=0,queued=0;
    Arrays result;
};
// No scalar pulls, checkpoint writes, logging, global alignments or
// explicit GPU synchronizations in the window. MLX can apply backpressure
// inside async_eval. Report its full elapsed host cost separately.
Arrays continuous(const Run& run,const Grid& grid,const Decoder& net,Arrays p,int base) {
    auto& c=run.cfg;
    int n=c.contexts/grid.rows(),steps=run.count*c.accumulation;
    ccc::Feed feed(c,grid.links,grid.row,run.home,steps,base,run.mode=="successive");
    std::vector<Step> log(steps);
    const size_t frame=n*stride(c.length);
    Words samples(frame*steps);
    Arrays bucket;
    mx::reset_peak_memory();
    auto before=transport(grid.features).metrics(),replica=transport(grid.replicas).metrics();
    auto st=transport(grid.features).sent(),sr=transport(grid.replicas).sent(),
         sa=transport(grid.all).sent();
    auto shared=transport(grid.all).metrics();
    const auto start=clock_ns();
    feed.start();
    for (int i=0;i<steps;++i) {
        auto& r=log[i];
        r.entered=clock_ns();
        if (i>=c.ahead)
            while (!log[i-c.ahead].result.back().is_available()) ccc::relax();
        r.credit=clock_ns();
        auto& record=feed.get(i);
        r.ready=clock_ns();
        r.published=record.published;
        std::copy_n(record.data.data(),frame,samples.data()+frame*i);
        Batch b(record.data,n,c.length);
        feed.release(i);
        auto [value,grads]=net.backward(b,p);
        if (c.accumulation>1) {
            if (bucket.empty()) bucket=std::move(grads);
            else for (size_t k=0;k<grads.size();++k)
                bucket[k]=bf(fp(bucket[k])+fp(grads[k]));
        }
        Arrays work;
        if ((i+1)%c.accumulation==0) {
            if (c.accumulation>1) {
                grads.clear();
                for (auto& g:bucket) grads.push_back(bf(fp(g)/float(c.accumulation)));
                bucket.clear();
            }
            auto avg=net.average(grads);
            auto next=net.update(p,avg,c.eta);
            auto head=mx::sum(mx::square(fp(next.back())-fp(p.back())));
            r.result={value[0],net.power(grads),net.power(avg),head};
            p=std::move(next);
            work=p;
        } else {
            r.result={value[0]};
            work=bucket;
        }
        work.insert(work.end(),r.result.begin(),r.result.end());
        r.encoded=clock_ns();
        mx::async_eval(std::move(work));
        r.queued=clock_ns();
    }
    Arrays pending=p;
    for (auto& r:log) pending.insert(pending.end(),r.result.begin(),r.result.end());
    mx::eval(std::move(pending));
    const auto end=clock_ns();
    auto peak=mx::get_peak_memory(),memory=rss();
    auto after=transport(grid.features).metrics(),replicas=transport(grid.replicas).metrics();
    auto tables=transport(grid.all).metrics();
    feed.finish(run.file(".inputs.tsv"));
    std::ofstream out(run.file(".tsv"));
    out<<"rank\trow\tcolumn\tmode\titeration\tupdate\tcontexts\tlength\tlayers\tparameters\t"
          "credit_ns\tinput_ns\tslack_ns\tencode_ns\tsubmit_ns\telapsed_ns\t"
          "ce\tlocal2\tmean2\thead_delta2\twall_ns\ttp_ns\ttp_bytes\tdp_ns\tdp_bytes\tshared_ns\tshared_bytes\tpeak\trss\tsha256\ttp_sent\tdp_sent\tshared_sent\n"
       <<std::setprecision(10);
    for (int i=0;i<steps;++i) {
        auto& a=log[i];
        auto metric=[&](size_t k){return k<a.result.size()?a.result[k].item<float>():0.f;};
        out<<grid.rank<<'\t'<<grid.row<<'\t'<<grid.column()<<'\t'<<run.mode<<'\t'
           <<i<<'\t'<<(i+1)/c.accumulation<<'\t'<<c.contexts<<'\t'<<c.length<<'\t'
           <<c.model.depth<<'\t'<<net.parameters()<<'\t'<<a.credit-a.entered<<'\t'
           <<(a.published>a.credit?a.published-a.credit:0)<<'\t'
           <<(a.credit>a.published?a.credit-a.published:0)<<'\t'<<a.encoded-a.ready<<'\t'
           <<a.queued-a.encoded<<'\t'<<a.queued-start<<'\t'<<metric(0)<<'\t'<<metric(1)
           <<'\t'<<metric(2)<<'\t'<<metric(3)<<'\t'<<end-start<<'\t'<<after[2]-before[2]
           <<'\t'<<after[1]-before[1]<<'\t'<<replicas[2]-replica[2]<<'\t'
           <<replicas[1]-replica[1]<<'\t'<<tables[2]-shared[2]<<'\t'<<tables[1]-shared[1]<<'\t'<<peak<<'\t'<<memory<<'\t'
           <<sha(std::span<const Word>(samples).subspan(frame*i,frame))<<'\t'
           <<transport(grid.features).sent()-st<<'\t'<<transport(grid.replicas).sent()-sr<<'\t'
           <<transport(grid.all).sent()-sa<<'\n';
    }
    std::cout<<steps<<" physical batches "<<run.count<<" optimizer steps "<<(end-start)*1e-9
             <<" s, loss "<<log.front().result[0].item<float>()<<" -> "
             <<log.back().result[0].item<float>()<<", peak "<<peak<<std::endl;
    return p;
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
    if (run.mode=="fresh" || run.mode=="successive") {
        p=continuous(run,grid,net,std::move(p),run.base);
        // Only after draining the timed window. Keep the final weights in
        // memory and reuse the initial draw sequence at the new checkpoint.
        if (argc==15) {
            run.count=std::stoi(argv[13]);
            run.home=argv[14];
            run.folder=Path(run.folder).parent_path()/("post-noise-"+Path(run.folder).filename().string());
            std::filesystem::create_directories(run.folder);
            run.mode="noise";
            measure(run,grid,net,p,run.length);
        }
    } else measure(run,grid,net,p,run.length);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
