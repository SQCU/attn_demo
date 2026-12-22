// Offline joins, uncertainty estimates and the supply side of the curve.
// The processes producing the observations do none of this work.
#include <cstring>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <vector>
#include "ccc_training.h"
#include "ccc_config.h"
#include "ccc_capacity.h"

namespace {
using namespace std;
using namespace std::filesystem;
using ccc::Word;
using ccc::Words;
using ccc::stride;
using Series=vector<double>;
using Row=map<string,string>;
constexpr int length=1024,skip=16;
const vector<string> media{"text","llvm-bc","image","jpeg","wav","motion","video","mpeg"};
string sha(const Word* w,size_t n) {
    return ccc::digest(w,n*sizeof(Word));
}
vector<string> split(const string& s) {
    istringstream in(s);
    vector<string> v;
    string a;
    while (getline(in,a,'\t')) v.push_back(a);
    return v;
}
string read(const path& p) {
    auto in=gzopen(p.c_str(),"rb");
    if (!in) throw runtime_error("missing input "+p.string());
    string s;
    char buffer[65536];
    int n;
    while ((n=gzread(in,buffer,sizeof buffer))>0) s.append(buffer,n);
    int rc=gzclose(in);
    if (n<0 || rc!=Z_OK) throw runtime_error("incomplete input "+p.string());
    return s;
}
template<class F> void rows(const path& p,F fn) {
    istringstream in(read(p));
    string line;
    getline(in,line);
    auto header=split(line);
    while (getline(in,line)) {
        Row r;
        auto fields=split(line);
        for (size_t i=0;i<fields.size();++i) r[header.at(i)]=fields[i];
        fn(r);
    }
}
double val(const Row& x,const string& k) {return stod(x.at(k));}
double mean(const Series& a) {return a.empty()?NAN:accumulate(a.begin(),a.end(),0.)/a.size();}
double quantile(Series a,double p) {
    if (a.empty()) return NAN;
    sort(a.begin(),a.end());
    double j=p*(a.size()-1);
    auto i=size_t(j);
    if (a[i]==a[size_t(ceil(j))] || j==i) return a[i];
    return a[i]+(j-i)*(a[size_t(ceil(j))]-a[i]);
}
ofstream output(string file,string head) {
    ofstream out("summary/"+file+".tsv");
    out<<head<<'\n'<<setprecision(11);
    return out;
}
struct Measure {
    Series service,ready,first;
};
struct Tape {
    Words w;
    map<pair<int,int>,string> expected;
    map<int,Measure> ms;
    vector<Row> audit;
    double available=0;
    const Word* doc(int i) const {return w.data()+stride(length)*i;}
    string signature(int batch,int count,int t) const {
        Words result;
        result.reserve(stride(t)*count);
        for (int j=0;j<count;++j) {
            auto src=doc(skip+(batch*count+j)%(audit.size()-skip));
            result.insert(result.end(),src,src+t+1);
            result.insert(result.end(),src+length+1,src+length+1+t);
        }
        return sha(result.data(),result.size());
    }
};
using Archive=map<string,Tape>;
Archive supply() {
    Archive archive;
    auto audit=output("lineage","kind\tdocs\tinput_bytes\tcl3_bytes\tids\tcontrols\tmotion_values\tmotion_targets"
        "\tmatched_sources\tmatched_tapes\texact_inverse\tmatched_windows\tmatched_batches\tbatch_total");
    auto deliveries=output("deliveries","kind\ttrial\tdocs\ttargets\trecovered\tchecksums\twall_ms\tcores\tscope_crc_sum");
    auto out=output("loader","kind\tcontexts\tlanes\tbatches\tmean_ms\tmedian_ms\tp95_ms\tready_ms\tfirst_ms"
        "\tstream_docs_s\tstream_Mids_s\tresident_docs_s\tingress_ms\tcores\tfull_windows_per_doc\tamortized_ms"
        "\twindow_docs_s\tconsume_Mtargets_s\tconsumed_ms\tmin_window_ms\tmax_window_ms\tbaseline_mean_ms");
    for (auto& k:media) {
        Tape& a=archive[k];
        auto packed=read("native/"+k+".windows.gz");
        a.w.resize(packed.size()/sizeof(Word));
        memcpy(a.w.data(),packed.data(),packed.size());
        map<string,Row> reference;
        rows("reference/"+k+"-samples.tsv",[&](Row r){reference[r.at("file")]=r;});
        int source=0,ids=0,exact=0,selected=0,matched=0,batches=0,lanes=0;
        double raw=0,wire=0,tokens=0,controls=0,motion=0,targets=0;
        rows("native/"+k+"-native.tsv.gz",[&](Row r){
            auto& ref=reference.at(r.at("file"));
            source+=ref.at("source_sha256")==r.at("source_sha256") && r.at("source")=="1";
            ids+=ref.at("tape_sha256")==r.at("tape_sha256") && ref.at("ids")==r.at("ids");
            exact+=ref.at("exact")=="1" && ref.at("source")=="1" && ref.at("same")=="1";
            selected+=sha(a.doc(a.audit.size()),stride(length))==r.at("window_sha256");
            raw+=val(r,"bytes");
            wire+=val(r,"cl3");
            tokens+=val(r,"ids");
            controls+=val(r,"controls");
            motion+=val(r,"motion");
            targets+=val(r,"motion_targets");
            a.available+=floor((val(r,"ids")-1)/length);
            a.audit.push_back(r);
        });
        Series stream,hot,ingress,cpu,drain,window;
        map<int,Series> previous;
        string folder="native/";
        if (exists("supply/"+k+"-service.tsv.gz")) {
            folder="supply/";
            size_t index=0;
            rows(folder+k+"-native.tsv.gz",[&](Row& r){
                auto& s=a.audit.at(index++);
                source-=r.at("source_sha256")!=s.at("source_sha256");
                ids-=r.at("tape_sha256")!=s.at("tape_sha256");
                selected-=r.at("window_sha256")!=s.at("window_sha256");
            });
            rows("native/"+k+"-service.tsv.gz",[&](Row& r){
                if (r.at("route")=="fresh") previous[val(r,"docs")].push_back(val(r,"wall_ns")*1e-6);
            });
        }
        auto all=sha(a.w.data(),a.w.size());
        rows(folder+k+"-service.tsv.gz",[&](Row& r){
            auto m=r.at("route");
            int c=val(r,"docs"),index=val(r,"batch");
            double wall=val(r,"wall_ns")*1e-6;
            lanes=val(r,"lanes");
            if (m=="ingress") {ingress.push_back(wall);return;}
            if (m=="drain" || m=="sample") {
                if (m=="drain") {
                    drain.push_back(wall);
                    deliveries<<k<<'\t'<<r.at("trial")<<'\t'<<c<<'\t'<<r.at("targets")<<'\t'
                        <<r.at("recovered")<<'\t'<<r.at("crc_match")<<'\t'<<wall<<'\t'
                        <<val(r,"cpu_ns")/val(r,"wall_ns")<<'\t'<<r.at("scope_crc_sum")<<'\n';
                } else window.push_back(wall);
                matched+=all==r.at("batch_sha256");
            } else if (m=="stream" || m=="resident") {
                (m=="stream"?stream:hot).push_back(wall);
                if (m=="stream") cpu.push_back(val(r,"cpu_ns")/val(r,"wall_ns"));
                matched+=all==r.at("batch_sha256");
            } else {
                auto& s=a.ms[c];
                if (m=="fresh") {
                    s.service.push_back(wall);
                    s.first.push_back(val(r,"first_ns")*1e-6);
                } else s.ready.push_back(wall);
                auto& sig=a.expected[{c,index}];
                if (sig.empty()) sig=a.signature(index,c,length);
                matched+=sig==r.at("batch_sha256");
            }
            ++batches;
        });
        audit<<k<<'\t'<<a.audit.size()<<'\t'<<fixed<<setprecision(0)<<raw<<'\t'<<wire<<'\t'<<tokens
             <<'\t'<<controls<<'\t'<<motion<<'\t'<<targets<<'\t'<<source<<'\t'<<ids<<'\t'<<exact
             <<'\t'<<selected<<'\t'<<matched<<'\t'<<batches<<'\n';
        for (auto& [c,s]:a.ms) {
            out<<k<<'\t'<<c<<'\t'<<lanes<<'\t'<<s.service.size()<<'\t'<<mean(s.service)<<'\t'
               <<quantile(s.service,.5)<<'\t'<<quantile(s.service,.95)<<'\t'<<mean(s.ready)<<'\t'
               <<mean(s.first)<<'\t'<<a.audit.size()*1000./mean(stream)<<'\t'<<tokens*.001/mean(stream)
               <<'\t'<<a.audit.size()*1000./mean(hot)<<'\t'<<mean(ingress)<<'\t'<<mean(cpu)
               <<'\t'<<a.available/a.audit.size()<<'\t'<<c*mean(stream)/a.available<<'\t'
               <<a.audit.size()*1000./mean(window)<<'\t'<<(tokens-a.audit.size())*.001/mean(drain)
               <<'\t'<<c*length*mean(drain)/(tokens-a.audit.size())<<'\t'
               <<quantile(s.service,0)<<'\t'<<quantile(s.service,1)<<'\t'<<mean(previous[c])<<'\n';
        }
    }
    return archive;
}


using Group=vector<Row>;
double maximum(const Group& g,const string& key) {
    double v=0;
    for (auto& r:g) v=max(v,val(r,key));
    return v;
}
double total(const Group& g,const string& key) {
    double v=0;
    for (auto& r:g) v+=val(r,key);
    return v;
}
double spread(const Group& g,const string& key) {
    map<int,Series> by;
    double d=0;
    for (auto& r:g) by[val(r,"row")].push_back(val(r,key));
    for (auto& [_,a]:by) d=max(d,*max_element(a.begin(),a.end())-*min_element(a.begin(),a.end()));
    return d;
}
struct Estimate {
    double S,G;
    double ratio() const {return G>0 ? S/G : INFINITY;}
};
Estimate noise(const Group& ranks) {
    auto& sample=ranks.at(0);
    double B=val(sample,"contexts"),b=B/3;
    double A=total(ranks,"local2")/3,C=total(ranks,"mean2")/3;
    return {(A-C)/(1/b-1/B),(B*C-b*A)/(B-b)};
}
struct Stat {
    Series p,f,b,fb,loss,graph,noise,transmitted;
    std::set<int> samples;
    vector<Estimate> pair;
    double peak=0,delta=0,parameters=0;
    int same=0,compared=0;
};
using Key=tuple<string,int,int,int,string>;
struct Bootstrap {
    mt19937_64 rng{20261222};
    template<class F> Series draw(size_t n,F f) {
        uniform_int_distribution<size_t> pick(0,n-1);
        vector<size_t> index(n);
        Series samples(4096);
        for (auto& result:samples) {
            for (auto& j:index) j=pick(rng);
            result=f(index);
        }
        return samples;
    }
    Series means(const Series& x) {
        return draw(x.size(),[&](auto& ix) {
            double sum=0;
            for (auto i:ix) sum+=x[i];
            return sum/ix.size();
        });
    }
    Series ratios(const vector<Estimate>& x) {
        return draw(x.size(),[&](auto& ix) {
            Estimate e{};
            for (auto i:ix) {e.S+=x[i].S;e.G+=x[i].G;}
            return e.ratio();
        });
    }
};
void phases(const Archive& a,const vector<path>& runs) {
    map<Key,Stat> stats;
    auto samples=output("observations","run\tkind\tsample\tcontexts\tlength\tlayers\tprefill_ms\tgraph_ms"
        "\tforward_ms\tbackward_ms\tforward_backward_ms\tce\tlocal2\tmean2\tS\tG2\tmax_ce_diff\tmatched\tranks\ttp_sent_mean");
    for (auto& folder:runs) {
        map<pair<string,int>,Group> batches;
        for (int i=0;i<12;++i)
            rows(folder/(to_string(i)+".tsv"),[&](Row r){
                int j=val(r,"sample");
                if (j>=0) batches[{r.at("kind"),j}].push_back(r);
            });
        for (auto& [key,g]:batches) {
            auto& x=g.at(0);
            auto& [k,j]=key;
            int n=val(x,"contexts"),t=val(x,"length"),depth=val(x,"layers");
            string mode=x.at("mode");
            const bool gradients=mode=="noise";
            const auto label=folder.filename().string();
            if (label=="phase-12x1024x4") mode="tree";
            if (label=="trees12" || label=="cycle12") mode=label;
            if (label.starts_with("post-noise-")) mode=label;
            auto& m=stats[{mode,n,t,depth,k}];
            m.samples.insert(j);
            string sig;
            if (gradients) {
                bool mixed=k=="mixed";
                size_t pos=find(media.begin(),media.end(),k)-media.begin();
                mt19937_64 rng(20261222+(mixed?0x100000000ULL+j:j*media.size()+pos));
                uniform_int_distribution<size_t> origin(0,media.size()-1);
                Words sample;
                for (int i=0;i<n;++i) {
                    auto& source=a.at(mixed?media[origin(rng)]:k);
                    uniform_int_distribution<int> draw(skip,int(source.audit.size())-1);
                    auto* w=source.doc(draw(rng));
                    sample.insert(sample.end(),w,w+t+1);
                    sample.insert(sample.end(),w+length+1,w+length+1+t);
                }
                sig=sha(sample.data(),sample.size());
            } else sig=a.at(k).signature(j,n,t);
            int agrees=0;
            double fb=0;
            for (auto& r:g) {
                agrees+=sig==r.at("sha256");
                fb=max(fb,val(r,"forward_ns")+val(r,"backward_ns")+val(r,"graph_ns"));
            }
            m.same+=agrees==12;
            m.compared++;
            m.parameters=val(x,"parameters");
            m.peak=max(m.peak,maximum(g,"peak"));
            m.delta=max(m.delta,spread(g,"ce"));
            m.p.push_back(maximum(g,"prefill_ns")*1e-6);
            m.f.push_back(maximum(g,"forward_ns")*1e-6);
            m.b.push_back(maximum(g,"backward_ns")*1e-6);
            m.graph.push_back(maximum(g,"graph_ns")*1e-6);
            m.fb.push_back(fb*1e-6);
            m.loss.push_back(total(g,"ce")/g.size());
            m.transmitted.push_back(x.contains("tp_sent")?total(g,"tp_sent")/g.size():NAN);
            auto e=noise(g);
            if (gradients) {
                m.pair.push_back(e);
                m.noise.push_back(maximum(g,"noise_ns")*1e-6);
            }
            samples<<folder.filename().string()<<'\t'<<k<<'\t'<<j<<'\t'<<n<<'\t'<<t<<'\t'<<depth<<'\t'
                <<m.p.back()<<'\t'<<m.graph.back()<<'\t'<<m.f.back()<<'\t'<<m.b.back()<<'\t'
                <<m.fb.back()<<'\t'<<m.loss.back()<<'\t'<<total(g,"local2")/3<<'\t'<<total(g,"mean2")/3
                <<'\t'<<e.S<<'\t'<<e.G<<'\t'<<spread(g,"ce")<<'\t'<<agrees<<'\t'<<g.size()
                <<'\t'<<m.transmitted.back()<<'\n';
        }
    }
    auto out=output("phases","mode\tcontexts\tlength\tlayers\tparameters\tkind\ttrials\tmatched"
        "\tprefill_ms\tprefill_low\tprefill_high\tgraph_ms\tforward_ms\tbackward_ms\ttrain_ms"
        "\ttrain_low\ttrain_high\tce\tmax_ce_diff\tpeak_bytes\tmatched_fresh_ms\twindow_prefill_ratio\ttp_sent_mean");
    auto gns=output("noise","kind\tcontexts\tlength\tlayers\tgroups\tS\tG2\tBsimple"
        "\tlo\tupper\tpredictions\tlo_predictions\tupper_predictions\tadjoint_reduce_ms\tmean_positive_fraction\tmatched\tstage");
    Bootstrap b;
    for (auto& [key,s]:stats) {
        auto& [mode,n,t,l,k]=key;
        if (!s.pair.empty()) {
            Estimate sum{};
            for (auto e:s.pair) {sum.S+=e.S;sum.G+=e.G;}
            auto x=b.ratios(s.pair);
            double low=quantile(x,.025),high=quantile(x,.975);
            gns<<k<<'\t'<<n<<'\t'<<t<<'\t'<<l<<'\t'<<s.pair.size()<<'\t'
               <<sum.S/s.pair.size()<<'\t'<<sum.G/s.pair.size()<<'\t'<<sum.ratio()<<'\t'
               <<low<<'\t'<<high<<'\t'<<sum.ratio()*t<<'\t'<<low*t<<'\t'<<high*t<<'\t'
               <<mean(s.noise)<<'\t'<<double(count_if(x.begin(),x.end(),[](double v){return isfinite(v);}))/x.size()<<'\t'<<s.same
               <<'\t'<<(mode=="noise"?"initial":mode)<<'\n';
        } else {
            auto u=b.means(s.p),v=b.means(s.fb);
            auto& m=a.at(k).ms.at(n);
            size_t per=(a.at(k).audit.size()-skip)/n;
            Series matched;
            for (size_t j=0;j<m.service.size();++j)
                if (s.samples.contains(int(j%per))) matched.push_back(m.service[j]);
            out<<mode<<'\t'<<n<<'\t'<<t<<'\t'<<l<<'\t'<<s.parameters<<'\t'<<k<<'\t'
               <<s.p.size()<<'\t'<<s.same<<'\t'<<mean(s.p)<<'\t'<<quantile(u,.025)<<'\t'<<quantile(u,.975)
               <<'\t'<<mean(s.graph)<<'\t'<<mean(s.f)<<'\t'<<mean(s.b)<<'\t'<<mean(s.fb)
               <<'\t'<<quantile(v,.025)<<'\t'<<quantile(v,.975)<<'\t'<<mean(s.loss)<<'\t'<<s.delta
               <<'\t'<<s.peak<<'\t'<<mean(matched)<<'\t'<<mean(s.p)/mean(matched)<<'\t'<<mean(s.transmitted)<<'\n';
        }
    }
}


void streams(const Archive& a,const vector<path>& runs) {
    auto out=output("streams","run\tsteps\tcontexts\tlength\tupdates\tobservations\tposted\tsource_bytes\tproduced_ids\t"
       "selected_targets\tmatched_rows\tcompared_rows\twithin_row_ce_diff\tmax_head_delta_diff\t"
       "initial_delay_ms\tlater_wait_ms\tlate_frames\tmedian_slack_ms\twall_ms\tms_per_step\tpredictions_s\t"
       "host_submit_pct\tcredit_pct\tfirst_ce\tlast_ce\tfirst_10_mean\tlast_10_mean\tpeak_bytes\t"
       "max_tp_ms\tmax_dp_ms\tmax_shared_ms\tmin_head_delta2\tmax_head_delta2");
    auto step=output("steps","run\tstep\tmean_ce\tmax_ce_delta\tmin_head_delta2\tmax_head_delta2\tmax_input_ms"
        "\tmin_slack_ms\tmax_credit_ms\tmax_encode_ms\tmax_submit_ms\telapsed_ms\tlocal2\tmean2\tS\tG2");
    for (auto& f:runs) {
        map<int,Group> batch;
        map<int,Row> requests;
        size_t raw=0,ids=0,targets=0,posted=0;
        for (int i=0;i<12;++i) {
            rows(f/(to_string(i)+".tsv"),[&](Row r){
                batch[int(val(r,"iteration"))].push_back(r);
            });
            rows(f/(to_string(i)+".inputs.tsv"),[&](Row r){
                requests[int(val(r,"ordinal"))]=r;
                raw+=val(r,"bytes");
                ids+=val(r,"ids");
                targets+=val(r,"targets");
                posted+=val(r,"bytes")>0;
            });
        }
        string name=f.filename();
        auto& z=batch.at(0);
        auto& x=z.at(0);
        int width=val(x,"contexts"),t=val(x,"length"),n=width/3;
        double wall=maximum(z,"wall_ns");
        int matches=0,compared=0,starved=0;
        double later=0,delay=0,ce_gap=0,head_gap=0,total_submit=0,total_credit=0,max_h=0,min_h=INFINITY;
        Series ce,slack;
        for (auto& [i,g]:batch) {
            double h=maximum(g,"head_delta2"),lo=h;
            auto err=spread(g,"ce");
            double ready=maximum(g,"input_ns"),earliest=INFINITY;
            for (auto& r:g) {
                double diff=val(r,"head_delta2");
                lo=min(lo,diff);
                total_submit+=val(r,"submit_ns");
                total_credit+=val(r,"credit_ns");
                earliest=min(earliest,val(r,"slack_ns"));
                if (i) {
                    slack.push_back(val(r,"slack_ns")*1e-6);
                    starved+=val(r,"input_ns")>0;
                }
                if (x.at("mode")=="fresh") {
                    int j=width*i+int(val(r,"row"))*n;
                    Words w;
                    bool same=true;
                    for (int d=j;d<j+n;++d) {
                        auto& obs=requests.at(d);
                        auto& src=a.at(obs.at("kind"));
                        int idx=val(obs,"doc");
                        auto p=src.doc(idx);
                        auto& ref=src.audit.at(idx);
                        for (auto field:{"start","targets","motion_targets","ids","bytes"})
                            same&=obs.at(field)==ref.at(field);
                        w.insert(w.end(),p,p+t+1);
                        w.insert(w.end(),p+length+1,p+length+1+t);
                    }
                    ++compared;
                    matches+=same && sha(w.data(),w.size())==r.at("sha256");
                }
            }
            if (!i) delay=ready;
            else later+=ready;
            ce_gap=max(ce_gap,err);
            head_gap=max(head_gap,h-lo);
            ce.push_back(total(g,"ce")/g.size());
            max_h=max(max_h,h);
            if (h>0) min_h=min(min_h,lo);
            auto e=noise(g);
            step<<name<<'\t'<<i<<'\t'<<ce.back()<<'\t'<<err<<'\t'<<lo<<'\t'<<h<<'\t'
                <<ready*1e-6<<'\t'<<earliest*1e-6<<'\t'<<maximum(g,"credit_ns")*1e-6<<'\t'
                <<maximum(g,"encode_ns")*1e-6<<'\t'<<maximum(g,"submit_ns")*1e-6<<'\t'
                <<maximum(g,"elapsed_ns")*1e-6<<'\t'<<total(g,"local2")/3<<'\t'
                <<total(g,"mean2")/3<<'\t'<<e.S<<'\t'<<e.G<<'\n';
        }
        size_t r=min<size_t>(10,ce.size());
        auto first=mean(Series(ce.begin(),ce.begin()+r)),last=mean(Series(ce.end()-r,ce.end()));
        out<<name<<'\t'<<batch.size()<<'\t'<<width<<'\t'<<t<<'\t'<<val(batch.rbegin()->second[0],"update")
           <<'\t'<<requests.size()<<'\t'<<posted<<'\t'<<raw<<'\t'<<ids<<'\t'<<targets<<'\t'<<matches<<'\t'
           <<compared<<'\t'<<ce_gap<<'\t'<<head_gap<<'\t'<<delay*1e-6<<'\t'<<later*1e-6<<'\t'<<starved
           <<'\t'<<quantile(slack,.5)<<'\t'<<wall*1e-6<<'\t'<<wall/batch.size()*1e-6<<'\t'
           <<targets*1e9/wall<<'\t'<<100*total_submit/total(z,"wall_ns")<<'\t'
           <<100*total_credit/total(z,"wall_ns")<<'\t'<<ce.front()<<'\t'<<ce.back()<<'\t'<<first<<'\t'
           <<last<<'\t'<<maximum(z,"peak")<<'\t'<<maximum(z,"tp_ns")*1e-6<<'\t'
           <<maximum(z,"dp_ns")*1e-6<<'\t'<<(x.count("shared_ns")?maximum(z,"shared_ns")*1e-6:0)
           <<'\t'<<min_h<<'\t'<<max_h<<'\n';
    }
}
// Calibrate the portable service equation once per measured physical shape.
// Per-source controls use the same decoder and layouts. Only the endpoint
// shape has measured model phase times for every source.
void capacity(const training::Config& cfg,const string& live,double readers,
              double windows,int accumulation,double speed,double scale) {
    using namespace ccc::capacity;
    using Size=tuple<int,int,int>;
    map<Size,map<string,Row>> times;
    map<pair<int,string>,Row> supply;
    map<string,double> targets;
    rows("summary/lineage.tsv",[&](Row r){
        targets[r.at("kind")]=val(r,"ids")/val(r,"docs")-1;
    });
    rows("summary/loader.tsv",[&](Row r){
        supply[{int(val(r,"contexts")),r.at("kind")}]=r;
    });
    rows("summary/phases.tsv",[&](Row r){
        if (r.at("mode")!="phase") return;
        times[{int(val(r,"contexts")),int(val(r,"length")),int(val(r,"layers"))}][r.at("kind")]=r;
    });
    if (times.empty()) return;
    double step=NAN;
    rows("summary/streams.tsv",[&](Row r){
        if (r.at("run")==live) step=val(r,"ms_per_step");
    });
    const auto& m=cfg.model;
    double tail=NAN;
    if (isfinite(step)) {
        Series at;
        for (auto& [_,r]:times.at({cfg.contexts,cfg.length,m.depth})) at.push_back(val(r,"train_ms"));
        tail=max(0.,step-mean(at));
    }
    Shape anchor{cfg.contexts,cfg.length,m.depth,m.width,m.ff,m.vocabulary,m.embedding,m.rows};
    auto out=output("capacity","kind\tcontexts\tlength\tlayers\tparameters\tclock_source\tprefill_ms"
        "\ttrain_ms\ttail_ms\tfresh_ms\tp95_ms\tfresh_prefill_factor\tdata_ms\tdata_all_ms"
        "\treaders_parity\tspeed_parity\tcritical_projection\taccumulate_to_projection\tbatch"
        "\tbatch_efficiency\taccumulate_optimum\tstep_ms\tfull_overlap_ms\tprefill_TF\tproduct_1200_ms"
        "\treaders_1200\tdata_all_1200_ratio\tdata_fraction\twindow_count\twindows_per_doc"
        "\treader_count\tmodel_speed\tassumed_scale\ttrain_prefill_ratio");
    for (auto& [size,by]:times) {
        auto [c,t,l]=size;
        Shape s{c,t,l,m.width,m.ff,m.vocabulary,m.embedding,m.rows};
        auto projected=scale*projected_targets(s.parameters());
        for (auto& k:media) {
            auto& clock=by.contains(k)?by.at(k):by.at("text");
            auto& src=supply.at({c,k});
            auto n=targets.at(k);
            ServiceTimes ms{val(src,"mean_ms"),1000./val(src,"window_docs_s"),
                .001*n/val(src,"consume_Mtargets_s"),n,val(clock,"prefill_ms"),
                val(clock,"train_ms"),tail*s.parameters()/anchor.parameters()};
            Policy p{readers,clamp(windows,1.,n/t),accumulation,speed,projected};
            auto x=evaluate(s,ms,p);
            p.windows=n/t;
            auto full=evaluate(s,ms,p);
            double ideal=s.product_ms(1200.);
            out<<k<<'\t'<<c<<'\t'<<t<<'\t'<<l<<'\t'<<fixed<<setprecision(0)<<s.parameters()
               <<defaultfloat<<setprecision(11)<<'\t'<<clock.at("kind")<<'\t'<<x.prefill_ms<<'\t'
               <<x.forward_backward_ms<<'\t'<<ms.update_tail_ms/speed<<'\t'<<ms.fresh_ms<<'\t'
               <<val(src,"p95_ms")<<'\t'<<x.empty_queue_ratio<<'\t'<<x.data_ms<<'\t'<<full.data_ms
               <<'\t'<<x.readers_at_parity<<'\t'<<x.model_speed_at_parity<<'\t'<<projected
               <<'\t'<<ceil(projected/s.predictions())<<'\t'<<x.effective_batch<<'\t'<<x.batch_efficiency
               <<'\t'<<x.accumulation_optimum<<'\t'<<x.step_ms<<'\t'<<x.full_overlap_ms
               <<'\t'<<s.flops(true)*1e-12<<'\t'<<ideal<<'\t'<<x.data_ms*readers/ideal
               <<'\t'<<full.data_ms/ideal<<'\t'<<x.data_ms/x.prefill_ms<<'\t'<<clamp(windows,1.,n/t)
               <<'\t'<<n/t<<'\t'<<readers<<'\t'<<speed<<'\t'<<scale<<'\t'
               <<x.forward_backward_ms/x.prefill_ms<<'\n';
        }
    }
}

}
int main(int argc,char** argv) try {
    if (argc!=4 && argc!=9) throw invalid_argument(
        "ccc_metrics throughput-folder config live-run [readers windows accumulation speed critical-scale]");
    auto cfg=training::configure(argv[2]);
    current_path(argv[1]);
    create_directories("summary");
    auto archive=supply();
    vector<path> live,model;
    for (auto& f:directory_iterator("model")) if (f.is_directory()) {
        auto k=f.path().filename().string();
        if (exists(f.path()/"0.inputs.tsv")) live.push_back(f.path());
        else if (k.starts_with("phase-") || k.starts_with("prefill-") || k.starts_with("noise-") ||
                 k.starts_with("post-noise-") || k=="cycle12" || k=="trees12")
            model.push_back(f.path());
    }
    sort(live.begin(),live.end());
    sort(model.begin(),model.end());
    phases(archive,model);
    streams(archive,live);
    if (argc==4) capacity(cfg,argv[3],1,1,1,1,1);
    else capacity(cfg,argv[3],stod(argv[4]),stod(argv[5]),stoi(argv[6]),stod(argv[7]),stod(argv[8]));
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
