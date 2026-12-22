// Offline byte, ID, window and target receipts from the native source.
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
#include <set>
#include <sstream>
#include <vector>
#include "ccc_prefetch.h"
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
void supply() {
    auto audit=output("lineage","kind\tdocs\tinput_bytes\tcl3_bytes\tids\tcontrols\tmotion_values\tmotion_targets"
        "\tmatched_sources\tmatched_tapes\texact_inverse\tmatched_windows\tmatched_batches\tbatch_total");
    auto deliveries=output("deliveries","kind\ttrial\tdocs\ttargets\trecovered\tchecksums\twall_ms\tcores\tscope_crc_sum");
    auto out=output("loader","kind\tcontexts\tlanes\tbatches\tmean_ms\tmedian_ms\tp95_ms\tready_ms\tfirst_ms"
        "\tstream_docs_s\tstream_Mids_s\tresident_docs_s\tingress_ms\tcores\tfull_windows_per_doc\tamortized_ms"
        "\twindow_docs_s\tconsume_Mtargets_s\tconsumed_ms\tmin_window_ms\tmax_window_ms\tbaseline_mean_ms");
    for (auto& k:media) {
        Tape a;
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
}
using namespace ccc::capacity;
using Curves=map<pair<string,string>,vector<Trace>>;
struct Scenario {
    string name;
    Model model;
    bool replay;
};
vector<Scenario> scenarios(const path& file) {
    vector<Scenario> result;
    rows(file,[&](Row& r) {
        Model m{val(r,"parameters"),val(r,"active"),val(r,"peak_tflops"),val(r,"utilization"),
                stoull(r.at("length")),stoull(r.at("iterations")),val(r,"batch_scale")};
        if (!m.length || !m.iterations || !(m.projected()>0) || !(m.targets_s(6)>0)
            || !isfinite(m.projected()) || !isfinite(m.targets_s(6)))
            throw invalid_argument("need a positive batch, context, horizon and throughput in "+r.at("name"));
        result.push_back({r.at("name"),m,stoi(r.at("deadlines"))!=0});
    });
    return result;
}
struct Clocks {
    uint64_t documents=0,targets=0,checksums=0,peak=0;
    int lanes=0;
    double cores=0;
    bool match=false;
};
void arrivals(Curves& curves,const string& kind,const path& file,string mode={}) {
    rows(file,[&](Row& r) {
        auto& runs=curves[{kind,mode.empty()?r.at("route"):mode}];
        auto i=stoull(r.at("trial"));
        if (i>=runs.size()) runs.resize(i+1);
        runs[i].duration=val(r,"wall_ns")*1e-9;
        runs[i].append(stoull(r.at("targets")),stoull(r.at("bytes")),val(r,"ready_ns")*1e-9);
    });
}

void arrival_diagnostics() {
    auto out=output("ordering","kind\troute\tselection\ttrials\tdocuments\tmean_MB_s"
        "\tmax_queue_ms\tp99_queue_ms\tmax_delivery_gap_ms\tp99_delivery_gap_ms"
        "\tavg_parse_ms\tavg_wire_ms\tavg_spell_ms\tavg_read_ms\tmin_MB_s\tmean_cores");
    for (auto& k:media) for (string folder:{"arrivals","ordered"}) {
        struct State {
            Series read,queue,parse,wire,spell,gaps,rates,cpu;
            map<int,double> delivered;
            double total=0,wall=0;
        };
        map<string,State> by;
        auto path=folder+"/"+k;
        rows(path+"-arrivals.tsv.gz",[&](Row& r) {
            auto& a=by[r.at("route")];
            auto& prev=a.delivered[stoi(r.at("trial"))];
            auto ready=val(r,"ready_ns");
            if (prev) a.gaps.push_back(max(0.,ready-prev)*1e-6);
            prev=max(ready,prev);
            a.read.push_back((val(r,"loaded_ns")-val(r,"offered_ns"))*1e-6);
            a.queue.push_back((val(r,"start_ns")-val(r,"loaded_ns"))*1e-6);
            a.parse.push_back((val(r,"parsed_ns")-val(r,"start_ns"))*1e-6);
            a.wire.push_back((val(r,"canonical_ns")-val(r,"parsed_ns"))*1e-6);
            a.spell.push_back((val(r,"spelled_ns")-val(r,"canonical_ns"))*1e-6);
        });
        rows(path+"-service.tsv.gz",[&](Row& r){
            auto& a=by.at(r.at("route"));
            a.rates.push_back(val(r,"bytes")*1000/val(r,"wall_ns"));
            a.cpu.push_back(val(r,"cpu_ns")/val(r,"wall_ns"));
            a.total+=val(r,"bytes");
            a.wall+=val(r,"wall_ns");
        });
        for (auto& [mode,a]:by) {
            out<<k<<'\t'<<mode<<'\t'<<(folder=="ordered"?"oldest_ready":"low_bit")
               <<'\t'<<a.rates.size()<<'\t'<<a.queue.size()<<'\t'<<a.total*1000/a.wall
               <<'\t'<<quantile(a.queue,1.)<<'\t'<<quantile(a.queue,.99)
               <<'\t'<<quantile(a.gaps,1.)<<'\t'<<quantile(a.gaps,.99)
               <<'\t'<<mean(a.parse)<<'\t'<<mean(a.wire)<<'\t'<<mean(a.spell)<<'\t'<<mean(a.read)
               <<'\t'<<quantile(a.rates,0)<<'\t'<<mean(a.cpu)<<'\n';
        }
    }
}

Curves traces() {
    Curves curves;
    auto out=output("service","kind\troute\ttrial\tdocs\tbytes\ttargets\tseconds\tMB_s\tMtargets_s"
        "\tbytes_per_target\tthreads\tcpu_seconds_per_s\tpeak_bytes\tmatched_windows\tmatched_crc"
        "\tmatched_targets\tfirst_ms\tmax_gap_ms");
    auto lineage=output("reproduction","kind\tdocs\tdeclared\tmatched_packs\tmatched_chart_hashes"
        "\tmatched_source_hashes\tmatched_canonical_tapes\tmatched_windows\tmin_bytes");
    for (auto& k:media) {
        string root="ordered/"+k;
        map<string,Row> reference,publication;
        rows("native/"+k+"-native.tsv.gz",[&](Row& r){reference[r.at("file")]=r;});
        rows("publications/"+(k=="motion"?"video":k)+".tsv.gz",[&](Row& r){publication[r.at("file")]=r;});
        int docs=0,packs=0,original=0,ids=0,selected=0,charts=0;
        uint64_t smallest=UINT64_MAX;
        rows(root+"-native.tsv.gz",[&](Row& r) {
            auto& expected=reference.at(r.at("file"));
            auto& pub=publication.at(r.at("file"));
            ++docs;
            smallest=min(smallest,uint64_t(stoull(r.at("bytes"))));
            bool same=pub.at("source_sha256")==r.at("source_sha256") && pub.at("equal")=="1";
            packs+=same;
            charts+=same && !pub.at("chart_sha256").empty();
            original+=r.at("source")=="1" && expected.at("source_sha256")==r.at("source_sha256");
            ids+=expected.at("tape_sha256")==r.at("tape_sha256") && expected.at("ids")==r.at("ids");
            selected+=expected.at("window_sha256")==r.at("window_sha256");
        });
        lineage<<k<<'\t'<<docs<<'\t'<<reference.size()<<'\t'<<packs<<'\t'<<charts<<'\t'
               <<original<<'\t'<<ids<<'\t'<<selected<<'\t'<<smallest<<'\n';
        auto windows=read("native/"+k+".windows.gz");
        string expected=ccc::digest(windows.data(),windows.size());
        map<pair<string,size_t>,Clocks> clocks;
        arrivals(curves,k,root+"-arrivals.tsv.gz");
        rows(root+"-service.tsv.gz",[&](Row& r){
            auto key=make_pair(r.at("route"),size_t(stoull(r.at("trial"))));
            clocks[key]={stoull(r.at("docs")),stoull(r.at("targets")),stoull(r.at("crc_match")),
                stoull(r.at("peak_bytes")),stoi(r.at("lanes")),val(r,"cpu_ns")/val(r,"wall_ns"),
                r.at("batch_sha256")==expected};
        });
        for (auto& [key,c]:clocks) {
            auto& [mode,i]=key;
            auto& t=curves.at({k,mode}).at(i);
            double prev=0,gap=0;
            for (auto& p:t.prefix) {
                if (prev) gap=max(gap,p.seconds-prev);
                prev=p.seconds;
            }
            auto s=t.service();
            out<<k<<'\t'<<mode<<'\t'<<i<<'\t'<<t.prefix.size()<<'\t'<<s.bytes<<'\t'<<s.targets
               <<'\t'<<s.seconds<<'\t'<<s.bytes_s()*1e-6<<'\t'<<s.targets_s()*1e-6
               <<'\t'<<s.bytes_per_target()<<'\t'<<c.lanes<<'\t'<<c.cores<<'\t'<<c.peak
               <<'\t'<<c.match<<'\t'<<c.checksums<<'\t'<<(c.targets==s.targets && c.documents==t.prefix.size())
               <<'\t'<<t.prefix.front().seconds*1000<<'\t'<<gap*1000<<'\n';
        }
    }
    return curves;
}

// The ordered consumer actually reads all scopes and shifted IDs. Its
// clocks include backpressure from holding a tape until its last window.
// Only the stopwatch boundaries depend on the requested update size.
void deliveries(Curves& curves) {
    auto out=output("updates","kind\ttrial\tbudget\tdocuments\tsource_bytes\ttargets"
        "\twindow_targets\twindows\tshort_windows\tcomplete_updates\ttail_targets"
        "\tcrc_matches\tscope_sum_match\tfirst_ms\tfirst_100_ms\tp99_gap_ms"
        "\tmax_gap_ms\tseconds\tcores\tpeak_bytes\tMB_s\tMtargets_s");
    for (auto& k:media) {
        auto stem="delivery/"+k;
        arrivals(curves,k,stem+"-output.tsv.gz","delivery");
        struct Trial {
            uint64_t budget=0,targets=0,count=0,tail=0,windows=0,shorts=0;
            uint64_t match=0,scope=0,reference=0,peak=0;
            double first=0,hundred=0,prev=0,cores=0;
            Series gaps;
        };
        map<size_t,Trial> trials;
        rows("ordered/"+k+"-service.tsv.gz",[&](Row& r) {
            if (r.at("route")=="drain")
                trials[stoull(r.at("trial"))].reference=stoull(r.at("scope_crc_sum"));
        });
        rows(stem+"-output.tsv.gz",[&](Row& r) {
            auto& t=trials.at(stoull(r.at("trial")));
            t.match+=stoull(r.at("crc_match"));
            t.scope+=stoull(r.at("scope_crc"));
            t.peak=stoull(r.at("peak_bytes"));
            t.cores=val(r,"cpu_ns")/val(r,"wall_ns");
        });
        rows(stem+"-updates.tsv.gz",[&](Row& r) {
            auto& t=trials.at(stoull(r.at("trial")));
            auto i=stoull(r.at("update")),n=stoull(r.at("targets"));
            t.budget=stoull(r.at("budget"));
            t.targets+=n;
            t.windows+=stoull(r.at("windows"));
            t.shorts+=stoull(r.at("short_windows"));
            double ms=val(r,"ready_ns")*1.e-6;
            if (n==t.budget) {
                ++t.count;
                if (!i) t.first=ms;
                else t.gaps.push_back(ms-t.prev);
                if (i==99) t.hundred=ms;
            } else t.tail=n;
            t.prev=ms;
        });
        for (auto& [i,t]:trials) {
            const auto& trace=curves.at({k,"delivery"}).at(i);
            auto s=trace.service();
            out<<k<<'\t'<<i<<'\t'<<t.budget<<'\t'<<trace.prefix.size()<<'\t'<<s.bytes
               <<'\t'<<s.targets<<'\t'<<t.targets<<'\t'<<t.windows<<'\t'<<t.shorts
               <<'\t'<<t.count<<'\t'<<t.tail<<'\t'<<t.match<<'\t'<<(t.scope==t.reference)
               <<'\t'<<t.first<<'\t'<<t.hundred<<'\t'<<quantile(t.gaps,.99)
               <<'\t'<<quantile(t.gaps,1.)<<'\t'<<s.seconds<<'\t'<<t.cores
               <<'\t'<<t.peak<<'\t'<<s.bytes_s()*1.e-6<<'\t'<<s.targets_s()*1.e-6<<'\n';
        }
    }
}

// A longer read can serve consecutive contexts with one shared boundary ID.
// Keep the measured rate independent of any particular model scenario.
void reads() {
    auto out=output("reads","kind\ttargets_per_read\tdocuments\tinput_bytes\tuseful_targets"
        "\tsame_tapes\tmatched_windows\ttrials\tmatched_passes\tmean_seconds\tMB_s"
        "\ttargets_s\tmin_targets_s\tmax_targets_s\tbytes_per_target");
    for (auto& k:media) {
        map<string,Row> reference;
        rows("native/"+k+"-native.tsv.gz",[&](Row r){reference[r.at("file")]=r;});
        for (size_t n:{length,2*length,3*length}) {
            auto root=n==length?"ordered/"+k:"reads/"+to_string(n)+"/"+k;
            if (!exists(root+"-service.tsv.gz")) continue;
            auto data=read((n==length?"native/"+k:root)+".windows.gz");
            auto expected=ccc::digest(data.data(),data.size());
            size_t docs=0,same=0,windows=0,passes=0;
            uint64_t bytes=0;
            rows(root+"-native.tsv.gz",[&](Row& r){
                auto& ref=reference.at(r.at("file"));
                same+=ref.at("tape_sha256")==r.at("tape_sha256")
                    && ref.at("source_sha256")==r.at("source_sha256") && ref.at("ids")==r.at("ids");
                auto block=string_view(data).substr(docs*stride(n)*sizeof(Word),stride(n)*sizeof(Word));
                windows+=r.at("window_sha256")==ccc::digest(block.data(),block.size());
                bytes+=stoull(r.at("bytes"));
                ++docs;
            });
            Series durations;
            rows(root+"-service.tsv.gz",[&](Row& r){
                if (r.at("route")!="sample") return;
                durations.push_back(val(r,"wall_ns")*1e-9);
                passes+=r.at("batch_sha256")==expected && stoull(r.at("targets"))==docs*n;
            });
            Supply s{bytes,docs*n,mean(durations)};
            out<<k<<'\t'<<n<<'\t'<<docs<<'\t'<<bytes<<'\t'<<s.targets<<'\t'<<same<<'\t'
               <<windows<<'\t'<<durations.size()<<'\t'<<passes<<'\t'<<s.seconds<<'\t'
               <<s.bytes_s()*1e-6<<'\t'<<s.targets_s()<<'\t'<<s.targets/quantile(durations,1.)
               <<'\t'<<s.targets/quantile(durations,0.)<<'\t'<<s.bytes_per_target()<<'\n';
        }
    }
}

void predict(const vector<Scenario>& jobs,const Curves& curves,const map<string,double>& weights={}) {
    const vector<pair<string,double>> phases{{"train",6.},{"prefill",2.},{"backward",4.}};
    map<pair<string,string>,Mixture> mix;
    auto blend=output("mixture","name\troute\tphase\tallocation\ttargets_s\tbytes_per_target"
        "\tbytes_s\tbytes_update\tshared_readers\theadroom");
    auto cap=output("capacity","name\tkind\troute\tphase\tparameters\tactive\tpeak_tflops\tutilization"
        "\tlength\tbatch_scale\tcontexts\ttargets_update\tseconds_update\ttargets_s\tbytes_target"
        "\tsource_bytes_update\tsource_bytes_s\tsupply_bytes_s\tmin_supply_bytes_s\theadroom"
        "\tmin_headroom\tengines_parity\tpeak_tflops_parity\tmax_input_B_target\ttoken_bytes_s"
        "\tids_and_scopes_bytes_s\tpasses_horizon\tactive_at_parity\tmin_windows_slowest"
        "\tuseful_targets_s\tsource_ms_update\tslowest_source_ms_update");
    auto clock=output("deadlines","name\tkind\troute\tphase\ttrial\tcontexts_per_request\titerations"
        "\tgroups\tstarter_ms\tmin_lead_ms\tlead_group\tmin_slots\tone_slot_late\tone_slot_worst_ms"
        "\ttrace_passes\tfinite_horizon_bytes\tmin_slots_late\tless_one_late\tsteady"
        "\tinitial_source_bytes\tmax_ring_bytes");
    auto reuse=output("reuse","name\tkind\tphase\twindows_per_doc\tbytes_target\tbytes_s\tservice_seconds"
        "\tmean_headroom\tmin_headroom");
    for (auto& [key,trial]:curves) {
        auto& [k,mode]=key;
        auto service=trial.front().service();
        Series elapsed;
        for (auto& t:trial) elapsed.push_back(t.duration);
        service.seconds=mean(elapsed);
        Supply slow=service;
        slow.seconds=*max_element(elapsed.begin(),elapsed.end());
        auto& full=curves.at({k,mode=="delivery"?"delivery":"drain"});
        double longest=0;
        for (auto& t:full) longest=max(longest,t.duration);
        mix[{mode,"targets"}].add(service,weights.empty()?1:weights.at(k));
        mix[{mode,"documents"}].add(service,double(service.targets)/trial.front().prefix.size());
        mix[{mode,"bytes"}].add(service,1/service.bytes_per_target());
        for (auto& job:jobs) {
            auto& m=job.model;
            for (auto& [phase,cost]:phases) {
                auto avg=evaluate(m,service,cost),worst=evaluate(m,slow,cost);
                auto all=m.batch()*m.iterations;
                cap<<job.name<<'\t'<<k<<'\t'<<mode<<'\t'<<phase<<'\t'<<m.parameters<<'\t'
                   <<m.active<<'\t'<<m.peak_tflops<<'\t'<<m.utilization<<'\t'<<m.length<<'\t'
                   <<m.batch_scale<<'\t'<<m.contexts()<<'\t'<<m.batch()<<'\t'<<avg.seconds_per_update
                   <<'\t'<<avg.targets_s<<'\t'<<service.bytes_per_target()<<'\t'<<avg.bytes_per_update
                   <<'\t'<<avg.bytes_s<<'\t'<<service.bytes_s()<<'\t'<<slow.bytes_s()<<'\t'<<avg.headroom
                   <<'\t'<<worst.headroom<<'\t'<<avg.source_engines<<'\t'<<avg.parity_tflops
                   <<'\t'<<service.bytes_s()/avg.targets_s<<'\t'<<2*avg.targets_s
                   <<'\t'<<double(sizeof(Word)*stride(m.length))*avg.targets_s/m.length
                   <<'\t'<<double(all)/service.targets<<'\t'<<m.active*avg.source_engines
                   <<'\t'<<full.front().windows_for(longest*avg.targets_s,m.length)
                   <<'\t'<<service.targets_s()<<'\t'<<m.batch()*1000./service.targets_s()
                   <<'\t'<<m.batch()*1000./slow.targets_s()<<'\n';
                if (mode=="drain" && phase!="backward") {
                    // Bound partial reuse with the measured cost of actually
                    // consuming the entire tape, including the final residue.
                    for (uint64_t w:{1,2,3,4,8,16,32,64,128,256,512,1024,2048,4096,8192}) {
                        auto count=trial.front().available(w*m.length);
                        Supply limited{service.bytes,count,service.seconds};
                        auto r=evaluate(m,limited,cost);
                        reuse<<job.name<<'\t'<<k<<'\t'<<phase<<'\t'<<w<<'\t'<<limited.bytes_per_target()
                             <<'\t'<<r.bytes_s<<'\t'<<service.seconds<<'\t'<<r.headroom
                             <<'\t'<<r.headroom*service.seconds/slow.seconds<<'\n';
                        if (count==service.targets) break;
                    }
                }
                if (!job.replay || phase=="backward") continue;
                for (size_t i=0;i<trial.size();++i) {
                    auto& t=trial[i];
                    for (auto q:set<uint64_t>{1,64,m.contexts()}) {
                        if (q>m.contexts()) continue;
                        Schedule run(m,t,cost,q);
                        auto r=run.reserve();
                        auto bytes=t.before(all).bytes;
                        auto first=t.before(q*m.length).bytes;
                        clock<<job.name<<'\t'<<k<<'\t'<<mode<<'\t'<<phase<<'\t'<<i<<'\t'<<q
                             <<'\t'<<m.iterations<<'\t'<<r.groups<<'\t'<<r.first*1e3<<'\t'
                             <<r.lead*1e3<<'\t'<<r.lead_index<<'\t'<<r.slots<<'\t'<<r.late_one_slot
                             <<'\t'<<r.one_slot_delay*1e3<<'\t'<<r.passes<<'\t'<<bytes
                             <<'\t'<<run.miss(r.slots).first<<'\t'
                             <<(r.slots>1?run.miss(r.slots-1).first:0)<<'\t'
                             <<(t.service().targets_s()>=avg.targets_s)<<'\t'<<first
                             <<'\t'<<r.slots*q*stride(m.length)*sizeof(Word)<<'\n';
                    }
                }
            }
        }
    }
    for (auto& [key,pool]:mix) for (auto& job:jobs) for (auto& [phase,cost]:phases) {
        auto& m=job.model;
        double r=m.targets_s(cost),b=pool.bytes_s(1.);
        blend<<job.name<<'\t'<<key.first<<'\t'<<phase<<'\t'<<key.second<<'\t'<<r<<'\t'
             <<b<<'\t'<<pool.bytes_s(r)<<'\t'<<b*m.batch()<<'\t'<<pool.engines(r)
             <<'\t'<<1./pool.engines(r)<<'\n';
    }
}


// Pending work changes the number of full reads. This is separate from
// the earlier fixed-increment replay of ordered document completions.
void horizons(const vector<Scenario>& jobs) {
    Series durations;
    double wall=0,bytes=0;
    rows("baseline/mpeg-arrivals.tsv.gz",[&](Row& r){
        if (r.at("route")!="sample") return;
        durations.push_back(val(r,"ready_ns")-val(r,"offered_ns"));
        wall=val(r,"wall_ns");
        bytes+=val(r,"bytes");
    });
    auto count=durations.size();
    auto reads_s=count*1.e9/wall;
    auto p95=uint64_t(quantile(durations,.95));
    auto table=output("horizons","scenario\tphase\tpopulation\ttargets_s\treads_s\tp95_ns"
        "\tprojected_k\tactive_k\tpending\tmean_distinct\tmean_targets_s\tmean_bytes_s\tmeets_rate");
    for (auto& job:jobs) for (auto cost:{2,6}) for (size_t n:{1024,65536,1048576}) {
        auto& m=job.model;
        auto rate=m.targets_s(cost);
        // Only arithmetic uses the high ceiling. No corresponding storage.
        ccc::Horizon projection({0,24,64,2,1ULL<<32,0,true},{0,0,0,m.batch(),size_t(m.length)},n);
        auto depth=projection.desired(reads_s,rate,p95);
        auto active=min<size_t>(depth,64),h=projection.horizon(active);
        double d=projection.distinct(h),supply=reads_s*m.length*h/d;
        table<<job.name<<'\t'<<(cost==2?"prefill":"update")<<'\t'<<n<<'\t'<<rate<<'\t'
             <<reads_s<<'\t'<<p95<<'\t'<<depth<<'\t'<<active<<'\t'<<h<<'\t'<<d<<'\t'
             <<supply<<'\t'<<rate/m.length*d/h*bytes/count<<'\t'<<(supply>=rate)<<'\n';
    }
}

void prefetch(const vector<Scenario>& jobs,const map<string,Row>& plans) {
    horizons(jobs);
    auto summary=output("runs","series\thost\tname\tcontexts\ttargets\tpages\treads\tbytes"
        "\tbytes_per_target\tcontexts_per_read\tdiscarded_reads\tfirst_ms\tstart_ms\thold_s\tlate"
        "\tlast_late_page\twait_s\tmax_wait_ms\twall_s\telapsed_targets_s\tmin_depth\tmax_depth"
        "\tfinal_depth\tring_bytes\tmin_slack_ms\tmax_poll_lag_ms\tclock_residual_ms\tpeak_bytes"
        "\tinitial_ready_pages");
    auto phases=output("phases","series\thost\tname\tbegin_page\tend_page\ttargets_s\tstart_k"
        "\tmin_k\tmax_k\tend_k\tlate\twait_ms\tfirst_ordinal");
    auto identities=output("identity","order\tfirst\tstep\tcontexts\ttargets\tseed\tobservations"
        "\tdraw_versions\toutput_versions\tdraw_sha256\toutput_sha256");
    struct Seen {int n=0;set<string> draws,outputs;};
    map<string,Seen> match;
    auto observe=[&](const Row& plan,const Row& r,uint64_t rank,uint64_t step) {
        auto& seen=match[plan.at("order")+"\t"+to_string(stoull(plan.at("first"))+rank)+"\t"
            +to_string(step)+"\t"+r.at("contexts")+"\t"+plan.at("targets")+"\t"+plan.at("seed")];
        ++seen.n;
        seen.draws.insert(r.at("draw_sha256"));
        seen.outputs.insert(r.at("output_sha256"));
    };
    set<path> runs;
    for (auto& f:recursive_directory_iterator("raw"))
        if (f.path().filename()=="runs.tsv") runs.insert(f.path().parent_path());
    ofstream chart("summary/traces.js");
    chart<<"const prefetchTraces = {\n"<<setprecision(9);
    for (auto& dir:runs) rows(dir/"runs.tsv",[&](Row& run) {
        auto series=dir.parent_path().filename().string(),host=dir.filename().string();
        auto name=run.at("name"),key=series+"\t"+host+"\t"+name;
        auto& plan=plans.at(name);
        auto cycle=stoi(plan.at("burst_pages"));
        bool lane=plan.at("lane")!="all";
        auto m=stoull(plan.at("parts"));
        observe(plan,run,lane?stoull(plan.at("lane")):0,lane?m:1);
        if (!lane && m>1) rows(dir/(name+"-parts.tsv"),[&](Row& r) {
            observe(plan,r,stoull(r.at("lane")),m);
        });
        bool graph=series=="paced" && (name=="vary" || name=="lead" || name=="sixteen" ||
            name=="thirtytwo" || name=="sixtyfour" || name=="deep" ||
            (name=="double" && host=="m6v1") || name=="continuous");
        graph|=series=="burst" && host=="m6v7" && (name=="burst" || name=="shallow");
        double first=0,slack=INFINITY,lag=0,worst=0,total=0,depth=0;
        double low=INFINITY,high=0,rate=0,lo=0,hi=0,k0=0,wait=0,ordinal=0;
        int page=0,last=-1,begin=0,late=0,initial=0;
        auto write_phase=[&] {
            phases<<key<<'\t'<<begin<<'\t'<<page<<'\t'<<rate<<'\t'<<k0<<'\t'<<lo<<'\t'
                  <<hi<<'\t'<<depth<<'\t'<<late<<'\t'<<wait*1.e-6<<'\t'<<ordinal<<'\n';
        };
        rows(dir/(name+".tsv"),[&](Row& p) {
            auto r=val(p,"targets_s"),k=val(p,"depth"),taken=val(p,"taken_ns");
            double due=val(p,"due_ns"),ready=val(p,"ready_ns"),gap=val(p,"wait_ns");
            if (!page) {
                first=taken;
                if (graph) chart<<name<<":{host:"<<quoted(host)<<",start:"<<first*1.e-9
                                <<",reads:"<<run.at("reads")<<",pages:[\n";
            }
            if (initial==page && ready<=first) ++initial;
            if (!page || r!=rate || (cycle && !(page%cycle))) {
                if (page) write_phase();
                begin=page;rate=r;k0=lo=hi=k;wait=late=0;ordinal=val(p,"first");
            }
            if (gap) {++late;last=page;}
            if (page && r) {
                slack=min(slack,due-ready);
                lag=max(lag,taken-max(ready,due));
            }
            total+=gap;
            worst=max(worst,gap);
            wait+=gap;
            low=min(low,k);high=max(high,k);depth=k;
            lo=min(lo,k);hi=max(hi,k);
            if (graph) chart<<'['<<r<<','<<val(p,"announced_targets_s")<<','<<k<<','
                <<(page?(due-ready)*1.e-6:0)<<','<<total*1.e-6<<"],\n";
            ++page;
        });
        write_phase();
        if (graph) chart<<"]},\n";
        auto targets=val(run,"targets"),wall=val(run,"wall_ns"),hold=val(run,"hold_ns");
        summary<<key<<'\t'<<run.at("contexts")<<'\t'<<run.at("targets")<<'\t'<<page<<'\t'
               <<run.at("reads")<<'\t'<<run.at("bytes")<<'\t'<<val(run,"bytes")/targets<<'\t'
               <<val(run,"contexts")/val(run,"reads")<<'\t'<<run.at("discarded_reads")<<'\t'
               <<val(run,"first_ns")*1.e-6<<'\t'<<first*1.e-6<<'\t'<<hold*1.e-9<<'\t'
               <<run.at("late")<<'\t'<<last<<'\t'<<total*1.e-9<<'\t'<<worst*1.e-6<<'\t'
               <<wall*1.e-9<<'\t'<<targets*1.e9/wall<<'\t'<<low<<'\t'<<high<<'\t'<<depth<<'\t'
               <<run.at("ring_bytes")<<'\t';
        if (hold) summary<<slack*1.e-6<<'\t'<<lag*1.e-6<<'\t'<<(wall-first-hold-total)*1.e-6;
        else summary<<"NA\tNA\tNA";
        summary<<'\t'<<run.at("peak_bytes")<<'\t'<<initial<<'\n';
    });
    chart<<"};\n";
    for (auto& [k,v]:match) identities<<k<<'\t'<<v.n<<'\t'<<v.draws.size()<<'\t'
        <<v.outputs.size()<<'\t'<<*v.draws.begin()<<'\t'<<*v.outputs.begin()<<'\n';
}

// An offline atlas opened with file:// cannot fetch its own TSV files.
// Carry the original tables verbatim so the viewer has no second
// implementation of the planner or dependency on a local server.
void atlas() {
    ofstream out("summary/curves.js");
    for (string table:{"capacity","deadlines","updates","reads"}) {
        istringstream in(read("summary/"+table+".tsv"));
        out<<"const ccc_"<<table<<" = [\n";
        for (string line;getline(in,line);) out<<quoted(line)<<",\n";
        out<<"];\n";
    }
}
}
int main(int argc,char** argv) try {
    if (argc==5 && string_view(argv[1])=="--prefetch") {
        auto jobs=scenarios(argv[3]);
        map<string,Row> plans;
        rows(argv[4],[&](Row& r){plans[r.at("name")]=r;});
        current_path(argv[2]);
        create_directories("summary");
        prefetch(jobs,plans);
        return 0;
    }
    if (argc>=7 && string_view(argv[1])=="--plan" && (argc-4)%3==0) {
        auto jobs=scenarios(argv[2]);
        Curves curves;
        map<string,double> weights;
        for (int i=4;i<argc;i+=3) {
            weights[argv[i]]=stod(argv[i+1]);
            arrivals(curves,argv[i],argv[i+2]);
        }
        create_directories(argv[3]);
        current_path(argv[3]);
        create_directories("summary");
        predict(jobs,curves,weights);
        return 0;
    }
    if (argc!=3) throw invalid_argument("ccc_metrics throughput-folder scenarios.tsv\n"
        "ccc_metrics --prefetch prefetch-folder scenarios.tsv plans.tsv\n"
        "ccc_metrics --plan scenarios.tsv destination source weight arrivals.tsv[.gz] [...]");
    auto jobs=scenarios(argv[2]);
    current_path(argv[1]);
    create_directories("summary");
    supply();
    arrival_diagnostics();
    auto curves=traces();
    deliveries(curves);
    reads();
    predict(jobs,curves);
    atlas();
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
