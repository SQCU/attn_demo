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
#include <random>
#include <set>
#include <sstream>
#include <vector>
#include "ccc_training.h"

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



}
int main(int argc,char** argv) try {
    if (argc!=2) throw invalid_argument("ccc_metrics throughput-folder");
    current_path(argv[1]);
    create_directories("summary");
    supply();
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
