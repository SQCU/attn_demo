// Timed source delivery. Only the consumer clock stands in for compute.
// All source reads, parses, spellings, gathers and output digests are real.
#include "ccc_prefetch.h"
#include "ccc_integrity.h"
#ifdef CCC_FABRIC
#include "ccc_mesh.h"
#endif
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mach/mach_time.h>
#include <sstream>
#include <sys/resource.h>
#include <thread>

namespace {
using namespace ccc;
using std::string;
using std::vector;
struct Pace {Count page,rate;};
struct Case {
    string name;
    Replay draws{0};
    Lookahead plan{};
    vector<Pace> phases;
    Count restart,notice,mean_rate;
    size_t parts=1;
    string lane="all";
    Case(const string& line,Service& service) {
        std::istringstream in(line);
        string order,schedule;
        plan.slots=service.slots();
        if (!(in>>name>>draws.seed>>order>>draws.first>>draws.count>>draws.targets
                >>plan.contexts>>plan.minimum>>plan.maximum>>plan.combine>>schedule>>restart
                >>plan.prime>>notice>>parts>>lane>>plan.burst>>mean_rate) ||
            draws.count==0 || plan.contexts==0) throw std::invalid_argument("invalid prefetch row "+line);
        if (order=="manifest") draws.order=Replay::manifest;
        else if (order!="uniform") throw std::invalid_argument("unknown draw order "+order);
        if (lane!="all") draws=draws.partition(std::stoull(lane),parts);
        if (!parts || !draws.count) throw std::invalid_argument("empty reader partition");
        std::istringstream changes(schedule);
        string entry;
        while (std::getline(changes,entry,',')) {
            auto j=entry.find('=');
            if (j==string::npos) throw std::invalid_argument("use page=targets/s");
            phases.push_back({std::stoull(entry.substr(0,j)),std::stoull(entry.substr(j+1))});
        }
        if (phases.empty() || phases.front().page) throw std::invalid_argument("missing initial pace");
        plan.targets_per_second=forecast(0,0);
        if (plan.burst && (phases.size()!=1 || !mean_rate || mean_rate>plan.targets_per_second ||
            (draws.count%plan.contexts) || (draws.count/plan.contexts)%plan.burst))
            throw std::invalid_argument("burst requires whole cycles and a positive mean at most peak");
    }
    Count forecast(size_t page,size_t phase) const {
        auto result=phases[phase].rate;
        for (auto i=phase+1;i<phases.size() && phases[i].page-page<=notice;++i)
            result=std::max(result,phases[i].rate);
        return result;
    }
};

struct Page {
    Count first,count,rate,k,requests,bytes,issued,ready,due,taken,hold,wait,released;
    double estimate,reads_s;
    Count announced,targets;
};
void record(const string& folder,const string& name,const vector<Page>& pages) {
    std::ofstream out(folder+"/"+name+".tsv");
    out<<"first\tcontexts\ttargets_s\tdepth\treads\tbytes\tissued_ns\tready_ns"
       <<"\tdue_ns\ttaken_ns\thold_ns\twait_ns\treleased_ns\testimated_targets_s"
         "\testimated_reads_s\tannounced_targets_s\ttargets\n"<<std::setprecision(11);
    for (auto& p:pages)
        out<<p.first<<'\t'<<p.count<<'\t'<<p.rate<<'\t'<<p.k<<'\t'<<p.requests<<'\t'
           <<p.bytes<<'\t'<<p.issued<<'\t'<<p.ready<<'\t'<<p.due<<'\t'<<p.taken<<'\t'
           <<p.hold<<'\t'<<p.wait<<'\t'<<p.released<<'\t'<<p.estimate<<'\t'<<p.reads_s<<'\t'<<p.announced<<'\t'<<p.targets<<'\n';
    if (!out) throw std::runtime_error("writing page receipts");
}
void run(const Case& row,Service& service,const string& folder,std::ofstream& out) {
    auto replay=row.draws;
    auto plan=row.plan;
    vector<Page> pages;
    pages.reserve(1+(replay.count-1)/plan.contexts);
    Digest values,identities,lengths;
    struct Totals {Count draws=0,short_draws=0,targets=0;};
    vector<Totals> totals(service.size(replay.source));
    // Optional reference digests in the order each independent reader
    // would see. The unpartitioned digest still covers the original order.
    auto parts=row.lane=="all" && row.parts>1 ? row.parts : 0;
    vector<Digest> part_values(parts),part_identities(parts);
    Reads io,used;
    Count restart=0,total_wait=0,late=0,holds=0,scheduled=0,short_draws=0;
    Count cycle_targets=0,cycle_hold=0;
    size_t phase=0;
    mach_timebase_info_data_t scale;
    mach_timebase_info(&scale);
    const auto start=clock_ns();
    auto due=start;
    while (replay.count) {
        Prefetch queue(service,replay,plan);
        while (!queue.done()) {
            const auto i=pages.size();
            if (phase+1<row.phases.size() && i==row.phases[phase+1].page) ++phase;
            plan.targets_per_second=row.forecast(i,phase);
            queue.rate(plan.targets_per_second);
            const Delivery* p;
            // The external clock can yield while the producer runs. No
            // timer, digest or logging belongs to Prefetch::poll().
            while (!(p=queue.poll())) std::this_thread::sleep_for(std::chrono::microseconds(50));
            auto taken=clock_ns(),rate=row.phases[phase].rate;
            Count n=p->locations.size();
            auto actual=p->predictions();
            scheduled+=actual;
            Count hold=rate ? Count((__uint128_t(actual)*1000000000+rate-1)/rate) : 0;
            if (plan.burst) {
                cycle_targets+=actual;
                if ((i+1)%plan.burst==0) {
                    auto time=Count((__uint128_t(cycle_targets)*1000000000+row.mean_rate-1)/row.mean_rate);
                    hold=std::max(hold,time>cycle_hold?time-cycle_hold:0);
                    cycle_targets=cycle_hold=0;
                } else cycle_hold+=hold;
            }
            // A restarted queue must also prime before the next page.
            auto ready=i && p->first==replay.first ? taken : p->ready_ns;
            Count wait=i && rate && ready>due ? ready-due : 0;
            total_wait+=wait;
            late+=wait!=0;
            holds+=hold;
            used.requests+=p->requests;
            used.bytes+=p->source_bytes;
            pages.push_back({p->first,n,rate,p->depth,p->requests,p->source_bytes,
                p->issued_ns-start,p->ready_ns-start,due-start,taken-start,hold,wait,0,
                p->estimated_targets_s,p->estimated_reads_s,plan.targets_per_second,actual});
            identities.append(p->locations.data(),p->locations.size_bytes());
            values.append(p->words.data(),p->words.size_bytes());
            lengths.append(p->ends.data(),p->ends.size_bytes());
            for (size_t j=0;j<n;++j) {
                auto window=p->window(j);
                auto& aggregate=totals[p->locations[j].document];
                ++aggregate.draws;
                aggregate.targets+=window.size()/2;
                if (window.size()/2!=replay.targets) {++aggregate.short_draws;++short_draws;}
                if (!parts) continue;
                auto part=(p->first+j-row.draws.first)%parts;
                part_identities[part].append(&p->locations[j],sizeof(Location));
                part_values[part].append(window.data(),window.size_bytes());
            }
            // Only missing input shifts the deadline. Absolute deadlines
            // keep timer coalescing from quietly reducing the requested rate.
            due=(i && rate ? due+wait : taken)+hold;
            auto tick=mach_absolute_time(),now=clock_ns();
            if (due>now) mach_wait_until(tick+Count(__uint128_t(due-now)*scale.denom/scale.numer));
            queue.release();
            pages.back().released=clock_ns()-start;
            if (row.restart && pages.size()==row.restart && !queue.done()) {
                restart=queue.cursor();
                break;
            }
        }
        auto next=queue.cursor();
        auto actual=queue.close();
        io.requests+=actual.requests;
        io.bytes+=actual.bytes;
        replay.count-=(next-replay.first)/replay.step;
        replay.first=next;
    }
    auto wall=clock_ns()-start;
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    auto n=row.draws.count;
    out<<row.name<<'\t'<<n<<'\t'<<scheduled<<'\t'<<pages.size()<<'\t'<<io.requests<<'\t'
       <<io.bytes<<'\t'<<io.requests-used.requests<<'\t'<<io.bytes-used.bytes<<'\t'
       <<pages.front().ready<<'\t'<<holds<<'\t'<<late<<'\t'<<total_wait<<'\t'<<wall<<'\t'
       <<scheduled*1.e9/wall<<'\t'<<plan.contexts*plan.maximum*stride(replay.targets)*sizeof(Word)
       <<'\t'<<usage.ru_maxrss<<'\t'<<restart<<'\t'<<identities.finish()<<'\t'<<values.finish()
       <<'\t'<<pages.front().taken<<'\t'<<short_draws<<'\t'<<lengths.finish()<<std::endl;
    std::ofstream origins(folder+"/"+row.name+"-sources.tsv");
    origins<<"document\tlabel\tkind\tordinal\tname\tsplit\tdraws\tshort\ttargets\n";
    for (size_t j=0;j<totals.size();++j) {
        auto& a=totals[j];
        auto o=service.origin(replay.source,j);
        origins<<j<<'\t'<<o.label<<'\t'<<o.kind<<'\t'<<o.ordinal<<'\t'<<o.name<<'\t'
               <<o.split<<'\t'<<a.draws<<'\t'<<a.short_draws<<'\t'<<a.targets<<'\n';
    }
    if (!origins.flush()) throw std::runtime_error("writing source counts");
    record(folder,row.name,pages);
    if (parts) {
        std::ofstream expected(folder+"/"+row.name+"-parts.tsv");
        expected<<"lane\tcontexts\tdraw_sha256\toutput_sha256\n";
        for (size_t i=0;i<parts;++i)
            expected<<i<<'\t'<<row.draws.partition(i,parts).count<<'\t'
                    <<part_identities[i].finish()<<'\t'<<part_values[i].finish()<<'\n';
        if (!expected) throw std::runtime_error("writing lane receipts");
    }
    if (!out) throw std::runtime_error("writing prefetch summary");
    std::cout<<row.name<<" reads "<<io.requests<<" startup_ms "<<pages.front().taken*1.e-6
             <<" late "<<late<<" wait_s "<<total_wait*1.e-9<<" wall_s "<<wall*1.e-9<<std::endl;
}
} // namespace

int main(int argc,char** argv) try {
    std::unique_ptr<Transport> remote;
#ifdef CCC_FABRIC
    if (argc==7 && string(argv[1])=="send") {
        mesh_serve(argv[2],{argv[3],argv[4],argv[5]},std::stoul(argv[6]));
        return 0;
    }
    if (argc<11 || string(argv[1])!="read")
        throw std::invalid_argument("ccc_fabric send EXCHANGE KIND INDEX BLOB SLOTS | read EXCHANGE <ccc_prefetch arguments>");
    remote=mesh_input(argv[2]);
    argv+=2;
    argc-=2;
#endif
    if (argc<9) throw std::invalid_argument(
        "ccc_prefetch kind manifest pack dictionary out workers slots plans.tsv [row ...]");
    std::filesystem::create_directories(argv[5]);
    std::ifstream table(argv[8]);
    std::ofstream out(string(argv[5])+"/runs.tsv");
    string line;
    if (!std::getline(table,line) || !out) throw std::runtime_error("opening prefetch plans or output");
    Service service({{argv[1],argv[2],argv[3],remote.get()}},argv[4],std::stoul(argv[6]),std::stoul(argv[7]));
    std::cout<<argv[1]<<" documents "<<service.size(0)<<" workers "<<service.workers()
             <<" slots "<<service.slots()<<" vocabulary "<<service.vocabulary()<<std::endl;
    out<<"name\tcontexts\ttargets\tpages\treads\tbytes\tdiscarded_reads\tdiscarded_bytes\tfirst_ns"
         "\thold_ns\tlate\twait_ns\twall_ns\ttargets_s\tring_bytes\tpeak_bytes\trestart_cursor"
         "\tdraw_sha256\toutput_sha256\tstart_ns\tshort_contexts\tpage_ends_sha256\n"<<std::setprecision(12);
    vector<Case> rows;
    while (std::getline(table,line)) if (!line.empty()) rows.emplace_back(line,service);
    if (argc==9) for (auto& row:rows) run(row,service,argv[5],out);
    for (int j=9;j<argc;++j) {
        auto it=std::find_if(rows.begin(),rows.end(),[&](auto& r){return r.name==argv[j];});
        if (it==rows.end()) throw std::invalid_argument("unknown prefetch case "+string(argv[j]));
        run(*it,service,argv[5],out);
    }
    return 0;
} catch (const std::exception& err) {
    std::cerr<<err.what()<<std::endl;
    return 1;
}
