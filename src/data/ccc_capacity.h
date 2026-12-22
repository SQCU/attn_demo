#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace ccc::capacity {
// A speedrun-sized update is a workload assumption. Nothing here calls a
// decoder or estimates compute throughput from an observed training loop.
struct Model {
    double parameters;
    double active;
    double peak_tflops;
    double utilization;
    uint64_t length;
    uint64_t iterations;
    double batch_scale;
    double reference_parameters=123532032.;   // 12 x 768, tied 50257-token head
    double reference_targets=524288.;         // 512 sequences x 1024 targets
    double projected() const {
        return batch_scale*reference_targets*parameters/reference_parameters;
    }
    uint64_t contexts() const {
        return std::max<int64_t>(1,std::llround(projected()/length));
    }
    uint64_t batch() const {return contexts()*length;}
    double targets_s(double flops_per_weight) const {
        return peak_tflops*1.e12*utilization/(flops_per_weight*active);
    }
};

// Use sums over the same documents. A completed tape of N IDs supplies
// N-1 next-ID targets. Each sampled window supplies its observed width.
struct Supply {
    uint64_t bytes,targets;
    double seconds;
    double bytes_per_target() const {return double(bytes)/targets;}
    double bytes_s() const {return bytes/seconds;}
    double targets_s() const {return targets/seconds;}
};
struct Rate {
    double targets_s,bytes_s,bytes_per_update,seconds_per_update;
    double source_engines,headroom,parity_tflops;
};
inline Rate evaluate(const Model& model,const Supply& source,double flops_per_weight) {
    double r=model.targets_s(flops_per_weight);
    double input=r*source.bytes_per_target();
    double engines=r/source.targets_s();
    return {r,input,model.batch()*source.bytes_per_target(),model.batch()/r,
            engines,1/engines,model.peak_tflops/engines};
}

// Weights are fractions of useful training targets. A shared processor
// pays the sum of its time shares. Independent processors pay their own.
struct Mixture {
    double weight=0,bytes=0,seconds=0;
    void add(const Supply& source,double targets) {
        weight+=targets;
        bytes+=targets*source.bytes_per_target();
        seconds+=targets/source.targets_s();
    }
    double bytes_s(double rate) const {return rate*bytes/weight;}
    double engines(double rate) const {return rate*seconds/weight;}
};

// Each source tape preserves its own order. A document becomes available
// after all earlier documents in the declared order have been released.
// The parallel producers can finish in any order.
struct Arrival {
    uint64_t targets;
    uint64_t bytes;
    double seconds;
};
struct Trace {
    std::vector<Arrival> prefix;
    double duration=0;
    void append(uint64_t targets,uint64_t bytes,double ready) {
        auto last=prefix.empty()?Arrival{}:prefix.back();
        prefix.push_back({last.targets+targets,last.bytes+bytes,std::max(last.seconds,ready)});
    }
    Supply service() const {return {prefix.back().bytes,prefix.back().targets,duration};}
    uint64_t available(uint64_t per_document) const {
        uint64_t count=0,last=0;
        for (auto& a:prefix) {
            count+=std::min(a.targets-last,per_document);
            last=a.targets;
        }
        return count;
    }
    // Conservative reuse estimate. Charge even the work of draining every
    // target. A zero result means that even a full pass cannot keep up.
    uint64_t windows_for(double demand,uint64_t length) const {
        if (demand>prefix.back().targets) return 0;
        uint64_t lo=1,hi=1;
        while (available(hi*length)<demand) hi*=2;
        while (lo<hi) {
            auto mid=lo+(hi-lo)/2;
            if (available(mid*length)<demand) lo=mid+1;
            else hi=mid;
        }
        return lo;
    }
    // Above one observed pass, repeat its cadence. Charge a whole final
    // document, including when the request terminates inside a tape.
    Arrival before(uint64_t targets) const {
        auto s=service();
        auto whole=(targets-1)/s.targets;
        auto rest=targets-whole*s.targets;
        auto it=std::lower_bound(prefix.begin(),prefix.end(),rest,
            [](const Arrival& x,uint64_t n){return x.targets<n;});
        return {whole*s.targets+it->targets,whole*s.bytes+it->bytes,whole*duration+it->seconds};
    }
};
struct Reserve {
    double lead,first,last,one_slot_delay;
    uint64_t slots,groups,late_one_slot,lead_index,passes;
};
struct Schedule {
    struct Group {double due,ready;};
    std::vector<Group> groups;
    uint64_t passes;
    double lead=0;
    size_t limiting=0;
    Schedule(const Model& model,const Trace& trace,double cost,uint64_t chunk) {
        uint64_t unit=(chunk?std::min(chunk,model.contexts()):model.contexts())*model.length;
        uint64_t total=model.batch()*model.iterations;
        double rate=model.targets_s(cost);
        passes=1+(total-1)/trace.service().targets;
        groups.reserve(model.iterations*(1+(model.batch()-1)/unit));
        uint64_t seen=0;
        while (seen<total) {
            auto next=seen+std::min(unit,model.batch()-seen%model.batch());
            Group g{seen/rate,trace.before(next).seconds};
            if (g.ready-g.due>lead) {lead=g.ready-g.due;limiting=groups.size();}
            groups.push_back(g);
            seen=next;
        }
    }
    // Start producer "lead" seconds early. Slot k can be reserved only
    // after the consumer takes the preceding group that occupied it.
    // Subtract the cumulative unthrottled ready time from both sides of
    // the recurrence. Only the maximum offset has to be carried forward.
    // Return the count and maximum lateness relative to ideal deadlines.
    std::pair<uint64_t,double> miss(size_t slots,bool stop=false) const {
        double offset=-lead,delay=0;
        uint64_t late=0;
        for (size_t i=0;i<groups.size();++i) {
            auto [due,ready]=groups[i];
            if (i>=slots) offset=std::max(offset,groups[i-slots].due-groups[i-1].ready);
            if (offset+ready-due>1e-9) {
                ++late;
                delay=std::max(delay,offset+ready-due);
                if (stop) break;
            }
        }
        return {late,delay};
    }
    Reserve reserve() const {
        auto [missed,delay]=miss(1);
        size_t low=1,high=missed?groups.size():1;
        while (low<high) {
            auto k=low+(high-low)/2;
            if (miss(k,true).first) low=k+1;
            else high=k;
        }
        return {lead,groups.front().ready,groups.back().ready,delay,
                low,groups.size(),missed,limiting,passes};
    }
};

} // namespace ccc::capacity
