#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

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
// N-1 next-ID targets. A randomly selected window supplies T targets.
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
} // namespace ccc::capacity
