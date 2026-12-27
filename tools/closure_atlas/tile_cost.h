#pragma once
#include <chrono>
#include <cstdint>
#ifdef __APPLE__
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

// Elapsed time, aggregate scheduled CPU cycles, and retired instructions.
// A core cycle and a transfer on the L2 interconnect have different units.
namespace tile_cost {
struct Sample {
    using Clock=std::chrono::steady_clock;
    Clock::time_point at;
    uint64_t cycles=0,instructions=0,pcycles=0;
    static Sample now() {
        Sample s;
#ifdef __APPLE__
        rusage_info_v6 v{};
        if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&v))) {
            s.cycles=v.ri_cycles;s.instructions=v.ri_instructions;s.pcycles=v.ri_pcycles;
        }
#endif
        s.at=Clock::now();
        return s;
    }
};
}
