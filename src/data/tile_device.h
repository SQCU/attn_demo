// A ticket owns its device slot until the last consumer posts it back.
// Shared buffers contain actual inputs and results of the CCC operators.
#pragma once
#include "tile.h"
#include <array>

namespace cca::tiles {
using I16x4=std::array<int16_t,4>;

struct RunStats {
    uint64_t cpu_color=0,ane_color=0,ane_calls=0,ane_lanes=0,ane_ns=0;
    uint64_t cpu_products=0,cpu_fma_lanes=0,gpu_products=0,gpu_lanes=0,gpu_calls=0,gpu_ns=0;
    RunStats& operator+=(const RunStats& s) {
        cpu_color+=s.cpu_color;ane_color+=s.ane_color;ane_calls+=s.ane_calls;
        ane_lanes+=s.ane_lanes;ane_ns+=s.ane_ns;
        cpu_products+=s.cpu_products;cpu_fma_lanes+=s.cpu_fma_lanes;
        gpu_products+=s.gpu_products;gpu_lanes+=s.gpu_lanes;
        gpu_calls+=s.gpu_calls;gpu_ns+=s.gpu_ns;
        return *this;
    }
};
struct DeviceSlot {
    Ticket completed;
    void* backend=nullptr;
    std::atomic<bool> taken{false};
    uint64_t nanos=0;
    bool success=false;
    bool acquire() {
        if(taken.load(std::memory_order_relaxed) || taken.exchange(true,std::memory_order_acquire)) return false;
        nanos=0;success=false;
        return true;
    }
    void release() {taken.store(false,std::memory_order_release);}
    void finish(bool ok,uint64_t ns) {
        success=ok;nanos=ns;
        completed.post();
    }
};
struct ColorSlot:DeviceSlot {
    static constexpr Size span=8192;
    _Float16 *x=nullptr,*y=nullptr;
    // The input observations of an asynchronous request remain local
    // to this slot, independent of other users of a worker's scratch.
    Pages held;
    Arena history;
    Size used=0;
    void reset() {held.clear();history.bind(held);used=0;}
    inline void put(I16x4 q) {
        for(unsigned c=0;c<4;++c) x[c*span+used]=_Float16(q[c]);
        ++used;
    }
    inline I16x4 get(Size i) const {
        return {int16_t(y[i]),int16_t(y[span+i]),int16_t(y[span*2+i]),int16_t(y[span*3+i])};
    }
    void send(Ticket);
};

// Integer fields have the same representation in the Metal argument
// table. The input vector at offset is packed by increasing set bit.
struct Incidence {int64_t weight;uint32_t offset,mask;};
struct Measurement {uint32_t start,count,own,mask;};
struct Destination {void* stream;uint64_t base;uint32_t tick,active;};
struct ProjectionSlot:DeviceSlot {
    static constexpr Size rows=8192,taps=65536,sites=65536;
    I16x4* values=nullptr;
    Incidence* factors=nullptr;
    Measurement* row=nullptr;
    std::array<int32_t,4>* result=nullptr;
    Destination target[rows];
    Size terms=0,cells=0,outputs=0;
    void reset(){terms=cells=outputs=0;}
    void send(Ticket);
};

struct Devices {
    ColorSlot* colors=nullptr;
    ProjectionSlot* projections=nullptr;
    Size color_count=0,projection_count=0;
    ColorSlot* color(Size origin) {
        for(Size i=0;i<color_count;++i) {
            auto& slot=colors[(origin+i)%color_count];
            if(slot.acquire()) {slot.reset();return &slot;}
        }
        return nullptr;
    }
    ProjectionSlot* projection(Size origin) {
        for(Size i=0;i<projection_count;++i) {
            auto& slot=projections[(origin+i)%projection_count];
            if(slot.acquire()) {slot.reset();return &slot;}
        }
        return nullptr;
    }
};
#if defined(__APPLE__) && defined(CCCTOK_DEVICE)
Devices& devices();
#else
inline Devices& devices() {static Devices d;return d;}
inline void ColorSlot::send(Ticket t) {completed=t;finish(false,0);}
inline void ProjectionSlot::send(Ticket t) {completed=t;finish(false,0);}
#endif
} // namespace cca::tiles
