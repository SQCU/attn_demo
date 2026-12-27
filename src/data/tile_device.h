// A ticket owns its device slot until the last consumer posts it back.
// Shared buffers contain actual inputs and results of the CCC operators.
#pragma once
#include "tile.h"
#include "tile_page.h"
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
    template<class Slot> void arm(Ticket t,Slot* p) {
        completed=t;
        t.task->resource=p;
        t.task->cancel=[](void* p){static_cast<Slot*>(p)->release();};
    }
    void finish(bool ok,uint64_t ns) {
        success=ok;nanos=ns;
        completed.post();
    }
};
struct ColorSlot:DeviceSlot {
    static constexpr Size span=8192;
    _Float16 *x=nullptr,*y=nullptr;
    Size used=0;
    void reset() {used=0;}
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
// The device and host address the same persistent set of pages. The
// occupancy bitmap describes physical capacity only. On a full pool the
// next complete, unclaimed row runs on an available CPU lane.
struct OutputDeck {
    Byte* base=nullptr;
    Size words=0;
    std::unique_ptr<std::atomic<uint64_t>[]> vacant;
    void bind(Byte* address,Size pages) {
        base=address;words=ceil_div(pages,64);
        vacant.reset(new std::atomic<uint64_t>[words]);
        for(Size i=0;i<words;++i) vacant[i].store(~uint64_t(0),std::memory_order_relaxed);
        if(pages%64) vacant[words-1].store((uint64_t(1)<<(pages%64))-1,std::memory_order_relaxed);
    }
    bool take(Size& hint,uint32_t& page) {
        for(Size n=0;n<words;++n) {
            auto j=(hint+n)%words;
            auto word=vacant[j].load(std::memory_order_relaxed);
            while(word) {
                auto bit=std::countr_zero(word);
                if(vacant[j].compare_exchange_weak(word,word&(word-1),std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
                    page=uint32_t(64*j+bit);
                    hint=j;
                    return true;
                }
            }
        }
        return false;
    }
    void put(uint32_t page) {
        vacant[page/64].fetch_or(uint64_t(1)<<(page%64),std::memory_order_release);
    }
};
struct HeldRankPages:Retained {
    OutputDeck* deck;
    uint32_t* index;
    Size n;
    Readers readers;
    void retire() {
        while(n) deck->put(index[--n]);
    }
    void open(Worker& w,OutputDeck* d,uint32_t* pages,Size count,Size clients) {
        index=w.output.array<uint32_t>(count);
        if(count) std::memcpy(index,pages,count*sizeof(uint32_t));
        n=count;deck=d;
        readers={clients,this,[](void* p,Worker&){static_cast<HeldRankPages*>(p)->retire();}};
        recycle=[](Retained* p){static_cast<HeldRankPages*>(p)->retire();};
        w.retain(this);
    }
};

struct ProjectionSlot:DeviceSlot {
    static constexpr Size rows=CCC_SLOT_ROWS,taps=65536,sites=65536;
    static constexpr Size directory=1+CCC_SLOT_PAGES;
    I16x4* values=nullptr;
    Incidence* factors=nullptr;
    Measurement* row=nullptr;
    uint32_t *result=nullptr,*payload=nullptr;
    OutputDeck* deck=nullptr;
    const Byte** target[rows];
    Size terms=0,cells=0,outputs=0,limit=0,reserved=0,hint=0;
    void reset(){
        terms=cells=outputs=limit=reserved=0;
        payload[0]=0;
    }
    bool room(Size input,Size links,Size count,Size live) {
        if(input>sites-cells || links>taps-terms || count>rows-outputs) return false;
        // 12-byte header, at most 4 digits and 20 carry bytes per
        // occupied site. Both bounds are multiples of four.
        const Size end=limit+12*count+24*live;
        auto need=ceil_div(end,CCC_PAGE_STEP);
        while(reserved<need) {
            if(!deck->take(hint,payload[1+reserved])) return false;
            ++reserved;
        }
        limit=end;
        return true;
    }
    void trim(Size count) {
        while(reserved>count) deck->put(payload[reserved--]);
    }
    Readers* transfer(Worker& w,Size clients) {
        // Publish addresses only. Ranks, presence, digit bytes and
        // carry bytes already occupy their final shared allocation.
        trim(ceil_div(payload[0],CCC_PAGE_STEP));
        Readers* readers=nullptr;
        if(reserved) {
            auto* owned=w.output.make<HeldRankPages>();
            owned->open(w,deck,payload+1,reserved,clients);
            reserved=0;readers=&owned->readers;
        }
        for(Size j=0;j<outputs;++j)
            *target[j]=result[j]==UINT32_MAX?nullptr:deck->base+result[j];
        return readers;
    }
    void release(){trim(0);DeviceSlot::release();}
    void send(Ticket);
};

// All synchronous exits release their slot. A successful submission
// transfers responsibility to the completion ticket, even on cancellation.
template<class Slot> struct SlotLease {
    Slot* slot;
    void dispatch(Ticket t) {std::exchange(slot,nullptr)->send(t);}
    void release(){if(auto* p=std::exchange(slot,nullptr)) p->release();}
    ~SlotLease(){release();}
};

// A tile owns the full stack of register planes, disjoint output
// offsets and all of the address views needed to evaluate the closure.
enum class Kernel { Match, Select, Expand };
struct BitGrid {
    const void* table;
    const void* source;
    Size size;
    const SpanView* parts=nullptr;
    const Size* index=nullptr;
    Coverage* relation=nullptr;
    Selection* selection=nullptr;
    Size* offsets=nullptr;
    Size grain=0,words=0;
    void* dst=nullptr;
    bool reverse=false;
    uint64_t map_ns=0,store_ns=0;
};
struct BitSlot:DeviceSlot {
    void send(Ticket,Pages&,Kernel,BitGrid&);
};
struct Devices {
    BitSlot* bits=nullptr;
    Size bit_count=0;
    BitSlot* bit_grid(Size origin) {
        for(Size i=0;i<bit_count;++i) {
            auto& slot=bits[(origin+i)%bit_count];
            if(slot.acquire()) return &slot;
        }
        return nullptr;
    }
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
std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Arc>,
                    std::span<const Slot32>,Bytes);
#else
inline void BitSlot::send(Ticket t,Pages&,Kernel,BitGrid&) {arm(t,this);finish(false,0);}
inline std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Arc>,
                    std::span<const Slot32>,Bytes){return {};}
inline Devices& devices() {static Devices d;return d;}
inline void ColorSlot::send(Ticket t) {arm(t,this);finish(false,0);}
inline void ProjectionSlot::send(Ticket t) {arm(t,this);finish(false,0);}
#endif
} // namespace cca::tiles
