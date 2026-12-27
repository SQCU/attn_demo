// Execution storage for finite maps, scans and reductions. No index in
// this file is a document address. A page can hold pieces of many tiles.
#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <type_traits>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#include <sys/mman.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#ifdef CCCTOK_MESH
#include <mesh-call.h>
#endif

namespace cca::tile {
using Byte=std::byte;
using Size=std::size_t;
using Page=std::uint32_t;
constexpr Size quantum=4096;
constexpr Page nil=UINT32_MAX;

template<class E> [[noreturn]] void fail(E error) {
#if defined(__cpp_exceptions)
    throw error;
#else
    std::terminate();
#endif
}
inline Size setting(const char* name,Size def) {
    if (auto s=std::getenv(name);s&&*s) return std::stoull(s);
    return def;
}
inline Size concurrency() {
    static const auto n=std::max<Size>(1,setting("CCCTOK_WORKERS",std::thread::hardware_concurrency()));
    return n;
}

// A borrowed mapping, a bridge allocation, and anonymous VM have the
// same interface. The table is fixed for the lifetime of all its slices.
// Pages are physically touched only for actual records on the VM backend.
class Mapping {
    Byte* ptr=nullptr;
    Size len=0;
    bool owner=false;
#ifdef CCCTOK_MESH
    mesh_ctx context{};
    std::vector<Page> indices;
#endif
public:
    Mapping()=default;
    Mapping(const Mapping&)=delete;
    explicit Mapping(std::span<Byte> buffer):ptr(buffer.data()),len(buffer.size()) {}
    explicit Mapping(Size bytes):len(bytes),owner(true) {
#ifdef CCCTOK_MESH
        if (setting("CCCTOK_MESH",0)) {
            static_assert(quantum==MESH_PAGE_BYTES);
            indices.resize(bytes/quantum);
            if (int e=mesh_attach(&context)) fail(std::system_error(e,std::generic_category(),"mesh_attach"));
            void* p=nullptr;
            if (int e=mesh_alloc_contiguous(&context,Page(indices.size()),indices.data(),&p)) {
                mesh_detach(&context);
                fail(std::system_error(e,std::generic_category(),"mesh_alloc_contiguous"));
            }
            ptr=static_cast<Byte*>(p);
            return;
        }
#endif
        ptr=static_cast<Byte*>(mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0));
        if (ptr==MAP_FAILED) fail(std::bad_alloc());
    }
    ~Mapping() {
        if (!owner) return;
#ifdef CCCTOK_MESH
        if (!indices.empty()) {
            mesh_free_indices(&context,indices.data(),Page(indices.size()));
            mesh_detach(&context);
            return;
        }
#endif
        munmap(ptr,len);
    }
    Byte* data() const {return ptr;}
    Size size() const {return len;}
};

// A resident bitmap owns page runs. No lock, freelist node allocation or
// directory growth in a producer. Sub-page appends are owner-private.
class Table {
    Mapping memory;
    using Bits=uint64_t;
    static constexpr Bits full=~Bits(0);
    std::unique_ptr<std::atomic<Bits>[]> available;
    Size words=0;
    std::atomic<Size> live_{0},high_{0},calls_{0};

    void setup() {
        const Size pages=memory.size()/quantum;
        if (!pages || pages>=nil || reinterpret_cast<uintptr_t>(memory.data())%alignof(__int128))
            fail(std::invalid_argument("page table size or alignment"));
        words=(pages+63)/64;
        available.reset(new std::atomic<Bits>[words]);
        for(Size i=0;i<words;++i) available[i].store(full,std::memory_order_relaxed);
        if(pages%64) available[words-1].store((Bits(1)<<(pages%64))-1,std::memory_order_relaxed);
    }
    Page small(Size pages) {
        static thread_local Size hint=0;
        const Bits mask=full>>(64-pages),starts=full/mask;
        if(hint>=words) hint=0;
        for(Size j=0,index=hint;j<words;++j,index=index+1==words?0:index+1) {
            auto& map=available[index];
            auto free=map.load(std::memory_order_relaxed);
            while(free) {
                Bits candidates=free;
                for(Size shift=1;shift<pages;shift*=2) candidates&=candidates>>shift;
                candidates&=starts;
                if(!candidates) break;
                const Size lo=std::countr_zero(candidates);
                if(map.compare_exchange_weak(free,free&~(mask<<lo),std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
                    hint=index;
                    return Page(index*64+lo);
                }
            }
        }
        return nil;
    }
    // Long contiguous views grow from the other end. Claim in descending
    // order. On collision return only our own already claimed words.
    Page large(Size words_needed) {
        for(Size hi=words;hi>=words_needed;) {
            Size i=hi;
            while(i>hi-words_needed) {
                Bits free=full;
                if(!available[i-1].compare_exchange_strong(free,0,std::memory_order_acquire,
                                                         std::memory_order_relaxed)) break;
                --i;
            }
            if(i==hi-words_needed) return Page(i*64);
            for(Size j=i;j<hi;++j) available[j].store(full,std::memory_order_release);
            hi=i-1;
        }
        return nil;
    }
public:
    struct Run {Page base=nil,order=0;};
    explicit Table(Size bytes):memory(bytes/quantum*quantum) {setup();}
    explicit Table(std::span<Byte> bytes):memory(bytes) {setup();}
    Size capacity() const {return memory.size()/quantum;}
    struct Usage {Size live,peak,claims;};
    Usage usage() const {return {live_.load(),high_.load(),calls_.load()};}
    void reset_meter() {high_=live_.load();calls_=0;}
    Run claim(Size bytes) {
        if (!bytes) return {};
        const Page order=std::bit_width((bytes-1)/quantum);
        const Size pages=Size(1)<<order;
        const Page base=pages<=64 ? small(pages) : large(pages/64);
        if (base==nil) fail(std::length_error("insufficient workspace pages for "+std::to_string(bytes)+
            " bytes with "+std::to_string(live_.load())+" live. Set CCCTOK_PAGES before starting the worker"));
        const auto n=live_.fetch_add(pages*quantum,std::memory_order_relaxed)+pages*quantum;
        calls_.fetch_add(1,std::memory_order_relaxed);
        auto peak=high_.load(std::memory_order_relaxed);
        while(peak<n&&!high_.compare_exchange_weak(peak,n,std::memory_order_relaxed)) {}
        return {base,order};
    }
    void release(Run r) {
        if (r.base==nil) return;
        const Size pages=Size(1)<<r.order;
        live_.fetch_sub(pages*quantum,std::memory_order_relaxed);
        if(pages<=64) {
            const Bits mask=(full>>(64-pages))<<(r.base%64);
            available[r.base/64].fetch_or(mask,std::memory_order_release);
        } else for(Size i=0;i<pages/64;++i)
            available[r.base/64+i].store(full,std::memory_order_release);
    }
    Byte* at(Run r) const {return r.base==nil?nullptr:memory.data()+Size(r.base)*quantum;}
};

using Owner=std::shared_ptr<Table>;
inline Owner& binding() {thread_local Owner p;return p;}
inline Owner& local() {
    auto& p=binding();
    if (!p) p=std::make_shared<Table>(setting("CCCTOK_PAGES",Size(1)<<18)*quantum);
    return p;
}
struct Binding {
    Owner saved;
    explicit Binding(Owner table):saved(std::exchange(binding(),std::move(table))) {}
    ~Binding(){binding()=std::move(saved);}
};

// One run per slab. A slab stores only the spans returned by emit().
// Its intrusive chain is retired as a unit when the last consumer ends.
class Arena {
    struct Link {Table::Run pages;Link* previous;};
    Table* table;
    Link* head=nullptr;
    Link* spare=nullptr;
    Byte* next=nullptr;
    Size left=0;
    void extend(Size n) {
        if(spare && n+sizeof(Link)<=(quantum<<spare->pages.order)) {
            auto* p=spare;
            spare=spare->previous;
            p->previous=head;
            head=p;
        } else {
            auto r=table->claim(std::max(head?16*quantum:quantum,n+sizeof(Link)));
            head=::new(table->at(r)) Link{r,head};
        }
        next=reinterpret_cast<Byte*>(head+1);
        left=(quantum<<head->pages.order)-sizeof(Link);
    }
public:
    explicit Arena(Table& t):table(&t) {}
    Arena(const Arena&)=delete;
    Arena(Arena&& x) noexcept:table(x.table),head(std::exchange(x.head,nullptr)),
          spare(std::exchange(x.spare,nullptr)),next(std::exchange(x.next,nullptr)),left(std::exchange(x.left,0)) {}
    void rewind() {
        while(head) {
            auto p=head;
            head=p->previous;
            p->previous=spare;
            spare=p;
        }
        left=0;next=nullptr;
    }
    void reset() {
        rewind();
        while(spare) {
            auto [r,prev]=*spare;
            table->release(r);
            spare=prev;
        }
        left=0;next=nullptr;
    }
    ~Arena(){reset();}
    void reserve(Size bytes) {if(left<bytes) extend(bytes);}
    template<class T> T* array(Size count) {
        static_assert(std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T>);
        if(!count) return nullptr;
        if(count>SIZE_MAX/sizeof(T)) fail(std::bad_array_new_length());
        auto* data=emit<T>((count-1)*sizeof(T));
        return ::new(data) T[count];
    }
    template<class T> T* emit(Size tail=0) {
        static_assert(alignof(T)<=alignof(__int128) && std::is_trivially_destructible_v<T>);
        const Size bytes=(sizeof(T)+tail+alignof(Link)-1)&~Size(alignof(Link)-1);
        if constexpr (alignof(T)>alignof(Link)) {
            const Size pad=(-reinterpret_cast<uintptr_t>(next))&(alignof(T)-1);
            if (bytes+pad>left) extend(bytes);
            else if(pad) {next+=pad;left-=pad;}
        } else if (bytes>left) extend(bytes);
        auto p=next;
        next+=bytes;left-=bytes;
        return ::new(p) T;
    }
};

// A typed single-writer view. Only trivial records live in the backing
// store. Growing a destination never resizes the page table itself.
template<class T> class Buffer {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    Table* base;
    Table::Run pages;
    T* ptr=nullptr;
    Size used=0,capacity_=0;
public:
    explicit Buffer(Table& t):base(&t) {}
    Buffer(const Buffer&)=delete;
    Buffer(Buffer&& b) noexcept:base(b.base) {swap(b);}
    void swap(Buffer& b) noexcept {
        std::swap(base,b.base);std::swap(pages,b.pages);std::swap(ptr,b.ptr);
        std::swap(used,b.used);std::swap(capacity_,b.capacity_);
    }
    Buffer& operator=(Buffer&& b) noexcept {swap(b);return *this;}
    ~Buffer(){base->release(pages);}
    void reserve(Size n) {
        if (n<=capacity_) return;
        if (n>SIZE_MAX/sizeof(T)) fail(std::bad_array_new_length());
        auto p=base->claim(n*sizeof(T));
        auto next=reinterpret_cast<T*>(base->at(p));
        if (used) std::memcpy(next,ptr,used*sizeof(T));
        base->release(pages);
        pages=p;ptr=next;capacity_=(quantum<<pages.order)/sizeof(T);
    }
    void reset() noexcept {base->release(pages);ptr=nullptr;used=capacity_=0;pages={};}
    void clear() noexcept {used=0;}
    T* data() const {return ptr;}
    T* begin() const {return ptr;}
    T* end() const {return ptr+used;}
    T& operator[](Size i) const {return ptr[i];}
    T& back() const {return ptr[used-1];}
    Size size() const {return used;}
    bool empty() const {return !used;}
    std::span<T> resize(Size n) {reserve(n);used=n;return {ptr,n};}
    std::span<T> append(Size n) {const auto lo=used;resize(lo+n);return {ptr+lo,n};}
    void push_back(T x) {if (used==capacity_) reserve(used+1);ptr[used++]=x;}
};

// Partition ownership is explicit. Expose at least three ranges per CPU
// to GCD where work permits. A callback owns a scratch slot and a contiguous
// interval. No shared claim word in the tile loop, no CPU affinity assumption.
inline Size partitions(Size available=SIZE_MAX) {
    const auto cores=concurrency();
    return std::min(available,cores==1?1:cores*3);
}
// Physical scheduling is independent of a source coordinate. A panel
// estimates private live bytes, distinct streaming bytes per job, and
// read-only bytes shared by its consumers. An ordered group is indivisible
// for locality. A large logical job may stream through many L1 strips.
struct Cache {
    Size line=64,l1=32<<10,l2=256<<10,sharing=1,cpus=1;
    static Cache machine() {
        Cache out;
        out.cpus=std::max(1u,std::thread::hardware_concurrency());
#if defined(__APPLE__)
        auto query=[](const char* key,Size def) {
            uint64_t v=0;
            size_t n=sizeof(v);
            return sysctlbyname(key,&v,&n,nullptr,0)==0 && v ? Size(v) : def;
        };
        out.line=query("hw.cachelinesize",out.line);
        out.l1=query("hw.l1dcachesize",out.l1);
        out.l2=query("hw.l2cachesize",out.l2);
        const auto levels=query("hw.nperflevels",1);
        for(Size i=0;i<levels;++i) {
            auto get=[i,query](const char* name,Size def) {
                char key[96];
                std::snprintf(key,sizeof(key),"hw.perflevel%zu.%s",i,name);
                return query(key,def);
            };
            out.l1=std::min(out.l1,get("l1dcachesize",out.l1));
            const auto l2=get("l2cachesize",out.l2);
            const auto siblings=get("cpusperl2",1);
            if(l2/siblings<=out.l2/out.sharing) {out.l2=l2;out.sharing=siblings;}
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        auto find=[](int key,Size def){long x=sysconf(key);return x>0?Size(x):def;};
        out.line=find(_SC_LEVEL1_DCACHE_LINESIZE,out.line);
        out.l1=find(_SC_LEVEL1_DCACHE_SIZE,out.l1);
        out.l2=find(_SC_LEVEL2_CACHE_SIZE,out.l2);
#endif
        return out;
    }
    Size align(Size n) const {return n+(line-n%line)%line;}
    Size local(Size fixed,Size copies) const {
        return std::max(line,(l1-std::min(l1,align(fixed)))/copies/line*line);
    }
    Size stripe(Size fixed,Size shared) const {
        const auto available=(l2-std::min(l2,align(shared)))/sharing;
        return std::max(line,available-std::min(available,align(fixed)));
    }
};
inline const Cache& cache() {
    static const auto observed=Cache::machine();
    return observed;
}

struct Grid {
    Size count;                         // occupied jobs only, already in reuse order
    Size slots;                         // maximum live range owners
    Size traffic=0;                     // distinct streamed bytes per job
    Size fixed=0,shared=0,group=1;        // bytes per consumer, shared bytes, adjacent reuse
};
struct Linear {
    Size operator()(Size i) const {return i;}
};
struct Range {Size begin,end;};

// Any monotone prefix in traffic units supplies legal cuts. Cut only
// between groups. Assign half-open ranges, irrespective of issue order.
// The linear specialization never calls the weighted binary search.
template<class Prefix=Linear>
struct Schedule {
    Grid g;
    Prefix prefix;
    Size groups,total,owners,window;
    Schedule(Grid grid,Prefix p={}):g(grid),prefix(p),groups(g.count/g.group+bool(g.count%g.group)),
        total(prefix(g.count)),owners(std::min(groups,g.slots)),
        window(cache().stripe(g.fixed,g.shared)/std::max<Size>(1,g.traffic)) {
        if constexpr(!std::is_same_v<Prefix,Linear>)
            window=cache().stripe(g.fixed,g.shared);
        window=std::max(window,g.group);
    }
    Size cut(Size i,Size parts) const {
        if (!i) return 0;
        if (i>=parts) return g.count;
        if constexpr(std::is_same_v<Prefix,Linear>)
            return g.group*((groups/parts)*i+std::min(i,groups%parts));
        const auto at=(total/parts)*i+std::min(i,total%parts);
        Size lo=0,hi=groups;
        while(lo<hi) {
            const Size mid=lo+(hi-lo)/2;
            if(prefix(mid*g.group)<at) lo=mid+1;
            else hi=mid;
        }
        return std::min(g.count,lo*g.group);
    }
    Range slice(Size lane) const {return {cut(lane,owners),cut(lane+1,owners)};}
    // Bound advance by the shared cache allowance. An oversize single
    // group stays whole and streams through the operator's private strips.
    Size panel(Size lo,Size end) const {
        if constexpr(std::is_same_v<Prefix,Linear>)
            return lo+std::min(end-lo,window/g.group*g.group);
        const Size start=prefix(lo);
        if(prefix(end)-start<=window) return end;
        Size l=lo/g.group+1,h=end/g.group;
        while(l<h) {
            const Size m=l+(h-l+1)/2;
            if(prefix(m*g.group)-start<=window) l=m;
            else h=m-1;
        }
        return std::min(end,l*g.group);
    }
};

inline void retain(const void* address) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    asm volatile("prfm pldl2keep, [%0]"::"r"(address));
#elif defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(address,0,2);
#else
    (void)address;
#endif
}
struct NoHint {void operator()(Size) const {}};

// A callback owns its entire panel. The same primitive handles a sparse
// prefix, an affine grid, or a ready subset of a dependency graph.
template<class F,class Prefix=Linear,class Hint=NoHint>
void map_tiles(Grid g,F&& body,Prefix offset={},Hint hint={}) {
    if (!g.count) return;
    Schedule<Prefix> plan(g,offset);
    const auto lanes=plan.owners;
    struct State {
        F& fn;
        const Schedule<Prefix>& plan;
        Hint& hint;
#if defined(__cpp_exceptions)
        std::atomic_flag failed{};
        std::exception_ptr error;
#endif
        void run(Size lane) noexcept {
#if defined(__cpp_exceptions)
            try {
#endif
                const auto [begin,end]=plan.slice(lane);
                for(Size lo=begin;lo<end;) {
                    const auto hi=plan.panel(lo,end);
                    if constexpr(!std::is_same_v<Hint,NoHint>) {
                        // Look ahead within this ownership interval only.
                        if(hi<end) hint(hi);
                    }
                    for(Size i=lo;i<hi;++i) fn(lane,i);
                    lo=hi;
                }
#if defined(__cpp_exceptions)
            } catch (...) {
                if(!failed.test_and_set(std::memory_order_relaxed)) error=std::current_exception();
            }
#endif
        }
    } state{body,plan,hint};
    if (lanes==1) state.run(0);
#if defined(__APPLE__)
    else dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&state,
        [](void* s,Size i){static_cast<State*>(s)->run(i);});
#else
    else {
        std::vector<std::jthread> pool;
        const auto workers=std::min(lanes,concurrency());
        auto run=[&](Size i){for(;i<lanes;i+=workers) state.run(i);};
        for(Size i=1;i<workers;++i) pool.emplace_back(run,i);
        run(0);
    }
#endif
#if defined(__cpp_exceptions)
    if(state.error) std::rethrow_exception(state.error);
#endif
}
} // namespace cca::tile
