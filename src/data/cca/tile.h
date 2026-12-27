// Execution storage for finite maps, scans and reductions. No index in
// this file is a document address. A page can hold pieces of many tiles.
#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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

// A buddy table over the supplied pages. Only allocation of a run and
// its last-reader return touch the directory. No lock in a tile body.
class Table {
    struct Link {Page prev=nil,next=nil,order=nil;};
    Mapping memory;
    std::vector<Link> links;
    Page head[32];
    mutable std::mutex gate;
    Size live_=0,high_=0,calls_=0;
    void insert(Page base,Page order) {
        auto& first=head[order];
        links[base]={nil,first,order};
        if (first!=nil) links[first].prev=base;
        first=base;
    }
    void erase(Page base) {
        const auto [prev,next,order]=links[base];
        if (prev==nil) head[order]=next;
        else links[prev].next=next;
        if (next!=nil) links[next].prev=prev;
        links[base]={};
    }
    void setup() {
        if (!memory.size() || memory.size()/quantum>=nil ||
            reinterpret_cast<uintptr_t>(memory.data())%alignof(__int128))
            fail(std::invalid_argument("page table size or alignment"));
        std::fill_n(head,32,nil);
        links.resize(memory.size()/quantum);
        Page left=Page(links.size());
        for (Page at=0;left;) {
            Page width=std::bit_floor(left);
            insert(at,std::countr_zero(width));
            at+=width;left-=width;
        }
    }
public:
    struct Run {Page base=nil,order=0;};
    explicit Table(Size bytes):memory(bytes/quantum*quantum) {setup();}
    explicit Table(std::span<Byte> bytes):memory(bytes) {setup();}
    Size capacity() const {return links.size()*quantum;}
    struct Usage {Size live,peak,claims;};
    Usage usage() const {std::lock_guard lock(gate);return {live_,high_,calls_};}
    void reset_meter() {std::lock_guard lock(gate); high_=live_;calls_=0;}
    Run claim(Size bytes) {
        if (!bytes) return {};
        const Page want=std::bit_width((bytes-1)/quantum);
        std::lock_guard lock(gate);
        Page level=want;
        while(level<32 && head[level]==nil) ++level;
        if (level>=32) fail(std::length_error("insufficient workspace pages for "+std::to_string(bytes)+
            " bytes with "+std::to_string(live_)+" live. Set CCCTOK_PAGES before starting the worker"));
        const Page base=head[level];
        erase(base);
        while(level>want) {--level;insert(base+(Page(1)<<level),level);}
        live_+=quantum<<want;
        high_=std::max(high_,live_); ++calls_;
        return {base,want};
    }
    void release(Run r) {
        if (r.base==nil) return;
        std::lock_guard lock(gate);
        live_-=quantum<<r.order;
        while (r.order<31) {
            const Page buddy=r.base^(Page(1)<<r.order);
            if (buddy>=links.size() || links[buddy].order!=r.order) break;
            erase(buddy);
            r.base=std::min(buddy,r.base);
            ++r.order;
        }
        insert(r.base,r.order);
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
    Byte* next=nullptr;
    Size left=0;
    void extend(Size n) {
        auto r=table->claim(std::max(head?16*quantum:quantum,n+sizeof(Link)));
        head=::new(table->at(r)) Link{r,head};
        next=reinterpret_cast<Byte*>(head+1);
        left=(quantum<<r.order)-sizeof(Link);
    }
public:
    explicit Arena(Table& t):table(&t) {}
    Arena(const Arena&)=delete;
    Arena(Arena&& x) noexcept:table(x.table),head(std::exchange(x.head,nullptr)),
          next(std::exchange(x.next,nullptr)),left(std::exchange(x.left,0)) {}
    void reset() {
        while(head) {
            auto [r,prev]=*head;
            table->release(r);
            head=prev;
        }
        left=0;next=nullptr;
    }
    ~Arena(){reset();}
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
template<class F>
void map(Size count,Size lanes,F&& body) {
    if (!count) return;
    lanes=std::min(count,std::max<Size>(lanes,1));
    if (lanes==1) {for(Size i=0;i<count;++i) body(0,i);return;}
    struct State {
        F& fn;
        Size width,excess;
        std::mutex fault;
        std::exception_ptr error;
        void run(Size lane) noexcept {
#if defined(__cpp_exceptions)
            try {
#endif
                const Size begin=lane*width+std::min(lane,excess);
                const Size end=begin+width+(lane<excess);
                for(Size i=begin;i<end;++i) fn(lane,i);
#if defined(__cpp_exceptions)
            } catch (...) {
                std::lock_guard guard(fault);
                if(!error) error=std::current_exception();
            }
#endif
        }
    } state{body,count/lanes,count%lanes,{}, {}};
#ifdef __APPLE__
    dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&state,
        [](void* s,Size i){static_cast<State*>(s)->run(i);});
#else
    {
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
// Divide a ragged map using its existing offsets. A cut moves to the
// start of a record, so adjacent callbacks own disjoint complete records.
// No second prefix table, permutation, shared counter or rank rewrite.
template<class Position,class F>
void map_weighted(Size count,Size parts,Position offset,F&& body) {
    if (!count) return;
    parts=std::min(count,std::max<Size>(1,parts));
    const Size total=offset(count);
    auto cut=[&](Size i) {
        if(!i || i==parts) return i?count:Size(0);
        const Size at=(total/parts)*i+std::min(i,total%parts);
        Size lo=0,hi=count;
        while(lo<hi) {
            const Size mid=lo+(hi-lo)/2;
            if(offset(mid)<at) lo=mid+1;
            else hi=mid;
        }
        return lo;
    };
    map(parts,parts,[&](Size lane,Size i) {
        const Size begin=cut(i),end=cut(i+1);
        for(Size j=begin;j<end;++j) body(lane,j);
    });
}
} // namespace cca::tile
