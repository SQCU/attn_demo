// Scheduling and storage for maps on occupied views. A worker runs a
// continuation as soon as its last input is published. No phase barrier.
#pragma once
#include "tile_bits.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <dispatch/dispatch.h>
#endif
#ifdef CCCTOK_MESH
#include <mesh-call.h>
#endif

namespace cca::tiles {
using Size=std::size_t;
using Byte=std::uint8_t;
using Bytes=std::span<const Byte>;
constexpr Size page_size=4096;

// API extent failures and exhausted storage are outside the byte grammar.
template<class Failure=std::length_error> [[noreturn]] inline void extent_error(const char* reason) {
#if defined(__cpp_exceptions)
    throw Failure(reason);
#else
    (void)reason;
    std::terminate();
#endif
}
[[noreturn]] inline void exhausted() {
    extent_error("Insufficient tile workspace. Supply more CCCTOK_PAGES.");
}
inline Size option(const char* id,Size standard) {
    auto str=std::getenv(id);
    if(str) if(auto n=std::strtoull(str,nullptr,10)) return n;
    return standard;
}
constexpr Size ceil_div(Size n,Size d) {return n/d+(n%d!=0);}
constexpr Size align(Size n,Size a) {return (n+a-1)&~(a-1);}

struct Topology {
    Size workers=option("CCCTOK_WORKERS",std::max(1u,std::thread::hardware_concurrency()));
    Size line=64,l1=32<<10,share=256<<10,group_size=1;
    Topology() {
#ifdef __APPLE__
        auto read=[](const char* key,Size fallback) {
            uint64_t result=0;
            size_t length=sizeof(result);
            return !sysctlbyname(key,&result,&length,nullptr,0) && result?Size(result):fallback;
        };
        line=read("hw.cachelinesize",line);
        l1=read("hw.l1dcachesize",l1);
        share=read("hw.l2cachesize",share);
        Size n=read("hw.nperflevels",1);
        for(Size i=0;i<n;++i) {
            auto capacity=[&](const char* name,Size fallback) {
                char path[80];
                std::snprintf(path,sizeof(path),"hw.perflevel%zu.%s",i,name);
                return read(path,fallback);
            };
            l1=std::min(l1,capacity("l1dcachesize",l1));
            Size members=std::max<Size>(capacity("cpusperl2",1),1);
            auto shared=capacity("sharesl2",0);
            for(Size k=0;k<n && k<sizeof(Size)*8;++k) if(k!=i && (shared&(Size(1)<<k))) {
                char path[80];
                std::snprintf(path,sizeof(path),"hw.perflevel%zu.cpusperl2",k);
                members+=read(path,0);
            }
            group_size=std::max(group_size,members);
            share=std::min(share,capacity("l2cachesize",share)/members);
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        if(auto n=sysconf(_SC_LEVEL1_DCACHE_SIZE);n>0) l1=n;
        if(auto n=sysconf(_SC_LEVEL1_DCACHE_LINESIZE);n>0) line=n;
        if(auto n=sysconf(_SC_LEVEL2_CACHE_SIZE);n>0) share=n;
        group_size=workers;
#endif
        group_size=std::min(workers,option("CCCTOK_CACHE_WORKERS",group_size));
    }
    Size groups(Size n) const {return ceil_div(n,group_size);}
};
inline const Topology& hardware() {
    static const Topology machine;
    return machine;
}

// The mapping and worker set persist across requests. A region has
// exactly one writer until it is published. Only refilling an arena
// consumes a shared page range. Retiring a producer returns its pages to
// the last reader's private cache. No return queue or lock is necessary.
struct Mapping {
    void* buffer=nullptr;
    void (*drop)(void*)=nullptr;
    ~Mapping(){clear();}
    void clear(){if(buffer) drop(std::exchange(buffer,nullptr));}
};
inline Size workspace_pages() {return option("CCCTOK_PAGES",Size(1)<<18);}

// Backing storage is registered only once for the whole request pool.
// The bitmap counts cache-sized extents, not documents. A request
// retains exclusive ownership until its last reader has published.
class PageTable {
    struct Grant {Size limit,previous,prior_size;};
    Size unit,slots;
    std::unique_ptr<std::atomic<Size>[]> occupied;
    std::unique_ptr<Grant[]> grants;
    std::atomic<Size> live{0},high{0};
    Byte* base;
    Size capacity;
    bool owned;
#ifdef CCCTOK_MESH
    mesh_ctx context{};
    std::unique_ptr<uint32_t[]> mesh_pages;
#endif
public:
    std::atomic<Mapping*> binding{nullptr};
    explicit PageTable(Size count,std::span<Byte> borrowed={}):base(borrowed.data()),
            capacity(borrowed.size()),owned(borrowed.empty()) {
        if(!owned) count=capacity/page_size;
        if(!count || count>UINT32_MAX) exhausted();
        unit=std::max<Size>(1,std::min(count,hardware().share/page_size));
        slots=ceil_div(count,unit);
        grants=std::make_unique<Grant[]>(slots);
        occupied=std::make_unique<std::atomic<Size>[]>(ceil_div(slots,64));
        if(slots%64) occupied[slots/64].store(UINT64_MAX<<(slots%64),std::memory_order_relaxed);
        if(!owned) return;
        capacity=page_size*count;
#ifdef CCCTOK_MESH
        if(option("CCCTOK_MESH",0)) {
            static_assert(page_size==MESH_PAGE_BYTES);
            if(count>UINT32_MAX) exhausted();
            mesh_pages.reset(new uint32_t[count]);
            if(mesh_attach(&context)) exhausted();
            void* p=nullptr;
            if(mesh_alloc_contiguous(&context,uint32_t(count),mesh_pages.get(),&p)) {
                mesh_detach(&context);
                exhausted();
            }
            base=static_cast<Byte*>(p);
            return;
        }
#endif
        auto p=mmap(nullptr,capacity,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        if(p==MAP_FAILED) exhausted();
        base=static_cast<Byte*>(p);
    }
    ~PageTable() {
        delete binding.load(std::memory_order_relaxed);
        if(!owned) return;
#ifdef CCCTOK_MESH
        if(mesh_pages) {
            mesh_free_indices(&context,mesh_pages.get(),uint32_t(capacity/page_size));
            mesh_detach(&context);
            return;
        }
#endif
        munmap(base,capacity);
    }
    Byte* data() const {return base;}
    Size reserved() const {return capacity;}
    Size peak() const {return high.load(std::memory_order_relaxed)*unit*page_size;}
    Size used(Size mark) const {
        return mark?grants[(mark>>32)-1].prior_size+Slot32(mark):0;
    }
    static Size mask(Size i,Size n) {return Register::below(n)<<(i&63);}
    void release(Size i,Size end) {
        while(i<end) {
            const Size k=std::min(end-i,64-i%64);
            occupied[i/64].fetch_and(~mask(i,k),std::memory_order_release);
            i+=k;
        }
    }
    // Claim a contiguous view. A failed extension relinquishes only
    // the words it owned. Neither readers nor issuers acquire a lock.
    Size claim(Size pages,Size start) {
        const Size width=ceil_div(pages,unit);
        if(pages>capacity/page_size) exhausted();
        if(start>=slots) start=0;
        auto find=[&](Size i,Size limit) {
            while(i<limit && i*unit+pages<=capacity/page_size) {
                Size j=i;
                while(j<i+width) {
                    const Size k=std::min(i+width-j,64-j%64);
                    const Size bits=mask(j,k);
                    auto& entry=occupied[j/64];
                    Size old=entry.load(std::memory_order_relaxed);
                    while(!(old&bits) && !entry.compare_exchange_weak(
                        old,old|bits,std::memory_order_acquire,std::memory_order_relaxed)) {}
                    if(old&bits) {
                        release(i,j);
                        // All intervening starts would include that occupied slot.
                        i=(j&~Size(63))+std::bit_width(old&bits);
                        if(k==1 && (old>>((j&63)))!=0)
                            i=std::max(i,j+std::countr_one(old>>(j&63)));
                        break;
                    }
                    j+=k;
                }
                if(j==i+width) return i;
            }
            return slots;
        };
        Size at=find(start,slots);
        if(at==slots) at=find(0,start);
        if(at==slots) exhausted();
        auto current=live.fetch_add(width,std::memory_order_relaxed)+width;
        auto before=high.load(std::memory_order_relaxed);
        while(before<current && !high.compare_exchange_weak(before,current,std::memory_order_relaxed)) {}
        return at;
    }
    void give(Size i,Size width) {
        live.fetch_sub(width,std::memory_order_relaxed);
        release(i,i+width);
    }
    void restore(Size from,Size mark) {
        while((from>>32)!=(mark>>32)) {
            const Size i=(from>>32)-1;
            auto g=grants[i];
            from=g.previous;
            give(i,ceil_div(g.limit,unit));
        }
    }
    Size origin(Size i,Size n) const {return slots*i/n;}
    Byte* take(std::atomic<Size>& cursor,Size bytes,Size home) {
        const Size n=ceil_div(bytes,page_size);
        auto p=cursor.load(std::memory_order_acquire);
        for(;;) {
            if(p) {
                const Size i=(p>>32)-1,at=Slot32(p);
                if(at+n<=grants[i].limit) {
                    if(cursor.compare_exchange_weak(p,p+n,std::memory_order_acq_rel))
                        return base+(i*unit+at)*page_size;
                    continue;
                }
            }
            const Size edge=(p>>32)-1;
            const Size i=claim(n,p?edge+ceil_div(grants[edge].limit,unit):home);
            const Size share=ceil_div(n,unit)*unit;
            grants[i]={std::min(share,capacity/page_size-i*unit),p,used(p)};
            if(cursor.compare_exchange_strong(p,((i+1)<<32)|n,std::memory_order_acq_rel))
                return base+i*unit*page_size;
            give(i,share/unit);
        }
    }
};

class Pages {
    std::unique_ptr<PageTable> owner;
    PageTable* table;
    std::atomic<Size> cursor{0};
    Size home=0;
public:
    explicit Pages(std::span<Byte> borrowed={},PageTable* shared=nullptr):
        owner(shared?nullptr:std::make_unique<PageTable>(workspace_pages(),borrowed)),
        table(shared?shared:owner.get()) {}
    ~Pages(){clear();}
    Byte* data() const {return table->data();}
    Size reserved() const {return table->reserved();}
    auto& binding() const {return table->binding;}
    Size checkpoint() const {return cursor.load(std::memory_order_acquire);}
    Size used() const {return page_size*table->used(checkpoint());}
    void clear(Size mark=0) {table->restore(cursor.exchange(mark),mark);}
    void prefer(Size i,Size n) {home=table->origin(i,n);}
    Byte* take(Size n) {return table->take(cursor,n,home);}
};
class Arena {
    struct Page {Page* following; Size bytes;};
public:
    struct Cache {
        // Only the consumer's own worker accesses these lists. The storage
        // stays mapped. No pointer in the old view survives retire().
        Page* free[8]{};
        Size returned=0,reused=0;
        unsigned occupied=0;
        static Size bin(Size bytes) {return std::bit_width(bytes/page_size)-1;}
        Page* take(Size need) {
            if(!occupied || need>128*page_size) return nullptr;
            unsigned suitable=occupied & ~(unsigned(std::bit_ceil(ceil_div(need,page_size)))-1);
            if(!suitable) return nullptr;
            auto i=std::countr_zero(suitable);
            auto* p=free[i];free[i]=p->following;
            if(!free[i]) occupied&=~(1u<<i);
            reused+=p->bytes;
            return p;
        }
        void give(Page* p) {
            auto i=bin(p->bytes);
            if(p->bytes>128*page_size || i>=std::size(free)) return;
            p->following=free[i];free[i]=p;returned+=p->bytes;
            occupied|=1u<<i;
        }
    };
private:
    Cache* cache=nullptr;
    Size refill=16*page_size;
    Page* first=nullptr;
    Page* page=nullptr;
    Size pos=0;
    Pages* storage=nullptr;
    void advance(Size n) {
        auto** link=page ? &page->following : &first;
        auto* block=*link;
        if(!block || block->bytes<n) {
            if(n>SIZE_MAX-sizeof(Page)-page_size) exhausted();
            Size size=std::max(align(n+sizeof(Page),page_size),page?refill:page_size);
            auto* previous=block;
            if(size<=128*page_size) size=std::bit_ceil(size);
            block=cache?cache->take(n+sizeof(Page)):nullptr;
            if(!block) block=::new(storage->take(size)) Page{nullptr,size};
            block->following=previous;
            *link=block;
        }
        page=block;pos=sizeof(Page);
    }
public:
    Pages* backing() const {return storage;}
    void bind(Pages& s,Cache* c=nullptr) {storage=&s;cache=c;first=page=nullptr;pos=0;}
    // A page cursor may move to a new worker only by dependency edge.
    void enter(Arena& local,Size pages=4) {
        storage=local.storage;cache=local.cache;refill=pages*page_size;
    }
    void retire(Arena& local) {
        for(auto* p=first;p;) {
            auto* n=p->following;
            if(local.cache) local.cache->give(p);
            p=n;
        }
        first=page=nullptr;pos=0;
    }
    void rewind(){page=nullptr;pos=0;}
    struct Mark {Page* page;Size pos;};
    Mark mark() const {return {page,pos};}
    void restore(Mark m){page=m.page;pos=m.pos;}
    void* get(Size n,Size a) {
        if(!n) return nullptr;
        Size at=page?align(reinterpret_cast<uintptr_t>(page)+pos,a)-reinterpret_cast<uintptr_t>(page):0;
        if(!page || at>page->bytes || n>page->bytes-at) {
            if(n>SIZE_MAX-a) exhausted();
            advance(n+sizeof(Page)+a);
            at=align(reinterpret_cast<uintptr_t>(page)+pos,a)-reinterpret_cast<uintptr_t>(page);
        }
        pos=at+n;
        return reinterpret_cast<Byte*>(page)+at;
    }
    template<class T> T* array(Size n) {
        static_assert(std::is_trivially_destructible_v<T>);
        if(n>SIZE_MAX/sizeof(T)) exhausted();
        return !n?nullptr: ::new(get(n*sizeof(T),alignof(T))) T[n];
    }
    template<class T,class... Args> T* make(Args&&... x) {
        static_assert(std::is_trivially_destructible_v<T>);
        return ::new(get(sizeof(T),alignof(T))) T{std::forward<Args>(x)...};
    }
};


// A retained reader may outlive the next submission (for example two
// simultaneous display cursors). Keep its arenas disjoint from the
// command graph. Recycle mappings on retirement, including across cuts.
class Storage {
    struct Item {
        Pages pages;
        Arena arena;
        Item* next;
    };
    // One borrower per originating thread. A training consumer can
    // return a document on any thread, even after the borrower exits.
    struct Cache {
        std::atomic<Item*> spare{nullptr};
        Item* borrow() {
            auto* p=spare.load(std::memory_order_acquire);
            while(p && !spare.compare_exchange_weak(p,p->next,std::memory_order_acquire)) {}
            return p?p:new Item;
        }
        void give(Item* p) {
            p->next=spare.load(std::memory_order_relaxed);
            while(!spare.compare_exchange_weak(p->next,p,std::memory_order_release,std::memory_order_relaxed)) {}
        }
        ~Cache() {
            auto* p=spare.load();
            while(p) {
                auto* q=p;
                p=p->next;
                delete q;
            }
        }
    };
    static auto local() {
        thread_local auto pool=std::make_shared<Cache>();
        return pool;
    }
    std::shared_ptr<Cache> owner;
    Item* item;
    void recycle() {
        if(item) owner->give(std::exchange(item,nullptr));
    }
public:
    Storage():owner(local()),item(owner->borrow()) {
        item->next=nullptr;item->pages.clear();item->arena.bind(item->pages);
    }
    Storage(const Storage&)=delete;
    Storage& operator=(const Storage&)=delete;
    Storage(Storage&& x) noexcept:owner(std::move(x.owner)),item(std::exchange(x.item,nullptr)) {}
    Storage& operator=(Storage&& x) noexcept {
        recycle();owner=std::move(x.owner);item=std::exchange(x.item,nullptr);
        return *this;
    }
    ~Storage(){recycle();}
    Arena& arena() const {return item->arena;}
    Pages& pages() const {return item->pages;}
};
template<class T> struct List {
    Arena* arena;
    T* data;
    Size used,capacity;
    Size size() const {return used;}
    T* begin() const {return data;}
    T* end() const {return data+used;}
    T& operator[](Size n) const {return data[n];}
    T& back() const {return data[used-1];}
    bool empty() const {return used==0;}
    void reserve(Size total) {
        static_assert(std::is_trivially_copyable_v<T>);
        if(total<=capacity) return;
        auto* dst=arena->array<T>(total);
        if(used) std::memcpy(dst,data,used*sizeof(T));
        data=dst;capacity=total;
    }
    void push_back(T x) {
        if(used==capacity) reserve(std::max<Size>(4,capacity*2));
        data[used++]=x;
    }
};

template<class T> struct View {
    Size rank;
    std::span<const T> items;
};
struct Range {Size lo,hi;};
struct Identity {Size operator()(Size i) const {return i;}};

// Work is presented in increasing read-reuse key. A group shares its
// input and is kept together. prefix(i) counts distinct streamed bytes.
// The physical window changes neither the logical rank nor a role cut.
struct Grid {
    Size size,private_bytes=0,shared_bytes=0,group=1,element=1;
    template<class P=Identity> Size groups(P prefix={}) const {
        if(!size) return 0;
        const auto& m=hardware();
        const Size available=std::max(m.line,m.share-std::min(m.share,private_bytes+shared_bytes));
        const Size target=std::max<Size>(m.workers*3,ceil_div(prefix(size)*element,available));
        return std::min(target,ceil_div(size,group));
    }
    template<class P=Identity> Size cut(Size k,Size n,P prefix={}) const {
        if(!k) return 0;
        if(k==n) return size;
        const auto split=[&](Size total){return k*(total/n)+std::min(k,total%n);};
        if constexpr(std::is_same_v<P,Identity>) return group*split(ceil_div(size,group));
        const Size goal=split(prefix(size));
        Size l=0,h=ceil_div(size,group);
        while(l<h) {
            Size m=l+(h-l)/2;
            if(prefix(m*group)<goal) l=m+1;
            else h=m;
        }
        return std::min(size,l*group);
    }
};
// Exact short stores at independently owned boundaries. No speculative
// vector load crosses a page or writes into the next producer's interval.
[[gnu::always_inline]] inline void copy_bytes(Byte* out,const Byte* in,Size n) {
    if(n>16) {std::memcpy(out,in,n);return;}
    if(n>=8) {
        std::memcpy(out,in,8);
        std::memcpy(out+n-8,in+n-8,8);
    } else if(n>=4) {
        std::memcpy(out,in,4);
        std::memcpy(out+n-4,in+n-4,4);
    } else if(n>=2) {
        std::memcpy(out,in,2);
        std::memcpy(out+n-2,in+n-2,2);
    } else if(n) *out=*in;
}

#if defined(__aarch64__)
// The same 2 KiB selection table covers both halves of a NEON vector.
inline constexpr auto select_eight=[] {
    std::array<std::array<Byte,8>,256> table{};
    for(unsigned m=0;m<256;++m) {
        auto& v=table[m];
        v.fill(255);
        unsigned j=0;
        for(unsigned i=0;i<8;++i) if(m&(1u<<i)) v[j++]=Byte(i);
    }
    return table;
}();
inline uint16_t mask16(uint8x16_t present) {
    constexpr Byte weight[]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const auto selected=vandq_u8(present,vld1q_u8(weight));
    return vaddv_u8(vget_low_u8(selected))|(uint16_t(vaddv_u8(vget_high_u8(selected)))<<8);
}
inline void compact16(Byte* dst,uint8x16_t input,uint16_t m) {
    auto lo=vld1_u8(select_eight[m&255].data());
    auto hi=vld1_u8(select_eight[m>>8].data());
    vst1_u8(dst,vtbl1_u8(vget_low_u8(input),lo));
    vst1_u8(dst+std::popcount(m&255u),vtbl1_u8(vget_high_u8(input),hi));
}
#endif

// Presence word for one register tile of up to 64 borrowed octets.
inline uint64_t ballot(Bytes lanes) {
    uint64_t mask=0;
    Size i=0;
#if defined(__aarch64__)
    for(;i+16<=lanes.size();i+=16) {
        mask|=uint64_t(mask16(vcgtq_u8(vld1q_u8(lanes.data()+i),vdupq_n_u8(0))))<<i;
    }
#endif
    for(;i<lanes.size();++i) mask|=uint64_t(lanes[i]!=0)<<i;
    return mask;
}
// The writer of a 64-lane ballot owns exactly popcount(bits) octets.
// Destination may trail source during in-place stable compaction.
inline Size gather(Byte* dst,Bytes x,uint64_t bits) {
    if(!bits) return 0;
    if(std::popcount(bits)==x.size()) {
        if(dst!=x.data()) std::memmove(dst,x.data(),x.size());
        return x.size();
    }
    Size used=0;
#if defined(__aarch64__)
    Size i=0;
    for(;i+16<=x.size();i+=16) {
        auto m=uint16_t(bits>>i);
        if(!m) continue;
        Byte bytes[16];
        compact16(bytes,vld1q_u8(x.data()+i),m);
        auto n=std::popcount(m);
        copy_bytes(dst+used,bytes,n);
        used+=n;
    }
    if(i==64) return used;
    bits&=~uint64_t(0)<<i;
#endif
    for(;bits;bits&=bits-1) dst[used++]=x[std::countr_zero(bits)];
    return used;
}
// Inverse compaction at the materialization boundary. All inactive lanes
// inside the requested destination inherit zero. The wire stays sparse.
inline void scatter_octets(std::span<Byte> dst,Bytes src,uint64_t mask) {
    if(src.size()==dst.size()) {copy_bytes(dst.data(),src.data(),src.size());return;}
#if defined(__aarch64__)
    static constexpr auto expand=[] {
        std::array<std::array<Byte,8>,256> t{};
        for(unsigned m=0;m<256;++m) {
            unsigned k=0;
            for(unsigned i=0;i<8;++i) t[m][i]=(m&(1u<<i))?Byte(k++):Byte(255);
        }
        return t;
    }();
    Size base=0;
    for(;dst.size()>=16;mask>>=16,dst=dst.subspan(16)) {
        auto m=uint16_t(mask);
        auto lo=vld1_u8(expand[m&255].data());
        auto hi=vqadd_u8(vld1_u8(expand[m>>8].data()),vdup_n_u8(std::popcount(m&255u)));
        Byte x[16]{};
        auto n=std::popcount(m);
        if(n) copy_bytes(x,src.data()+base,n);
        base+=n;
        vst1q_u8(dst.data(),vqtbl1q_u8(vld1q_u8(x),vcombine_u8(lo,hi)));
    }
    src=src.subspan(base);
#endif
    if(!dst.empty()) {
        std::memset(dst.data(),0,dst.size());
        Register{{mask}}.each([&](unsigned,unsigned i,unsigned k){dst[i]=src[k];});
    }
}

// The returned count concerns payload alone. The caller assigns each
// support word its final rank, possibly after an ordered offset scan.
template<class Read,class Record>
inline Size select_octets(Size size,Read read,Byte* output,Record record) {
    Size used=0;
    for(Size i=0;i<size;i+=64) {
        auto x=read(i,std::min<Size>(64,size-i));
        auto mask=ballot(x);
        record(i/64,mask);
        if(output) used+=gather(output+used,x,mask);
    }
    return used;
}
template<class Record> inline Size select_octets(Bytes input,Byte* output,Record record) {
    return select_octets(input.size(),[&](Size i,Size n){return input.subspan(i,n);},output,record);
}
inline void prefetch(const void* p) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    asm volatile("prfm pldl2keep, [%0]"::"r"(p));
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p,0,2);
#else
    (void)p;
#endif
}

class Team;
struct Worker;
struct Task {
    Task* next;
    void (*run)(Task*,Worker&);
};
struct Ticket {
    Team* team;
    Task* task;
    Size owner;
    void post(bool event=true) const;
};
struct alignas(128) Worker {
    Team* team;
    Size id,group,base,width;
    Size near(Size rank) const {return base+rank%width;}
    Arena output,temporary,destination;
    Arena::Cache cache;
    // Register external storage once per borrowed span. Calls on native
    // page tables have no imports. Their binding lives with the table.
    struct Import {
        void* address;
        void (*drop)(void*);
        Import* next;
    };
    Import* imports=nullptr;
    template<class T> T* import_view() {
        auto* x=::new(output.get(sizeof(T),alignof(T))) T{};
        imports=output.make<Import>(x,[](void* p){static_cast<T*>(p)->~T();},imports);
        return x;
    }
    void release() {
        while(imports) {
            auto* p=imports;
            imports=p->next;
            p->drop(p->address);
        }
    }
    std::atomic<Task*> ready{nullptr},deferred{nullptr};
    // Only the owner appends to a partial batch or executes its yield.
    // The task remains runnable even when no more input can arrive.
    void* partial[unsigned(Kernel::Count)]{};
    template<class F> void at_yield(F fn) {
        auto* task=defer<false>(id,fn).task;
        task->next=deferred.load(std::memory_order_relaxed);
        deferred.store(task,std::memory_order_release);
    }
    std::atomic<bool> active{false};
#ifndef __APPLE__
    std::jthread thread;
#endif
    Task* pop() {
        auto p=ready.load(std::memory_order_acquire);
        while(p && !ready.compare_exchange_weak(p,p->next,std::memory_order_acquire)) {}
        return p;
    }
    template<bool Event=true,class F> Ticket defer(Size owner,F fn);
    template<class F> void submit(Size owner,F fn){defer<false>(owner,fn).post(false);}
    // The fan-in continuation belongs to the final producer. It sees
    // all predecessor writes via the release sequence on this one cell.
    template<class F> void arrived(Size& remaining,F resume) {
        if(std::atomic_ref<Size>(remaining).fetch_sub(1,std::memory_order_acq_rel)==1)
            resume(*this);
    }
};

// Combine independently ready rows of comparable occupied extent. Each
// slot owns at most one partial operand. Exchanging it is a transfer of
// ownership, never a lock on it. Every successful merge at least doubles
// the lower bound on the extent. No producer waits for a partner.
template<class T> struct Pack {
    static constexpr unsigned levels=std::numeric_limits<Size>::digits;
    std::atomic<T*> open[levels]{};
    Size remaining,capacity;
    template<class Merge,class Send>
    bool push(Worker& w,T& x,Merge merge,Send send) {
        auto* group=&x;
        while(group->size && group->size<capacity) {
            auto& slot=open[std::bit_width(group->size)-1];
            T* empty=nullptr;
            if(slot.compare_exchange_strong(empty,group,std::memory_order_release,
                                           std::memory_order_relaxed)) {
                group=nullptr;
                break;
            }
            if(auto* peer=slot.exchange(nullptr,std::memory_order_acquire))
                merge(*group,*peer);
        }
        if(group) send(w,*group);
        // Only the last producer can see a final ragged suffix. The
        // occupied work held here is strictly less than 2*capacity
        // for a power-of-two capacity, independent of document size.
        bool final=false;
        w.arrived(remaining,[&](Worker& lane) {
            final=true;
            T* tail=nullptr;
            for(unsigned i=0;i<std::bit_width(capacity-1);++i)
                if(auto* p=open[i].exchange(nullptr,std::memory_order_acquire)) {
                    if(!tail) tail=p;
                    else merge(*tail,*p);
                }
            if(tail) send(lane,*tail);
        });
        return final;
    }
};

struct Readers {
    Size remaining=1;
    void* owner=nullptr;
    void (*release)(void*,Worker&)=nullptr;
    void retain(){std::atomic_ref<Size>(remaining).fetch_add(1,std::memory_order_relaxed);}
    void drop(Worker& w) {
        w.arrived(remaining,[this](Worker& lane){release(owner,lane);});
    }
};


// A continuation is a single published value. Adjacent reductions keep
// the two operands at the parent until the second producer arrives.
template<class T> struct To {
    void* context;
    void (*receive)(void*,Worker&,T);
    void operator()(Worker& w,T x) const {receive(context,w,x);}
    template<class F> static To bind(Worker& w,F f) {
        return {w.output.make<F>(f),[](void* p,Worker& w,T x){(*static_cast<F*>(p))(w,x);}};
    }
    template<class Join> std::pair<To,To> fork(Worker& w,Join f) const {
        struct Pair {
            To parent;
            Join join;
            Size left;
            T first,second;
            void arrive(Worker& w) {
                w.arrived(left,[this](Worker& q) {
                    if constexpr(std::is_invocable_v<Join,Worker&,T,T,To>) join(q,first,second,parent);
                    else parent(q,join(q,first,second));
                });
            }
        };
        auto* p=w.output.make<Pair>(*this,f,Size(2));
        return {{p,[](void* p,Worker& w,T x) {
                    auto* a=static_cast<Pair*>(p);a->first=x;a->arrive(w);
                }},
                {p,[](void* p,Worker& w,T x) {
                    auto* a=static_cast<Pair*>(p);a->second=x;a->arrive(w);
                }}};
    }
};

// Independent subdomains begin immediately. Neither a range directory
// nor a sequence of submissions of document length is needed.
template<class T,class Leaf,class Join>
void adjacent(Worker& w,Range x,Size grain,Leaf leaf,Join join,To<T> out) {
    while(x.hi-x.lo>grain) {
        const auto mid=x.lo+((x.hi-x.lo)/2);
        const Range right{mid,x.hi};
        auto pair=out.fork(w,join);
        w.submit(w.near(mid),[=](Worker& q){adjacent(q,right,grain,leaf,join,pair.second);});
        x.hi=mid;
        out=pair.first;
    }
    leaf(w,x,out);
}

struct AtLeaf {
    template<class T> bool operator()(const T&) const {return false;}
};
template<class Node,class State,class Split,class Send,class Stop=AtLeaf>
void descend(Worker& w,const Node* node,State state,Split split,Send send,To<Size> out,Stop stop={}) {
    while(node->left && !stop(*node)) {
        auto next=split(*node,state);
        auto* right=node->right;
        auto pair=out.fork(w,[](Worker&,Size a,Size b){return a+b;});
        w.submit(w.near(right->start),[=](Worker& q) {
            descend(q,right,next.second,split,send,pair.second,stop);
        });
        node=node->left;state=next.first;out=pair.first;
    }
    send(w,node,state,out);
}

// A ragged map owns a compact output interval per row. Lengths are
// retained only at the granularity of one bounded group. Both directions
// of a variable-width transform share this ordered address calculation.
template<class Width>
inline Size rank_block(Range r,Size* out,Width measure) {
    Size total=0;
    for(auto i=r.lo;i<r.hi;++i) {
        const auto width=measure(i);
        out[i]=total;
        total+=width;
    }
    return total;
}

// A persistent ordered view. The two extents are the byte and leaf
// ranks of the next sibling. A join neither walks nor copies the views.
template<class T> struct Run {
    struct Node {
        Size size,leaves;
        struct Branch {Node* left,*right;};
        union {T item;Branch children;};
        Node(Size n,T x):size(n),leaves(1),item(x) {}
        Node(Node* a,Node* b):size(a->size+b->size),leaves(a->leaves+b->leaves),children{a,b} {}
    };
    Node* root=nullptr;
    Size size=0;
    Size leaves() const {return root?root->leaves:0;}
    static Run published(Arena& a,T x) {
        if(!x.size()) return {};
        if(x.owner) x.owner->retain();
        return {a.make<Node>(x.size(),x),x.size()};
    }
    void join(Arena& a,Run right) {
        if(!right.size) return;
        root=root?a.make<Node>(root,right.root):right.root;
        size+=right.size;
    }
    template<class F> static void each(const Node* p,Size j,Size rank,F f) {
        while(p->leaves>1) {
            auto [l,r]=p->children;
            each(l,j,rank,f);
            j+=l->leaves;rank+=l->size;p=r;
        }
        f(j,rank,p->item);
    }
    template<class Send> void visit(Size rank,Send f) const {
        if(root) each(root,0,rank,[&](Size,Size i,const T& part){f(View<Byte>{i,part.bytes});});
    }
    // Distribute ranks by the same shape that joined the views. A
    // single worker handles only a bounded group of adjacent segments.
    template<class Y,class Leaf,class Join>
    static void transform(Worker& w,const Node* p,Size j,Size rank,Size grain,
                          Leaf leaf,Join join,To<Y> out) {
        while(p->leaves>grain) {
            auto [l,r]=p->children;
            auto pair=out.fork(w,join);
            w.submit(w.near(j+l->leaves),[=](Worker& q){
                transform(q,r,j+l->leaves,rank+l->size,grain,leaf,join,pair.second);
            });
            out=pair.first;p=l;
        }
        if constexpr(std::is_invocable_v<Leaf,Worker&,const Node*,Size,Size,To<Y>>) leaf(w,p,j,rank,out);
        else out(w,leaf(w,p,j,rank));
    }
    template<class F> void distribute(Worker& w,F f,To<Size> done) const {
        if(!root) {done(w,0);return;}
        transform(w,root,0,0,64,[f](Worker& q,const Node* p,Size j,Size rank) {
            each(p,j,rank,[&](Size i,Size lo,const T& t){f(q,i,lo,t);});
            return p->size;
        },[](Worker&,Size a,Size b){return a+b;},done);
    }
};
struct Octets {
    Bytes bytes;
    Readers* owner=nullptr;
    Size size() const {return bytes.size();}
};
using ByteRun=Run<Octets>;

// A task is pushed once and never re-used in its generation. Therefore
// a stolen stack head cannot be reinserted underneath a late reader.
class Team {
    friend struct Worker;
    friend struct Ticket;
    std::unique_ptr<Worker[]> pool;
    const Size n;
    std::atomic<bool> open{false},cancelled{false};
    std::atomic<void*> producer{nullptr};
    void (*last_input)(void*,Worker&)=nullptr;
    std::exception_ptr error;
    Pages storage;
    Size generation=0;
#ifdef __APPLE__
    dispatch_group_t events=dispatch_group_create();
    dispatch_queue_t queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
    void retain() {dispatch_group_enter(events);}
    void release() {dispatch_group_leave(events);}
#else
    std::atomic<Size> events{0};
    Ticket successor{};
    void retain() {events.fetch_add(1,std::memory_order_relaxed);}
    void release() {
        if(events.fetch_sub(1,std::memory_order_acq_rel)==1) {
            if(successor.task) {
                auto ticket=std::exchange(successor,Ticket{});
                ticket.post();
            } else events.notify_one();
        }
    }
#endif
    // One callback owns a page cursor. A completion can post to the
    // cursor during a drain. The exchange pairs with the closing exchange
    // below. In particular an idle GPU never occupies a CPU thread.
    void activate(Worker& w) {
#ifdef __APPLE__
        if(w.active.exchange(true,std::memory_order_acq_rel)) return;
        dispatch_group_async_f(events,queue,&w,[](void* slot) {
            auto& lane=*static_cast<Worker*>(slot);
            lane.team->drain(lane);
        });
#else
        retain();
        if(w.active.exchange(true,std::memory_order_acq_rel)) {release();return;}
        w.active.notify_one();
#endif
    }
    Task* next(Worker& w) {
        auto* t=w.pop();
        for(Size i=1;!t && i<w.width;++i) t=pool[w.near(w.id-w.base+i)].pop();
        for(Size i=w.width;!t && i<n;++i) t=pool[(w.base+i)%n].pop();
        if(!t) {
            t=w.deferred.load(std::memory_order_acquire);
            if(t) w.deferred.store(t->next,std::memory_order_relaxed);
        }
        return t;
    }
    void drain(Worker& w) noexcept {
        do {
            while(auto* t=next(w)) {
                if(cancelled.load(std::memory_order_relaxed)) continue;
                w.temporary.rewind();
#if defined(__cpp_exceptions)
                try {
#endif
                    t->run(t,w);
#if defined(__cpp_exceptions)
                } catch(...) {
                    if(!cancelled.exchange(true)) {
                        error=std::current_exception();
                        finish_input(w);
                    }
                }
#endif
            }
            w.active.exchange(false,std::memory_order_acq_rel);
        } while(w.ready.load(std::memory_order_acquire) &&
                !w.active.exchange(true,std::memory_order_acq_rel));
    }
public:
    // A map can finish supplying device work before its final readers
    // release their pages. Close the input on either normal exit or
    // cancellation, without tying it to completion of device requests.
    void begin_input(void* stream,void (*finish)(void*,Worker&)) {
        last_input=finish;
        producer.store(stream,std::memory_order_release);
    }
    void finish_input(Worker& w) {
        if(auto* s=producer.exchange(nullptr,std::memory_order_acq_rel)) last_input(s,w);
    }
    explicit Team(Size workers=hardware().workers,std::span<Byte> borrowed={},PageTable* shared=nullptr):
        pool(new Worker[std::max<Size>(workers,1)]),n(std::max<Size>(workers,1)),storage(borrowed,shared) {
        for(Size i=0;i<n;++i) {
            auto& w=pool[i];
            w.team=this;w.id=i;
            w.group=i/hardware().group_size;
            w.base=w.group*hardware().group_size;
            w.width=std::min(n-w.base,hardware().group_size);
#ifndef __APPLE__
            w.thread=std::jthread([this,&w](std::stop_token stop){
                std::stop_callback quit(stop,[&w]{w.active.store(true);w.active.notify_one();});
                for(;;) {
                    w.active.wait(false,std::memory_order_acquire);
                    if(stop.stop_requested()) return;
                    drain(w);
                    release();
                }
            });
#endif
        }
    }
#ifdef __APPLE__
    ~Team() {
#if !OS_OBJECT_USE_OBJC
        dispatch_release(events);
#endif
    }
#endif
    Size size() const {return n;}
    Size used() const {return storage.used();}
    Pages& pages() {return storage;}
    Size phase() const {return generation;}
    Size reused() const {
        Size bytes=0;for(Size i=0;i<n;++i) bytes+=pool[i].cache.reused;
        return bytes;
    }
    Size retired() const {
        Size bytes=0;for(Size i=0;i<n;++i) bytes+=pool[i].cache.returned;
        return bytes;
    }
    // Returned views live through the next call to begin() on this team.
    Worker& begin(Pages* destination=nullptr) {
        storage.clear();
        for(Size i=0;i<n;++i) {
            pool[i].cache={};
            pool[i].output.bind(storage,&pool[i].cache);
            pool[i].temporary.bind(storage,&pool[i].cache);
            pool[i].destination.bind(destination?*destination:storage,destination?nullptr:&pool[i].cache);
            pool[i].ready.store(nullptr,std::memory_order_relaxed);
        }
        error=nullptr;cancelled=false;
        return pool[0];
    }
    // The inverse can read views still owned by a finished producer
    // on this team. Borrow unused pages above its position for one
    // synchronous map. Keep both its views and their last readers alive.
    struct Scratch {
        Team& team;
        Size position;
        struct Saved {Arena output,temporary;};
        Saved* saved;
        explicit Scratch(Team& t):team(t),position(t.storage.checkpoint()) {
            auto* p=t.storage.take(align(sizeof(Saved)*t.n,page_size));
            saved=::new(p) Saved[t.n];
            for(Size i=0;i<t.n;++i) {
                auto& w=t.pool[i];
                saved[i]={w.output,w.temporary};
                w.output.bind(t.storage);w.temporary.bind(t.storage);
            }
            t.error=nullptr;t.cancelled=false;
        }
        ~Scratch() {
            for(Size i=0;i<team.n;++i) {
                auto& w=team.pool[i];
                w.output=saved[i].output;w.temporary=saved[i].temporary;
            }
            team.storage.clear(position);
        }
    };
    // Continue from published pages without opening a new document.
    Worker& resume() {return pool[0];}
    // Start every independent root. New producers transfer their live
    // reference to their successor before leaving the active set.
    void start() {
        open.store(true,std::memory_order_seq_cst);
        for(Size i=0;i<n;++i)
            if(pool[i].ready.load(std::memory_order_seq_cst) ||
               pool[i].deferred.load(std::memory_order_acquire)) activate(pool[i]);
    }
    std::exception_ptr collect() {
        open.store(false,std::memory_order_release);
        for(Size i=0;i<n;++i) {
            pool[i].release();
            std::fill_n(pool[i].partial,unsigned(Kernel::Count),nullptr);
        }
        ++generation;
        return error;
    }
    // A stream has no per-document join. Its last publication makes
    // the consuming operation ready on the enclosing page set.
    void then(Ticket result) {
#ifdef __APPLE__
        auto* p=pool[0].output.make<Ticket>(result);
        start();
        dispatch_group_notify_f(events,queue,p,[](void* ctx) {
            const Ticket next=*static_cast<Ticket*>(ctx);
            next.post();
        });
#else
        successor=result;
        retain();start();release();
#endif
    }
    template<class F> void notify(F ready) {
#ifdef __APPLE__
        struct Publication {Team* team;F ready;};
        auto* state=pool[0].output.make<Publication>(this,ready);
        start();
        dispatch_group_notify_f(events,queue,state,[](void* p){
            // ready() can recycle the page containing this record.
            auto event=*static_cast<Publication*>(p);
            auto error=event.team->collect();
            event.ready(error);
        });
#else
        std::exception_ptr error;
        try {finish();} catch(...) {error=std::current_exception();}
        ready(error);
#endif
    }
    // Only the caller asking for a synchronous result joins the stream.
    void finish() {
        start();
#ifdef __APPLE__
        dispatch_group_wait(events,DISPATCH_TIME_FOREVER);
#else
        for(Size k;(k=events.load(std::memory_order_acquire));) events.wait(k);
#endif
        auto failure=collect();
#if defined(__cpp_exceptions)
        if(failure) std::rethrow_exception(failure);
#endif
    }
    // A caller that admits several documents owns one inner team per
    // active lane. Binding is scoped, so nested archive consumers can
    // use exactly the same entry points as single-document consumers.
    class Binding {
        Team* saved;
    public:
        explicit Binding(Team& t):saved(std::exchange(bound,&t)) {}
        ~Binding(){bound=saved;}
    };
    inline static thread_local Team* bound=nullptr;
    static Team& local() {
        if(bound) return *bound;
        thread_local Team team;
        return team;
    }
};

template<bool Event,class F>
Ticket Worker::defer(Size owner,F body) {
    struct Call : Task {
        F body;
        explicit Call(F fn):Task{nullptr,[](Task* t,Worker& w) {
            static_cast<Call*>(t)->body(w);
        }},body(fn) {}
    };
    auto t=output.make<Call>(body);
    if constexpr(Event) team->retain();
    return {team,t,owner%team->n};
}
inline void Ticket::post(bool event) const {
    auto& owner_lane=team->pool[owner];
    auto& head=owner_lane.ready;
    task->next=head.load(std::memory_order_relaxed);
    // An event may already be complete while the caller is opening the
    // graph. The release and acquire on the ready stack cover internal
    // children. External posts also order against the initial roster.
    const auto order=event?std::memory_order_seq_cst:std::memory_order_release;
    while(!head.compare_exchange_weak(task->next,task,order,std::memory_order_relaxed)) {}
    if(team->open.load(event?std::memory_order_seq_cst:std::memory_order_acquire))
        team->activate(owner_lane);
    if(event) team->release();
}

#if defined(__APPLE__) && defined(CCCTOK_DEVICE)
void resident(Pages&);
#endif

// Separate source lifetimes. Size the runnable CPU lanes across the
// entire roster independently of the AIR and ANE issue resources.
class Requests {
    Team queue;
    PageTable backing;
    std::unique_ptr<std::unique_ptr<Team>[]> teams;
public:
    explicit Requests(Size count):queue(count),
        backing(option("CCCTOK_POOL_PAGES",workspace_pages()*std::min(queue.size(),hardware().workers))),
        teams(new std::unique_ptr<Team>[queue.size()]) {
#ifdef __APPLE__
        const Size workers=hardware().workers;
        const Size width=option("CCCTOK_REQUEST_WORKERS",
                                std::min(workers,ceil_div(2*workers,queue.size())));
#else
        const Size width=std::max<Size>(1,hardware().workers/queue.size());
#endif
        for(Size i=0;i<queue.size();++i) {
            teams[i]=std::make_unique<Team>(width,std::span<Byte>{},&backing);
            teams[i]->pages().prefer(i,queue.size());
        }
#if defined(__APPLE__) && defined(CCCTOK_DEVICE)
        resident(teams[0]->pages());
#endif
    }
    Size capacity() const {return queue.size();}
    Size width() const {return teams[0]->size();}
    Size reserved() const {return backing.reserved();}
    Size peak() const {return backing.peak();}
    // Each physical page set has one outstanding admission. No cursor
    // and no host thread is held by a document between publications.
    template<class Launch,class Consume>
    Team& feed(Size n,Launch launch,Consume consume) {
        struct Feeder {
            Requests& owner;
            Size limit;
            Launch launch;
            Consume consume;
            std::atomic<Size> cursor{0};
            void admit(Worker& w,Size slot) {
                const Size j=cursor.fetch_add(1,std::memory_order_relaxed);
                if(j>=limit) return;
                auto& team=*owner.teams[slot];
                Team::Binding active(team);
                launch(team,slot,j);
                team.then(w.defer(slot,[this,slot,j](Worker& q) {
                    auto& ready=*owner.teams[slot];
                    auto error=ready.collect();
                    {
                        Team::Binding active(ready);
                        consume(ready,slot,j,error);
                    }
                    admit(q,slot);
                }));
            }
        };
        auto& w=queue.begin();
        auto* feeder=w.output.make<Feeder>(*this,n,launch,consume);
        for(Size i=0;i<std::min(capacity(),n);++i)
            w.submit(i,[feeder,i](Worker& r){feeder->admit(r,i);});
        return queue;
    }
    template<class Launch,class Consume>
    void stream(Size n,Launch launch,Consume consume) {feed(n,launch,consume).finish();}
    template<class F> Team& prepare(Size n,F fn) {
        auto& w=queue.begin();
        auto* cursor=w.output.make<std::atomic<Size>>(Size(0));
        for(Size i=0;i<std::min(n,queue.size());++i) w.submit(i,[this,cursor,n,fn](Worker& lane) {
            Team::Binding active(*teams[lane.id]);
            for(Size j;(j=cursor->fetch_add(1,std::memory_order_relaxed))<n;) fn(j);
        });
        return queue;
    }
    template<class F> void map(Size n,F fn) {prepare(n,fn).finish();}
};

// A map partitions a domain of borrowed stable views.
// No dependency joins an unrelated grid. Continuations are trivial
// captures by value or references to the owning document.
template<class F,class Done,class Prefix=Identity>
void map_tiles(Worker& w,Grid g,F fn,Done done,Prefix prefix={}) {
    const Size n=g.groups(prefix);
    if(n<=1) {
        for(Size i=0;i<g.size;++i) fn(w,i);
        done(w);
        return;
    }
    auto* pending=w.output.make<Size>(n);
    Size first=0;
    for(Size i=0;i<n;++i) {
        const auto last=g.cut(i+1,n,prefix);
        w.submit(w.id+i,[=](Worker& worker) {
            for(Size j=first;j<last;++j) fn(worker,j);
            worker.arrived(*pending,done);
        });
        first=last;
    }
}

template<class T,class Sink>
inline void emit(Size rank,std::span<const T> x,Sink&& sink) {
    if(!x.empty()) sink(View<T>{rank,x});
}

// Every live sibling pair contracts immediately. Missing right edges
// carry their left value unchanged, without padded jobs.
template<class T> struct Neighbours {
    struct Node {T value;Size waiting;bool both;};
    Node* nodes;
    Size width;
    void* context;
    T (*join)(void*,Worker&,T,T);
    void (*publish)(void*,Worker&,T);
    void open(Arena& storage,Size n,void* ctx,decltype(join) product,decltype(publish) ready) {
        context=ctx;join=product;publish=ready;
        width=std::bit_ceil(n);
        nodes=storage.array<Node>(2*width);
        for(Size i=1;i<width;++i) {
            const auto level=std::bit_width(width)-std::bit_width(i)-1;
            nodes[i].both=((2*i+1)<<level)<width+n;
            nodes[i].waiting=1+nodes[i].both;
        }
    }
    void offer(Worker& w,Size j,T value) {
        Size i=width+j;
        while(i>1) {
            nodes[i].value=value;
            auto& p=nodes[i/2];
            if(std::atomic_ref<Size>(p.waiting).fetch_sub(1,std::memory_order_acq_rel)!=1) return;
            i/=2;
            if(p.both) value=join(context,w,nodes[2*i].value,nodes[2*i+1].value);
        }
        publish(context,w,value);
    }
};

// Ordered scan with independent publication of interval summaries.
// For each interior node, its left summary and its entering value suffice
// to start the right child. A leaf never waits for a later interval.
// Each cell owns two different page cursors, since the sums and prefixes
// may be produced concurrently by different workers.
template<class T,class Product,class Visit,class Done>
struct Scan {
    struct Cell {
        T total,prefix;
        Size children=2,ready=2;
        Arena sum_pages,prefix_pages;
    };
    Cell* nodes;
    Size n,width,retiring;
    Product product;
    Visit visit;
    Done done;

    static Scan* start(Arena& table,Worker& first,Size count,T identity,
                       Product combine,Visit use,Done complete) {
        auto w=std::bit_ceil(count);
        auto* cells=table.array<Cell>(2*w);
        auto* s=table.make<Scan>(cells,count,w,2*count,combine,use,complete);
        for(Size i=0;i<2*w;++i) {
            cells[i].children=2;
            cells[i].ready=2;
        }
        // All absent leaves are on the far right in scan order.
        for(Size i=count;i<w;++i) {
            cells[w+i].total=identity;
            for(Size j=(w+i)/2;j;j/=2) {
                if(--cells[j].children) break;
                cells[j].total=identity;
            }
        }
        s->enter(first,1,identity);
        return s;
    }
    void retire(Worker& w) {
        w.arrived(retiring,[this](Worker& q){
            for(Size i=1;i<2*width;++i) {
                nodes[i].sum_pages.retire(q.output);
                nodes[i].prefix_pages.retire(q.output);
            }
            // The callback may return the scan's table to its reader.
            auto complete=done;
            complete(q);
        });
    }
    bool exists(Size i) const {
        return (i<<(std::bit_width(width)-std::bit_width(i))) < width+n;
    }
    void pair(Worker& w,Size parent) {
        if(!exists(2*parent+1)) return;
        w.arrived(nodes[parent].ready,[this,parent](Worker& q) {
            q.submit(q.id+1,[this,parent](Worker& lane) {
                auto& c=nodes[2*parent+1];
                c.prefix_pages.enter(lane.output);
                T a=product(lane,c.prefix_pages,nodes[parent].prefix,nodes[2*parent].total);
                enter(lane,2*parent+1,a);
            });
        });
    }
    void leaf(Worker& w,Size i) {
        w.arrived(nodes[i].ready,[this,i](Worker& q) {
            const auto k=i-width;
            visit(q,k,nodes[i].prefix,[this](Worker& r){retire(r);});
        });
    }
    void enter(Worker& w,Size i,T value) {
        while(i<width) {
            nodes[i].prefix=value;
            pair(w,i);
            i*=2;
        }
        nodes[i].prefix=value;
        leaf(w,i);
    }
    void supply(Worker& w,Size ordinal,T value) {
        Size i=width+ordinal;
        nodes[i].total=value;
        const auto terminal=i;
        while(i>1) {
            if(!(i&1)) pair(w,i/2);
            auto& p=nodes[i/2];
            if(std::atomic_ref<Size>(p.children).fetch_sub(1,std::memory_order_acq_rel)!=1) break;
            i/=2;
            if(!exists(2*i+1)) p.total=nodes[2*i].total;
            else {
                p.sum_pages.enter(w.output);
                p.total=product(w,p.sum_pages,nodes[2*i].total,nodes[2*i+1].total);
            }
        }
        leaf(w,terminal);
        retire(w);
    }
};
template<class T,class Product,class Visit,class Done>
auto ordered_scan(Arena& table,Worker& w,Size n,T identity,
                  Product product,Visit visit,Done done) {
    return Scan<T,Product,Visit,Done>::start(table,w,n,identity,product,visit,done);
}

} // namespace cca::tiles
