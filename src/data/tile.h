// Scheduling and storage for maps on occupied views. A worker runs a
// continuation as soon as its last input is published. No phase barrier.
#pragma once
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
#endif
#ifdef CCCTOK_MESH
#include <mesh-call.h>
#endif

namespace cca::tiles {
using Size=std::size_t;
using Byte=std::uint8_t;
using Bytes=std::span<const Byte>;
constexpr Size page_size=4096;

[[noreturn]] inline void exhausted() {
#if defined(__cpp_exceptions)
    throw std::length_error("Insufficient tile workspace. Supply more CCCTOK_PAGES.");
#else
    std::terminate();
#endif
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
    Size line=64,l1=32<<10,share=256<<10;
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
            share=std::min(share,capacity("l2cachesize",share)/capacity("cpusperl2",1));
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        if(auto n=sysconf(_SC_LEVEL1_DCACHE_SIZE);n>0) l1=n;
        if(auto n=sysconf(_SC_LEVEL1_DCACHE_LINESIZE);n>0) line=n;
        if(auto n=sysconf(_SC_LEVEL2_CACHE_SIZE);n>0) share=n;
#endif
    }
};
inline const Topology& hardware() {
    static const Topology machine;
    return machine;
}

// The mapping and worker set persist across requests. A region has
// exactly one writer until it is published. Only refilling an arena
// consumes a shared page range. Retiring a producer returns its pages to
// the last reader's private cache. No return queue or lock is necessary.
class Pages {
    Byte* base;
    Size capacity;
    bool owned;
    std::atomic<Size> next{0};
#ifdef CCCTOK_MESH
    mesh_ctx context{};
    std::unique_ptr<uint32_t[]> mesh_pages;
#endif
public:
    explicit Pages(std::span<Byte> borrowed={}):base(borrowed.data()),
            capacity(borrowed.size()),owned(borrowed.empty()) {
        if(!owned) return;
        const Size count=option("CCCTOK_PAGES",Size(1)<<18);
        if(count>SIZE_MAX/page_size) exhausted();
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
    ~Pages() {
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
    Size used() const {return next.load(std::memory_order_relaxed);}
    void clear(){next.store(0,std::memory_order_relaxed);}
    Byte* take(Size n) {
        if(n>capacity) exhausted();
        const Size start=next.fetch_add(n,std::memory_order_relaxed);
        if(start>capacity-n) exhausted();
        return base+start;
    }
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
    struct Cache {
        Item* spare=nullptr;
        ~Cache() {
            while(spare) {
                auto* p=spare;
                spare=p->next;
                delete p;
            }
        }
    };
    static Cache& local() {thread_local Cache pool;return pool;}
    Item* item;
    void recycle() {
        if(!item) return;
        auto& spare=local().spare;
        item->next=spare;spare=item;item=nullptr;
    }
public:
    Storage() {
        auto& spare=local().spare;
        item=spare?spare:new Item;
        if(spare) spare=spare->next;
        item->next=nullptr;item->pages.clear();item->arena.bind(item->pages);
    }
    Storage(const Storage&)=delete;
    Storage& operator=(const Storage&)=delete;
    Storage(Storage&& x) noexcept:item(std::exchange(x.item,nullptr)) {}
    Storage& operator=(Storage&& x) noexcept {
        recycle();item=std::exchange(x.item,nullptr);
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
    void post() const;
    static void complete(void* p) {static_cast<Ticket*>(p)->post();}
};
struct alignas(128) Worker {
    Team* team;
    Size id;
    Arena output,temporary;
    Arena::Cache cache;
    std::atomic<Task*> ready{nullptr};
    std::atomic<Size> generation{0};
    std::jthread thread;
    Task* pop() {
        auto p=ready.load(std::memory_order_acquire);
        while(p && !ready.compare_exchange_weak(p,p->next,std::memory_order_acquire)) {}
        return p;
    }
    template<class F> Ticket defer(Size owner,F fn);
    template<class F> void submit(Size owner,F fn){defer(owner,fn).post();}
    // The fan-in continuation belongs to the final producer. It sees
    // all predecessor writes via the release sequence on this one cell.
    template<class F> void arrived(Size& remaining,F resume) {
        if(std::atomic_ref<Size>(remaining).fetch_sub(1,std::memory_order_acq_rel)==1)
            resume(*this);
    }
};

// A task is pushed once and never re-used in its generation. Therefore
// a stolen stack head cannot be reinserted underneath a late reader.
class Team {
    friend struct Worker;
    friend struct Ticket;
    std::unique_ptr<Worker[]> pool;
    const Size n;
    std::atomic<Size> live{0},epoch{0};
    alignas(128) std::atomic<Size> signal{0};
    void publish(bool last=false) {
        signal.fetch_add(1,std::memory_order_release);
        if(last) signal.notify_all();else signal.notify_one();
    }
    std::atomic<bool> stopping{false},cancelled{false};
    std::exception_ptr error;
    Pages storage;
    void consume(Worker& w) noexcept {
        Size other=w.id;
        for(;;) {
            auto observed=signal.load(std::memory_order_acquire);
            auto t=w.pop();
            if(!t) {
                for(Size i=1;!t&&i<n;++i) {
                    if(++other==n) other=0;
                    if(other==w.id && ++other==n) other=0;
                    t=pool[other].pop();
                }
            }
            if(!t) {
                if(!live.load(std::memory_order_acquire)) return;
                // An armed device event counts as live until its callback
                // posts the continuation. Sleep on the publication epoch.
                signal.wait(observed,std::memory_order_acquire);
                continue;
            }
            if(!cancelled.load(std::memory_order_relaxed)) {
                w.temporary.rewind();
#if defined(__cpp_exceptions)
                try {
#endif
                    t->run(t,w);
#if defined(__cpp_exceptions)
                } catch(...) {
                    if(!cancelled.exchange(true)) error=std::current_exception();
                }
#endif
            }
            if(live.fetch_sub(1,std::memory_order_acq_rel)==1) {publish(true);return;}
        }
    }
    void assist(Worker& w) {
        Size prev=0;
        for(;;) {
            epoch.wait(prev,std::memory_order_acquire);
            prev=epoch.load(std::memory_order_acquire);
            if(stopping.load(std::memory_order_acquire)) return;
            consume(w);
            w.generation.store(prev,std::memory_order_release);
            w.generation.notify_one();
        }
    }
public:
    explicit Team(Size workers=hardware().workers,std::span<Byte> borrowed={}):
        pool(new Worker[std::max<Size>(workers,1)]),n(std::max<Size>(workers,1)),storage(borrowed) {
#if defined(__cpp_exceptions)
        try {
#endif
            for(Size i=0;i<n;++i) {
                pool[i].team=this;pool[i].id=i;
                if(i) pool[i].thread=std::jthread([this,i]{assist(pool[i]);});
            }
#if defined(__cpp_exceptions)
        } catch(...) {stop();throw;}
#endif
    }
    void stop() {
        stopping.store(true,std::memory_order_release);
        epoch.fetch_add(1,std::memory_order_release);
        epoch.notify_all();
        for(Size i=1;i<n;++i) if(pool[i].thread.joinable()) pool[i].thread.join();
    }
    ~Team() {stop();}
    Size size() const {return n;}
    Size used() const {return storage.used();}
    Size reused() const {
        Size bytes=0;for(Size i=0;i<n;++i) bytes+=pool[i].cache.reused;
        return bytes;
    }
    Size retired() const {
        Size bytes=0;for(Size i=0;i<n;++i) bytes+=pool[i].cache.returned;
        return bytes;
    }
    // Returned views live through the next call to begin() on this team.
    Worker& begin() {
        storage.clear();
        for(Size i=0;i<n;++i) {
            pool[i].cache={};
            pool[i].output.bind(storage,&pool[i].cache);
            pool[i].temporary.bind(storage,&pool[i].cache);
            pool[i].ready.store(nullptr,std::memory_order_relaxed);
        }
        error=nullptr;cancelled=false;live=0;
        return pool[0];
    }
    void finish() {
        if(live.load(std::memory_order_relaxed)) {
            const auto current=epoch.fetch_add(1,std::memory_order_release)+1;
            epoch.notify_all();
            consume(pool[0]);
            for(Size i=1;i<n;++i) {
                auto& done=pool[i].generation;
                done.wait(current-1,std::memory_order_acquire);
            }
        }
#if defined(__cpp_exceptions)
        if(error) std::rethrow_exception(error);
#endif
    }
    static Team& local() {
        thread_local Team team;
        return team;
    }
};

template<class F>
Ticket Worker::defer(Size owner,F body) {
    struct Call : Task {
        F body;
        explicit Call(F fn):Task{nullptr,[](Task* t,Worker& w) {
            static_cast<Call*>(t)->body(w);
        }},body(fn) {}
    };
    auto t=output.make<Call>(body);
    team->live.fetch_add(1,std::memory_order_relaxed);
    return {team,t,owner%team->n};
}
inline void Ticket::post() const {
    auto& head=team->pool[owner].ready;
    task->next=head.load(std::memory_order_relaxed);
    while(!head.compare_exchange_weak(task->next,task,std::memory_order_release,std::memory_order_relaxed)) {}
    team->publish();
}

// The only work distribution operation. Ranges borrow stable views.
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

// Bounded ordered fold on an already restricted domain. A caller can
// fuse projection with combination, leaving no mapped temporary.
template<class A,class X,class F>
inline A fold(X items,A value,F combine) {
    for(auto&& item:items) value=combine(value,item);
    return value;
}
template<class A,class X,class F,class G>
inline A scan(X items,A value,F combine,G visit) {
    for(auto&& item:items) {
        visit(item,value);
        value=combine(value,item);
    }
    return value;
}
template<class T,class Sink>
inline void emit(Size rank,std::span<const T> x,Sink&& sink) {
    if(!x.empty()) sink(View<T>{rank,x});
}

// Exclusive scan of ordered associative transfers. At each branch the
// second arriving child completes the reduction. On descent both outputs
// are ready at once. Leaves need no level-by-level dispatch or padding.
template<bool Right,class T,class Product,class Visit,class Complete>
void scan_tree(Worker& first,std::span<const T> in,T unit,Product product,Visit visit,Complete complete) {
    const auto n=in.size();
    if(!n) {complete(first);return;}
    struct Tree {
        struct Cell {T value;Size waiting;};
        Cell* nodes;
        Size leaves,count,done;
        Product product; Visit visit; Complete complete;
        void down(Worker& worker,Size i,T state) {
            while(i<leaves) {
                const auto a=i*2+Right,b=i*2+!Right;
                auto next=product(worker,state,nodes[a].value);
                worker.submit(b,[this,b,next](Worker& w){down(w,b,next);});
                i=a;
            }
            if(i-leaves<count) visit(worker,i-leaves,state);
            worker.arrived(done,complete);
        }
    };
    // A perfect tree makes chronological order identical to leaf order.
    const auto width=std::bit_ceil(n);
    auto* tree=first.output.make<Tree>(first.output.array<typename Tree::Cell>(2*width),
                                       width,n,width,product,visit,complete);
    for(Size i=1;i<width;++i) tree->nodes[i].waiting=2;
    for(Size j=0;j<width;++j) first.submit(j,[=](Worker& worker) {
        auto i=width+j;
        tree->nodes[i].value=j<n?in[j]:unit;
        while(i>1) {
            i>>=1;
            if(std::atomic_ref<Size>(tree->nodes[i].waiting).fetch_sub(1,std::memory_order_acq_rel)!=1) return;
            tree->nodes[i].value=product(worker,tree->nodes[2*i+Right].value,tree->nodes[2*i+!Right].value);
        }
        tree->down(worker,1,unit);
    });
}
} // namespace cca::tiles
