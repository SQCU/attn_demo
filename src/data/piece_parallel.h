// Jobs cover disjoint output ranges. Use the system pool on Apple silicon.
// The caller owns one lane. No detached work survives a returned buffer.
inline size_t concurrency(size_t requested) {
    static const size_t count=std::max(1u,std::thread::hardware_concurrency());
    return requested ? std::min(requested,count) : count;
}

template<class F>
void distribute(size_t jobs, size_t workers, F operation) {
    size_t lanes=std::min(concurrency(workers),jobs);
    if (lanes<=1) {
        for (size_t j=0; j<jobs; ++j) operation(j);
        return;
    }
    struct Queue {
        F& run;
        size_t end;
        std::atomic<size_t> next{0};
        std::exception_ptr error;
        std::mutex lock;
        static void work(void* context,size_t) noexcept {
            auto& q=*static_cast<Queue*>(context);
            try {
                for (;;) {
                    size_t j=q.next.fetch_add(1,std::memory_order_relaxed);
                    if (j>=q.end) break;
                    q.run(j);
                }
            } catch (...) {
                std::lock_guard guard(q.lock);
                if (!q.error) q.error=std::current_exception();
                q.next.store(q.end,std::memory_order_relaxed);
            }
        }
    } queue{operation,jobs};
#ifdef __APPLE__
    dispatch_apply_f(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                     &queue,Queue::work);
#else
    vector<std::thread> pool;
    pool.reserve(lanes-1);
    try {
        for (size_t i=1; i<lanes; ++i) pool.emplace_back(Queue::work,&queue,i);
    } catch (...) {
        for (auto& t : pool) t.join();
        throw;
    }
    Queue::work(&queue,0);
    for (auto& t : pool) t.join();
#endif
    if (queue.error) std::rethrow_exception(queue.error);
}

inline size_t grain(size_t n, size_t workers) {
    size_t k=concurrency(workers);
    return k==1 ? std::max<size_t>(1,n) : std::max<size_t>(16384,n/(4*k));
}

// Read buffers directly, even if a transport has unaligned its first ID.
template<class Word=Id>
inline Id read_id(const char* data) {
    Word value;
    std::memcpy(&value,data,sizeof(value));
    return value;
}

template<class Word> inline void store_id(char* data,Id id) {
    Word value=Word(id);
    std::memcpy(data,&value,sizeof(value));
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
// The two absent planes of a 16-bit tape are known to be zero. Keep
// all four planes for uint32. No truncation precedes a range decision.
template<class Word> inline uint8x16x4_t planes(const char* data) {
    const auto p=reinterpret_cast<const uint8_t*>(data);
    if constexpr (sizeof(Word)==2) {
        auto q=vld2q_u8(p);
        return {q.val[0],q.val[1],vdupq_n_u8(0),vdupq_n_u8(0)};
    }
    return vld4q_u8(p);
}
// One bit every nibble, in ID order.
inline uint64_t compounds(uint8x16x4_t q) {
    auto high=vorrq_u8(q.val[1],vorrq_u8(q.val[2],q.val[3]));
    auto nz=vreinterpretq_u16_u8(vcgtq_u8(high,vdupq_n_u8(0)));
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(nz,4)),0)&0x1111111111111111ull;
}
#endif

// All-zero high planes certify sixteen literal expansions.
template<bool write,class Word=Id>
inline bool literal_group(const char* src,char* dst) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if constexpr (!write && sizeof(Word)==4) {
        auto a=vld1q_u8_x4(reinterpret_cast<const uint8_t*>(src));
        auto any=vorrq_u8(vorrq_u8(a.val[0],a.val[1]),vorrq_u8(a.val[2],a.val[3]));
        return vmaxvq_u32(vreinterpretq_u32_u8(any))<256;
    }
    auto q=planes<Word>(src);
    if (vmaxvq_u8(vorrq_u8(q.val[1],vorrq_u8(q.val[2],q.val[3])))) return false;
    if constexpr (write) vst1q_u8(reinterpret_cast<uint8_t*>(dst),q.val[0]);
    return true;
#else
    return false;
#endif
}

template<class Word=Id>
inline void widen(char* dst, Bytes s) {
    for (size_t j=0; j<s.size(); ++j) {
        store_id<Word>(dst+sizeof(Word)*j,uint8_t(s[j]));
    }
}

template<class Word=Id>
inline Bytes id_view(const py::buffer_info& buffer) {
    if (buffer.ndim!=1 || (buffer.itemsize!=1 && buffer.itemsize!=sizeof(Word)) ||
        (buffer.size && buffer.strides[0]!=buffer.itemsize))
        throw invalid_argument("expected a contiguous ID buffer");
    return {static_cast<const char*>(buffer.ptr),size_t(buffer.size*buffer.itemsize)};
}

inline bool short_ids(const py::buffer_info& buf) {
    return buf.itemsize==2 && buf.format==py::format_descriptor<uint16_t>::format();
}

template<class F> decltype(auto) with_words(const py::buffer_info& buf,F apply) {
    if (short_ids(buf)) return apply.template operator()<uint16_t>();
    return apply.template operator()<Id>();
}

template<class Word> inline void copy_words(char* dest,const vector<Id>& ids) {
    if constexpr (sizeof(Word)==4) {
        if (!ids.empty()) std::memcpy(dest,ids.data(),ids.size()*sizeof(Word));
    } else {
        for (size_t j=0;j<ids.size();++j)
            store_id<Word>(dest+j*sizeof(Word),ids[j]);
    }
}

// Allocate an immutable result exactly once, still private to the caller.
// All byte positions must be initialized before returning it to Python.
inline py::bytes allocate_result(size_t n) {
    if (n>size_t(PY_SSIZE_T_MAX)) throw std::length_error("output exceeds buffer size");
    auto* raw=PyBytes_FromStringAndSize(nullptr,Py_ssize_t(n));
    if (!raw) throw py::error_already_set();
    return py::reinterpret_steal<py::bytes>(raw);
}
