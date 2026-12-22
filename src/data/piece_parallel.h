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
inline Id read_id(const char* data) {
    Id value;
    std::memcpy(&value,data,sizeof(value));
    return value;
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
// One bit every nibble, in ID order. All three high planes participate,
// including for out-of-range IDs that cannot be shortened to uint16.
inline uint64_t compounds(uint8x16x4_t q) {
    auto high=vorrq_u8(q.val[1],vorrq_u8(q.val[2],q.val[3]));
    auto nz=vreinterpretq_u16_u8(vcgtq_u8(high,vdupq_n_u8(0)));
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(nz,4)),0)&0x1111111111111111ull;
}
#endif

// Little-endian uint32 IDs deinterleave into one byte vector and three
// high planes. All-zero high planes certify sixteen literal expansions.
template<bool write>
inline bool literal_group(const char* src,char* dst) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if constexpr (!write) {
        auto a=vld1q_u8_x4(reinterpret_cast<const uint8_t*>(src));
        auto any=vorrq_u8(vorrq_u8(a.val[0],a.val[1]),vorrq_u8(a.val[2],a.val[3]));
        return vmaxvq_u32(vreinterpretq_u32_u8(any))<256;
    }
    auto q=vld4q_u8(reinterpret_cast<const uint8_t*>(src));
    if (vmaxvq_u8(vorrq_u8(q.val[1],vorrq_u8(q.val[2],q.val[3])))) return false;
    if constexpr (write) vst1q_u8(reinterpret_cast<uint8_t*>(dst),q.val[0]);
    return true;
#else
    return false;
#endif
}

inline void widen(char* dst, Bytes s) {
    for (size_t j=0; j<s.size(); ++j) {
        Id id=uint8_t(s[j]);
        std::memcpy(dst+sizeof(Id)*j,&id,sizeof(id));
    }
}

inline Bytes id_view(const py::buffer_info& buffer) {
    if (buffer.ndim!=1 || (buffer.itemsize!=1 && buffer.itemsize!=sizeof(Id)) ||
        (buffer.size && buffer.strides[0]!=buffer.itemsize))
        throw invalid_argument("expected a contiguous ID buffer");
    return {static_cast<const char*>(buffer.ptr),size_t(buffer.size*buffer.itemsize)};
}

// Allocate an immutable result exactly once, still private to the caller.
// All byte positions must be initialized before returning it to Python.
inline py::bytes allocate_result(size_t n) {
    if (n>size_t(PY_SSIZE_T_MAX)) throw std::length_error("output exceeds buffer size");
    auto* raw=PyBytes_FromStringAndSize(nullptr,Py_ssize_t(n));
    if (!raw) throw py::error_already_set();
    return py::reinterpret_steal<py::bytes>(raw);
}
