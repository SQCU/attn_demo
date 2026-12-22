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

// Allocate an immutable result exactly once, still private to the caller.
// All byte positions must be initialized before returning it to Python.
inline py::bytes allocate_result(size_t n) {
    if (n>size_t(PY_SSIZE_T_MAX)) throw std::length_error("output exceeds buffer size");
    auto* raw=PyBytes_FromStringAndSize(nullptr,Py_ssize_t(n));
    if (!raw) throw py::error_already_set();
    return py::reinterpret_steal<py::bytes>(raw);
}
