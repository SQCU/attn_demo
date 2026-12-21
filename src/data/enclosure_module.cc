// Python coordinates whole observations. No callback, container conversion
// or interpreter lock for a digit walk, a sparse row traversal or JPEG I/O.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include "enclosure_fields.h"

namespace py = pybind11;
using namespace enclosure;
using Unlock = py::gil_scoped_release;

void bind_jpeg(py::module_&);

namespace {
struct Collector { List entries; };

template<class T>
std::span<const T> view(const py::buffer_info& b) {
  if (b.ndim != 1 || b.itemsize != sizeof(T) ||
      (b.size && b.strides[0] != sizeof(T)))
    throw invalid_argument("expected a contiguous vector");
  return {static_cast<const T*>(b.ptr),size_t(b.size)};
}

Rows relation(py::buffer data) {
  auto b = data.request();
  auto input = view<uint8_t>(b);
  Unlock unlock;
  if (input.size()%sizeof(Entry)) throw invalid_argument("incomplete ordinal/value pair");
  auto result = std::make_shared<Relation>();
  result->entries.resize(input.size()/sizeof(Entry));
  if (!input.empty()) std::memcpy(result->entries.data(),input.data(),input.size());
  return result;
}

py::list fields(const Session& io) {
  py::list out;
  for (const auto& f : io.fields) out.append(py::bytes(f));
  return out;
}

template<class T, auto Feed>
size_t feed(Session& io, py::buffer data, size_t start) {
  auto b = data.request();
  auto input = view<T>(b);
  if (start > input.size()) throw invalid_argument("fragment offset");
  Unlock unlock;
  return start+(io.*Feed)(input.subspan(start));
}
}  // namespace

PYBIND11_MODULE(_enclosure, m) {
  py::class_<Relation,Rows>(m,"Relation")
    .def(py::init<>())
    .def(py::init(&relation))
    .def("__len__",[](const Relation& r){ return r.entries.size(); })
    .def("packed",[](const Relation& r){
      return py::bytearray(reinterpret_cast<const char*>(r.entries.data()),
                           r.entries.size()*sizeof(Entry));
    })
    .def("__eq__",[](const Relation& a, const Relation& b){
      return a.entries == b.entries;
    },py::call_guard<Unlock>())
    .def("window",[](const Relation& r, U start, U count){
      const auto end = r.entries.end();
      auto p = std::lower_bound(r.entries.begin(),end,start,
                                [](Entry e,U a){return e.site<a;});
      if (p == end || p->site-start >= count) return py::bytearray("",0);
      py::bytearray out(static_cast<const char*>(nullptr),count*sizeof(I));
      char* raw = PyByteArray_AsString(out.ptr());
      {
        Unlock unlock;
        std::memset(raw,0,count*sizeof(I));
        for (;p != end && p->site-start < count; ++p)
          std::memcpy(raw+(p->site-start)*sizeof(I),&p->value,sizeof(I));
      }
      return out;
    });

  py::class_<Collector>(m,"Collector")
    .def(py::init<>())
    .def("append",[](Collector& r, U start, py::buffer integers){
      auto b = integers.request();
      auto p = view<uint8_t>(b);
      Unlock unlock;
      if (p.size()%sizeof(I) || (!r.entries.empty() && start <= r.entries.back().site))
        throw invalid_argument("coefficient cover is incomplete or out of order");
      for (size_t j = 0; j < p.size()/sizeof(I); ++j) {
        I v;
        std::memcpy(&v,p.data()+j*sizeof(I),sizeof(I));
        if (v) r.entries.push_back({start+j,v});
      }
    })
    .def("finish",[](Collector& r){
      auto result = std::make_shared<Relation>();
      result->entries.swap(r.entries);
      return result;
    },py::call_guard<Unlock>());

  py::class_<Session>(m,"Session")
    .def(py::init<bool>())
    .def("ask",[](Session& io, unsigned role, U n, U proposed){
      io.run(io.choice(Role(role),n,proposed));
    },py::call_guard<Unlock>())
    .def("metadata",[](Session& io, Headers inherited, std::vector<U> limits,
                       Headers proposed){
      io.base = std::move(inherited);
      io.limits = std::move(limits);
      io.fields = std::move(proposed);
      io.run(metadata(io,io.base,io.limits,io.fields));
    },py::call_guard<Unlock>())
    .def("literal",[](Session& io, U n, Bytes text){
      io.text = std::move(text);
      io.run(literal(io,n,io.text));
    },py::call_guard<Unlock>())
    .def("sparse",[](Session& io, U n, U p, U m, Rows live){
      io.rows = {std::move(live)};
      io.run(io.flat(n,{p,m}));
    },py::call_guard<Unlock>())
    .def("sections",[](Session& io, Shape shape, Sections rows){
      io.shape = std::move(shape);
      io.rows = std::move(rows);
      io.published.clear();
      io.run(io.body());
    },py::call_guard<Unlock>())
    .def("read",&feed<uint8_t,&Cursor::read>)
    .def("consume",&feed<uint16_t,&Cursor::consume>)
    .def("cut",&Session::cut)
    .def_property_readonly("legal",&Session::legal)
    .def_property_readonly("ready",&Session::ready)
    .def_property_readonly("fields",&fields)
    .def_property_readonly("text",[](const Session& io){ return py::bytes(io.text); })
    .def_property_readonly("position",[](const Session& io){
      return std::make_pair(io.ids.size(),io.wire.size());
    })
    .def_property_readonly("wire",[](const Session& io){return py::bytes(io.wire);})
    .def_property_readonly("digits",[](const Session& io){
      return py::bytes(reinterpret_cast<const char*>(io.ids.data()),2*io.ids.size());
    })
    .def_readonly("rows",&Session::rows)
    .def_readonly("cuts",&Session::published)
    .def_readonly("header_counts",&Session::header_counts)
    .def_readonly("answer",&Session::answer)
    .def_readonly("bits",&Session::bits)
    .def_readonly("steps",&Session::questions)
    .def_readonly("implied",&Session::forced)
    .def_readonly("available",&Session::available);
  bind_jpeg(m);
}
