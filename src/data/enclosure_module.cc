// Python coordinates whole observations. No callback, container conversion
// or interpreter lock for a digit walk, a sparse row traversal or JPEG I/O.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include "enclosure_order.h"
#include "enclosure_neighborhoods.h"

namespace py = pybind11;
using namespace enclosure;
using Unlock = py::gil_scoped_release;

void bind_jpeg(py::module_&);

namespace {
// Compare occupied sites in one public section. Never visit the complement
// or allocate a join. Equality of ordinals and of their values are separate.
std::pair<U,U> overlap(const Relation& a, const Relation& b) {
  auto i = a.entries.begin(), j = b.entries.begin();
  U shared = 0, changed = 0;
  while (i != a.entries.end() && j != b.entries.end()) {
    if (i->site < j->site) ++i;
    else if (j->site < i->site) ++j;
    else {
      ++shared;
      changed += i->value != j->value;
      ++i;
      ++j;
    }
  }
  return {shared,changed};
}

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

// A byte inherits the previous byte in its lane, or zero for a plain
// byte field and the first snapshot. The exception list alone is sparse.
Rows byte_changes(py::buffer data, size_t stride) {
  auto b = data.request();
  auto x = view<uint8_t>(b);
  Unlock unlock;
  auto r = std::make_shared<Relation>();
  for (size_t j = 0; j < x.size(); ++j) {
    const uint8_t d = x[j] ^ (stride && j >= stride ? x[j-stride] : 0);
    if (d) r->entries.push_back({j,int8_t(d)});
  }
  return r;
}

py::bytes restore_bytes(const Relation& r, size_t count, size_t stride) {
  auto result = py::reinterpret_steal<py::bytes>(PyBytes_FromStringAndSize(nullptr,count));
  if (!result) throw py::error_already_set();
  auto out = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(result.ptr()));
  {
    Unlock unlock;
    auto it = r.entries.begin();
    for (size_t j = 0; j < count; ++j) {
      uint8_t value = stride && j >= stride ? out[j-stride] : 0;
      if (it != r.entries.end() && it->site == j) value ^= uint8_t((it++)->value);
      out[j] = value;
    }
  }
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
    .def("overlap",&overlap,py::call_guard<Unlock>())
    .def("packed",[](const Relation& r){
      return py::bytearray(reinterpret_cast<const char*>(r.entries.data()),
                           r.entries.size()*sizeof(Entry));
    })
    .def("__eq__",[](const Relation& a, const Relation& b){
      return a.entries == b.entries;
    },py::call_guard<Unlock>());

  py::class_<Collector>(m,"Collector")
    .def(py::init<>())
    .def("finish",&Collector::finish,py::call_guard<Unlock>());

  py::class_<Frontier>(m,"Frontier")
    .def(py::init<Index,Index,Index,std::vector<Frontier::Event>,U>())
    .def_readonly("size",&Frontier::size)
    .def("rank",&Frontier::rank)
    .def("address",&Frontier::address)
    .def("project",&Frontier::project,py::call_guard<Unlock>())
    .def("import_rows",[](const Frontier& f,const Relation& r,const Index& shape) {
      if (shape.size()!=f.end.size() || std::ranges::find(shape,0)!=shape.end())
        throw invalid_argument("invalid source extent");
      return f.import_rows(r,shape);
    },py::call_guard<Unlock>())
    .def("export_rows",[](const Frontier& f,const Relation& r,const Index& shape,Collector& c) {
      if (shape.size()!=f.end.size()) throw invalid_argument("source rank");
      Frontier::Export visitor{{r.entries},shape,c.entries};
      f.run(visitor);
    },py::call_guard<Unlock>())
    .def("transfer",[](const Frontier& f,const Index& offset,const Index& shape,
                       py::buffer buffer,Collector* to,const Relation* from) {
      if (offset.size()!=f.end.size() || bool(to)==bool(from))
        throw invalid_argument("strip rank or direction");
      auto b=buffer.request(from!=nullptr);
      auto bytes=view<uint8_t>(b);
      if (bytes.size()%sizeof(I) || reinterpret_cast<uintptr_t>(b.ptr)%alignof(I))
        throw invalid_argument("expected aligned int64 strip");
      Unlock unlock;
      std::span<I> data{static_cast<I*>(b.ptr),bytes.size()/sizeof(I)};
      Frontier::Strip strip(offset,shape,f.lanes,data.size());
      if (to) {
        Frontier::Gather visitor{strip,data,to->entries};
        f.run(visitor);
      } else {
        Frontier::Scatter visitor{{from->entries},strip,data};
        f.run(visitor);
      }
    });

  py::class_<Session>(m,"Session")
    .def(py::init<bool,bool>())
    .def("coefficient_matches",[](const Session& io,py::buffer left,py::buffer right,
                                  size_t header,bool shared_history) {
      auto x=left.request(),y=right.request();
      auto a=view<uint16_t>(x),b=view<uint16_t>(y);
      if (header>a.size() || header>b.size()) throw invalid_argument("header exceeds input");
      Unlock unlock;
      Neighborhoods result(io.shape,a,b,header,shared_history);
      return std::make_tuple(result.prefix,std::move(result.counts),std::move(result.examples));
    })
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
    .def("sections",[](Session& io, Shape shape, Sections rows){
      io.shape = std::move(shape);
      io.rows = std::move(rows);
      io.published.clear();
      io.run(io.body());
    },py::call_guard<Unlock>())
    .def("read",&feed<uint8_t,&Cursor::read>)
    .def("consume",&feed<uint16_t,&Cursor::consume>)
    .def("cut",&Session::cut)
    .def("suffix",[](const Session& io,size_t stop,size_t length){
      if (!io.retain || stop>io.ids.size()) throw invalid_argument("missing ID prefix");
      auto last=io.ids.begin()+stop;
      return std::vector<uint16_t>(last-std::min(stop,length),last);
    })
    .def_property_readonly("legal",&Session::legal)
    .def_property_readonly("ready",&Session::ready)
    .def_property_readonly("fields",&fields)
    .def_property_readonly("text",[](const Session& io){ return py::bytes(io.text); })
    .def_property_readonly("position",[](const Session& io){
      return std::make_pair(io.id_count,io.octets);
    })
    .def_property_readonly("wire",[](const Session& io){
      if (!io.retain) throw invalid_argument("reader did not retain the spelling");
      return py::bytes(io.wire);
    })
    .def("tokens",[](const Session& io, size_t start){
      if (!io.retain) throw invalid_argument("reader did not retain the spelling");
      if (start > io.ids.size()) throw invalid_argument("token offset");
      auto out = py::module_::import("array").attr("array")("H");
      // array.frombytes copies synchronously. No borrowed view escapes this call.
      out.attr("frombytes")(py::memoryview::from_memory(
        static_cast<const void*>(io.ids.data()+start),2*(io.ids.size()-start)));
      return out;
    })
    .def_readonly("rows",&Session::rows)
    .def_readonly("cuts",&Session::published)
    .def_readwrite("trace_limit",&Session::trace_limit)
    .def_readwrite("trace_last",&Session::trace_last)
    .def_readonly("trace",&Session::trace)
    .def_readonly("header_counts",&Session::header_counts)
    .def_readonly("answer",&Session::answer)
    .def_readonly("bits",&Session::bits)
    .def_readonly("steps",&Session::questions)
    .def_readonly("implied",&Session::forced)
    .def_readonly("available",&Session::available);
  m.def("byte_changes",&byte_changes);
  m.def("restore_bytes",&restore_bytes);
  bind_jpeg(m);
}
