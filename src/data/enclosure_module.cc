// Python coordinates whole observations. No callback, container conversion
// or interpreter lock for a digit walk, a sparse row traversal or transfer.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include "ccc_tokenizer.h"
#include "ccc_algebra.h"
#include "enclosure_plane.h"
#include "enclosure_octets.h"
#include "enclosure_neighborhoods.h"
#include "enclosure_windows.h"
#include "enclosure_spatial.h"
#include "enclosure_short.h"

namespace py = pybind11;
using namespace enclosure;
using Unlock = py::gil_scoped_release;

namespace {
py::bytes fragment(const Session& io,size_t first,size_t stop) {
  if (!io.retain || first>stop || stop>io.octets || (io.splices.empty() && stop>io.wire.size()))
    throw invalid_argument("outside retained spelling");
  if (io.splices.empty()) return py::bytes(io.wire.data()+first,stop-first);
  auto raw=PyBytes_FromStringAndSize(nullptr,stop-first);
  if (!raw) throw py::error_already_set();
  auto result=py::reinterpret_steal<py::bytes>(raw);
  auto dst=PyBytes_AS_STRING(raw);
  {
    Unlock unlock;
    io.fragments(io.wire,[&](U,size_t at,std::string_view body) {
      size_t lo=std::max(first,at),hi=std::min(stop,at+body.size());
      if (lo<hi) std::memcpy(dst+(lo-first),body.data()+(lo-at),hi-lo);
    });
  }
  return result;
}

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

std::span<double> band_view(py::buffer_info& b) {
  auto bytes=view<uint8_t>(b);
  if (bytes.size()%sizeof(double) || reinterpret_cast<uintptr_t>(b.ptr)%alignof(double))
    throw invalid_argument("expected an aligned double strip");
  return {static_cast<double*>(b.ptr),bytes.size()/sizeof(double)};
}

Rows relation(py::buffer data) {
  auto b = data.request();
  auto input = view<uint8_t>(b);
  Unlock unlock;
  if (input.size()%sizeof(Entry)) throw invalid_argument("incomplete ordinal/value pair");
  auto result = std::make_shared<Relation>();
  result->entries.reserve(input.size()/sizeof(Entry));
  for (size_t offset=0;offset<input.size();offset+=sizeof(Entry)) {
    Entry item;
    std::memcpy(&item,input.data()+offset,sizeof(item));
    result->entries.push_back(item);
  }
  result->entries.order();
  return result;
}

struct ByteOwner final : ImmutableSource {
  PyObject* base;
  explicit ByteOwner(PyObject* value):base(Py_NewRef(value)) {}
  ~ByteOwner() override {
    if (PyGILState_Check()) {Py_DECREF(base); return;}
    py::gil_scoped_acquire lock;
    Py_DECREF(base);
  }
};

// Read-only memoryview alone is insufficient. Its underlying allocation
// could be a mutable bytearray. Share only known immutable owners.
Storage pin(py::buffer data) {
  auto* base=PyMemoryView_Check(data.ptr()) ? PyMemoryView_GET_BASE(data.ptr()) : data.ptr();
  if (!base) return {};
  if (PyBytes_Check(base)) return std::make_shared<ByteOwner>(base);
  py::handle h(base);
  if (py::isinstance<ImmutableSource>(h))
    return py::cast<std::shared_ptr<ImmutableSource>>(h);
  return {};
}

Rows byte_changes(py::buffer data, size_t stride) {
  auto b=data.request();
  auto x=view<uint8_t>(b);
  Storage owner=stride || x.size()<4096 ? Storage() : pin(data);
  Unlock unlock;
  return byte_source(x,stride,owner);
}

// The parser has already committed the schedule, including the physical
// permutation. Cross the interpreter boundary once for the whole chart.
Sections byte_spans(py::buffer data,const Intervals& spans) {
  auto b=data.request();
  auto x=view<uint8_t>(b);
  Storage owner=pin(data);
  Unlock unlock;
  Sections out;
  out.reserve(spans.size());
  for (auto [lo,hi]:spans) {
    if (lo>hi || hi>x.size()) throw invalid_argument("range outside source");
    out.push_back(byte_source(x.subspan(lo,hi-lo),0,owner));
  }
  return out;
}

py::bytes restore_bytes(const Relation& r, size_t count, size_t stride) {
  auto result = py::reinterpret_steal<py::bytes>(PyBytes_FromStringAndSize(nullptr,count));
  if (!result) throw py::error_already_set();
  auto out = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(result.ptr()));
  {
    Unlock unlock;
    restore_into(r,out,count,stride);
  }
  return result;
}

py::bytes restore_spans(const Sections& rows,const Index& sizes) {
  if (rows.size()!=sizes.size()) throw invalid_argument("incomplete span layout");
  size_t n=0;
  for (auto k:sizes) {
    if (k>PY_SSIZE_T_MAX-n) throw std::length_error("span layout exceeds buffer");
    n+=k;
  }
  auto result=py::reinterpret_steal<py::bytes>(PyBytes_FromStringAndSize(nullptr,n));
  if (!result) throw py::error_already_set();
  auto dst=reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(result.ptr()));
  {
    Unlock unlock;
    for (size_t i=0;i<sizes.size();++i) {
      restore_into(*rows[i],dst,sizes[i],0);
      dst+=sizes[i];
    }
  }
  return result;
}

std::optional<U> ordinal(U x) {return x==Cursor::none?std::optional<U>{}:x;}

py::list meta_fields(const Fields& fields) {
  py::list out;
  for (const auto& f : fields) {
    if (auto s=std::get_if<Bytes>(&f)) out.append(py::bytes(*s));
    else out.append(py::cast(std::get<Indexed>(f)));
  }
  return out;
}

py::list fields(const Session& io) {return meta_fields(io.fields);}

template<class T, auto Feed>
size_t feed(Session& io, py::buffer data, size_t start) {
  auto b = data.request();
  auto input = view<T>(b);
  if (start > input.size()) throw invalid_argument("fragment offset");
  struct Release {
    Session& s;
    ~Release() {s.fragment_owner.reset();}
  } drop{io};
  if (!io.retain && input.size()-start>=4096) io.fragment_owner=pin(data);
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
      auto* data=PyByteArray_FromStringAndSize(nullptr,Py_ssize_t(r.entries.size()*sizeof(Entry)));
      if (!data) throw py::error_already_set();
      auto result=py::reinterpret_steal<py::bytearray>(data);
      {
        Unlock unlock;
        r.entries.packed(PyByteArray_AS_STRING(data));
      }
      return result;
    })
    .def("__eq__",[](const Relation& a, const Relation& b){
      return a.entries == b.entries;
    },py::call_guard<Unlock>());


  py::class_<LiteralTerm>(m,"Term")
    .def_readonly("scope",&LiteralTerm::scope)
    .def_readonly("question",&LiteralTerm::question)
    .def_readonly("first",&LiteralTerm::first)
    .def_readonly("stop",&LiteralTerm::stop)
    .def_property_readonly("owner",[](const LiteralTerm& t){return ordinal(t.owner);})
    .def_property_readonly("anchor",[](const LiteralTerm& t){return ordinal(t.anchor);})
    .def_property_readonly("payload",[](const LiteralTerm& t){return ordinal(t.payload);})
    .def_property_readonly("end",[](const LiteralTerm& t){return ordinal(t.end);});
  py::class_<ByteClosure>(m,"ByteClosure")
    .def_readonly("record",&ByteClosure::record)
    .def_readonly("root",&ByteClosure::root)
    .def_readonly("first",&ByteClosure::first)
    .def_readonly("stop",&ByteClosure::stop)
    .def_readonly("parents",&ByteClosure::parents);
  py::class_<OuterBytes>(m,"OuterBytes")
    .def_property_readonly("data",[](const OuterBytes& o){return py::bytes(o.bytes);})
    .def_readonly("closures",&OuterBytes::closures);
  py::class_<ObservedRecord>(m,"ObservedRecord")
    .def_readonly("start",&ObservedRecord::start)
    .def_readonly("stop",&ObservedRecord::stop)
    .def_readonly("header_end",&ObservedRecord::header_end)
    .def_readonly("ended",&ObservedRecord::ended)
    .def_readonly("known",&ObservedRecord::known)
    .def_readonly("completed",&ObservedRecord::completed)
    .def_readonly("lifted",&ObservedRecord::lifted)
    .def_readonly("stages",&ObservedRecord::stages)
    .def_property_readonly("intact",&ObservedRecord::intact)
    .def_property_readonly("fields",[](const ObservedRecord& x){
      return x.doc?meta_fields(x.doc->fields):py::list();
    })
    .def_property_readonly("rows",[](const ObservedRecord& x){
      return x.doc?x.doc->body:Sections{};
    })
    .def("implicit",&ObservedRecord::implicit)
    .def("project_rows",[](const ObservedRecord& x){
      return x.project().body;
    },py::call_guard<Unlock>())
    .def("placement",[](const ObservedRecord& x,U j){
      const auto& s=x.support.at(j);
      py::list runs;
      for (auto r:s.runs) runs.append(py::make_tuple(r.first,r.count));
      return py::make_tuple(s.size,runs,s.unbound);
    });
  py::class_<Observation>(m,"Observation")
    .def_readonly("pending",&Observation::pending)
    .def_readonly("closed",&Observation::closed)
    .def_property_readonly("wire",[](const Observation& o){return py::bytes(o.wire);})
    .def_property_readonly("tail",[](const Observation& o){return py::bytes(o.tail().data(),o.tail().size());})
    .def_property_readonly("records",[](py::object self){
      auto& records=self.cast<Observation&>().records;
      py::tuple items(records.size());
      for (U i=0;i<records.size();++i)
        items[i]=py::cast(&records[i],py::return_value_policy::reference_internal,self);
      return items;
    })
    .def("outer",&outer_bytes,py::call_guard<Unlock>());
  py::class_<Detokenizer>(m,"Detokenizer")
    .def(py::init<>())
    .def("feed",[](Detokenizer& reader,py::buffer data){
      auto b=data.request();
      auto bytes=view<uint8_t>(b);
      Unlock unlock;
      reader.feed({reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    })
    .def("finish",[](Detokenizer& reader){return std::move(reader).finish();},py::call_guard<Unlock>());
  m.def("tokenize",[](py::buffer data){
    auto b=data.request();
    auto src=view<uint8_t>(b);
    Bytes raw;
    {Unlock unlock;raw=tokenize(View(reinterpret_cast<const char*>(src.data()),src.size()));}
    return py::bytes(raw);
  });
  m.def("detokenize",[](py::buffer data){
    auto b=data.request();
    auto wire=view<uint8_t>(b);
    Unlock unlock;
    return detokenize(View(reinterpret_cast<const char*>(wire.data()),wire.size()));
  },py::arg("wire"));

  // Register-native Closure Codec Algebra (CCA1): bit-vector pyramid + POD transducer + tropical Vocab.
  py::class_<cca::Span>(m,"CCASpan")
    .def_readonly("parent",&cca::Span::parent)
    .def_readonly("owner",&cca::Span::owner)
    .def_property_readonly("kind",[](const cca::Span& s){return uint8_t(s.kind);})
    .def_readonly("flags",&cca::Span::flags)
    .def_readonly("bit_width",&cca::Span::bit_width)
    .def_readonly("encoding",&cca::Span::encoding)
    .def_readonly("wire_lo",&cca::Span::wire_lo)
    .def_readonly("wire_hi",&cca::Span::wire_hi)
    .def_readonly("data_lo",&cca::Span::data_lo)
    .def_readonly("data_hi",&cca::Span::data_hi);
  py::class_<cca::StageDesc>(m,"CCAStageDesc")
    .def_readonly("extent",&cca::StageDesc::extent)
    .def_readonly("bit_width",&cca::StageDesc::bit_width)
    .def_readonly("encoding",&cca::StageDesc::encoding)
    .def_readonly("parent",&cca::StageDesc::parent)
    .def_readonly("stride",&cca::StageDesc::stride);
  py::class_<cca::RecordView>(m,"CCARecord")
    .def_readonly("span_idx",&cca::RecordView::span_idx)
    .def_property_readonly("kind_tag",[](const cca::RecordView& r){return r.header.kind_tag;})
    .def_readonly("meta_lo",&cca::RecordView::meta_lo)
    .def_readonly("meta_hi",&cca::RecordView::meta_hi)
    .def_readonly("stage_lo",&cca::RecordView::stage_lo)
    .def_readonly("stage_hi",&cca::RecordView::stage_hi)
    .def_readonly("complete",&cca::RecordView::complete)
    .def_readonly("intact",&cca::RecordView::intact);
  py::class_<cca::Forest>(m,"CCAForest")
    .def_property_readonly("wire",[](const cca::Forest& f){
      return py::bytes(reinterpret_cast<const char*>(f.wire.data()),f.wire.size());
    })
    .def_readonly("spans",&cca::Forest::spans)
    .def_readonly("records",&cca::Forest::records)
    .def_readonly("stages",&cca::Forest::stages)
    .def_readonly("sites",&cca::Forest::sites)
    .def_readonly("values",&cca::Forest::values)
    .def_readonly("lifted_count",&cca::Forest::lifted_count)
    .def_readonly("closed",&cca::Forest::closed)
    .def_readonly("pending",&cca::Forest::pending)
    .def_readonly("pending_kind",&cca::Forest::pending_kind)
    .def_property_readonly("strict_valid",&cca::Forest::is_strict_valid)
    .def("replay_leaves",[](const cca::Forest& f){
      std::vector<uint8_t> out;
      {Unlock unlock; out=f.replay_leaves();}
      return py::bytes(reinterpret_cast<const char*>(out.data()),out.size());
    })
    .def("restore_bytes",[](const cca::Forest& f,uint32_t record_idx){
      std::vector<uint8_t> out;
      bool ok=false;
      {Unlock unlock; ok=f.restore_bytes(record_idx,out);}
      if (!ok) throw invalid_argument("record is not a complete intact byte publication");
      return py::bytes(reinterpret_cast<const char*>(out.data()),out.size());
    },py::arg("record_idx")=0)
    .def("restore_stage_dense",[](const cca::Forest& f,uint32_t stage_idx){
      std::vector<int64_t> out;
      bool ok=false;
      {Unlock unlock; ok=f.restore_stage_dense(stage_idx,out);}
      if (!ok) throw invalid_argument("invalid stage index");
      return out;
    },py::arg("stage_idx")=0);
  py::class_<cca::Transducer>(m,"CCATransducer")
    .def(py::init<>())
    .def("feed",[](cca::Transducer& t,py::buffer data){
      auto b=data.request();
      auto bytes=view<uint8_t>(b);
      Unlock unlock;
      t.feed(bytes);
    })
    .def("finish",[](cca::Transducer& t){return std::move(t).finish();},py::call_guard<Unlock>());
  py::class_<cca::Vocab>(m,"CCAVocab")
    .def(py::init<>())
    .def_readonly("method",&cca::Vocab::method)
    .def_readonly("size",&cca::Vocab::size)
    .def_readonly("max_len",&cca::Vocab::max_len)
    .def("load_ccv1",[](cca::Vocab& v,py::buffer data){
      auto b=data.request();
      auto bytes=view<uint8_t>(b);
      Unlock unlock;
      if (!v.load_ccv1(bytes)) throw invalid_argument("invalid CCV1 vocabulary");
    })
    .def("tile",[](const cca::Vocab& v,py::buffer data){
      auto b=data.request();
      auto bytes=view<uint8_t>(b);
      std::vector<uint16_t> ids;
      {Unlock unlock; ids=v.tile(bytes);}
      return py::bytes(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(uint16_t));
    });
  m.def("cca_tokenize_bytes",[](py::buffer data){
    auto b=data.request();
    auto bytes=view<uint8_t>(b);
    std::vector<uint8_t> out;
    {Unlock unlock; out=cca::encode_bytes(bytes);}
    return py::bytes(reinterpret_cast<const char*>(out.data()),out.size());
  });
  m.def("cca_tokenize_stages",[](uint32_t kind_tag,py::buffer meta_buf,
                                 const std::vector<py::buffer>& stage_bufs){
    auto mb=meta_buf.request();
    auto meta=view<uint8_t>(mb);
    std::vector<py::buffer_info> infos;
    infos.reserve(stage_bufs.size());
    std::vector<cca::StageInput> stages(stage_bufs.size());
    for (size_t i=0;i<stage_bufs.size();++i) {
      infos.push_back(stage_bufs[i].request());
      auto vals=view<int64_t>(infos.back());
      stages[i].extent=vals.size();
      stages[i].encoding=cca::ENC_ZIGZAG_NZ;
      stages[i].parent=i?uint16_t(i-1):cca::kRootParent;
      stages[i].dense_i64=vals;
    }
    std::vector<uint8_t> out;
    {Unlock unlock; out=cca::encode_publication(kind_tag,meta,stages);}
    return py::bytes(reinterpret_cast<const char*>(out.data()),out.size());
  });
  m.def("cca_detokenize",[](py::buffer data){
    auto b=data.request();
    auto wire=view<uint8_t>(b);
    Unlock unlock;
    return cca::detokenize(wire);
  });
  m.def("cca_encode_ids",[](const cca::Forest& canonical,const cca::Vocab& vocab){
    std::vector<uint16_t> ids;
    {Unlock unlock; ids=cca::encode_ids(canonical,vocab);}
    return py::bytes(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(uint16_t));
  });
  m.def("cca_detokenize_ids",[](py::buffer id_buf,const cca::Vocab& vocab){
    auto b=id_buf.request();
    auto raw=view<uint8_t>(b);
    if (raw.size()%sizeof(uint16_t)) throw invalid_argument("odd byte length for uint16 IDs");
    std::span<const uint16_t> ids(reinterpret_cast<const uint16_t*>(raw.data()),raw.size()/2);
    Unlock unlock;
    return cca::detokenize_ids(ids,vocab);
  });

  py::class_<Collector>(m,"Collector")
    .def(py::init<>())
    .def("finish",&Collector::finish,py::call_guard<Unlock>());

  py::class_<Frontier>(m,"Frontier")
    .def(py::init<Index,Index,Index,U>())
    .def_readonly("size",&Frontier::size)
    .def("rank",&Frontier::rank)
    .def("address",&Frontier::address)
    .def("project",&Frontier::project,py::call_guard<Unlock>())
    .def("transfer",[](const Frontier& f,const Index& offset,const Index& shape,
                       py::buffer buffer,Collector* to,const Relation* from,bool observed) {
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
        Frontier::Gather visitor{strip,data,to->entries,observed};
        f.run(visitor);
      } else {
        Frontier::Scatter visitor{{from->entries},strip,data};
        f.run(visitor);
      }
    });

  m.def("short_window",[](py::buffer input,py::buffer phase,py::buffer carrier,
                           U count,U first,const std::vector<std::pair<py::buffer,Index>>& bands,
                           bool inverse) {
    auto a=input.request(inverse),b=phase.request(),c=carrier.request();
    auto data=band_view(a);
    ShortWindow window(band_view(b),band_view(c),data.size(),count,first);
    std::vector<py::buffer_info> views;
    for (auto& [bytes,indices]:bands) {
      views.push_back(bytes.request(!inverse));
      window.bind(band_view(views.back()),indices);
    }
    Unlock unlock;
    window.apply(data.data(),inverse);
  });
  m.def("constant_frames",[](py::buffer data,U size) {
    auto b=data.request();
    auto x=view<uint8_t>(b);
    if (!size || size>x.size()) throw invalid_argument("missing frame");
    Unlock unlock;
    return !std::memcmp(x.data(),x.data()+size,x.size()-size);
  });
  m.def("spatial",[](py::buffer input,py::buffer field,U h,U w,U c,double unit) {
    auto a=input.request(),b=field.request(true);
    auto x=view<uint8_t>(a);
    auto values=band_view(b);
    if (x.empty() || x.size()!=values.size()) throw invalid_argument("image size");
    Unlock unlock;
    Spatial(h,w,c,x.size(),unit).apply<false>(static_cast<uint8_t*>(a.ptr),values);
  });
  m.def("image_bytes",[](py::buffer field,U h,U w,U c,double unit) {
    auto b=field.request(true);
    auto values=band_view(b);
    if (values.empty()) return py::bytes("");
    auto raw=PyBytes_FromStringAndSize(nullptr,values.size());
    if (!raw) throw py::error_already_set();
    auto result=py::reinterpret_steal<py::bytes>(raw);
    auto pixels=reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(raw));
    Unlock unlock;
    Spatial(h,w,c,values.size(),unit).apply<true>(pixels,values);
    return result;
  });
  m.def("constant_bytes",[](py::buffer bytes,uint8_t value) {
    auto b=bytes.request();
    auto raw=view<uint8_t>(b);
    Unlock unlock;
    return std::all_of(raw.begin(),raw.end(),[&](uint8_t b){return b==value;});
  });
  m.def("pcm_window",[](py::buffer bytes,U channels,U bits,py::buffer phase,py::buffer band,bool inverse) {
    auto x=bytes.request(inverse),g=phase.request(),z=band.request(!inverse);
    auto raw=view<uint8_t>(x);
    Unlock unlock;
    pcm_window(static_cast<uint8_t*>(x.ptr),raw.size(),channels,bits,
               band_view(g),band_view(z),inverse);
  });

  py::class_<WindowBand>(m,"WindowBand")
    .def(py::init<U,U,U,U,U,double,Index>())
    .def("rotate",[](const WindowBand& band,py::buffer buffer,bool inverse) {
      auto b=buffer.request(true);
      Unlock unlock;
      band.rotate(band_view(b),inverse);
    })
    .def("transfer",[](const WindowBand& band,const Frontier& f,const Index& origin,
                       const Index& shape,py::buffer buffer,Collector* to,const Relation* from,
                       unsigned part,double scale) {
      auto b=buffer.request(from!=nullptr);
      Unlock unlock;
      band.transfer(f,origin,shape,band_view(b),to,from,part,scale);
    });

  py::class_<Plane>(m,"Plane")
    .def(py::init<Index,std::vector<Frontier>>())
    .def("gather",&Plane::gather,py::call_guard<Unlock>())
    .def("scatter",&Plane::scatter,py::call_guard<Unlock>());

  py::class_<Session>(m,"Session")
    .def(py::init<bool,bool>())
    .def("coefficient_matches",[](const Session& io,py::buffer left,py::buffer right,
                                  size_t header,bool shared_history) {
      auto x=left.request(),y=right.request();
      auto a=view<uint8_t>(x),b=view<uint8_t>(y);
      if (header>a.size() || header>b.size()) throw invalid_argument("header exceeds input");
      Unlock unlock;
      Neighborhoods result(io,a,b,header,shared_history);
      return std::make_tuple(result.prefix,std::move(result.counts),std::move(result.examples));
    })
    .def("envelope",[](Session& io,bool first,Fields base,Fields fields,bool closed,
                       bool can_close){
      io.closed = closed;
      io.base = std::move(base);
      io.fields = std::move(fields);
      io.run(io.envelope(first,can_close));
    },py::call_guard<Unlock>())
    .def("sections",[](Session& io, Shape shape, Sections rows){
      io.shape = std::move(shape);
      io.rows = std::move(rows);
      io.published.clear();
      io.run(io.body());
    },py::call_guard<Unlock>())
    .def("read",&feed<uint8_t,&Cursor::read>)
    .def("read_until",[](Session& io,py::buffer data,size_t start,U first){
        auto b=data.request();
        auto input=view<uint8_t>(b);
        if (start>input.size()) throw invalid_argument("fragment offset");
        Unlock unlock;
        return start+io.read_until(input.subspan(start),first);
    })
    .def_readwrite("recent",&Session::recent)
    .def("take_trace",[](Session& io){ return std::exchange(io.trace,{}); })
    .def_property_readonly("ready",&Session::ready)
    .def_property_readonly("choices",[](const Session& io){ return py::bytes(io.choices()); })
    .def_property_readonly("pending",[](const Session& io)->py::object {
      if (io.ready() || !io.question) return py::none();
      auto ordinal=[](U k)->py::object {
        if (k==Cursor::none) return py::none();
        return py::int_(k);
      };
      return py::make_tuple(io.scope,io.question,ordinal(io.owner),ordinal(io.anchor),io.shift/7);
    })
    .def_property_readonly("fields",&fields)
    .def_readonly("octets",&Session::octets)
    .def_readonly("shift",&Session::shift)
    .def_readonly("closed",&Session::closed)
    .def_readonly("meta_end",&Session::meta_end)
    .def("metadata_runs",[](const Session& io) {
      py::list out;
      size_t i=0;
      for (auto r:io.changes.runs) for (U j=r.first;j<r.stop();++j) {
        const U n=extent(io.fields[j]);
        std::vector<std::pair<U,U>> spans;
        for (auto run:io.edits[i++].runs) spans.emplace_back(run.first,run.stop());
        out.append(py::make_tuple(j,n&~indexed,bool(n&indexed),spans));
      }
      return out;
    })
    .def_readonly("known_sections",&Session::known_sections)
    .def_readonly("stages",&Session::stages)
    .def_property_readonly("support_end",[](const Session& io){
      return io.stages.empty() ? U(0) : io.stages.front()[3];
    })
    .def_readonly("complete_sections",&Session::complete_sections)
    .def("support_counts",[](Session& io,size_t section) {
      const auto& mask=io.mask_with_runs(section);
      return std::make_tuple(mask.size,mask.runs.size(),io.rows.at(section)->entries.size());
    })
    .def("runs",[](Session& io,size_t section,size_t limit) {
      std::vector<std::pair<U,U>> spans;
      for (auto r : io.mask_with_runs(section).runs) {
        if (spans.size()==limit) break;
        spans.emplace_back(r.first,r.stop());
      }
      return spans;
    })
    .def_property_readonly("wire",[](const Session& io){
      if (!io.retain) throw invalid_argument("reader did not retain the spelling");
      return fragment(io,0,io.octets);
    })
    .def("fragment",&fragment)
    .def_readonly("rows",&Session::rows)
    .def_readonly("cuts",&Session::published)
    .def("value_spans",[](const Session& io){
        std::vector<std::pair<U,U>> spans;
        io.value_spans([&](U,U a,U b){spans.emplace_back(a,b);});
        return spans;
    })
    .def_readwrite("trace_limit",&Session::trace_limit)
    .def_readwrite("trace_last",&Session::trace_last)
    .def_readonly("trace",&Session::trace)
    .def_readonly("header_counts",&Session::header_counts);
  m.def("byte_changes",&byte_changes);
  m.def("restore_bytes",&restore_bytes);
  m.def("byte_spans",&byte_spans);
  m.def("restore_spans",&restore_spans);
}
