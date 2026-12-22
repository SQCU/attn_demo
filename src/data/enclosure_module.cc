// Python coordinates whole observations. No callback, container conversion
// or interpreter lock for a digit walk, a sparse row traversal or transfer.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include "enclosure_plane.h"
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

#if defined(__aarch64__) && defined(__AARCH64EL__)
// One 2 KiB table shared by all eight-byte selections. Fill positions belong
// only to the store overlap, never to the logical set of witnesses.
constexpr auto selects=[] {
  std::array<std::array<uint8_t,8>,256> table{};
  for (unsigned i=0;i<table.size();++i) {
    unsigned j=0;
    for (unsigned bits=i;bits;bits&=bits-1)
      table[i][j++]=uint8_t(std::countr_zero(bits));
  }
  return table;
}();

inline void collect_word(uint8_t* dest,const uint8_t* x,const uint8_t* prior,uint64_t bits) {
  auto input=vld1q_u8_x4(x);
  if (prior) {
    auto inherited=vld1q_u8_x4(prior);
    for (unsigned i=0;i<4;++i) input.val[i]=veorq_u8(input.val[i],inherited.val[i]);
  }
  if (bits==UINT64_MAX) {
    vst1q_u8_x4(dest,input);
    return;
  }
  // The count consumed before each write is at most 8 per previous
  // block. All eight stores fit inside the caller's 64-byte window.
  auto take=[&](uint8x8_t values,uint8_t set) {
    auto indices=vld1_u8(selects[set].data());
    vst1_u8(dest,vtbl1_u8(values,indices));
    dest+=std::popcount(set);
  };
#pragma clang loop unroll(full)
  for (unsigned i=0;i<4;++i) {
    take(vget_low_u8(input.val[i]),uint8_t(bits>>(16*i)));
    take(vget_high_u8(input.val[i]),uint8_t(bits>>(16*i+8)));
  }
}
#endif

// A byte inherits the previous byte in its lane, or zero for a plain
// byte field and the first snapshot. The exception list alone is sparse.
Rows byte_source(std::span<const uint8_t> x,size_t stride,const Storage& owner) {
  auto r=std::make_shared<Relation>();
  auto& a=r->entries;
  auto delta=[&](size_t j) {return int8_t(x[j]^(stride && j>=stride ? x[j-stride] : 0));};
  if (x.size()<16 || x.size()>UINT32_MAX) {
    for (size_t i=0;i<x.size();++i)
      if (auto d=delta(i)) a.emplace_back(i,d);
    return r;
  }
  Octets col;
  if (!stride && !std::memchr(x.data(),0,x.size())) {
    col.slices.push_back({0,0});
    col.capture(x.data(),x.size(),owner);
    a.take(std::move(col));
    return r;
  }
  // For a start bit h, lower occupied bits in this word have rank
  // popcount(w & (h-1)). A high bit inherited from the preceding word
  // suppresses a false start. No end record or interval merge is needed.
  uint64_t previous=0;
  const size_t total=changed_words(x.data(),x.size(),x.data(),stride,stride ? x.size() : 0,
    [&](size_t base,Witness w,unsigned width,size_t at) {
      auto heads=w.bits&~((w.bits<<1)|previous);
      previous=w.bits>>(width-1);
      if (!w.bits) return;
      if (col.values.size()-at<64) col.values.resize(std::max(at+64,col.values.size()*2));
      auto* dest=reinterpret_cast<uint8_t*>(col.values.data())+at;
      if (heads==w.bits) {
        // Each new witness starts a run. Ranking and gathering are the
        // same walk, including an isolated last bit continued next word.
        for (;heads;heads&=heads-1) {
          auto site=base+std::countr_zero(heads);
          col.slices.push_back({uint32_t(site),uint32_t(at++)});
          *dest++=uint8_t(delta(site));
        }
        return;
      }
      while (heads) {
        auto bit=heads&-heads;
        auto offset=at+std::popcount(w.bits&(bit-1));
        col.slices.push_back({uint32_t(base+std::countr_zero(heads)),uint32_t(offset)});
        heads&=heads-1;
      }
#if defined(__aarch64__) && defined(__AARCH64EL__)
      if (width==64 && w.count>=8) {
        collect_word(dest,x.data()+base,stride && base>=stride ? x.data()+base-stride : nullptr,w.bits);
        return;
      }
#endif
      for (auto set=w.bits;set;set&=set-1)
        *dest++=uint8_t(delta(base+std::countr_zero(set)));
    });
  if (!total) return r;
  col.values.resize(total);
  a.take(std::move(col));
  return r;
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

// Restore the actual snapshots in place. A new row initially inherits
// the completed preceding row. Change only the bytes named by the
// current column, including runs that cross a snapshot boundary.
void replay_snapshots(const Octets& col,uint8_t* out,size_t count,size_t stride) {
  const auto* values=reinterpret_cast<const uint8_t*>(col.body().data());
  size_t stop=std::min(count,stride);
  std::memset(out,0,stop);
  auto advance=[&] {
    size_t n=std::min(stride,count-stop);
    std::memcpy(out+stop,out+stop-stride,n);
    stop+=n;
  };
  col.each([&](size_t pos,size_t at,size_t n) {
    if (pos>count || n>count-pos) throw invalid_argument("octet run outside source");
    while (pos>=stop && stop<count) advance();
    if (n==1) {
      out[pos]^=values[at];
      return;
    }
    while (n) {
      auto part=std::min(n,stop-pos);
      for (size_t i=0;i<part;++i) out[pos+i]^=values[at+i];
      n-=part;
      at+=part;
      pos+=part;
      if (n) advance();
    }
  });
  while (stop<count) advance();
}

void restore_into(const Relation& r,uint8_t* out,size_t count,size_t stride) {
  if (auto* col=r.entries.octets()) {
    if (stride) return replay_snapshots(*col,out,count,stride);
    // Only the external byte buffer is dense. Many short changes cost
    // one fill of that buffer and a scatter of the present intervals.
    const bool scattered=col->slices.size()>count/128;
    if (scattered) std::memset(out,0,count);
    const auto* values=col->body().data();
    size_t next=0;
    col->each([&](size_t pos,size_t at,size_t n) {
      if (pos>count || n>count-pos) throw invalid_argument("octet run outside source");
      if (!scattered && pos>next) std::memset(out+next,0,pos-next);
      if (n==1) out[pos]=uint8_t(values[at]);
      else std::memcpy(out+pos,values+at,n);
      next=pos+n;
    });
    if (!scattered && count>next) std::memset(out+next,0,count-next);
  } else {
    if (count) std::memset(out,0,count);
    r.entries.visit([&](const auto& entries) {
      for (size_t i=0;i<entries.size();++i) {
        auto [j,v]=entries[i];
        if (j>=count) throw invalid_argument("octet outside source");
        out[j]=uint8_t(v);
      }
    });
  }
  if (stride) {
    size_t j=stride;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if (stride>=16) for (;j+16<=count;j+=16)
      vst1q_u8(out+j,veorq_u8(vld1q_u8(out+j),vld1q_u8(out+j-stride)));
#endif
    for (;j<count;++j) out[j]^=out[j-stride];
  }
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

py::list fields(const Session& io) {
  py::list out;
  for (const auto& f : io.fields) {
    if (auto s=std::get_if<Bytes>(&f)) out.append(py::bytes(*s));
    else out.append(py::cast(std::get<Indexed>(f)));
  }
  return out;
}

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
                       U version,bool staged,bool can_close){
      io.closed = closed;
      io.version = version;
      io.staged = staged;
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
    .def_readonly("version",&Session::version)
    .def_readonly("staged",&Session::staged)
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
