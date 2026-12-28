// Python binding for Register-native Void-Algebra Closure Codec (CCA3).
// ccctok owns CCA3 bytes. clodtok spells their disclosed intervals.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "clodtok_fit.h"
#include "cca/field_wire.h"
#ifdef CCCTOK_ZSTD
#include "cca/field_tape.h"
#endif

namespace py = pybind11;
using Unlock = py::gil_scoped_release;

namespace {
template <class T>
std::span<const T> view(const py::buffer_info& b) {
  if (b.ndim != 1 || b.itemsize != sizeof(T) || (sizeof(T) > 1 && !b.item_type_is_equivalent_to<T>()) ||
      (b.size && b.strides[0] != sizeof(T)))
    throw std::invalid_argument("expected a contiguous 1D buffer");
  return {static_cast<const T*>(b.ptr), size_t(b.size)};
}

struct StageViews {
  std::vector<py::buffer_info> infos;
  std::vector<std::span<const int64_t>> stages;

  explicit StageViews(const std::vector<py::buffer>& buffers) {
    infos.reserve(buffers.size());
    stages.reserve(buffers.size());
    for (const auto& buffer : buffers) {
      infos.push_back(buffer.request());
      stages.push_back(view<int64_t>(infos.back()));
    }
  }
};

// Create an unpublished result with one writable span. Only publish the
// bytes after the native producer has filled the complete requested range.
template<class T>
std::pair<py::bytes,std::span<T>> fresh_bytes(size_t n) {
  if (n>size_t(PY_SSIZE_T_MAX)/sizeof(T)) throw std::length_error("Python buffer size");
  auto* obj=PyBytes_FromStringAndSize(nullptr,Py_ssize_t(n*sizeof(T)));
  if (!obj) throw py::error_already_set();
  auto* data=reinterpret_cast<T*>(PyBytes_AS_STRING(obj));
  return {py::reinterpret_steal<py::bytes>(obj),std::span<T>(data,n)};
}

template<class T>
py::bytes to_bytes(const std::vector<T>& v) {
  auto [result,out]=fresh_bytes<T>(v.size());
  { Unlock unlock; if(!v.empty()) std::memcpy(out.data(),v.data(),out.size_bytes()); }
  return result;
}

// A live stream or display cursor can change under another call.
// Snapshot that borrowed state while its Python owner is exclusive.
py::bytes raw_bytes(const void* data, size_t size) {
  return py::bytes(reinterpret_cast<const char*>(data), size);
}

std::span<const uint8_t> py_bytes_span(const py::bytes& b) {
  char* data = nullptr;
  Py_ssize_t len = 0;
  if (PyBytes_AsStringAndSize(b.ptr(), &data, &len) < 0) throw py::error_already_set();
  return {reinterpret_cast<const uint8_t*>(data), size_t(len)};
}

struct OptionalBytes {
  py::buffer_info info;
  std::span<const uint8_t> data;
  explicit OptionalBytes(const py::object& obj) {
    if (!obj.is_none()) {
      info = obj.cast<py::buffer>().request();
      data = view<uint8_t>(info);
    }
  }
};

std::span<const uint16_t> view_u16_any(const py::buffer_info& b) {
  if (b.ndim != 1) throw std::invalid_argument("expected a contiguous 1D buffer");
  if (b.itemsize == sizeof(uint16_t)) return view<uint16_t>(b);
  if (b.itemsize == 1) {
    if (b.size && b.strides[0] != 1)
      throw std::invalid_argument("expected a contiguous 1D byte buffer");
    if (b.size % sizeof(uint16_t))
      throw std::invalid_argument("odd byte length for uint16 buffer");
    return {static_cast<const uint16_t*>(b.ptr), size_t(b.size) / 2};
  }
  throw std::invalid_argument("expected uint16 or packed-bytes buffer");
}
}  // namespace

PYBIND11_MODULE(_enclosure, m) {
  m.attr("SPAN_LITERAL")       = uint8_t(cca::SPAN_LITERAL);
  m.attr("SPAN_STREAM")        = uint8_t(cca::SPAN_STREAM);
  m.attr("SPAN_ENCLOSURE")     = uint8_t(cca::SPAN_ENCLOSURE);
  m.attr("SPAN_HEADER")        = uint8_t(cca::SPAN_HEADER);
  m.attr("SPAN_META")          = uint8_t(cca::SPAN_META);
  m.attr("SPAN_SUPPORT")       = uint8_t(cca::SPAN_SUPPORT);
  m.attr("SPAN_VALUES")        = uint8_t(cca::SPAN_VALUES);
  m.attr("SPAN_CLOSE")         = uint8_t(cca::SPAN_CLOSE);
  m.attr("SPAN_PENDING")       = uint8_t(cca::SPAN_PENDING);
  m.attr("MAX_DENSE_RESTORE")  = uint64_t(cca::kMaxDenseRestore);
  m.attr("SPEC_OBSERVED_ZERO") = uint8_t(cca::kSpecObservedZeroBit);
  m.attr("BIT_PRIOR_XOR")      = uint8_t(cca::BIT_PRIOR_XOR);
  m.attr("MAX_PIECE_LEN")      = uint32_t(cca::kMaxPieceLen);
  py::class_<cca::Span>(m, "CCASpan")
      .def_readonly("parent", &cca::Span::parent)
      .def_readonly("owner", &cca::Span::owner)
      .def_property_readonly("kind", [](const cca::Span& s) { return uint8_t(s.kind); })
      .def_readonly("flags", &cca::Span::flags)
      .def_readonly("val_spec", &cca::Span::val_spec)
      .def_readonly("mark", &cca::Span::mark)
      .def_readonly("wire_lo", &cca::Span::wire_lo)
      .def_readonly("wire_hi", &cca::Span::wire_hi)
      .def_readonly("data_lo", &cca::Span::data_lo)
      .def_readonly("data_hi", &cca::Span::data_hi);

  py::class_<cca::Enclosure>(m, "CCAEnclosure")
      .def_readonly("parent", &cca::Enclosure::parent)
      .def_readonly("span_idx", &cca::Enclosure::span_idx)
      .def_readonly("extent", &cca::Enclosure::extent)
      .def_readonly("meta_lo", &cca::Enclosure::meta_lo)
      .def_readonly("meta_hi", &cca::Enclosure::meta_hi)
      .def_readonly("wire_lo", &cca::Enclosure::wire_lo)
      .def_readonly("wire_hi", &cca::Enclosure::wire_hi)
      .def_readonly("data_lo", &cca::Enclosure::data_lo)
      .def_readonly("data_hi", &cca::Enclosure::data_hi)
      .def_readonly("mark", &cca::Enclosure::mark)
      .def_readonly("val_spec", &cca::Enclosure::val_spec)
      .def_readonly("complete", &cca::Enclosure::complete)
      .def_readonly("intact", &cca::Enclosure::intact);

  py::class_<cca::Forest>(m, "CCAForest")
      .def_property_readonly("wire", [](const cca::Forest& f) { return to_bytes(f.wire); })
      .def_readonly("spans", &cca::Forest::spans)
      .def_readonly("enclosures", &cca::Forest::enclosures)
      .def_readonly("sites", &cca::Forest::sites)
      .def_readonly("values", &cca::Forest::values)
      .def_readonly("lifted_count", &cca::Forest::lifted_count)
      .def_readonly("invalid_ids", &cca::Forest::invalid_ids)
      .def_readonly("misplaced_compounds", &cca::Forest::misplaced_compounds)
      .def_readonly("noncanonical_spans", &cca::Forest::noncanonical_spans)
      .def("is_text_u8_enclosure", &cca::is_text_u8_enclosure)
      .def_readonly("closed", &cca::Forest::closed)
      .def_readonly("pending", &cca::Forest::pending)
      .def_readonly("pending_kind", &cca::Forest::pending_kind)
      .def_property_readonly("strict_valid", &cca::Forest::is_strict_valid)
      .def("replay_leaves", [](const cca::Forest& f) {
        std::vector<uint8_t> out;
        { Unlock unlock; out = f.replay_leaves(); }
        return to_bytes(out);
      })
      .def("outer_bytes", [](const cca::Forest& f, uint64_t limit) {
        std::vector<uint8_t> out;
        { Unlock unlock; out = f.outer_bytes(limit); }
        return to_bytes(out);
      }, py::arg("limit") = cca::kMaxDenseRestore)
      .def("restore_bytes", [](const cca::Forest& f, uint32_t root_enc_idx,
                               py::object prior_obj, uint64_t limit) {
        std::vector<uint8_t> out;
        OptionalBytes prior(prior_obj);
        bool ok = false;
        {
          Unlock unlock;
          ok = f.restore_bytes(root_enc_idx, out, prior.data, limit);
          if (!ok) out.clear();
        }
        return to_bytes(out);
      }, py::arg("root_enc_idx") = 0, py::arg("prior") = py::none(),
         py::arg("limit") = cca::kMaxDenseRestore)
      .def("restore_enclosure_dense", [](const cca::Forest& f, uint32_t enc_idx, uint64_t limit) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_enclosure_dense(enc_idx, out, limit); }
        if (!ok) throw std::invalid_argument("invalid enclosure index or exceeds dense restore limit");
        return out;
      }, py::arg("enc_idx") = 0, py::arg("limit") = cca::kMaxDenseRestore)
      .def("restore_enclosure_sparse", [](const cca::Forest& f, uint32_t enc_idx) {
        std::vector<uint64_t> out_sites;
        std::vector<int64_t> out_vals;
        bool ok = false;
        { Unlock unlock; ok = f.restore_enclosure_sparse(enc_idx, out_sites, out_vals); }
        if (!ok) throw std::invalid_argument("invalid enclosure index");
        return std::make_pair(std::move(out_sites), std::move(out_vals));
      }, py::arg("enc_idx") = 0)
      .def("read_window", [](const cca::Forest& f, uint32_t enc_idx, uint64_t lo, uint64_t hi,
                             uint64_t limit) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.read_window(enc_idx, lo, hi, out, limit); }
        if (!ok) throw std::invalid_argument("invalid window or exceeds dense restore limit");
        return out;
      }, py::arg("enc_idx"), py::arg("lo"), py::arg("hi"),
         py::arg("limit") = cca::kMaxDenseRestore)
      .def("restore_progressive_dense", [](const cca::Forest& f, uint32_t root_enc_idx, uint64_t limit) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_progressive_dense(root_enc_idx, out, limit); }
        if (!ok) throw std::invalid_argument("invalid progressive enclosure index or exceeds limit");
        return out;
      }, py::arg("root_enc_idx") = 0, py::arg("limit") = cca::kMaxDenseRestore)
      .def("can_attend", [](const cca::Forest& f, uint32_t query_enc, uint32_t key_enc) {
        return cca::enclosure_can_attend(f, query_enc, key_enc);
      }, py::arg("query_enc"), py::arg("key_enc"));

  py::class_<cca::Transducer>(m, "CCATransducer")
      .def(py::init<>())
      .def("feed", [](cca::Transducer& t, py::buffer data) {
        auto b = data.request();
        auto bytes = view<uint8_t>(b);
        Unlock unlock;
        t.feed(bytes);
      })
      .def("snapshot", &cca::Transducer::snapshot, py::call_guard<Unlock>())
      .def("finish", [](cca::Transducer& t) { return std::move(t).finish(); },
           py::call_guard<Unlock>())
      .def_property_readonly("current_scope_u16", &cca::Transducer::current_scope_u16);

  py::class_<cca::StreamWriter>(m, "CCAStreamWriter")
      .def(py::init<bool>(), py::arg("write_magic") = true)
      .def("begin_enclosure", [](cca::StreamWriter& w, uint64_t extent, bool has_extent,
                                 uint8_t bit_width, bool is_signed, py::bytes meta_bytes,
                                 bool observed_zero, bool prior_xor) {
        auto meta = py_bytes_span(meta_bytes);
        return w.begin_enclosure(extent, has_extent, bit_width, is_signed, meta, observed_zero, prior_xor);
      }, py::arg("extent") = 0, py::arg("has_extent") = false, py::arg("bit_width") = 0xFE,
         py::arg("is_signed") = false, py::arg("meta") = py::bytes(""),
         py::arg("observed_zero") = false, py::arg("prior_xor") = false)
      .def("end_enclosure", &cca::StreamWriter::end_enclosure)
      .def("write_bytes", [](cca::StreamWriter& w, py::buffer data_buf,
                             py::bytes meta_bytes, py::object prior_obj) {
        auto db = data_buf.request();
        auto data = view<uint8_t>(db);
        auto meta = py_bytes_span(meta_bytes);
        OptionalBytes prior(prior_obj);
        Unlock unlock;
        w.write_bytes(data, meta, prior.data);
      }, py::arg("data"), py::arg("meta") = py::bytes(""), py::arg("prior_bytes") = py::none())
      .def("write_stages", [](cca::StreamWriter& w, uint32_t kind_tag,
                              const std::vector<py::buffer>& buffers, bool progressive, uint8_t min_plane) {
        StageViews views(buffers);
        Unlock unlock;
        w.write_stages(kind_tag, views.stages, progressive, min_plane);
      }, py::arg("kind_tag"), py::arg("stages"), py::arg("progressive_bitplanes") = false,
         py::arg("min_plane") = 0)
      .def("write_dense_i64", [](cca::StreamWriter& w, py::buffer data_buf, bool is_signed,
                                 uint8_t bit_width, py::bytes meta_bytes) {
        auto db = data_buf.request();
        auto data = view<int64_t>(db);
        auto meta = py_bytes_span(meta_bytes);
        Unlock unlock;
        w.write_dense_i64(data, is_signed, bit_width, meta);
      }, py::arg("data"), py::arg("is_signed") = true, py::arg("bit_width") = 0xFF,
         py::arg("meta") = py::bytes(""))
      .def("write_sparse_i64", [](cca::StreamWriter& w, uint64_t extent,
                                  py::buffer sites_buf, py::buffer vals_buf,
                                  bool is_signed, uint8_t bit_width, bool observed_zero,
                                  py::bytes meta_bytes) {
        auto sb = sites_buf.request();
        auto vb = vals_buf.request();
        auto sites = view<uint64_t>(sb);
        auto vals  = view<int64_t>(vb);
        if (sites.size() != vals.size() || extent > cca::kMaxExtent ||
            (!sites.empty() && sites.back() >= extent) ||
            std::adjacent_find(sites.begin(), sites.end(), std::greater_equal<uint64_t>()) != sites.end())
          throw std::invalid_argument("sparse sites must be increasing, in range and aligned with values");
        auto meta = py_bytes_span(meta_bytes);
        Unlock unlock;
        w.write_sparse_i64(extent, sites, vals, is_signed, bit_width, observed_zero, meta);
      }, py::arg("extent"), py::arg("sites"), py::arg("values"),
         py::arg("is_signed") = true, py::arg("bit_width") = 0xFF,
         py::arg("observed_zero") = false, py::arg("meta") = py::bytes(""))
      .def("write_close_stream", &cca::StreamWriter::write_close_stream)
      .def("bytes", [](const cca::StreamWriter& w) { return raw_bytes(w.bytes().data(), w.bytes().size()); })
      .def_property_readonly("size", &cca::StreamWriter::size)
      .def_property_readonly("depth", &cca::StreamWriter::depth);

  py::class_<cca::IDTransducer>(m, "CCAIDTransducer")
      .def(py::init([](const cca::Vocab& v,bool bind_and_audit) { return cca::IDTransducer(&v,bind_and_audit); }),
           py::arg("vocab"), py::arg("bind_and_audit")=true, py::keep_alive<1, 2>())
      .def("push_id", &cca::IDTransducer::push_id, py::arg("id"))
      .def("push_ids", [](cca::IDTransducer& t, py::buffer id_buf) {
        auto b = id_buf.request();
        auto ids = view_u16_any(b);
        Unlock unlock;
        t.push_ids(ids);
      }, py::arg("ids"))
      .def("commit_actor_handoff", &cca::IDTransducer::commit_actor_handoff,
           py::arg("emit_close") = false, py::call_guard<Unlock>())
      .def("snapshot", &cca::IDTransducer::snapshot, py::call_guard<Unlock>())
      .def("finish", [](cca::IDTransducer& t) { return std::move(t).finish(); },
           py::call_guard<Unlock>())
      .def_property_readonly("current_scope_u16", &cca::IDTransducer::current_scope_u16)
      .def_property_readonly("tokens_pushed", &cca::IDTransducer::tokens_pushed)
      .def_property_readonly("handoff_count", &cca::IDTransducer::handoff_count)
      .def_property_readonly("handoff_positions", &cca::IDTransducer::handoff_positions);

  py::class_<cca::EngramCursor>(m, "CCAEngramCursor")
      .def(py::init<>())
      .def("reset", &cca::EngramCursor::reset)
      .def("step", [](cca::EngramCursor& c, uint16_t id, uint16_t scope, uint64_t num_buckets) {
        const auto st = c.step(id, scope, num_buckets);
        return std::make_tuple(
            raw_bytes(st.serial.data(), sizeof(st.serial)),
            raw_bytes(st.enclosure.data(), sizeof(st.enclosure)),
            raw_bytes(st.mixed.data(), sizeof(st.mixed)),
            raw_bytes(st.buckets.data(), sizeof(st.buckets)));
      }, py::arg("id"), py::arg("scope"), py::arg("num_buckets") = 131072);

  m.def("clodtok_fit", [](py::sequence groups, const std::vector<double>& weights,
                          uint8_t method, uint32_t size, uint32_t max_length,
                          double overshoot, uint32_t iterations, double floor,
                          uint32_t min_pair_freq, uint32_t workers, uint64_t byte_limit) {
    using namespace cca::clodtok;
    if (py::len(groups) != weights.size()) throw std::invalid_argument("source weights");
    std::vector<Source> input(weights.size());
    std::vector<py::buffer_info> held;
    for (size_t g = 0; g < input.size(); ++g) {
      input[g].weight = weights[g];
      for (auto wire : groups[g]) {
        held.emplace_back(py::cast<py::buffer>(wire).request());
        input[g].documents.push_back(view<uint8_t>(held.back()));
      }
    }
    FitResult result;
    {
      Unlock unlock;
      result = fit(input,{method,size,max_length,overshoot,iterations,floor,
                          min_pair_freq,workers,byte_limit});
    }
    py::list sources;
    for (const auto& g : result.sources)
      sources.append(py::make_tuple(g.documents,g.wire_bytes,g.atoms,g.tokens,g.weight));
    py::dict roles;
    for (unsigned k=cca::SPAN_HEADER; k<=cca::SPAN_CLOSE; ++k) {
      const auto& r = result.by_role[k];
      roles[py::int_(k)] = py::make_tuple(result.wire_by_role[k],r.atoms,r.intervals,r.ids,
                                         r.compounds,r.marker_compounds);
    }
    return py::make_tuple(to_bytes(result.ccv),result.seed_size,sources,roles,
                          result.unique_controls,result.shared_controls);
  }, py::arg("groups"), py::arg("weights"), py::arg("method"), py::arg("size"),
     py::arg("max_length"), py::arg("overshoot"), py::arg("iterations"), py::arg("floor"),
     py::arg("min_pair_freq"), py::arg("workers"), py::arg("byte_limit"));

  py::class_<cca::Vocab>(m, "CCAVocab")
      .def(py::init<>())
      .def_readonly("method", &cca::Vocab::method)
      .def_readonly("size", &cca::Vocab::size)
      .def_readonly("max_len", &cca::Vocab::max_len)
      .def_property_readonly("integer_weights", [](const cca::Vocab& v) {
        return raw_bytes(v.scores.data(), v.scores.size() * sizeof(cca::I64));
      })
      .def("load_ccv1", [](cca::Vocab& v, py::buffer data) {
        auto b = data.request();
        auto bytes = view<uint8_t>(b);
        Unlock unlock;
        if (!v.load_ccv1(bytes)) throw std::invalid_argument("invalid CCV1 vocabulary");
      })
      .def("tile", [](const cca::Vocab& v, py::buffer data) {
        auto b = data.request();
        auto bytes = view<uint8_t>(b);
        std::vector<uint16_t> ids;
        { Unlock unlock; ids = cca::clodtok::tile(v,bytes); }
        return to_bytes(ids);
      });

  m.def("cca_tokenize_bytes", [](py::buffer data, uint32_t kind_tag, py::object prior_obj) {
    auto b = data.request();
    auto bytes = view<uint8_t>(b);
    OptionalBytes prior(prior_obj);
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_bytes(bytes, kind_tag, prior.data); }
    return to_bytes(out);
  }, py::arg("data"), py::arg("kind_tag") = cca::fourcc('B', 'Y', 'T', 'E'),
     py::arg("prior_bytes") = py::none());

  m.def("cca_tokenize_stages", [](uint32_t kind_tag, py::buffer meta_buf,
                                  const std::vector<py::buffer>& stage_bufs, bool nest_chain,
                                  bool progressive, uint8_t min_plane,std::optional<double> release) -> py::object {
    auto mb = meta_buf.request();
    auto meta = view<uint8_t>(mb);
    StageViews views(stage_bufs);
    std::vector<uint8_t> out;
    size_t cut=0;
    { Unlock unlock; out=cca::encode_stages(kind_tag,meta,views.stages,nest_chain,progressive,
                                             min_plane,release.value_or(-1),&cut); }
    if(release) return py::make_tuple(to_bytes(out),cut);
    return to_bytes(out);
  }, py::arg("kind_tag"), py::arg("meta"), py::arg("stages"), py::arg("nest_chain") = false,
     py::arg("progressive_bitplanes") = false, py::arg("min_plane") = 0, py::arg("release_fraction")=py::none());

  m.def("cca_tokenize_bitplanes", [](uint32_t kind_tag, py::buffer meta_buf,
                                     py::buffer dense_buf, uint8_t min_plane) {
    auto mb = meta_buf.request();
    auto db = dense_buf.request();
    auto meta = view<uint8_t>(mb);
    auto dense = view<int64_t>(db);
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_progressive_bitplanes(kind_tag, meta, dense, min_plane); }
    return to_bytes(out);
  }, py::arg("kind_tag"), py::arg("meta"), py::arg("dense"), py::arg("min_plane") = 0);

  // Multi-arrival nested enclosure stream: ONE outer scope carries shared (kind_tag, meta)
  // via Bricken Pervasion (0 repeated header bytes!), each temporal arrival is a child enclosure!
  m.def("cca_encode_stream", [](uint32_t kind_tag, py::bytes shared_meta,
                                const std::vector<std::vector<py::buffer>>& arrivals,
                                bool progressive_bitplanes, uint8_t min_plane, bool close_stream) {
    auto sm = py_bytes_span(shared_meta);
    std::vector<uint8_t> root_meta(4 + sm.size());
    cca::store_le32(root_meta.data(), kind_tag);
    if (!sm.empty()) std::memcpy(root_meta.data() + 4, sm.data(), sm.size());
    cca::StreamWriter writer;
    writer.begin_enclosure(0, false, 0xFE, false, root_meta);
    for (const auto& arrival : arrivals) {
      StageViews views(arrival);
      Unlock unlock;
      writer.begin_enclosure(0, true);
      writer.write_stages(kind_tag, views.stages, progressive_bitplanes, min_plane);
      writer.end_enclosure();
    }
    writer.end_enclosure();
    if (close_stream) writer.write_close_stream();
    return to_bytes(writer.bytes());
  }, py::arg("kind_tag"), py::arg("shared_meta"), py::arg("arrivals"),
     py::arg("progressive_bitplanes") = false, py::arg("min_plane") = 0, py::arg("close_stream") = true);

  using Sink=cca::field::program::Sink;
  using ClosureTable=cca::field::program::ClosureTable;
  auto materialize=[](const ClosureTable& p,bool actions) {
    auto& team=cca::tiles::Team::local();
    if(actions) {
      auto ids=fresh_bytes<uint16_t>(p.id_count),scopes=fresh_bytes<uint16_t>(p.id_count);
      {Unlock unlock;p.write(team,ids.second,scopes.second);}
      return std::pair{ids.first,scopes.first};
    }
    auto wire=fresh_bytes<uint8_t>(p.wire_bytes);
    {Unlock unlock;p.write(team,wire.second);}
    return std::pair{wire.first,py::bytes("")};
  };
  auto publish=[materialize](py::buffer data,const cca::Vocab* v,bool cuts) -> py::object {
    auto b=data.request();
    auto bytes=view<uint8_t>(b);
    const auto& p=[&]() -> const ClosureTable& {
      Unlock unlock;
      return cca::field::program::encode({bytes,v},{v?Sink::IDDestination:Sink::ByteDestination}).closure;
    }();
    auto [body,scopes]=materialize(p,v!=nullptr);
    py::list ends;
    if(cuts) p.cuts([&](size_t stage,size_t bytes,size_t ids) {
      ends.append(py::make_tuple(stage,v?ids:bytes));
    });
    if(v) {
      if(cuts) return py::make_tuple(body,scopes,ends);
      return py::make_tuple(body,scopes);
    }
    if(cuts) return py::make_tuple(body,ends);
    return body;
  };
  m.def("cca_tokenize_gif_field",[publish](py::buffer data,bool cuts) {
    return publish(data,nullptr,cuts);
  },py::arg("data"),py::arg("cuts")=false);
  m.def("cca_tokenize_gif_ids",[publish](py::buffer data,const cca::Vocab& book,bool cuts) {
    return publish(data,&book,cuts);
  },py::arg("data"),py::arg("vocab"),py::arg("cuts")=false);
  auto window=[&]<class Cursor>(const char* name) {
    py::class_<Cursor>(m,name)
      .def_property_readonly("pairs",[](const Cursor& c){return c.pairs;})
      .def_property_readonly("raw_bytes",[](const Cursor& c){return c.source_bytes;})
      .def("copy_into",[](Cursor& w,py::buffer x,py::buffer y,py::buffer scopes,py::buffer mask){
        auto a=x.request(true),b=y.request(true),c=scopes.request(true),d=mask.request(true);
        auto outputs=[]<class T>(py::buffer_info& data,T) {
          return std::span(static_cast<T*>(data.ptr),view<T>(data).size());
        };
        auto xs=outputs(a,uint16_t{}),ys=outputs(b,uint16_t{}),ss=outputs(c,uint16_t{});
        auto ms=outputs(d,float{});
        Unlock unlock;
        w.copy(xs,ys,ss,ms);
      });
  };
  window.operator()<cca::WireWindow>("CCAWireWindow");
  m.def("cca_action_window",[](py::buffer data,const cca::Vocab& v,uint64_t size,size_t cut) {
    auto input=data.request();
    auto wire=view<uint8_t>(input);
    Unlock unlock;
    return std::make_unique<cca::WireWindow>(wire,v,size,cut);
  });
#ifdef CCCTOK_ZSTD
  using Tapes=cca::tape::Source;
  using Window=cca::tape::Window;
  window.operator()<Window>("CCAActionWindow");
  py::class_<Tapes>(m,"CCAFieldTapes")
      .def(py::init<const std::string&,const std::string&,uint64_t,const std::string&,const std::string&,const std::string&>(),
           py::arg("root"),py::arg("dictionary"),py::arg("modulus"),py::arg("originals"),
           py::arg("catalog")="",py::arg("observation")="",py::call_guard<Unlock>())
      .def("identity",[](const Tapes& t,bool holdout,const std::string& modality,size_t ordinal){
        const auto& e=t.row(holdout,modality,ordinal);
        return py::make_tuple(e.parent,e.path,e.modality,e.total);
      })
      .def_property_readonly("dictionary",[](const Tapes& t){return to_bytes(t.book_bytes);})
      .def("count",[](const Tapes& t,bool holdout,const std::string& modality){
        return t.domain(holdout,modality).size();
      })
      .def("window",[](const Tapes& t,bool holdout,const std::string& modality,size_t ordinal,
                       double fraction,const cca::Vocab* book) {
        return std::make_unique<Window>(t,t.row(holdout,modality,ordinal),fraction,book);
      },py::arg("holdout"),py::arg("modality"),py::arg("ordinal"),py::arg("fraction"),
        py::arg("vocab")=nullptr,py::keep_alive<0,1>(),py::call_guard<Unlock>())
      .def("read",[materialize](const Tapes& t,bool holdout,const std::string& modality,size_t ordinal,
                                 double fraction,bool actions,const cca::Vocab* book) -> py::tuple {
        const auto& row=t.row(holdout,modality,ordinal);
        uint64_t end=0,source_bytes=row.source_bytes;
        if(t.originals) {
          const auto& p=[&]() -> const ClosureTable& {
            Unlock unlock;
            return t.publish(row,{actions?Sink::IDDestination:Sink::ByteDestination},source_bytes,book);
          }();
          end=cca::tape::Entry::release(p,fraction,actions);
          auto [data,scopes]=materialize(p,actions);
          return py::make_tuple(row.parent,row.modality,source_bytes,end,data,scopes);
        }
        if(actions) {
          auto input=[&] {Unlock unlock;return Window(t,row,fraction);}();
          auto ids=fresh_bytes<uint16_t>(input.pairs+1),scopes=fresh_bytes<uint16_t>(input.pairs+1);
          {Unlock unlock;input.read(ids.second,scopes.second);}
          return py::make_tuple(row.parent,row.modality,source_bytes,input.prompt,ids.first,scopes.first);
        }
        auto f=[&]{Unlock unlock;return cca::tape::replay(t.open_tape(row),t.book);}();
        if(fraction>=0) end=row.cuts.empty()?f.wire.size()-1:
            row.cuts[cca::release_count(row.cuts.size(),fraction)-1].wire;
        return py::make_tuple(row.parent,row.modality,source_bytes,end,to_bytes(f.wire),py::bytes(""));
      },py::arg("holdout"),py::arg("modality"),py::arg("ordinal"),py::arg("fraction"),
        py::arg("actions"),py::arg("vocab")=nullptr);
#endif
  using Field=cca::field::Field;
  using Displays=cca::field::Displays;
  py::class_<Displays>(m,"CCADisplays")
      .def("__iter__",[](Displays& d)->Displays&{return d;},py::return_value_policy::reference_internal)
      .def("__next__",[](Displays& d){
        bool valid;
        { Unlock unlock; valid=d.next(); }
        if (!valid) throw py::stop_iteration();
        return raw_bytes(d.pixels.data(), d.pixels.size());
      });
  py::class_<Field>(m,"CCAField")
      .def_property_readonly("width",[](const Field& f){return f.clock.width;})
      .def_property_readonly("height",[](const Field& f){return f.clock.height;})
      .def_property_readonly("loops",[](const Field& f){return f.clock.loops;})
      .def_property_readonly("durations",[](const Field& f){return f.clock.delay;})
      .def_property_readonly("time_base",[](const Field& f){
        return std::pair(f.clock.unit_num,f.clock.unit_den);
      })
      .def_readonly("image_terms",&Field::image)
      .def_readonly("motion_terms",&Field::motion)
      .def_property_readonly("changes",[](const Field& f){return f.changes.count;})
      .def("displays",[](const Field& f){return Displays(f);},py::keep_alive<0,1>());
  m.def("cca_read_field",[](const cca::Forest& f,uint64_t through,bool key_only){
    Unlock unlock;
    return cca::field::detokenize(f,through,key_only);
  });
  m.def("cca_read_field",[](py::buffer data,uint64_t through,bool key_only){
    auto b=data.request();
    auto wire=view<uint8_t>(b);
    Unlock unlock;
    cca::Transducer p(false);
    p.feed(wire);
    return cca::field::detokenize(std::move(p).finish(),through,key_only);
  });

  m.def("cca_tokenize_spans", [](py::buffer data_buf,
                                 const std::vector<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>>& spans_list,
                                 uint32_t kind_tag, bool retain_tags) {
    auto b = data_buf.request();
    auto bytes = view<uint8_t>(b);
    std::vector<cca::ByteSpan> spans;
    spans.reserve(spans_list.size());
    for (const auto& [lo, hi, parent, tag] : spans_list) {
      if (lo > hi || hi > bytes.size()) throw std::invalid_argument("span outside input");
      spans.push_back({lo, hi, parent, tag});
    }
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_spans(bytes, spans, kind_tag, retain_tags); }
    return to_bytes(out);
  }, py::arg("data"), py::arg("spans"), py::arg("kind_tag") = cca::fourcc('S', 'P', 'A', 'N'),
     py::arg("retain_tags") = false);

  m.def("cca_detokenize", [](py::buffer wire_buf) {
    auto b = wire_buf.request();
    auto wire = view<uint8_t>(b);
    Unlock unlock;
    return cca::detokenize(wire);
  }, py::arg("wire"));

  // Exact source-sized inverse for the byte-leaf profile. The caller
  // supplies storage. The support walk never collects per-byte sites.
  m.def("cca_detokenize_into", [](py::buffer input,py::buffer target,const cca::Vocab* vocab) {
    auto i=input.request();
    auto t=target.request(true);
    auto size=view<uint8_t>(t).size();
    std::span<uint8_t> dst(static_cast<uint8_t*>(t.ptr),size);
    if (vocab) {
      auto ids=view_u16_any(i);
      Unlock unlock;
      return cca::detokenize_ids(ids,*vocab,false).restore_byte_tree_into(dst);
    }
    auto wire=view<uint8_t>(i);
    Unlock unlock;
    cca::Transducer reader(false);
    reader.feed(wire);
    return std::move(reader).finish().restore_byte_tree_into(dst);
  }, py::arg("input"),py::arg("target"),py::arg("vocab")=nullptr);

  m.def("cca_detokenize_outer_bytes", [](py::buffer wire_buf, uint64_t limit) {
    auto b = wire_buf.request();
    auto wire = view<uint8_t>(b);
    std::vector<uint8_t> out;
    {
      Unlock unlock;
      out = cca::detokenize(wire).outer_bytes(limit);
    }
    return to_bytes(out);
  }, py::arg("wire"), py::arg("limit") = cca::kMaxDenseRestore);

  m.def("cca_encode_ids", [](const cca::Forest& forest, const cca::Vocab& vocab) {
    std::vector<uint16_t> ids;
    { Unlock unlock; ids = cca::encode_ids(forest, vocab); }
    return to_bytes(ids);
  }, py::arg("forest"), py::arg("vocab"));

  m.def("clodtok_encode_content", [](py::buffer data, const cca::Vocab& vocab, bool text) {
    auto b = data.request();
    auto bytes = view<uint8_t>(b);
    std::vector<uint16_t> ids;
    { Unlock unlock; cca::clodtok::Scratch work; cca::append_content(bytes,text,vocab,work,ids); }
    return to_bytes(ids);
  }, py::arg("data"), py::arg("vocab"), py::arg("text"));

  m.def("clodtok_decode_content", [](py::buffer data, const cca::Vocab& vocab, bool text) {
    auto b = data.request();
    auto ids = view_u16_any(b);
    std::vector<uint8_t> bytes;
    { Unlock unlock; cca::clodtok::Scratch work; cca::expand_content(ids,text,vocab,work,bytes); }
    return to_bytes(bytes);
  }, py::arg("ids"), py::arg("vocab"), py::arg("text"));

  m.def("cca_encode_to_ids_with_scopes", [](py::buffer wire_buf, const cca::Vocab& vocab,
                                         std::optional<size_t> release) -> py::tuple {
    auto b = wire_buf.request();
    auto wire = view<uint8_t>(b);
    auto cursor=[&] {
      Unlock unlock;
      return cca::WireWindow(wire,vocab,wire.size(),release.value_or(0));
    }();
    auto ids=fresh_bytes<uint16_t>(cursor.count),scopes=fresh_bytes<uint16_t>(cursor.count);
    {Unlock unlock;cursor.directory.write(ids.second,scopes.second);}
    if(release) return py::make_tuple(ids.first,scopes.first,cursor.prompt);
    return py::make_tuple(ids.first,scopes.first);
  }, py::arg("wire"), py::arg("vocab"), py::arg("release_byte")=py::none());

  m.def("cca_detokenize_ids", [](py::buffer id_buf, const cca::Vocab& vocab, bool bind_and_audit) {
    auto b = id_buf.request();
    auto ids = view_u16_any(b);
    Unlock unlock;
    return cca::detokenize_ids(ids, vocab, bind_and_audit);
  }, py::arg("ids"), py::arg("vocab"), py::arg("bind_and_audit")=true);

  m.def("cca_engram_extract_keys", [](py::buffer ids_buf, py::buffer scopes_buf, uint64_t num_buckets) {
    auto ib = ids_buf.request();
    auto sb = scopes_buf.request();
    auto ids = view_u16_any(ib);
    auto scopes = view_u16_any(sb);
    if (ids.size() != scopes.size())
      throw std::invalid_argument("ids_u16 and scopes_u16 must have identical length");
    cca::EngramBatchKeys res;
    { Unlock unlock; res = cca::engram_extract_keys(ids, scopes, num_buckets); }
    return std::make_tuple(
        to_bytes(res.serial_keys),
        to_bytes(res.enclosure_keys),
        to_bytes(res.mixed_keys),
        to_bytes(res.buckets_24head));
  }, py::arg("ids_u16"), py::arg("scopes_u16"), py::arg("num_buckets") = 131072);

  m.def("cca_land_mark", [](py::buffer data_buf, bool capscode) {
    auto b = data_buf.request();
    auto bytes = view<uint8_t>(b);
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::land_mark(bytes, capscode); }
    return to_bytes(out);
  }, py::arg("data"), py::arg("capscode") = true);

  m.def("cca_land_unmark", [](py::buffer data_buf) {
    auto b = data_buf.request();
    auto bytes = view<uint8_t>(b);
    std::vector<uint8_t> out;
    bool ok = false;
    { Unlock unlock; ok = cca::land_unmark(bytes, out); }
    return std::make_pair(to_bytes(out), ok);
  }, py::arg("data"));

  m.def("cca_encode_varint", [](uint64_t value) {
    uint8_t buf[10];
    return raw_bytes(buf, size_t(cca::number(buf, value) - buf));
  }, py::arg("value"));

  m.def("cca_feed_varint_step", [](uint64_t val, unsigned shift, uint8_t byte, uint64_t max_val) {
    const int rc = cca::feed_varint_step(val, shift, byte, max_val);
    return py::make_tuple(rc, val, shift);
  }, py::arg("val"), py::arg("shift"), py::arg("byte"), py::arg("max_val") = UINT64_MAX);

  m.def("cca_zigzag_decode", [](uint64_t value) {
    return cca::zigzag_std_decode(value);
  }, py::arg("value"));

  m.def("cca_encode_close", []() { return to_bytes(cca::encode_close()); });

  m.def("cca_close_ancestors", [](const cca::Forest& forest, const std::vector<uint8_t>& keep_mask) {
    return cca::close_ancestors(forest, keep_mask);
  }, py::arg("forest"), py::arg("keep_mask"));

  m.def("cca_beam", [](const cca::Forest& forest, const std::vector<uint8_t>& keep_mask) {
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::beam_enclosures(forest, keep_mask); }
    if (out.empty()) throw std::invalid_argument("forest is not a strict valid CCA3 enclosure tree");
    return to_bytes(out);
  }, py::arg("forest"), py::arg("keep_mask"));
}
