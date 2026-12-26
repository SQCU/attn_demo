// Python binding for Register-native Void-Algebra Closure Codec (CCA3).
// Wraps only src/data/ccc_algebra.h — zero StageDesc, zero HeaderDesc, zero parent pointers.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "ccc_algebra.h"

namespace py = pybind11;
using Unlock = py::gil_scoped_release;

namespace {
template <class T>
std::span<const T> view(const py::buffer_info& b) {
  if (b.ndim != 1 || b.itemsize != sizeof(T) ||
      (b.size && b.strides[0] != sizeof(T)))
    throw std::invalid_argument("expected a contiguous 1D buffer");
  return {static_cast<const T*>(b.ptr), size_t(b.size)};
}

py::bytes to_bytes(const std::vector<uint8_t>& v) {
  return py::bytes(reinterpret_cast<const char*>(v.data()), v.size());
}

py::bytes to_u16_bytes(const std::vector<uint16_t>& v) {
  return py::bytes(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(uint16_t));
}
}  // namespace

PYBIND11_MODULE(_enclosure, m) {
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
      .def_readonly("closed", &cca::Forest::closed)
      .def_readonly("pending", &cca::Forest::pending)
      .def_readonly("pending_kind", &cca::Forest::pending_kind)
      .def_property_readonly("strict_valid", &cca::Forest::is_strict_valid)
      .def("replay_leaves", [](const cca::Forest& f) {
        std::vector<uint8_t> out;
        { Unlock unlock; out = f.replay_leaves(); }
        return to_bytes(out);
      })
      .def("restore_bytes", [](const cca::Forest& f, uint32_t root_enc_idx) {
        std::vector<uint8_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_bytes(root_enc_idx, out); }
        if (!ok) throw std::invalid_argument("enclosure is not an intact byte tree");
        return to_bytes(out);
      }, py::arg("root_enc_idx") = 0)
      .def("restore_enclosure_dense", [](const cca::Forest& f, uint32_t enc_idx) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_enclosure_dense(enc_idx, out); }
        if (!ok) throw std::invalid_argument("invalid enclosure index");
        return out;
      }, py::arg("enc_idx") = 0)
      .def("restore_progressive_dense", [](const cca::Forest& f, uint32_t root_enc_idx) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_progressive_dense(root_enc_idx, out); }
        if (!ok) throw std::invalid_argument("invalid progressive enclosure index");
        return out;
      }, py::arg("root_enc_idx") = 0)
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
      .def("finish", [](cca::Transducer& t) { return std::move(t).finish(); },
           py::call_guard<Unlock>());

  py::class_<cca::Vocab>(m, "CCAVocab")
      .def(py::init<>())
      .def_readonly("method", &cca::Vocab::method)
      .def_readonly("size", &cca::Vocab::size)
      .def_readonly("max_len", &cca::Vocab::max_len)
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
        { Unlock unlock; ids = v.tile(bytes); }
        return to_u16_bytes(ids);
      });

  m.def("cca_tokenize_bytes", [](py::buffer data, uint32_t kind_tag) {
    auto b = data.request();
    auto bytes = view<uint8_t>(b);
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_bytes(bytes, kind_tag); }
    return to_bytes(out);
  }, py::arg("data"), py::arg("kind_tag") = cca::fourcc('B', 'Y', 'T', 'E'));

  m.def("cca_tokenize_stages", [](uint32_t kind_tag, py::buffer meta_buf,
                                  const std::vector<py::buffer>& stage_bufs, bool nest_chain) {
    auto mb = meta_buf.request();
    auto meta = view<uint8_t>(mb);
    std::vector<py::buffer_info> infos;
    infos.reserve(stage_bufs.size());
    std::vector<std::span<const int64_t>> stages;
    stages.reserve(stage_bufs.size());
    for (const auto& sb : stage_bufs) {
      infos.push_back(sb.request());
      stages.push_back(view<int64_t>(infos.back()));
    }
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_stages(kind_tag, meta, stages, nest_chain); }
    return to_bytes(out);
  }, py::arg("kind_tag"), py::arg("meta"), py::arg("stages"), py::arg("nest_chain") = true);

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
    std::string sm = shared_meta;
    std::vector<std::vector<py::buffer_info>> infos(arrivals.size());
    std::vector<std::vector<std::span<const int64_t>>> spans(arrivals.size());
    for (size_t i = 0; i < arrivals.size(); ++i) {
      infos[i].reserve(arrivals[i].size());
      spans[i].reserve(arrivals[i].size());
      for (const auto& b : arrivals[i]) {
        infos[i].push_back(b.request());
        spans[i].push_back(view<int64_t>(infos[i].back()));
      }
    }
    std::vector<uint8_t> wire(cca::kMagic, cca::kMagic + 4);
    {
      Unlock unlock;
      std::vector<uint8_t> root_meta(4 + sm.size());
      cca::store_le32(root_meta.data(), kind_tag);
      if (!sm.empty()) std::memcpy(root_meta.data() + 4, sm.data(), sm.size());

      if (progressive_bitplanes) {
        // Outer scope declares 1-bit unsigned + shared meta ONCE via Bricken Pervasion!
        const uint8_t root_spec = cca::make_val_spec(1, false);
        wire.push_back(cca::BIT_SPEC | cca::BIT_META);
        wire.push_back(root_spec);
        cca::append_varint(root_meta.size(), wire);
        wire.insert(wire.end(), root_meta.begin(), root_meta.end());
        for (size_t i = 0; i < spans.size(); ++i) {
          const auto dense = spans[i].empty() ? std::span<const int64_t>{} : spans[i][0];
          uint64_t max_mag = 0;
          for (int64_t v : dense) {
            const uint64_t m = v < 0 ? (uint64_t(-(v + 1)) + 1) : uint64_t(v);
            if (m > max_mag) max_mag = m;
          }
          const uint8_t top_p = (max_mag && !dense.empty()) ? uint8_t(std::bit_width(max_mag) - 1) : min_plane;
          // Child arrival inherits root's 1-bit unsigned val_spec; carries 6B [kind_tag, top_p, min_plane] + extent!
          uint8_t arr_meta[6];
          cca::store_le32(arr_meta, kind_tag);
          arr_meta[4] = top_p;
          arr_meta[5] = min_plane;
          wire.push_back(cca::BIT_EXTENT | cca::BIT_META);
          cca::append_varint(dense.size(), wire);
          cca::append_varint(6, wire);
          wire.insert(wire.end(), arr_meta, arr_meta + 6);
          cca::ScopeBindings sc{dense.size(), root_spec, true};
          uint8_t dummy = 0;
          cca::append_progressive_bitplane_children(dense, min_plane, dummy, wire, sc);
          wire.push_back(cca::kClose);
        }
        wire.push_back(cca::kClose);
      } else {
        // Outer container carries shared meta ONCE; each temporal arrival is a child enclosure
        // (inheriting shared meta via Bricken Pervasion with ZERO repeated header bytes!).
        wire.push_back(cca::BIT_META);
        cca::append_varint(root_meta.size(), wire);
        wire.insert(wire.end(), root_meta.begin(), root_meta.end());
        cca::ScopeBindings sc{};
        for (size_t i = 0; i < spans.size(); ++i) {
          cca::EnclosureSpec arr{};
          arr.emit_support = false;
          arr.emit_values  = false;
          if (!spans[i].empty()) {
            // Nest coarse-to-fine stages inside each arrival!
            auto mk = [&](size_t s) {
              cca::EnclosureSpec e{};
              e.extent       = spans[i][s].size();
              e.has_extent   = true;
              e.is_signed    = true;
              e.bit_width    = 0xFF;
              e.emit_support = (e.extent > 0);
              e.emit_values  = (e.extent > 0);
              e.dense_i64    = spans[i][s];
              return e;
            };
            cca::EnclosureSpec cur = mk(spans[i].size() - 1);
            for (size_t s = spans[i].size() - 1; s-- > 0;) {
              cca::EnclosureSpec p = mk(s);
              p.children.push_back(std::move(cur));
              cur = std::move(p);
            }
            arr.children.push_back(std::move(cur));
          }
          cca::append_enclosure(arr, sc, wire);
        }
        wire.push_back(cca::kClose);
      }
      if (close_stream) wire.push_back(cca::kClose);
    }
    return to_bytes(wire);
  }, py::arg("kind_tag"), py::arg("shared_meta"), py::arg("arrivals"),
     py::arg("progressive_bitplanes") = false, py::arg("min_plane") = 0, py::arg("close_stream") = true);

  m.def("cca_tokenize_spans", [](py::buffer data_buf,
                                 const std::vector<std::tuple<uint64_t, uint64_t, uint16_t, uint32_t>>& spans_list,
                                 uint32_t kind_tag) {
    auto b = data_buf.request();
    auto bytes = view<uint8_t>(b);
    std::vector<cca::ByteSpan> spans;
    spans.reserve(spans_list.size());
    for (const auto& [lo, hi, parent, tag] : spans_list) {
      if (lo > hi || hi > bytes.size()) throw std::invalid_argument("span outside input");
      spans.push_back({lo, hi, parent, tag});
    }
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_spans(bytes, spans, kind_tag); }
    return to_bytes(out);
  }, py::arg("data"), py::arg("spans"), py::arg("kind_tag") = cca::fourcc('S', 'P', 'A', 'N'));

  m.def("cca_detokenize", [](py::buffer wire_buf) {
    auto b = wire_buf.request();
    auto wire = view<uint8_t>(b);
    Unlock unlock;
    return cca::detokenize(wire);
  }, py::arg("wire"));

  m.def("cca_encode_ids", [](const cca::Forest& forest, const cca::Vocab& vocab) {
    std::vector<uint16_t> ids;
    { Unlock unlock; ids = cca::encode_ids(forest, vocab); }
    return to_u16_bytes(ids);
  }, py::arg("forest"), py::arg("vocab"));

  m.def("cca_detokenize_ids", [](py::buffer id_buf, const cca::Vocab& vocab) {
    auto b = id_buf.request();
    auto raw = view<uint8_t>(b);
    if (raw.size() % sizeof(uint16_t)) throw std::invalid_argument("odd byte length for uint16 IDs");
    std::span<const uint16_t> ids(reinterpret_cast<const uint16_t*>(raw.data()), raw.size() / 2);
    Unlock unlock;
    return cca::detokenize_ids(ids, vocab);
  }, py::arg("ids"), py::arg("vocab"));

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
