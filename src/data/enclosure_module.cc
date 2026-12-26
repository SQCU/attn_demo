// Python binding for Register-native Closure Codec Algebra (CCA2).
// Wraps only src/data/ccc_algebra.h — zero legacy enclosure/zlib dependencies.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <span>
#include <stdexcept>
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
      .def_readonly("bit_width", &cca::Span::bit_width)
      .def_readonly("encoding", &cca::Span::encoding)
      .def_readonly("wire_lo", &cca::Span::wire_lo)
      .def_readonly("wire_hi", &cca::Span::wire_hi)
      .def_readonly("data_lo", &cca::Span::data_lo)
      .def_readonly("data_hi", &cca::Span::data_hi);

  py::class_<cca::StageDesc>(m, "CCAStageDesc")
      .def_readonly("extent", &cca::StageDesc::extent)
      .def_readonly("bit_width", &cca::StageDesc::bit_width)
      .def_readonly("encoding", &cca::StageDesc::encoding)
      .def_readonly("parent", &cca::StageDesc::parent)
      .def_readonly("stride", &cca::StageDesc::stride);

  py::class_<cca::RecordView>(m, "CCARecord")
      .def_readonly("span_idx", &cca::RecordView::span_idx)
      .def_property_readonly("kind_tag", [](const cca::RecordView& r) { return r.header.kind_tag; })
      .def_readonly("meta_lo", &cca::RecordView::meta_lo)
      .def_readonly("meta_hi", &cca::RecordView::meta_hi)
      .def_readonly("stage_lo", &cca::RecordView::stage_lo)
      .def_readonly("stage_hi", &cca::RecordView::stage_hi)
      .def_readonly("complete", &cca::RecordView::complete)
      .def_readonly("intact", &cca::RecordView::intact);

  py::class_<cca::Forest>(m, "CCAForest")
      .def_property_readonly("wire", [](const cca::Forest& f) { return to_bytes(f.wire); })
      .def_readonly("spans", &cca::Forest::spans)
      .def_readonly("records", &cca::Forest::records)
      .def_readonly("stages", &cca::Forest::stages)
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
      .def("restore_bytes", [](const cca::Forest& f, uint32_t record_idx) {
        std::vector<uint8_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_bytes(record_idx, out); }
        if (!ok) throw std::invalid_argument("record is not a complete intact byte publication");
        return to_bytes(out);
      }, py::arg("record_idx") = 0)
      .def("restore_stage_dense", [](const cca::Forest& f, uint32_t stage_idx) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_stage_dense(stage_idx, out); }
        if (!ok) throw std::invalid_argument("invalid stage index");
        return out;
      }, py::arg("stage_idx") = 0)
      .def("restore_progressive_dense", [](const cca::Forest& f, uint32_t record_idx) {
        std::vector<int64_t> out;
        bool ok = false;
        { Unlock unlock; ok = f.restore_progressive_dense(record_idx, out); }
        if (!ok) throw std::invalid_argument("invalid record index or empty record");
        return out;
      }, py::arg("record_idx") = 0);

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
                                  const std::vector<py::buffer>& stage_bufs) {
    auto mb = meta_buf.request();
    auto meta = view<uint8_t>(mb);
    std::vector<py::buffer_info> infos;
    infos.reserve(stage_bufs.size());
    std::vector<cca::StageInput> stages(stage_bufs.size());
    for (size_t i = 0; i < stage_bufs.size(); ++i) {
      infos.push_back(stage_bufs[i].request());
      auto vals = view<int64_t>(infos.back());
      stages[i].extent = vals.size();
      stages[i].encoding = cca::ENC_ZIGZAG_NZ;
      stages[i].parent = i ? uint16_t(i - 1) : cca::kRootParent;
      stages[i].dense_i64 = vals;
    }
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_publication(kind_tag, meta, stages); }
    return to_bytes(out);
  }, py::arg("kind_tag"), py::arg("meta"), py::arg("stages"));

  m.def("cca_tokenize_bitplanes", [](uint32_t kind_tag, py::buffer meta_buf,
                                     py::buffer dense_buf, uint32_t stride, uint8_t min_plane) {
    auto mb = meta_buf.request();
    auto db = dense_buf.request();
    auto meta = view<uint8_t>(mb);
    auto dense = view<int64_t>(db);
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::encode_progressive_bitplanes(kind_tag, meta, dense, stride, min_plane); }
    return to_bytes(out);
  }, py::arg("kind_tag"), py::arg("meta"), py::arg("dense"),
     py::arg("stride") = 0, py::arg("min_plane") = 0);

  m.def("cca_encode_stream", [](const std::vector<std::tuple<uint32_t, py::bytes, std::vector<py::buffer>>>& rels,
                                bool progressive_bitplanes, uint8_t min_plane, bool close_stream) {
    struct Held {
      uint32_t kind_tag;
      std::string meta;
      std::vector<py::buffer_info> infos;
      std::vector<std::span<const int64_t>> stages;
    };
    std::vector<Held> held;
    held.reserve(rels.size());
    for (const auto& [ktag, mbytes, sbufs] : rels) {
      Held h;
      h.kind_tag = ktag;
      h.meta = mbytes;
      h.infos.reserve(sbufs.size());
      h.stages.reserve(sbufs.size());
      for (const auto& sb : sbufs) {
        h.infos.push_back(sb.request());
        h.stages.push_back(view<int64_t>(h.infos.back()));
      }
      held.push_back(std::move(h));
    }
    std::vector<uint8_t> wire(cca::kMagic, cca::kMagic + 4);
    {
      Unlock unlock;
      for (size_t i = 0; i < held.size(); ++i) {
        const bool same = (i > 0 && held[i].kind_tag == held[i - 1].kind_tag &&
                           held[i].meta == held[i - 1].meta);
        wire.push_back(cca::kTagRelease);
        if (same) {
          wire.push_back(cca::kHdrInherit);
        } else {
          wire.push_back(cca::kHdrExplicit);
          const size_t hpos = wire.size();
          wire.resize(hpos + 6 + held[i].meta.size());
          cca::store_le32(wire.data() + hpos, held[i].kind_tag);
          cca::store_le16(wire.data() + hpos + 4, uint16_t(held[i].meta.size()));
          if (!held[i].meta.empty()) {
            std::memcpy(wire.data() + hpos + 6, held[i].meta.data(), held[i].meta.size());
          }
        }
        uint16_t sc = 0;
        for (size_t s = 0; s < held[i].stages.size(); ++s) {
          if (progressive_bitplanes) {
            const uint16_t par = sc ? uint16_t(sc - 1) : cca::kRootParent;
            cca::append_progressive_bitplane_stages(wire, held[i].stages[s], uint32_t(s), min_plane, par, &sc);
          } else {
            cca::StageInput st{};
            st.extent = held[i].stages[s].size();
            st.encoding = cca::ENC_ZIGZAG_NZ;
            st.parent = sc ? uint16_t(sc - 1) : cca::kRootParent;
            st.stride = uint32_t(s);
            st.dense_i64 = held[i].stages[s];
            cca::append_stage_wire(st, wire);
            ++sc;
          }
        }
        wire.push_back(cca::kTagClose);
      }
      if (close_stream) wire.push_back(cca::kTagClose);
    }
    return to_bytes(wire);
  }, py::arg("releases"), py::arg("progressive_bitplanes") = false,
     py::arg("min_plane") = 0, py::arg("close_stream") = true);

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

  m.def("cca_encode_close", []() {
    return to_bytes(cca::encode_close());
  });

  m.def("cca_close_ancestors", [](const cca::Forest& forest, uint32_t record_idx,
                                  const std::vector<uint8_t>& keep_mask) {
    if (record_idx >= forest.records.size())
      throw std::invalid_argument("invalid record index");
    const auto& rec = forest.records[record_idx];
    const auto st = std::span<const cca::StageDesc>(
        forest.stages.data() + rec.stage_lo, rec.stage_hi - rec.stage_lo);
    return cca::close_ancestors(st, keep_mask);
  }, py::arg("forest"), py::arg("record_idx") = 0, py::arg("keep_mask"));

  m.def("cca_beam_stages", [](const cca::Forest& forest, const std::vector<uint8_t>& keep_mask,
                              bool drop_pruned, uint8_t ext_shift_r, uint32_t record_idx) {
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::beam_stages(forest, record_idx, keep_mask, drop_pruned, ext_shift_r); }
    if (out.empty()) throw std::invalid_argument("record is not a complete intact CCA1 publication");
    return to_bytes(out);
  }, py::arg("forest"), py::arg("keep_mask"), py::arg("drop_pruned") = true,
     py::arg("ext_shift_r") = 64, py::arg("record_idx") = 0);

  m.def("cca_beam_sites", [](const cca::Forest& forest, const std::vector<uint8_t>& stage_modes,
                             const std::vector<std::vector<uint64_t>>& keep_sites,
                             uint8_t ext_shift_r, uint32_t record_idx) {
    std::vector<uint8_t> out;
    { Unlock unlock; out = cca::beam_sites(forest, record_idx, stage_modes, keep_sites, ext_shift_r); }
    if (out.empty()) throw std::invalid_argument("record is not a complete intact CCA1 publication");
    return to_bytes(out);
  }, py::arg("forest"), py::arg("stage_modes"), py::arg("keep_sites"),
     py::arg("ext_shift_r") = 64, py::arg("record_idx") = 0);
}
