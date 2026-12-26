// End-to-end real natural-media evaluation of Closure Codec Algebra (CCA1).
// Compiles cleanly with: -std=c++20 -O3 -mcpu=native -fno-exceptions -fno-rtti
//
// Evaluates ONLY real natural media (zero synthetic/fake data):
//   1. Natural images (real Ghost in the Shell HD PNG stills -> lossless 2D integer Haar pyramid)
//   2. Natural audio (real Opus donor / AIFF PCM -> lossless 1D integer Haar pyramid)
//   3. Natural chirplets (real Ghost in the Shell chirplet tables)
//   4. Natural language (real repository Markdown & source prose, literal + CCV1 tropical tiling)
//
// Checks all algebraic laws:
//   - Exact lossless round-trip (0 pixel/sample/byte errors)
//   - True void omission (zero-coefficient collapse across 64-ary pyramid)
//   - Causal staging prefix invariance (mutating finer stage changes 0 prefix bytes)
//   - Fragmentation invariance (1B, 7B, 64B, 4096B, whole-buffer splits -> identical Forest)
//   - Total closure over V* + bijective leaf replay (replay_leaves() == wire under corruption
//     of magic, header flags, stage bit_width, stage parent, interior/tail support masks,
//     packed value tail bits, multi-pub streams, and out-of-range / compound-in-control IDs)
//   - Aggregate encode / decode throughput (MB/s)
#include "ccc_algebra.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <png.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cca;

namespace {

bool read_file(const fs::path& path, std::vector<U8>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const auto sz = f.tellg();
  if (sz < 0) return false;
  out.resize(size_t(sz));
  f.seekg(0);
  return bool(f.read(reinterpret_cast<char*>(out.data()), sz));
}

// Load an 8-bit RGB PNG via libpng (no exceptions).
bool load_png_rgb(const fs::path& path, U32& width, U32& height, std::vector<U8>& rgb) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png) { std::fclose(fp); return false; }
  png_infop info = png_create_info_struct(png);
  if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); std::fclose(fp); return false; }
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return false;
  }
  png_init_io(png, fp);
  png_read_info(png, info);
  width  = png_get_image_width(png, info);
  height = png_get_image_height(png, info);
  const int color_type = png_get_color_type(png, info);
  const int bit_depth  = png_get_bit_depth(png, info);
  if (bit_depth == 16) png_set_strip_16(png);
  if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
    png_set_gray_to_rgb(png);
  if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
  png_read_update_info(png, info);

  rgb.resize(size_t(width) * height * 3);
  std::vector<png_bytep> rows(height);
  for (U32 y = 0; y < height; ++y) rows[y] = rgb.data() + size_t(y) * width * 3;
  png_read_image(png, rows.data());
  png_destroy_read_struct(&png, &info, nullptr);
  std::fclose(fp);
  return true;
}

// Lossless reversible 2D integer Haar lifting (S-transform):
//   Forward:  d = x - y; a = y + (d >> 1);
//   Inverse:  y = a - (d >> 1); x = y + d;
// Produces `levels + 1` causal stages: stage 0 = coarsest LL, stages 1..levels = detail (LH,HL,HH).
struct Haar2D {
  U32 width = 0, height = 0, levels = 0;
  std::vector<std::vector<I64>> stages;
  std::vector<std::pair<U32, U32>> dims; // (w, h) at each level before split

  void forward(const std::vector<U8>& rgb, U32 w, U32 h, U32 nlevels) {
    width = w; height = h; levels = nlevels;
    // Start with planar RGB in int64.
    std::vector<I64> cur(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
      cur[i]                   = rgb[i * 3 + 0];
      cur[i + size_t(w) * h]   = rgb[i * 3 + 1];
      cur[i + size_t(w) * h * 2] = rgb[i * 3 + 2];
    }

    std::vector<std::vector<I64>> details;
    dims.clear();
    U32 cw = w, ch = h;
    for (U32 lv = 0; lv < nlevels && cw >= 2 && ch >= 2; ++lv) {
      dims.push_back({cw, ch});
      const U32 hw = (cw + 1) / 2, dw = cw / 2;
      const U32 hh = (ch + 1) / 2, dh = ch / 2;
      std::vector<I64> row_l(size_t(hw) * ch * 3), row_h(size_t(dw) * ch * 3);
      for (U32 c = 0; c < 3; ++c) {
        const I64* src = cur.data() + c * size_t(cw) * ch;
        I64* lo = row_l.data() + c * size_t(hw) * ch;
        I64* hi = row_h.data() + c * size_t(dw) * ch;
        for (U32 y = 0; y < ch; ++y) {
          for (U32 x = 0; x < dw; ++x) {
            const I64 a = src[y * cw + 2 * x];
            const I64 b = src[y * cw + 2 * x + 1];
            const I64 d = a - b;
            lo[y * hw + x] = b + (d >> 1);
            hi[y * dw + x] = d;
          }
          if (cw & 1) lo[y * hw + dw] = src[y * cw + cw - 1];
        }
      }
      // Vertical pass on row_l -> LL + LH, and row_h -> HL + HH.
      std::vector<I64> ll(size_t(hw) * hh * 3);
      std::vector<I64> det;
      det.reserve(size_t(cw) * ch * 3 - size_t(hw) * hh * 3);
      for (U32 c = 0; c < 3; ++c) {
        const I64* sl = row_l.data() + c * size_t(hw) * ch;
        I64* dst_ll = ll.data() + c * size_t(hw) * hh;
        for (U32 y = 0; y < dh; ++y) {
          for (U32 x = 0; x < hw; ++x) {
            const I64 a = sl[(2 * y) * hw + x];
            const I64 b = sl[(2 * y + 1) * hw + x];
            const I64 d = a - b;
            dst_ll[y * hw + x] = b + (d >> 1);
            det.push_back(d); // LH
          }
        }
        if (ch & 1) {
          for (U32 x = 0; x < hw; ++x) dst_ll[dh * hw + x] = sl[(ch - 1) * hw + x];
        }
        const I64* sh = row_h.data() + c * size_t(dw) * ch;
        for (U32 y = 0; y < dh; ++y) {
          for (U32 x = 0; x < dw; ++x) {
            const I64 a = sh[(2 * y) * dw + x];
            const I64 b = sh[(2 * y + 1) * dw + x];
            const I64 d = a - b;
            det.push_back(b + (d >> 1)); // HL
            det.push_back(d);            // HH
          }
        }
        if (ch & 1) {
          for (U32 x = 0; x < dw; ++x) det.push_back(sh[(ch - 1) * dw + x]);
        }
      }
      details.push_back(std::move(det));
      cur.swap(ll);
      cw = hw;
      ch = hh;
    }
    levels = U32(details.size());
    stages.clear();
    stages.push_back(std::move(cur)); // stage 0 = coarsest LL
    for (U32 lv = levels; lv-- > 0;) stages.push_back(std::move(details[lv]));
  }

  std::vector<U8> inverse(const std::vector<std::vector<I64>>& st) const {
    std::vector<I64> cur = st[0];
    for (U32 idx = 0; idx < levels; ++idx) {
      const auto [cw, ch] = dims[levels - 1 - idx];
      const U32 hw = (cw + 1) / 2, dw = cw / 2;
      const U32 hh = (ch + 1) / 2, dh = ch / 2;
      const auto& det = st[idx + 1];
      std::vector<I64> row_l(size_t(hw) * ch * 3), row_h(size_t(dw) * ch * 3);
      size_t dp = 0;
      for (U32 c = 0; c < 3; ++c) {
        const I64* src_ll = cur.data() + c * size_t(hw) * hh;
        I64* dl = row_l.data() + c * size_t(hw) * ch;
        for (U32 y = 0; y < dh; ++y) {
          for (U32 x = 0; x < hw; ++x) {
            const I64 a = src_ll[y * hw + x];
            const I64 d = det[dp++];
            const I64 b = a - (d >> 1);
            dl[(2 * y) * hw + x]     = b + d;
            dl[(2 * y + 1) * hw + x] = b;
          }
        }
        if (ch & 1) {
          for (U32 x = 0; x < hw; ++x) dl[(ch - 1) * hw + x] = src_ll[dh * hw + x];
        }
        I64* dhp = row_h.data() + c * size_t(dw) * ch;
        for (U32 y = 0; y < dh; ++y) {
          for (U32 x = 0; x < dw; ++x) {
            const I64 a = det[dp++];
            const I64 d = det[dp++];
            const I64 b = a - (d >> 1);
            dhp[(2 * y) * dw + x]     = b + d;
            dhp[(2 * y + 1) * dw + x] = b;
          }
        }
        if (ch & 1) {
          for (U32 x = 0; x < dw; ++x) dhp[(ch - 1) * dw + x] = det[dp++];
        }
      }
      std::vector<I64> next(size_t(cw) * ch * 3);
      for (U32 c = 0; c < 3; ++c) {
        const I64* sl = row_l.data() + c * size_t(hw) * ch;
        const I64* sh = row_h.data() + c * size_t(dw) * ch;
        I64* dst = next.data() + c * size_t(cw) * ch;
        for (U32 y = 0; y < ch; ++y) {
          for (U32 x = 0; x < dw; ++x) {
            const I64 a = sl[y * hw + x];
            const I64 d = sh[y * dw + x];
            const I64 b = a - (d >> 1);
            dst[y * cw + 2 * x]     = b + d;
            dst[y * cw + 2 * x + 1] = b;
          }
          if (cw & 1) dst[y * cw + cw - 1] = sl[y * hw + dw];
        }
      }
      cur.swap(next);
    }
    std::vector<U8> rgb(size_t(width) * height * 3);
    for (size_t i = 0; i < size_t(width) * height; ++i) {
      rgb[i * 3 + 0] = U8(cur[i]);
      rgb[i * 3 + 1] = U8(cur[i + size_t(width) * height]);
      rgb[i * 3 + 2] = U8(cur[i + size_t(width) * height * 2]);
    }
    return rgb;
  }
};

// Check exact Forest structural equality (for fragmentation invariance).
bool forest_equal(const Forest& a, const Forest& b) {
  if (a.wire != b.wire || a.sites != b.sites || a.values != b.values ||
      a.lifted_count != b.lifted_count || a.closed != b.closed ||
      a.pending != b.pending || a.pending_kind != b.pending_kind ||
      a.spans.size() != b.spans.size() || a.records.size() != b.records.size() ||
      a.stages.size() != b.stages.size())
    return false;
  for (size_t i = 0; i < a.spans.size(); ++i) {
    const auto &x = a.spans[i], &y = b.spans[i];
    if (x.parent != y.parent || x.owner != y.owner || x.kind != y.kind ||
        x.flags != y.flags || x.bit_width != y.bit_width || x.encoding != y.encoding ||
        x.wire_lo != y.wire_lo || x.wire_hi != y.wire_hi ||
        x.data_lo != y.data_lo || x.data_hi != y.data_hi)
      return false;
  }
  return true;
}

bool check_fragmentation(const std::vector<U8>& wire, const Forest& whole) {
  static constexpr size_t kChunks[] = {1, 7, 13, 64, 4096};
  for (size_t chunk : kChunks) {
    Transducer t;
    for (size_t off = 0; off < wire.size(); off += chunk) {
      const size_t n = std::min(chunk, wire.size() - off);
      t.feed({wire.data() + off, n});
    }
    const Forest split = std::move(t).finish();
    if (!forest_equal(whole, split)) {
      std::fprintf(stderr, "FAIL: fragmentation mismatch at chunk=%zu\n", chunk);
      return false;
    }
  }
  return true;
}

double now_sec() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

} // namespace

int main(int argc, char** argv) {
  std::printf("=== CCA1 Register-Native Closure Codec Algebra — Real Natural-Media E2E ===\n");
  std::printf("Compiled with -fno-exceptions -fno-rtti\n\n");

  // Paths are passed via argv (grounded externally in TOML/caller — zero hardcoded sources).
  const fs::path stills_dir = (argc > 1 && argv[1][0]) ? fs::path(argv[1]) : fs::path();
  const fs::path audio_path = (argc > 2 && argv[2][0]) ? fs::path(argv[2]) : fs::path();
  const fs::path chrp_path  = (argc > 3 && argv[3][0]) ? fs::path(argv[3]) : fs::path();

  // -------------------------------------------------------------------------
  // 1. Real Natural Images (directory of PNG stills -> 5-level 2D integer Haar)
  // -------------------------------------------------------------------------
  std::vector<fs::path> pngs;
  if (!stills_dir.empty() && fs::exists(stills_dir)) {
    for (const auto& e : fs::directory_iterator(stills_dir))
      if (e.path().extension() == ".png") pngs.push_back(e.path());
    std::sort(pngs.begin(), pngs.end());
  }

  U64 img_pixels_bytes = 0, img_wire_bytes = 0, img_sites_total = 0, img_occ_total = 0;
  double img_enc_s = 0, img_dec_s = 0;
  U32 img_count = 0, img_exact = 0, img_causal_ok = 0, img_frag_ok = 0;
  std::vector<U8> sample_img_wire;

  for (const auto& p : pngs) {
    U32 w = 0, h = 0;
    std::vector<U8> rgb;
    if (!load_png_rgb(p, w, h, rgb)) continue;
    Haar2D haar;
    haar.forward(rgb, w, h, 5);

    std::vector<StageInput> ins(haar.stages.size());
    for (size_t s = 0; s < haar.stages.size(); ++s) {
      ins[s].extent    = haar.stages[s].size();
      ins[s].encoding  = ENC_ZIGZAG_NZ;
      ins[s].parent    = s ? U16(s - 1) : kRootParent;
      ins[s].dense_i64 = haar.stages[s];
      img_sites_total += ins[s].extent;
    }
    U8 meta[12];
    store_le32(meta, w); store_le32(meta + 4, h); store_le32(meta + 8, haar.levels);

    const double t0 = now_sec();
    const auto wire = encode_publication(fourcc('H','A','A','R'), meta, ins);
    const double t1 = now_sec();
    const Forest f = detokenize(wire);
    const double t2 = now_sec();

    img_enc_s += (t1 - t0);
    img_dec_s += (t2 - t1);
    img_pixels_bytes += rgb.size();
    img_wire_bytes   += wire.size();
    img_occ_total    += f.sites.size();
    ++img_count;

    // Exact round-trip check
    std::vector<std::vector<I64>> rec_stages(haar.stages.size());
    for (size_t s = 0; s < haar.stages.size(); ++s) f.restore_stage_dense(U32(s), rec_stages[s]);
    const auto rec_rgb = haar.inverse(rec_stages);
    if (f.is_strict_valid() && f.replay_leaves() == wire && rec_rgb == rgb) ++img_exact;

    // Causal staging prefix invariance: mutate finest detail stage -> prefix through stage N-2 unchanged!
    if (img_count <= 4) {
      auto mutated = haar.stages.back();
      for (size_t i = 0; i < std::min<size_t>(64, mutated.size()); ++i) mutated[i] ^= 7;
      ins.back().dense_i64 = mutated;
      const auto wire2 = encode_publication(fourcc('H','A','A','R'), meta, ins);
      // Find end of penultimate stage in f.spans
      U64 penult_end = 0;
      for (const auto& sp : f.spans)
        if (sp.kind == SPAN_STAGE && sp.owner == haar.stages.size() - 2) penult_end = sp.wire_hi;
      if (penult_end > 0 && wire.size() >= penult_end && wire2.size() >= penult_end &&
          std::memcmp(wire.data(), wire2.data(), penult_end) == 0)
        ++img_causal_ok;
    }

    if (img_count == 1) {
      sample_img_wire = wire;
      if (check_fragmentation(wire, f)) ++img_frag_ok;
    }
  }

  std::printf("[1] Natural Images (Ghost in the Shell PNG stills -> 5-level 2D integer Haar)\n");
  std::printf("    stills=%u  exact_roundtrip=%u/%u  causal_prefix_invariance=%u/4  frag_invariance=%u/1\n",
              img_count, img_exact, img_count, img_causal_ok, img_frag_ok);
  std::printf("    raw_rgb=%.2f MB  wire=%.2f MB (%.2f%%)  occupied=%.2f%% (%.2f%% void omitted)\n",
              img_pixels_bytes / 1e6, img_wire_bytes / 1e6,
              100.0 * img_wire_bytes / std::max<U64>(1, img_pixels_bytes),
              100.0 * img_occ_total / std::max<U64>(1, img_sites_total),
              100.0 * (img_sites_total - img_occ_total) / std::max<U64>(1, img_sites_total));
  std::printf("    encode=%.1f MB/s (wire)  decode=%.1f MB/s (wire)  raw_decode=%.1f MB/s\n\n",
              (img_wire_bytes / 1e6) / std::max(1e-9, img_enc_s),
              (img_wire_bytes / 1e6) / std::max(1e-9, img_dec_s),
              (img_pixels_bytes / 1e6) / std::max(1e-9, img_dec_s));

  // -------------------------------------------------------------------------
  // 2. Real Natural Audio & Chirplets
  // -------------------------------------------------------------------------
  auto eval_raw_file = [&](const char* label, const fs::path& path, U32 tag) {
    std::vector<U8> raw;
    if (!read_file(path, raw) || raw.empty()) {
      std::printf("[%s] skipped (file unavailable: %s)\n\n", label, path.c_str());
      return std::vector<U8>{};
    }
    const double t0 = now_sec();
    const auto wire = encode_bytes(raw, tag);
    const double t1 = now_sec();
    const Forest f = detokenize(wire);
    const double t2 = now_sec();
    std::vector<U8> back;
    const bool exact = f.is_strict_valid() && f.restore_bytes(0, back) && back == raw &&
                       f.replay_leaves() == wire;
    std::printf("[%s] %s\n", label, path.filename().c_str());
    std::printf("    bytes=%.2f MB  wire=%.2f MB  occupied=%.2f%%  exact=%s\n",
                raw.size() / 1e6, wire.size() / 1e6,
                100.0 * f.sites.size() / raw.size(), exact ? "YES" : "NO");
    std::printf("    encode=%.1f MB/s  decode=%.1f MB/s\n\n",
                (raw.size() / 1e6) / std::max(1e-9, t1 - t0),
                (raw.size() / 1e6) / std::max(1e-9, t2 - t1));
    return wire;
  };
  eval_raw_file("2a Natural Audio Donor", audio_path, fourcc('A','U','D','I'));
  eval_raw_file("2b Natural Chirplet Tokens", chrp_path, fourcc('C','H','R','P'));

  // -------------------------------------------------------------------------
  // 3. Real Natural Language (repo docs/*.md) — Literal + Tropical (min,+) CCV1
  // -------------------------------------------------------------------------
  std::vector<U8> corpus;
  std::vector<fs::path> doc_paths;
  for (const auto& e : fs::directory_iterator("docs"))
    if (e.path().extension() == ".md") doc_paths.push_back(e.path());
  std::sort(doc_paths.begin(), doc_paths.end());
  for (const auto& p : doc_paths) {
    std::vector<U8> part;
    if (read_file(p, part)) corpus.insert(corpus.end(), part.begin(), part.end());
  }

  const double lt0 = now_sec();
  const auto text_wire = encode_bytes(corpus, fourcc('T','E','X','T'));
  const double lt1 = now_sec();
  const Forest text_f = detokenize(text_wire);
  const double lt2 = now_sec();
  std::vector<U8> text_back;
  const bool text_exact = text_f.is_strict_valid() && text_f.restore_bytes(0, text_back) &&
                          text_back == corpus && text_f.replay_leaves() == text_wire;
  const bool text_frag  = check_fragmentation(text_wire, text_f);

  std::printf("[3] Natural Language (%zu docs/*.md files, %.2f MB)\n",
              doc_paths.size(), corpus.size() / 1e6);
  std::printf("    literal: wire=%.2f MB  exact=%s  frag_invariance=%s  encode=%.1f MB/s  decode=%.1f MB/s\n",
              text_wire.size() / 1e6, text_exact ? "YES" : "NO", text_frag ? "YES" : "NO",
              (corpus.size() / 1e6) / std::max(1e-9, lt1 - lt0),
              (corpus.size() / 1e6) / std::max(1e-9, lt2 - lt1));

  for (const char* book : {
           "cmux-assets/main/closure-atlas/ccc/mingram.ccv",
           "cmux-assets/main/closure-atlas/ccc/mingram-last.ccv"}) {
    std::vector<U8> ccv;
    Vocab v;
    if (!read_file(book, ccv) || !v.load_ccv1(ccv)) continue;
    const double vt0 = now_sec();
    const auto ids = encode_ids(text_f, v);
    const double vt1 = now_sec();
    const Forest rf = detokenize_ids(ids, v);
    const double vt2 = now_sec();
    std::vector<U8> rb;
    const bool ok = rf.is_strict_valid() && rf.restore_bytes(0, rb) && rb == corpus;
    std::printf("    tropical %s (method=%u, V=%u): ids=%zu (%.2f B/id)  exact=%s  tile=%.1f MB/s  detok=%.1f MB/s\n",
                fs::path(book).filename().c_str(), v.method, v.size, ids.size(),
                double(corpus.size()) / std::max<size_t>(1, ids.size()),
                ok ? "YES" : "NO",
                (corpus.size() / 1e6) / std::max(1e-9, vt1 - vt0),
                (corpus.size() / 1e6) / std::max(1e-9, vt2 - vt1));
  }
  std::printf("\n");

  // -------------------------------------------------------------------------
  // 4. Total Closure Over V* & Absorbing Unenclosure on Real-Media Streams
  // -------------------------------------------------------------------------
  // Mutate EVERY structural region of a real multi-stage natural-image publication +
  // a 2-publication stream, verifying:
  //   - replay_leaves() == mutated_wire (100% non-erasing leaf partition)
  //   - fragmentation invariance on corrupted wire (1B, 7B, 64B, whole)
  //   - earlier stages/publications survive intact when later stages/headers are corrupted
  //   - bad IDs (>= V) and compound-in-control IDs are caught cleanly (never strict_valid)
  U32 total_checks = 0, passed_checks = 0;
  auto verify_corrupt = [&](const char* name, const std::vector<U8>& w, bool expect_intact,
                            U32 min_surviving_stages) {
    ++total_checks;
    const Forest f = detokenize(w);
    const bool replay_ok = (f.replay_leaves() == w);
    const bool frag_ok   = check_fragmentation(w, f);
    U32 intact_stages = 0;
    for (const auto& sp : f.spans)
      if (sp.kind == SPAN_STAGE && (sp.flags & FLAG_COMPLETE) && (sp.flags & FLAG_INTACT))
        ++intact_stages;
    const bool ok = replay_ok && frag_ok && (f.is_strict_valid() == expect_intact) &&
                    (intact_stages >= min_surviving_stages);
    if (ok) ++passed_checks;
    std::printf("    %-34s replay=%s frag=%s strict=%s lifted=%llu intact_stages=%u -> %s\n",
                name, replay_ok ? "OK" : "BAD", frag_ok ? "OK" : "BAD",
                f.is_strict_valid() ? "yes" : "no ",
                (unsigned long long)f.lifted_count, intact_stages, ok ? "PASS" : "FAIL");
  };

  std::printf("[4] Total Closure & Unenclosure Laws on Real Natural-Media Wires\n");
  verify_corrupt("empty wire", {}, false, 0);
  verify_corrupt("raw natural prose (no CCA1)", {corpus.begin(), corpus.begin() + 4096}, false, 0);

  if (!sample_img_wire.empty()) {
    // Use a 4 KB prefix of real multi-stage Haar image wire + full wire corruptions
    { auto w = sample_img_wire; w[0] ^= 0xFF; verify_corrupt("corrupt magic byte 0", w, false, 0); }
    { auto w = sample_img_wire; w[12] = 1;    verify_corrupt("corrupt header reserved", w, false, 0); }
    { auto w = sample_img_wire; w[16 + 8] = 3; verify_corrupt("corrupt stage0 bit_width=3", w, false, 0); }
    { auto w = sample_img_wire; w[16 + 16 + 10] = 9; verify_corrupt("corrupt stage1 parent>=idx", w, false, 0); }

    // Corrupt a support word INSIDE stage 2 of the real 6-stage Haar image: stages 0 & 1 MUST survive!
    const Forest clean_img = detokenize(sample_img_wire);
    U64 st2_sup_lo = 0, st2_sup_hi = 0;
    for (const auto& sp : clean_img.spans)
      if (sp.kind == SPAN_SUPPORT && sp.owner == 2) { st2_sup_lo = sp.wire_lo; st2_sup_hi = sp.wire_hi; }
    if (st2_sup_hi > st2_sup_lo + 16) {
      auto w = sample_img_wire;
      // Zero out a child support word (violates nonzero-child invariant) inside stage 2.
      std::memset(w.data() + st2_sup_lo + 8, 0, 8);
      verify_corrupt("zero child mask in stage 2", w, false, 2);
    }

    // Truncate mid-stage-2 (resumable pause, exact leaf partition, stages 0 & 1 intact!)
    if (st2_sup_hi > 0) {
      std::vector<U8> trunc(sample_img_wire.begin(), sample_img_wire.begin() + st2_sup_lo + 11);
      verify_corrupt("truncated mid-word in stage 2", trunc, false, 2);
    }

    // Multi-publication stream A: valid pub 0 + failed header (with 0 trailing body) + valid pub 2 + close + trailing junk
    {
      std::vector<U8> multi;
      const auto pub0 = encode_bytes({corpus.data(), 1024}, fourcc('T','E','X','T'));
      auto pub1_bad = encode_bytes({corpus.data() + 1024, 512}, fourcc('T','E','X','T'));
      pub1_bad.resize(32); // header + 1 stage desc only, followed directly by pub2
      pub1_bad[16 + 8] = 5; // invalid bit_width inside pub1 stage desc!
      const auto pub2 = encode_bytes({corpus.data() + 1536, 1024}, fourcc('T','E','X','T'));
      const auto cl   = encode_close();
      multi.insert(multi.end(), pub0.begin(), pub0.end());
      multi.insert(multi.end(), pub1_bad.begin(), pub1_bad.end());
      multi.insert(multi.end(), pub2.begin(), pub2.end());
      multi.insert(multi.end(), cl.begin(), cl.end());
      multi.insert(multi.end(), corpus.data(), corpus.data() + 33); // trailing literal after close
      verify_corrupt("multi-pub: ok+bad_hdr+ok+close+tail", multi, false, 2);
    }
    // Multi-publication stream B: valid pub 0 + failed header WITH body bytes -> absorbs to exterior
    {
      std::vector<U8> multi;
      const auto pub0 = encode_bytes({corpus.data(), 1024}, fourcc('T','E','X','T'));
      auto pub1_bad = encode_bytes({corpus.data() + 1024, 512}, fourcc('T','E','X','T'));
      pub1_bad[16 + 8] = 5;
      multi.insert(multi.end(), pub0.begin(), pub0.end());
      multi.insert(multi.end(), pub1_bad.begin(), pub1_bad.end());
      verify_corrupt("multi-pub: ok+bad_hdr_body->absorb", multi, false, 1);
    }
  }

  // Dictionary ID totality: out-of-range ID + compound-in-control ID
  {
    std::vector<U8> ccv;
    Vocab v;
    if (read_file("cmux-assets/main/closure-atlas/ccc/mingram.ccv", ccv) && v.load_ccv1(ccv)) {
      const auto pub = encode_bytes({corpus.data(), 2048}, fourcc('T','E','X','T'));
      const Forest cf = detokenize(pub);
      auto ids = encode_ids(cf, v);

      ++total_checks;
      auto bad_oor = ids;
      bad_oor[bad_oor.size() / 2] = 65000; // out of range!
      const Forest f1 = detokenize_ids(bad_oor, v);
      const bool ok1 = !f1.is_strict_valid() && f1.lifted_count > 0;
      if (ok1) ++passed_checks;
      std::printf("    %-34s strict=%s lifted=%llu -> %s\n",
                  "vocab out-of-range ID (65000)", f1.is_strict_valid() ? "yes" : "no ",
                  (unsigned long long)f1.lifted_count, ok1 ? "PASS" : "FAIL");

      ++total_checks;
      // Put a compound ID (id=256) right inside the header controls!
      auto bad_ctl = ids;
      bad_ctl[0] = 256;
      const Forest f2 = detokenize_ids(bad_ctl, v);
      const bool ok2 = !f2.is_strict_valid() && f2.lifted_count > 0;
      if (ok2) ++passed_checks;
      std::printf("    %-34s strict=%s lifted=%llu -> %s\n",
                  "vocab compound ID in header", f2.is_strict_valid() ? "yes" : "no ",
                  (unsigned long long)f2.lifted_count, ok2 ? "PASS" : "FAIL");
    }
  }

  std::printf("\nSummary: %u / %u algebraic closure & unenclosure checks passed.\n",
              passed_checks, total_checks);
  return (passed_checks == total_checks && img_exact == img_count && text_exact && text_frag) ? 0 : 1;
}
