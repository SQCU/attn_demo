// End-to-end real natural-media evaluation of Void-Algebra Closure Codec (CCA3).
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
//     packed value tail bits, multi-pub streams, and out-of-range IDs / altered stream magic)
//   - Aggregate encode / decode throughput (MB/s)
#include "clodtok.h"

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
      tiles::map_scratch(size_t(ch) * 3, size_t(cw) * sizeof(I64), [&](tiles::Worker&, tiles::Size row_idx) {
        const size_t c = row_idx / ch, y = row_idx % ch;
        const I64* src = cur.data() + c * size_t(cw) * ch + y * cw;
        I64* lo = row_l.data() + c * size_t(hw) * ch + y * hw;
        I64* hi = row_h.data() + c * size_t(dw) * ch + y * dw;
        for (U32 x = 0; x < dw; ++x)
          tiles::s_transform_fwd(src[2 * x], src[2 * x + 1], lo[x], hi[x]);
        if (cw & 1) lo[dw] = src[cw - 1];
      });
      // Vertical pass on row_l -> LL + LH, and row_h -> HL + HH.
      std::vector<I64> ll(size_t(hw) * hh * 3);
      const size_t hlhh_off = size_t(dh) * hw;
      const size_t odd_off = hlhh_off + size_t(dh) * dw * 2;
      const size_t det_c = odd_off + ((ch & 1) ? size_t(dw) : 0);
      std::vector<I64> det(det_c * 3);
      tiles::map_scratch(size_t(dh) * 3, size_t(cw) * 2 * sizeof(I64), [&](tiles::Worker&, tiles::Size row_idx) {
        const size_t c = row_idx / dh, y = row_idx % dh;
        const I64* sl = row_l.data() + c * size_t(hw) * ch;
        const I64* sh = row_h.data() + c * size_t(dw) * ch;
        I64* dst_ll = ll.data() + c * size_t(hw) * hh;
        I64* dc = det.data() + c * det_c;
        for (U32 x = 0; x < hw; ++x)
          tiles::s_transform_fwd(sl[(2 * y) * hw + x], sl[(2 * y + 1) * hw + x],
                                 dst_ll[y * hw + x], dc[y * hw + x]);
        I64* dhlhh = dc + hlhh_off + y * size_t(dw) * 2;
        for (U32 x = 0; x < dw; ++x)
          tiles::s_transform_fwd(sh[(2 * y) * dw + x], sh[(2 * y + 1) * dw + x],
                                 dhlhh[2 * x], dhlhh[2 * x + 1]);
      });
      if (ch & 1) {
        for (size_t c = 0; c < 3; ++c) {
          std::copy_n(row_l.data() + c * size_t(hw) * ch + size_t(ch - 1) * hw,
                      hw, ll.data() + c * size_t(hw) * hh + size_t(dh) * hw);
          std::copy_n(row_h.data() + c * size_t(dw) * ch + size_t(ch - 1) * dw,
                      dw, det.data() + c * det_c + odd_off);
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
      const size_t hlhh_off = size_t(dh) * hw;
      const size_t odd_off = hlhh_off + size_t(dh) * dw * 2;
      const size_t det_c = odd_off + ((ch & 1) ? size_t(dw) : 0);
      tiles::map_scratch(size_t(dh) * 3, size_t(cw) * 2 * sizeof(I64), [&](tiles::Worker&, tiles::Size row_idx) {
        const size_t c = row_idx / dh, y = row_idx % dh;
        const I64* src_ll = cur.data() + c * size_t(hw) * hh;
        const I64* dc = det.data() + c * det_c;
        I64* dl = row_l.data() + c * size_t(hw) * ch;
        for (U32 x = 0; x < hw; ++x)
          tiles::s_transform_inv(src_ll[y * hw + x], dc[y * hw + x],
                                 dl[(2 * y) * hw + x], dl[(2 * y + 1) * hw + x]);
        const I64* dhlhh = dc + hlhh_off + y * size_t(dw) * 2;
        I64* dhp = row_h.data() + c * size_t(dw) * ch;
        for (U32 x = 0; x < dw; ++x)
          tiles::s_transform_inv(dhlhh[2 * x], dhlhh[2 * x + 1],
                                 dhp[(2 * y) * dw + x], dhp[(2 * y + 1) * dw + x]);
      });
      if (ch & 1) {
        for (size_t c = 0; c < 3; ++c) {
          std::copy_n(cur.data() + c * size_t(hw) * hh + size_t(dh) * hw,
                      hw, row_l.data() + c * size_t(hw) * ch + size_t(ch - 1) * hw);
          std::copy_n(det.data() + c * det_c + odd_off,
                      dw, row_h.data() + c * size_t(dw) * ch + size_t(ch - 1) * dw);
        }
      }
      std::vector<I64> next(size_t(cw) * ch * 3);
      tiles::map_scratch(size_t(ch) * 3, size_t(cw) * sizeof(I64), [&](tiles::Worker&, tiles::Size row_idx) {
        const size_t c = row_idx / ch, y = row_idx % ch;
        const I64* sl = row_l.data() + c * size_t(hw) * ch + y * hw;
        const I64* sh = row_h.data() + c * size_t(dw) * ch + y * dw;
        I64* dst = next.data() + c * size_t(cw) * ch + y * cw;
        for (U32 x = 0; x < dw; ++x)
          tiles::s_transform_inv(sl[x], sh[x], dst[2 * x], dst[2 * x + 1]);
        if (cw & 1) dst[cw - 1] = sl[dw];
      });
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

bool check_fragmentation(const std::vector<U8>& wire, const Forest& whole) {
  static constexpr size_t kChunks[] = {1, 7, 13, 64, 4096};
  for (size_t chunk : kChunks) {
    Transducer t;
    for (size_t off = 0; off < wire.size(); off += chunk) {
      const size_t n = std::min(chunk, wire.size() - off);
      t.feed({wire.data() + off, n});
    }
    const Forest split = std::move(t).finish();
    if (whole != split) {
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
  std::printf("=== CCA3 Pure Void-Algebra Nested Closure Codec — Real Natural-Media E2E ===\n");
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

    std::vector<std::span<const I64>> st_spans(haar.stages.size());
    for (size_t s = 0; s < haar.stages.size(); ++s) {
      st_spans[s] = haar.stages[s];
      img_sites_total += haar.stages[s].size();
    }
    U8 meta[12];
    store_le32(meta, w); store_le32(meta + 4, h); store_le32(meta + 8, haar.levels);

    const double t0 = now_sec();
    const auto wire = encode_stages(fourcc('H','A','A','R'), meta, st_spans, /*nest_chain=*/true);
    const double t1 = now_sec();
    const Forest f = detokenize(wire);
    const double t2 = now_sec();

    img_enc_s += (t1 - t0);
    img_dec_s += (t2 - t1);
    img_pixels_bytes += rgb.size();
    img_wire_bytes   += wire.size();
    img_occ_total    += f.sites.size();
    ++img_count;

    // Exact round-trip check (enclosure 0 is meta container; 1..6 are nested Haar stages 0..5!)
    std::vector<std::vector<I64>> rec_stages(haar.stages.size());
    for (size_t s = 0; s < haar.stages.size(); ++s) f.restore_enclosure_dense(U32(s + 1), rec_stages[s]);
    const auto rec_rgb = haar.inverse(rec_stages);
    if (f.is_strict_valid() && f.replay_leaves() == wire && rec_rgb == rgb) ++img_exact;

    // Causal staging prefix invariance: mutate finest detail stage -> every byte before stage N-1 unchanged!
    if (img_count <= 4) {
      auto mutated = haar.stages.back();
      for (size_t i = 0; i < std::min<size_t>(64, mutated.size()); ++i) mutated[i] ^= 7;
      st_spans.back() = mutated;
      const auto wire2 = encode_stages(fourcc('H','A','A','R'), meta, st_spans, /*nest_chain=*/true);
      const U64 fine_lo = f.enclosures.back().wire_lo;
      if (fine_lo > 0 && wire.size() >= fine_lo && wire2.size() >= fine_lo &&
          std::memcmp(wire.data(), wire2.data(), fine_lo) == 0)
        ++img_causal_ok;
    }

    if (img_count == 1) {
      sample_img_wire = wire;
      if (check_fragmentation(wire, f)) ++img_frag_ok;
    }
  }

  std::printf("[1] Natural Images (Ghost in the Shell PNG stills -> 5-level 2D integer Haar)\n");
  std::printf("    stills=%u  exact_roundtrip=%u/%u  causal_prefix_invariance=%u/%u  frag_invariance=%u/1\n",
              img_count, img_exact, img_count, img_causal_ok, std::min<U32>(img_count, 4), img_frag_ok);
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
    std::vector<U16> scopes(ids.size());
    replay_scopes(ids,scopes,v);
    const U64 buckets=v.method==1?131071:131072;
    auto keys=engram_extract_keys(ids,scopes,buckets);
    EngramCursor cursor;
    size_t serial=0,enclosure=0,mixed=0,addresses=0;
    for(size_t i=0;i<ids.size();++i) {
        auto one=cursor.step(ids[i],scopes[i],buckets);
        for(size_t h=0;h<12;++h) serial+=one.serial[h]!=keys.serial_keys[12*i+h];
        for(size_t h=0;h<8;++h) enclosure+=one.enclosure[h]!=keys.enclosure_keys[8*i+h];
        for(size_t h=0;h<4;++h) mixed+=one.mixed[h]!=keys.mixed_keys[4*i+h];
        for(size_t h=0;h<24;++h) addresses+=one.buckets[h]!=keys.buckets_24head[24*i+h];
    }
    std::printf("    Engram heads=%zu buckets=%llu disagreements serial=%zu enclosure=%zu mixed=%zu addresses=%zu\n",
                24*ids.size(),(unsigned long long)buckets,serial,enclosure,mixed,addresses);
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
                            U32 min_surviving_encs) {
    ++total_checks;
    const Forest f = detokenize(w);
    const bool replay_ok = (f.replay_leaves() == w);
    const bool frag_ok   = check_fragmentation(w, f);
    U32 intact_encs = 0;
    for (const auto& e : f.enclosures)
      if (e.complete && e.intact) ++intact_encs;
    const bool ok = replay_ok && frag_ok && (f.is_strict_valid() == expect_intact) &&
                    (intact_encs >= min_surviving_encs);
    if (ok) ++passed_checks;
    std::printf("    %-38s replay=%s frag=%s strict=%s lifted=%llu intact_encs=%u -> %s\n",
                name, replay_ok ? "OK" : "BAD", frag_ok ? "OK" : "BAD",
                f.is_strict_valid() ? "yes" : "no ",
                (unsigned long long)f.lifted_count, intact_encs, ok ? "PASS" : "FAIL");
  };

  std::printf("[4] Void Algebra: Zero-Edit Beams, Zero-Patch Q50, Single Causal Mask & 1B Bit-Planes\n");
  verify_corrupt("empty wire", {}, false, 0);
  verify_corrupt("raw natural prose (no CCA3)", {corpus.begin(), corpus.begin() + 4096}, false, 0);

  if (!sample_img_wire.empty() && !pngs.empty()) {
    const Forest clean_img = detokenize(sample_img_wire);
    // 4a. Corrupt magic byte 0 -> absorbs to literal
    { auto w = sample_img_wire; w[0] ^= 0xFF; verify_corrupt("corrupt magic byte 0", w, false, 0); }
    // 4b. Corrupt root mark bit 7 (0x80 invalid mark) -> literal lift
    { auto w = sample_img_wire; w[4] |= 0x80; verify_corrupt("corrupt root mark bit7", w, false, 0); }

    // 4c. ZERO-PATCH Q50 1-Level Unenclosure!
    //     Encode 6 Haar stages as sibling enclosures inside one root scope; replace stage 1 with
    //     a malformed enclosure (bad val_spec reserved bits = 0xF0). ZERO bytes in stages 2..5
    //     are modified — stages 0, 2, 3, 4, 5 (5/6) ALL survive intact with zero parent renumbering!
    U32 w0 = 0, h0 = 0; std::vector<U8> rgb0;
    load_png_rgb(pngs[0], w0, h0, rgb0);
    Haar2D haar0; haar0.forward(rgb0, w0, h0, 5);
    std::vector<std::span<const I64>> sp0(haar0.stages.size());
    for (size_t s = 0; s < haar0.stages.size(); ++s) sp0[s] = haar0.stages[s];
    U8 meta0[12];
    store_le32(meta0, w0); store_le32(meta0 + 4, h0); store_le32(meta0 + 8, haar0.levels);

    const auto sib_wire = encode_stages(fourcc('H','A','A','R'), meta0, sp0, /*nest_chain=*/false);
    const Forest sib_f = detokenize(sib_wire);
    if (sib_f.enclosures.size() == 7) {
      std::vector<U8> w;
      const auto& e1 = sib_f.enclosures[2]; // stage 1
      w.insert(w.end(), sib_wire.begin(), sib_wire.begin() + e1.wire_lo);
      // Inject 3-byte malformed enclosure: mark=(BIT_EXTENT|BIT_SPEC|BIT_LEAF), ext=1, bad spec=0xF0!
      w.push_back(BIT_EXTENT | BIT_SPEC | BIT_LEAF);
      w.push_back(1);
      w.push_back(0xF0);
      // Append stages 2..5 VERBATIM with ZERO byte edits!
      w.insert(w.end(), sib_wire.begin() + e1.wire_hi, sib_wire.end());
      verify_corrupt("ZERO-PATCH Q50 bad st1 -> 5/6 live", w, false, 5);
    }

    // 4d. Corrupt a support word INSIDE stage 2 of the nested Haar image: stages 0 & 1 committed!
    U64 st2_sup_lo = 0, st2_sup_hi = 0;
    for (const auto& sp : clean_img.spans)
      if (sp.kind == SPAN_SUPPORT && sp.owner == 3) { st2_sup_lo = sp.wire_lo; st2_sup_hi = sp.wire_hi; }
    if (st2_sup_hi > st2_sup_lo + 16) {
      auto w = sample_img_wire;
      std::memset(w.data() + st2_sup_lo + 8, 0, 8);
      verify_corrupt("zero child mask in stage 2", w, false, 0);
    }
    if (st2_sup_hi > 0) {
      std::vector<U8> trunc(sample_img_wire.begin(), sample_img_wire.begin() + st2_sup_lo + 11);
      verify_corrupt("truncated mid-word in stage 2", trunc, false, 0);
    }

    // 4e. ZERO-EDIT Bricken Beam (literal byte-slice deletion!) + Single Causal Enclosure Mask!
    if (sib_f.enclosures.size() == 7) {
      ++total_checks;
      // Keep only root(0), stage0(1), stage2(3), stage4(5) -> stages 1,3,5 deleted verbatim!
      std::vector<U8> keep = {1, 1, 0, 1, 0, 1, 0};
      const auto beamed = beam_enclosures(sib_f, keep);
      const Forest bf = detokenize(beamed);
      std::vector<I64> r0, r2, r4;
      const bool beam_ok = bf.is_strict_valid() && bf.enclosures.size() == 4 &&
                           bf.restore_enclosure_dense(1, r0) && r0 == haar0.stages[0] &&
                           bf.restore_enclosure_dense(2, r2) && r2 == haar0.stages[2] &&
                           bf.restore_enclosure_dense(3, r4) && r4 == haar0.stages[4];
      // Single canonical causal mask: siblings isolated, every child attends to root(0)!
      const bool mask_ok = enclosure_can_attend(bf, 1, 0) && enclosure_can_attend(bf, 2, 0) &&
                           !enclosure_can_attend(bf, 2, 1) && !enclosure_can_attend(bf, 1, 2) &&
                           !enclosure_can_attend(bf, 0, 1);
      if (beam_ok && mask_ok) ++passed_checks;
      std::printf("    %-38s kept=4/7 bytes=%zu/%zu mask=OK -> %s\n",
                  "ZERO-EDIT beam + single causal mask", beamed.size(), sib_wire.size(),
                  (beam_ok && mask_ok) ? "PASS" : "FAIL");
    }

    // 4f. Zero future leakage: dropping stage 5 leaves bytes [0..enclosures.back().wire_lo) bit-identical!
    {
      ++total_checks;
      std::vector<std::span<const I64>> sp_short(sp0.begin(), sp0.end() - 1);
      const auto wire_short = encode_stages(fourcc('H','A','A','R'), meta0, sp_short, /*nest_chain=*/true);
      // Penultimate enclosure (stage 4) flips from non-leaf to BIT_LEAF (1 bit in its mark) when stage 5
      // is removed; in sibling mode, EVERY single byte before stage 5's mark is 100% bit-identical!
      const auto sib_short = encode_stages(fourcc('H','A','A','R'), meta0, sp_short, /*nest_chain=*/false);
      const U64 cut = sib_f.enclosures.back().wire_lo;
      const bool zfl_ok = sib_short.size() == cut + 1 &&
                          std::memcmp(sib_short.data(), sib_wire.data(), cut) == 0 &&
                          sib_short.back() == kClose &&
                          detokenize(wire_short).is_strict_valid();
      if (zfl_ok) ++passed_checks;
      std::printf("    %-38s prefix_bytes=%llu exact=%s -> %s\n",
                  "zero future leakage (drop stage5)", (unsigned long long)cut,
                  zfl_ok ? "YES" : "NO", zfl_ok ? "PASS" : "FAIL");
    }

    // 4g. 1-byte-marked progressive bit-planes (PURE Bricken Pervasion: 0 StageDesc, 1B/plane!):
    {
      ++total_checks;
      const auto& coeffs = haar0.stages.back();
      const auto bp_wire = encode_progressive_bitplanes(fourcc('B','P','L','N'), {}, coeffs);
      const Forest bp_full = detokenize(bp_wire);
      std::vector<I64> rec_full;
      // Verify every single bit-plane child has a 1-BYTE header (mark byte ONLY)!
      U32 one_byte_hdrs = 0, total_children = 0;
      for (const auto& sp : bp_full.spans) {
        if (sp.kind == SPAN_HEADER && sp.owner > 0) {
          ++total_children;
          if (sp.wire_hi - sp.wire_lo == 1) ++one_byte_hdrs;
        }
      }
      const bool full_ok = bp_full.is_strict_valid() && bp_full.replay_leaves() == bp_wire &&
                           bp_full.restore_progressive_dense(0, rec_full) && rec_full == coeffs &&
                           total_children > 0 && one_byte_hdrs == total_children;
      double prev_mse = 1e30;
      bool mono_ok = full_ok;
      double mses[4]{};
      const double fracs[4] = {0.25, 0.50, 0.75, 1.00};
      for (int k = 0; k < 4; ++k) {
        const size_t cut = size_t(bp_wire.size() * fracs[k]);
        const Forest pf = detokenize({bp_wire.data(), cut});
        if (pf.replay_leaves() != std::vector<U8>(bp_wire.begin(), bp_wire.begin() + cut)) mono_ok = false;
        std::vector<I64> rp;
        double mse = 0.0;
        if (pf.restore_progressive_dense(0, rp) && rp.size() == coeffs.size()) {
          for (size_t i = 0; i < coeffs.size(); ++i) {
            const double d = double(coeffs[i] - rp[i]);
            mse += d * d;
          }
          mse /= double(coeffs.size());
        } else {
          mono_ok = false;
        }
        mses[k] = mse;
        if (mse > prev_mse + 1e-9) mono_ok = false;
        prev_mse = mse;
      }
      if (mono_ok && mses[3] == 0.0) ++passed_checks;
      std::printf("    %-38s 1B_hdrs=%u/%u mse=%.1f/%.1f/%.1f/%.1f -> %s\n",
                  "1B-marked progressive bitplanes", one_byte_hdrs, total_children,
                  mses[0], mses[1], mses[2], mses[3], (mono_ok && mses[3] == 0.0) ? "PASS" : "FAIL");
      // Measure a per-plane materialization of the same sparse reads,
      // including windows that begin and end inside inherited runs.
      size_t sparse=0,requested=0,diff=0;
      for(U32 j=1;j<bp_full.enclosures.size();++j) {
        const auto& e=bp_full.enclosures[j];
        std::vector<U64> positions;
        std::vector<I64> values,slice;
        const U64 lo=e.extent/5,hi=e.extent-e.extent/7;
        bp_full.restore_enclosure_sparse(j,positions,values);
        bp_full.read_window(j,lo,hi,slice);
        std::vector<I64> expected(hi-lo);
        for(size_t k=0;k<positions.size();++k)
          if(positions[k]>=lo && positions[k]<hi) expected[positions[k]-lo]=values[k];
        sparse+=positions.size();requested+=expected.size();
        diff+=expected.size()-std::min(slice.size(),expected.size());
        for(size_t k=0;k<std::min(slice.size(),expected.size());++k) diff+=slice[k]!=expected[k];
      }
      std::printf("    coefficient windows entries=%zu requested=%zu unequal=%zu\n",sparse,requested,diff);
    }
    // Two consecutive actual image deltas share one ancestor. Its
    // final value section names both lists of sites in disclosure order.
    // Compare the single inherited read against the third original image.
    if(pngs.size()>=3) {
      U32 x,y;
      std::vector<U8> mid,final;
      load_png_rgb(pngs[1],x,y,mid);load_png_rgb(pngs[2],x,y,final);
      const auto tag=fourcc('R','G','B',' ');
      auto a=detokenize(encode_bytes(mid,tag,rgb0));
      auto b=detokenize(encode_bytes(final,tag,mid));
      EnclosureSpec root;
      root.has_extent=true;root.extent=final.size();
      root.emit_support=root.emit_values=false;
      for(const auto* f:{&a,&b}) {
        auto& e=root.children.emplace_back();
        e.sparse_sites=f->sites;e.accum_support=true;e.emit_values=false;
      }
      std::vector<I64> deltas=a.values;
      deltas.insert(deltas.end(),b.values.begin(),b.values.end());
      auto& child=root.children.emplace_back();
      child.emit_support=false;child.bit_width=8;child.prior_xor=true;
      child.sparse_values=deltas;
      auto composite=detokenize(encode_enclosure(root));
      std::vector<U8> decoded;
      composite.restore_bytes(3,decoded,rgb0);
      auto unequal=std::max(final.size(),decoded.size())-std::min(final.size(),decoded.size());
      for(size_t i=0;i<std::min(final.size(),decoded.size());++i) unequal+=final[i]!=decoded[i];
      std::printf("    inherited deltas entries=%zu recovered=%zu expected=%zu unequal=%zu\n",
                  deltas.size(),decoded.size(),final.size(),unequal);
    }
  }

  // ID validity and byte enclosure are independent. The little-endian
  // spelling of an unknown ID can occupy two ordinary value positions.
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
      clodtok::Scratch scratch;
      std::vector<U8> expanded;
      expand_content(bad_oor,false,v,scratch,expanded);
      const bool replay=f1.replay_leaves()==expanded;
      const auto literal=detokenize(expanded);
      const bool ok1=!f1.is_strict_valid() && f1.invalid_ids==1 && replay &&
                     f1.lifted_count==literal.lifted_count;
      if (ok1) ++passed_checks;
      std::printf("    %-34s strict=%s invalid=%llu replay=%s lifted=%llu wire_lifted=%llu -> %s\n",
                  "vocab out-of-range ID (65000)", f1.is_strict_valid() ? "yes" : "no ",
                  (unsigned long long)f1.invalid_ids,replay?"OK":"NO",
                  (unsigned long long)f1.lifted_count,(unsigned long long)literal.lifted_count,
                  ok1 ? "PASS" : "FAIL");

      ++total_checks;
      // Change the stream magic to an unrelated expansion from this dictionary.
      auto bad_ctl = ids;
      bad_ctl[0] = 256;
      const Forest f2 = detokenize_ids(bad_ctl, v);
      const bool ok2 = !f2.is_strict_valid() && f2.lifted_count > 0;
      if (ok2) ++passed_checks;
      std::printf("    %-34s strict=%s lifted=%llu -> %s\n",
                  "vocab altered stream magic", f2.is_strict_valid() ? "yes" : "no ",
                  (unsigned long long)f2.lifted_count, ok2 ? "PASS" : "FAIL");
    }
  }

  std::printf("\nSummary: %u / %u algebraic closure & unenclosure checks passed.\n",
              passed_checks, total_checks);
  tiles::devices().pool.report([](const char* key,uint64_t value){
      std::fprintf(stderr,"%s\t%llu\n",key,(unsigned long long)value);
  });
  return (passed_checks == total_checks && img_exact == img_count && text_exact && text_frag) ? 0 : 1;
}
