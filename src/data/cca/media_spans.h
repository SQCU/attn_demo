// Shared by the _cca_media binding and native archive analysis.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

namespace cca::media {
static constexpr int kBuf = 32768;

struct MemIO {
  const uint8_t* rptr = nullptr;
  int64_t rsize = 0, pos = 0;
  std::vector<uint8_t> wbuf;

  static int rcb(void* o, uint8_t* d, int n) {
    auto* s = static_cast<MemIO*>(o);
    if (s->pos >= s->rsize) return AVERROR_EOF;
    int k = int(std::min<int64_t>(n, s->rsize - s->pos));
    std::memcpy(d, s->rptr + s->pos, size_t(k));
    s->pos += k;
    return k;
  }
  static int wcb(void* o, const uint8_t* d, int n) {
    auto* s = static_cast<MemIO*>(o);
    if (s->pos + n > int64_t(s->wbuf.size())) s->wbuf.resize(size_t(s->pos + n), 0);
    std::memcpy(s->wbuf.data() + s->pos, d, size_t(n));
    s->pos += n;
    return n;
  }
  static int64_t seek(void* o, int64_t off, int w, bool wr) {
    auto* s = static_cast<MemIO*>(o);
    int64_t sz = wr ? int64_t(s->wbuf.size()) : s->rsize;
    if (w == AVSEEK_SIZE) return sz;
    int64_t np = (w & ~AVSEEK_FORCE) == SEEK_SET ? off : ((w & ~AVSEEK_FORCE) == SEEK_CUR ? s->pos + off : sz + off);
    if (np < 0) return AVERROR(EINVAL);
    if (wr && np > sz) s->wbuf.resize(size_t(np), 0);
    return s->pos = wr ? np : std::min(np, sz);
  }
  static int64_t rseek(void* o, int64_t off, int w) { return seek(o, off, w, false); }
  static int64_t wseek(void* o, int64_t off, int w) { return seek(o, off, w, true); }
};

struct InFmt {
  MemIO io_st; AVFormatContext* fmt = nullptr; AVIOContext* io = nullptr;
  InFmt(const uint8_t* p, size_t n, const std::string& hint) {
    io_st.rptr = p; io_st.rsize = int64_t(n);
    auto* b = static_cast<uint8_t*>(av_malloc(kBuf));
    io = avio_alloc_context(b, kBuf, 0, &io_st, MemIO::rcb, nullptr, MemIO::rseek);
    fmt = avformat_alloc_context(); fmt->pb = io; fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    AVDictionary* opts = nullptr; av_dict_set(&opts, "err_detect", "ignore_err", 0);
    int e = avformat_open_input(&fmt, nullptr, hint.empty() ? nullptr : av_find_input_format(hint.c_str()), &opts);
    av_dict_free(&opts);
    if (e < 0) {
      av_freep(&io->buffer);
      avio_context_free(&io);
      throw std::runtime_error("avformat_open_input failed");
    }
    avformat_find_stream_info(fmt, nullptr);
  }
  ~InFmt() { if (fmt) avformat_close_input(&fmt); if (io) { av_freep(&io->buffer); avio_context_free(&io); } }
};

// Upstream libavformat closure extractor: emits contiguous causal DAG from real
// demuxer packet byte positions (stream header -> keyframes -> dependent packets).
inline std::vector<std::tuple<uint64_t, uint64_t, uint16_t, uint32_t>> demux_spans_ram(const uint8_t* p, size_t len) {
  InFmt in(p, len, "");
  struct PktSpan { uint64_t lo, hi; int st; bool key; int media; };
  std::vector<PktSpan> pkts;
  AVPacket* pkt = av_packet_alloc();
  while (av_read_frame(in.fmt, pkt) >= 0) {
    if (pkt->pos >= 0 && pkt->size > 0 && uint64_t(pkt->pos + pkt->size) <= len) {
      int mt = in.fmt->streams[pkt->stream_index]->codecpar->codec_type;
      pkts.push_back({uint64_t(pkt->pos), uint64_t(pkt->pos + pkt->size), pkt->stream_index,
                      (pkt->flags & AV_PKT_FLAG_KEY) != 0, mt});
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  std::sort(pkts.begin(), pkts.end(), [](const PktSpan& a, const PktSpan& b) { return a.lo < b.lo; });

  std::vector<std::tuple<uint64_t, uint64_t, uint16_t, uint32_t>> out;
  uint64_t cur = 0;
  std::vector<uint16_t> last_key(in.fmt->nb_streams, 0);
  auto tag_of = [](int mt, bool key) -> uint32_t {
    if (mt == AVMEDIA_TYPE_VIDEO) return key ? 0x4B444956u : 0x50444956u; // VIDK / VIDP
    if (mt == AVMEDIA_TYPE_AUDIO) return 0x4B445541u;                      // AUDK
    return 0x41544144u;                                                    // DATA
  };
  for (const auto& pk : pkts) {
    if (pk.lo < cur) continue;
    if (pk.lo > cur) {
      out.emplace_back(cur, pk.lo, out.empty() ? uint16_t(0xFFFF) : uint16_t(0),
                       out.empty() ? 0x52444843u : 0x4D415246u); // CHDR / FRAM
      cur = pk.lo;
    }
    uint16_t par = out.empty() ? uint16_t(0xFFFF) : (pk.key ? uint16_t(0) : last_key[size_t(pk.st)]);
    uint16_t id = uint16_t(out.size());
    out.emplace_back(pk.lo, pk.hi, par, tag_of(pk.media, pk.key));
    if (pk.key) last_key[size_t(pk.st)] = id;
    cur = pk.hi;
  }
  if (cur < len) out.emplace_back(cur, len, out.empty() ? uint16_t(0xFFFF) : uint16_t(0), 0x4C494154u); // TAIL
  return out;
}

} // namespace cca::media
