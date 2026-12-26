// Compact in-process RAM AVIOContext media codec & upstream libavformat packet
// closure extractor (_cca_media). Zero subprocesses, zero temp files, zero
// hand-written container parsers.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace py = pybind11;
using Unlock = py::gil_scoped_release;

namespace {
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
    if (e < 0) { fmt = nullptr; throw std::runtime_error("avformat_open_input failed"); }
    avformat_find_stream_info(fmt, nullptr);
  }
  ~InFmt() { if (fmt) avformat_close_input(&fmt); if (io) { av_freep(&io->buffer); avio_context_free(&io); } }
};

struct OutFmt {
  MemIO io_st; AVFormatContext* fmt = nullptr; AVIOContext* io = nullptr;
  explicit OutFmt(const std::string& c) {
    if (avformat_alloc_output_context2(&fmt, nullptr, c.c_str(), nullptr) < 0 || !fmt)
      throw std::runtime_error("alloc_output_context2 failed");
    auto* b = static_cast<uint8_t*>(av_malloc(kBuf));
    io = avio_alloc_context(b, kBuf, 1, &io_st, nullptr, MemIO::wcb, MemIO::wseek);
    io->seekable = AVIO_SEEKABLE_NORMAL; fmt->pb = io; fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
  }
  ~OutFmt() { if (fmt) avformat_free_context(fmt); if (io) { av_freep(&io->buffer); avio_context_free(&io); } }
};

void drain(AVCodecContext* enc, AVFormatContext* f, AVStream* st, AVPacket* pkt) {
  while (avcodec_receive_packet(enc, pkt) == 0) {
    av_packet_rescale_ts(pkt, enc->time_base, st->time_base);
    pkt->stream_index = st->index; av_interleaved_write_frame(f, pkt); av_packet_unref(pkt);
  }
}

std::vector<uint8_t> encode_ram(const uint8_t* rgb, size_t nf, int h, int w,
                                const float* pcm, size_t n_pcm, int sr, int ch, int fps, const std::string& c) {
  OutFmt out(c);
  AVStream *vst = nullptr, *ast = nullptr; AVCodecContext *ve = nullptr, *ae = nullptr;
  if (c != "mp3" && nf > 0) {
    const AVCodec* vc = c == "mpeg" ? avcodec_find_encoder(AV_CODEC_ID_MPEG2VIDEO) : avcodec_find_encoder_by_name("libx264");
    vst = avformat_new_stream(out.fmt, vc); ve = avcodec_alloc_context3(vc);
    ve->width = w; ve->height = h; ve->pix_fmt = AV_PIX_FMT_YUV420P;
    ve->time_base = {1, fps}; ve->framerate = {fps, 1}; ve->gop_size = c == "mpeg" ? 8 : 4;
    if (c == "mpeg") { ve->bit_rate = 1800000; ve->max_b_frames = 2; }
    else { av_opt_set(ve->priv_data, "preset", "veryfast", 0); av_opt_set(ve->priv_data, "crf", "24", 0); }
    if (out.fmt->oformat->flags & AVFMT_GLOBALHEADER) ve->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(ve, vc, nullptr) < 0) throw std::runtime_error("open video enc failed");
    avcodec_parameters_from_context(vst->codecpar, ve); vst->time_base = ve->time_base;
  }
  if (pcm && n_pcm > 0) {
    const AVCodec* ac = c == "mpeg" ? avcodec_find_encoder(AV_CODEC_ID_MP2)
                      : (c == "mp3" ? avcodec_find_encoder_by_name("libmp3lame") : avcodec_find_encoder(AV_CODEC_ID_AAC));
    ast = avformat_new_stream(out.fmt, ac); ae = avcodec_alloc_context3(ac);
    ae->sample_rate = sr; av_channel_layout_default(&ae->ch_layout, ch); ae->bit_rate = 128000;
    ae->sample_fmt = c == "mpeg" ? AV_SAMPLE_FMT_S16 : AV_SAMPLE_FMT_FLTP; ae->time_base = {1, sr};
    if (out.fmt->oformat->flags & AVFMT_GLOBALHEADER) ae->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(ae, ac, nullptr) < 0) throw std::runtime_error("open audio enc failed");
    avcodec_parameters_from_context(ast->codecpar, ae); ast->time_base = ae->time_base;
  }
  if (avformat_write_header(out.fmt, nullptr) < 0) throw std::runtime_error("write_header failed");
  AVPacket* pkt = av_packet_alloc();
  if (ve) {
    SwsContext* sws = sws_getContext(w, h, AV_PIX_FMT_RGB24, w, h, AV_PIX_FMT_YUV420P, SWS_BILINEAR, nullptr, nullptr, nullptr);
    AVFrame* vf = av_frame_alloc(); vf->format = AV_PIX_FMT_YUV420P; vf->width = w; vf->height = h; av_frame_get_buffer(vf, 32);
    int ss[1] = {w * 3};
    for (size_t i = 0; i < nf; ++i) {
      av_frame_make_writable(vf); const uint8_t* sp[1] = {rgb + i * size_t(h) * size_t(w) * 3};
      sws_scale(sws, sp, ss, 0, h, vf->data, vf->linesize); vf->pts = int64_t(i);
      if (avcodec_send_frame(ve, vf) >= 0) drain(ve, out.fmt, vst, pkt);
    }
    avcodec_send_frame(ve, nullptr); drain(ve, out.fmt, vst, pkt);
    av_frame_free(&vf); sws_freeContext(sws); avcodec_free_context(&ve);
  }
  if (ae) {
    AVChannelLayout il{}; av_channel_layout_default(&il, ch); SwrContext* swr = nullptr;
    swr_alloc_set_opts2(&swr, &ae->ch_layout, ae->sample_fmt, ae->sample_rate, &il, AV_SAMPLE_FMT_FLT, sr, 0, nullptr);
    swr_init(swr); av_channel_layout_uninit(&il);
    int fsz = ae->frame_size > 0 ? ae->frame_size : 1024;
    int est = int(n_pcm) + fsz; uint8_t** dst = nullptr; int ls = 0;
    av_samples_alloc_array_and_samples(&dst, &ls, ch, est, ae->sample_fmt, 0);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(pcm);
    int got = std::max(0, swr_convert(swr, dst, est, &sp, int(n_pcm)));
    int bps = av_get_bytes_per_sample(ae->sample_fmt); bool pl = av_sample_fmt_is_planar(ae->sample_fmt) != 0;
    AVFrame* af = av_frame_alloc(); int64_t pts = 0;
    for (int off = 0; off < got; off += fsz) {
      int nb = std::min(fsz, got - off); af->nb_samples = nb; af->format = ae->sample_fmt; af->sample_rate = ae->sample_rate;
      av_channel_layout_copy(&af->ch_layout, &ae->ch_layout); av_frame_get_buffer(af, 0);
      if (pl) for (int k = 0; k < ch; ++k) std::memcpy(af->data[k], dst[k] + off * bps, size_t(nb * bps));
      else std::memcpy(af->data[0], dst[0] + off * bps * ch, size_t(nb * bps * ch));
      af->pts = pts; pts += nb;
      if (avcodec_send_frame(ae, af) >= 0) drain(ae, out.fmt, ast, pkt);
      av_frame_unref(af);
    }
    avcodec_send_frame(ae, nullptr); drain(ae, out.fmt, ast, pkt);
    av_freep(&dst[0]); av_freep(&dst); av_frame_free(&af); swr_free(&swr); avcodec_free_context(&ae);
  }
  av_packet_free(&pkt); av_write_trailer(out.fmt); avio_flush(out.io);
  return std::move(out.io_st.wbuf);
}

// Upstream libavformat closure extractor: emits contiguous causal DAG from real
// demuxer packet byte positions (stream header -> keyframes -> dependent packets).
std::vector<std::tuple<uint64_t, uint64_t, uint16_t, uint32_t>> demux_spans_ram(const uint8_t* p, size_t len) {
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

std::tuple<std::vector<uint8_t>, int, int> decode_audio_ram(const uint8_t* p, size_t len, const std::string& hint) {
  InFmt in(p, len, hint);
  int ai = av_find_best_stream(in.fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (ai < 0) throw std::runtime_error("no audio stream");
  const AVCodec* dc = avcodec_find_decoder(in.fmt->streams[ai]->codecpar->codec_id);
  AVCodecContext* dec = avcodec_alloc_context3(dc);
  avcodec_parameters_to_context(dec, in.fmt->streams[ai]->codecpar); dec->err_recognition = AV_EF_IGNORE_ERR;
  avcodec_open2(dec, dc, nullptr);
  std::vector<float> pcm; int sr = 48000, ch = 2; SwrContext* swr = nullptr;
  AVPacket* pkt = av_packet_alloc(); AVFrame* fr = av_frame_alloc();
  auto pull = [&]() {
    while (avcodec_receive_frame(dec, fr) == 0) {
      if (!swr) {
        sr = fr->sample_rate > 0 ? fr->sample_rate : 48000; ch = std::max(1, fr->ch_layout.nb_channels);
        AVChannelLayout ol{}; av_channel_layout_default(&ol, ch);
        swr_alloc_set_opts2(&swr, &ol, AV_SAMPLE_FMT_FLT, sr, &fr->ch_layout, AVSampleFormat(fr->format), sr, 0, nullptr);
        swr_init(swr); av_channel_layout_uninit(&ol);
      }
      size_t base = pcm.size(); pcm.resize(base + size_t(fr->nb_samples) * size_t(ch));
      uint8_t* dp[1] = {reinterpret_cast<uint8_t*>(pcm.data() + base)};
      int g = std::max(0, swr_convert(swr, dp, fr->nb_samples, const_cast<const uint8_t**>(fr->extended_data), fr->nb_samples));
      pcm.resize(base + size_t(g) * size_t(ch)); av_frame_unref(fr);
    }
  };
  while (av_read_frame(in.fmt, pkt) >= 0) { if (pkt->stream_index == ai && avcodec_send_packet(dec, pkt) >= 0) pull(); av_packet_unref(pkt); }
  avcodec_send_packet(dec, nullptr); pull();
  av_frame_free(&fr); av_packet_free(&pkt); if (swr) swr_free(&swr); avcodec_free_context(&dec);
  std::vector<uint8_t> raw(pcm.size() * sizeof(float));
  if (!raw.empty()) std::memcpy(raw.data(), pcm.data(), raw.size());
  return {std::move(raw), sr, ch};
}

py::bytes to_b(const std::vector<uint8_t>& v) { return py::bytes(reinterpret_cast<const char*>(v.data()), v.size()); }
} // namespace

PYBIND11_MODULE(_cca_media, m) {
  av_log_set_level(AV_LOG_QUIET);
  m.def("encode_media", [](py::buffer r, size_t nf, int h, int w, py::buffer p, int sr, int ch, int fps, const std::string& c) {
    auto rb = r.request(), pb = p.request();
    std::vector<uint8_t> out;
    { Unlock u; out = encode_ram(rb.size ? static_cast<const uint8_t*>(rb.ptr) : nullptr, nf, h, w,
                                 pb.size ? static_cast<const float*>(pb.ptr) : nullptr,
                                 (pb.size && ch > 0) ? size_t(pb.size * pb.itemsize) / (4 * size_t(ch)) : 0, sr, ch, fps, c); }
    return to_b(out);
  });
  m.def("demux_packet_spans", [](py::buffer d) {
    auto b = d.request();
    std::vector<std::tuple<uint64_t, uint64_t, uint16_t, uint32_t>> out;
    { Unlock u; out = demux_spans_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize)); }
    return out;
  });
  m.def("decode_audio_f32", [](py::buffer d, const std::string& hint) {
    auto b = d.request(); std::tuple<std::vector<uint8_t>, int, int> out;
    { Unlock u; out = decode_audio_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize), hint); }
    return py::make_tuple(to_b(std::get<0>(out)), std::get<1>(out), std::get<2>(out));
  }, py::arg("data"), py::arg("in_fmt") = "");
}
