// Pure in-process, memory-to-memory AVIOContext media octet codec (_cca_media).
// Zero subprocesses, zero fork/exec, zero temporary files — Plan-9 octet streams
// in RAM directly via libavformat / libavcodec / libswscale / libswresample.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace py = pybind11;
using Unlock = py::gil_scoped_release;

namespace {

static constexpr int kAvioBufSize = 32768;

struct MemReadState {
  const uint8_t* data = nullptr;
  int64_t size = 0;
  int64_t pos  = 0;
};

int mem_read_cb(void* opaque, uint8_t* buf, int buf_size) {
  auto* s = static_cast<MemReadState*>(opaque);
  if (s->pos >= s->size) return AVERROR_EOF;
  const int64_t avail = std::min<int64_t>(buf_size, s->size - s->pos);
  std::memcpy(buf, s->data + s->pos, size_t(avail));
  s->pos += avail;
  return int(avail);
}

int64_t mem_read_seek_cb(void* opaque, int64_t offset, int whence) {
  auto* s = static_cast<MemReadState*>(opaque);
  if (whence == AVSEEK_SIZE) return s->size;
  int64_t np = 0;
  switch (whence & ~AVSEEK_FORCE) {
    case SEEK_SET: np = offset; break;
    case SEEK_CUR: np = s->pos + offset; break;
    case SEEK_END: np = s->size + offset; break;
    default: return AVERROR(EINVAL);
  }
  if (np < 0) return AVERROR(EINVAL);
  s->pos = std::min(np, s->size);
  return s->pos;
}

struct MemWriteState {
  std::vector<uint8_t> buf;
  int64_t pos = 0;
};

int mem_write_cb(void* opaque, const uint8_t* data, int size) {
  auto* s = static_cast<MemWriteState*>(opaque);
  const int64_t end = s->pos + size;
  if (end > int64_t(s->buf.size())) s->buf.resize(size_t(end), 0);
  std::memcpy(s->buf.data() + s->pos, data, size_t(size));
  s->pos = end;
  return size;
}

int64_t mem_write_seek_cb(void* opaque, int64_t offset, int whence) {
  auto* s = static_cast<MemWriteState*>(opaque);
  if (whence == AVSEEK_SIZE) return int64_t(s->buf.size());
  int64_t np = 0;
  switch (whence & ~AVSEEK_FORCE) {
    case SEEK_SET: np = offset; break;
    case SEEK_CUR: np = s->pos + offset; break;
    case SEEK_END: np = int64_t(s->buf.size()) + offset; break;
    default: return AVERROR(EINVAL);
  }
  if (np < 0) return AVERROR(EINVAL);
  if (np > int64_t(s->buf.size())) s->buf.resize(size_t(np), 0);
  s->pos = np;
  return s->pos;
}

struct InputCtx {
  MemReadState state;
  AVFormatContext* fmt = nullptr;
  AVIOContext* io = nullptr;

  InputCtx(const uint8_t* ptr, size_t len, const std::string& fmt_hint) {
    state.data = ptr;
    state.size = int64_t(len);
    auto* buf = static_cast<uint8_t*>(av_malloc(kAvioBufSize));
    if (!buf) throw std::runtime_error("av_malloc failed");
    io = avio_alloc_context(buf, kAvioBufSize, 0, &state, mem_read_cb, nullptr, mem_read_seek_cb);
    if (!io) { av_free(buf); throw std::runtime_error("avio_alloc_context(read) failed"); }
    fmt = avformat_alloc_context();
    fmt->pb = io;
    fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    const AVInputFormat* ifmt = fmt_hint.empty() ? nullptr : av_find_input_format(fmt_hint.c_str());
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "err_detect", "ignore_err", 0);
    int err = avformat_open_input(&fmt, nullptr, ifmt, &opts);
    av_dict_free(&opts);
    if (err < 0) {
      fmt = nullptr; // avformat_open_input frees fmt on failure
      throw std::runtime_error("avformat_open_input failed: " + std::to_string(err));
    }
    avformat_find_stream_info(fmt, nullptr);
  }

  ~InputCtx() {
    if (fmt) avformat_close_input(&fmt);
    if (io) {
      av_freep(&io->buffer);
      avio_context_free(&io);
    }
  }
};

struct OutputCtx {
  MemWriteState state;
  AVFormatContext* fmt = nullptr;
  AVIOContext* io = nullptr;

  explicit OutputCtx(const std::string& container) {
    int err = avformat_alloc_output_context2(&fmt, nullptr, container.c_str(), nullptr);
    if (err < 0 || !fmt) throw std::runtime_error("alloc_output_context2 failed for " + container);
    auto* buf = static_cast<uint8_t*>(av_malloc(kAvioBufSize));
    if (!buf) throw std::runtime_error("av_malloc failed");
    io = avio_alloc_context(buf, kAvioBufSize, 1, &state, nullptr, mem_write_cb, mem_write_seek_cb);
    if (!io) { av_free(buf); throw std::runtime_error("avio_alloc_context(write) failed"); }
    io->seekable = AVIO_SEEKABLE_NORMAL;
    fmt->pb = io;
    fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
  }

  void finish() {
    if (fmt) {
      av_write_trailer(fmt);
      avio_flush(io);
    }
  }

  ~OutputCtx() {
    if (fmt) avformat_free_context(fmt);
    if (io) {
      av_freep(&io->buffer);
      avio_context_free(&io);
    }
  }
};

void drain_encoder(AVCodecContext* enc, AVFormatContext* out_fmt, AVStream* out_st, AVPacket* pkt) {
  while (true) {
    int r = avcodec_receive_packet(enc, pkt);
    if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
    if (r < 0) throw std::runtime_error("avcodec_receive_packet failed");
    av_packet_rescale_ts(pkt, enc->time_base, out_st->time_base);
    pkt->stream_index = out_st->index;
    av_interleaved_write_frame(out_fmt, pkt);
    av_packet_unref(pkt);
  }
}

void feed_pcm_to_audio_enc(
    AVCodecContext* aenc,
    AVFormatContext* out_fmt,
    AVStream* ast,
    const float* pcm,
    size_t total_samples_per_ch,
    int in_sr,
    int in_ch) {
  AVChannelLayout in_layout{};
  av_channel_layout_default(&in_layout, in_ch);
  SwrContext* swr = nullptr;
  if (swr_alloc_set_opts2(&swr, &aenc->ch_layout, aenc->sample_fmt, aenc->sample_rate,
                          &in_layout, AV_SAMPLE_FMT_FLT, in_sr, 0, nullptr) < 0 ||
      swr_init(swr) < 0) {
    av_channel_layout_uninit(&in_layout);
    throw std::runtime_error("swr_init failed");
  }
  av_channel_layout_uninit(&in_layout);

  const int fsz = aenc->frame_size > 0 ? aenc->frame_size : 1024;
  AVFrame* af = av_frame_alloc();
  AVPacket* pkt = av_packet_alloc();
  int64_t apts = 0;

  // Convert full buffer into planar/packed resampled scratch, then chunk into exact encoder frame sizes.
  const int64_t est_out = av_rescale_rnd(int64_t(total_samples_per_ch), aenc->sample_rate, in_sr, AV_ROUND_UP) + fsz;
  uint8_t** dst_data = nullptr;
  int dst_linesize = 0;
  av_samples_alloc_array_and_samples(&dst_data, &dst_linesize, aenc->ch_layout.nb_channels,
                                     int(est_out), aenc->sample_fmt, 0);
  const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(pcm);
  int got = swr_convert(swr, dst_data, int(est_out), &src_ptr, int(total_samples_per_ch));
  if (got < 0) got = 0;

  const int bps = av_get_bytes_per_sample(aenc->sample_fmt);
  const bool planar = av_sample_fmt_is_planar(aenc->sample_fmt) != 0;
  const int nch = aenc->ch_layout.nb_channels;

  for (int off = 0; off < got; off += fsz) {
    const int nb = std::min(fsz, got - off);
    af->nb_samples = nb;
    af->format = aenc->sample_fmt;
    af->sample_rate = aenc->sample_rate;
    av_channel_layout_copy(&af->ch_layout, &aenc->ch_layout);
    av_frame_get_buffer(af, 0);
    if (planar) {
      for (int c = 0; c < nch; ++c)
        std::memcpy(af->data[c], dst_data[c] + off * bps, size_t(nb * bps));
    } else {
      std::memcpy(af->data[0], dst_data[0] + off * bps * nch, size_t(nb * bps * nch));
    }
    af->pts = apts;
    apts += nb;
    if (avcodec_send_frame(aenc, af) >= 0) drain_encoder(aenc, out_fmt, ast, pkt);
    av_frame_unref(af);
  }
  avcodec_send_frame(aenc, nullptr);
  drain_encoder(aenc, out_fmt, ast, pkt);

  if (dst_data) { av_freep(&dst_data[0]); av_freep(&dst_data); }
  av_frame_free(&af);
  av_packet_free(&pkt);
  swr_free(&swr);
}

std::vector<uint8_t> encode_media_ram(
    const uint8_t* rgb_ptr,
    size_t num_frames,
    int height,
    int width,
    const float* pcm_ptr,
    size_t pcm_samples_per_ch,
    int sample_rate,
    int channels,
    int fps,
    const std::string& container) {
  OutputCtx out(container);
  const bool want_video = (container != "mp3") && (num_frames > 0);
  const bool want_audio = (pcm_ptr != nullptr && pcm_samples_per_ch > 0);

  AVStream* vst = nullptr;
  AVCodecContext* venc = nullptr;
  if (want_video) {
    const AVCodec* vc = (container == "mpeg")
                            ? avcodec_find_encoder(AV_CODEC_ID_MPEG2VIDEO)
                            : avcodec_find_encoder_by_name("libx264");
    if (!vc) vc = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!vc) throw std::runtime_error("video encoder not found");
    vst = avformat_new_stream(out.fmt, vc);
    venc = avcodec_alloc_context3(vc);
    venc->width = width;
    venc->height = height;
    venc->pix_fmt = AV_PIX_FMT_YUV420P;
    venc->time_base = {1, fps};
    venc->framerate = {fps, 1};
    venc->gop_size = (container == "mpeg") ? 8 : 4;
    venc->max_b_frames = (container == "mpeg") ? 2 : 0;
    if (container == "mpeg") {
      venc->bit_rate = 1800000;
    } else {
      av_opt_set(venc->priv_data, "preset", "veryfast", 0);
      av_opt_set(venc->priv_data, "crf", "24", 0);
    }
    if (out.fmt->oformat->flags & AVFMT_GLOBALHEADER) venc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(venc, vc, nullptr) < 0) throw std::runtime_error("open video encoder failed");
    avcodec_parameters_from_context(vst->codecpar, venc);
    vst->time_base = venc->time_base;
  }

  AVStream* ast = nullptr;
  AVCodecContext* aenc = nullptr;
  if (want_audio) {
    const AVCodec* ac = (container == "mpeg")
                            ? avcodec_find_encoder(AV_CODEC_ID_MP2)
                            : (container == "mp3"
                                   ? avcodec_find_encoder_by_name("libmp3lame")
                                   : avcodec_find_encoder(AV_CODEC_ID_AAC));
    if (!ac) throw std::runtime_error("audio encoder not found for " + container);
    ast = avformat_new_stream(out.fmt, ac);
    aenc = avcodec_alloc_context3(ac);
    aenc->sample_rate = sample_rate;
    av_channel_layout_default(&aenc->ch_layout, channels);
    aenc->bit_rate = 128000;
    aenc->sample_fmt = (container == "mpeg") ? AV_SAMPLE_FMT_S16 : AV_SAMPLE_FMT_FLTP;
    aenc->time_base = {1, sample_rate};
    if (out.fmt->oformat->flags & AVFMT_GLOBALHEADER) aenc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(aenc, ac, nullptr) < 0) throw std::runtime_error("open audio encoder failed");
    avcodec_parameters_from_context(ast->codecpar, aenc);
    ast->time_base = aenc->time_base;
  }

  if (avformat_write_header(out.fmt, nullptr) < 0) {
    throw std::runtime_error("avformat_write_header failed");
  }

  if (want_video) {
    SwsContext* sws = sws_getContext(width, height, AV_PIX_FMT_RGB24,
                                     width, height, AV_PIX_FMT_YUV420P,
                                     SWS_BILINEAR, nullptr, nullptr, nullptr);
    AVFrame* vf = av_frame_alloc();
    vf->format = AV_PIX_FMT_YUV420P;
    vf->width = width;
    vf->height = height;
    av_frame_get_buffer(vf, 32);
    AVPacket* pkt = av_packet_alloc();
    const size_t stride_frame = size_t(height) * size_t(width) * 3;
    const int src_stride[1] = {width * 3};
    for (size_t i = 0; i < num_frames; ++i) {
      av_frame_make_writable(vf);
      const uint8_t* src_slices[1] = {rgb_ptr + i * stride_frame};
      sws_scale(sws, src_slices, src_stride, 0, height, vf->data, vf->linesize);
      vf->pts = int64_t(i);
      if (avcodec_send_frame(venc, vf) >= 0) drain_encoder(venc, out.fmt, vst, pkt);
    }
    avcodec_send_frame(venc, nullptr);
    drain_encoder(venc, out.fmt, vst, pkt);
    av_frame_free(&vf);
    av_packet_free(&pkt);
    sws_freeContext(sws);
    avcodec_free_context(&venc);
  }

  if (want_audio) {
    feed_pcm_to_audio_enc(aenc, out.fmt, ast, pcm_ptr, pcm_samples_per_ch, sample_rate, channels);
    avcodec_free_context(&aenc);
  }

  out.finish();
  return std::move(out.state.buf);
}

std::vector<uint8_t> transcode_video_mp4_ram(
    const uint8_t* ptr, size_t len, const std::string& in_fmt, int fps_override, double max_secs) {
  InputCtx in(ptr, len, in_fmt);
  int vidx = av_find_best_stream(in.fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  int aidx = av_find_best_stream(in.fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (vidx < 0) throw std::runtime_error("no video stream in input octets");

  AVStream* ivs = in.fmt->streams[vidx];
  const AVCodec* vdec_c = avcodec_find_decoder(ivs->codecpar->codec_id);
  AVCodecContext* vdec = avcodec_alloc_context3(vdec_c);
  avcodec_parameters_to_context(vdec, ivs->codecpar);
  vdec->err_recognition = AV_EF_IGNORE_ERR;
  if (avcodec_open2(vdec, vdec_c, nullptr) < 0) throw std::runtime_error("open video decoder failed");

  AVCodecContext* adec = nullptr;
  AVStream* ias = nullptr;
  if (aidx >= 0) {
    ias = in.fmt->streams[aidx];
    const AVCodec* adec_c = avcodec_find_decoder(ias->codecpar->codec_id);
    if (adec_c) {
      adec = avcodec_alloc_context3(adec_c);
      avcodec_parameters_to_context(adec, ias->codecpar);
      adec->err_recognition = AV_EF_IGNORE_ERR;
      if (avcodec_open2(adec, adec_c, nullptr) < 0) avcodec_free_context(&adec);
    }
  }

  // Decode all surviving video frames (and audio samples if present) into RAM first so
  // width/height are guaranteed known even on truncated elementary streams.
  std::vector<std::vector<uint8_t>> rgb_frames;
  std::vector<float> audio_f32;
  int out_w = 0, out_h = 0, out_sr = 48000, out_ch = 2;
  SwsContext* sws = nullptr;
  SwrContext* swr = nullptr;

  AVPacket* pkt = av_packet_alloc();
  AVFrame* fr = av_frame_alloc();
  const int fps = fps_override > 0 ? fps_override
                  : (ivs->avg_frame_rate.num > 0 && ivs->avg_frame_rate.den > 0
                         ? std::max(1, int(std::round(av_q2d(ivs->avg_frame_rate))))
                         : 6);
  const size_t max_frames = max_secs > 0.0 ? size_t(std::ceil(max_secs * fps)) : size_t(100000);
  const size_t max_a_samples = max_secs > 0.0 ? size_t(std::ceil(max_secs * 48000.0)) : size_t(48000 * 600);

  auto pull_v = [&]() {
    while (avcodec_receive_frame(vdec, fr) == 0) {
      if (rgb_frames.size() >= max_frames) { av_frame_unref(fr); continue; }
      if (!out_w) { out_w = fr->width; out_h = fr->height; }
      if (!sws) {
        sws = sws_getContext(fr->width, fr->height, AVPixelFormat(fr->format),
                             out_w, out_h, AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
      }
      std::vector<uint8_t> rgb(size_t(out_w) * size_t(out_h) * 3);
      uint8_t* dst[1] = {rgb.data()};
      int dst_s[1] = {out_w * 3};
      sws_scale(sws, fr->data, fr->linesize, 0, fr->height, dst, dst_s);
      rgb_frames.push_back(std::move(rgb));
      av_frame_unref(fr);
    }
  };

  auto pull_a = [&]() {
    if (!adec) return;
    while (avcodec_receive_frame(adec, fr) == 0) {
      if (audio_f32.size() / size_t(out_ch) >= max_a_samples) { av_frame_unref(fr); continue; }
      if (!swr) {
        out_sr = fr->sample_rate > 0 ? fr->sample_rate : 48000;
        out_ch = fr->ch_layout.nb_channels > 0 ? fr->ch_layout.nb_channels : 2;
        AVChannelLayout out_lay{};
        av_channel_layout_default(&out_lay, out_ch);
        swr_alloc_set_opts2(&swr, &out_lay, AV_SAMPLE_FMT_FLT, out_sr,
                            &fr->ch_layout, AVSampleFormat(fr->format), out_sr, 0, nullptr);
        swr_init(swr);
        av_channel_layout_uninit(&out_lay);
      }
      const size_t base = audio_f32.size();
      audio_f32.resize(base + size_t(fr->nb_samples) * size_t(out_ch));
      uint8_t* dst_p[1] = {reinterpret_cast<uint8_t*>(audio_f32.data() + base)};
      int got = swr_convert(swr, dst_p, fr->nb_samples,
                            const_cast<const uint8_t**>(fr->extended_data), fr->nb_samples);
      audio_f32.resize(base + size_t(std::max(0, got)) * size_t(out_ch));
      av_frame_unref(fr);
    }
  };

  while (av_read_frame(in.fmt, pkt) >= 0) {
    if (pkt->stream_index == vidx) {
      if (avcodec_send_packet(vdec, pkt) >= 0) pull_v();
    } else if (adec && pkt->stream_index == aidx) {
      if (avcodec_send_packet(adec, pkt) >= 0) pull_a();
    }
    av_packet_unref(pkt);
  }
  avcodec_send_packet(vdec, nullptr); pull_v();
  if (adec) { avcodec_send_packet(adec, nullptr); pull_a(); }

  av_frame_free(&fr);
  av_packet_free(&pkt);
  if (sws) sws_freeContext(sws);
  if (swr) swr_free(&swr);
  avcodec_free_context(&vdec);
  if (adec) avcodec_free_context(&adec);

  if (rgb_frames.empty()) throw std::runtime_error("no decodable video frames in beam");
  std::vector<uint8_t> packed;
  packed.reserve(rgb_frames.size() * rgb_frames[0].size());
  for (const auto& f : rgb_frames) packed.insert(packed.end(), f.begin(), f.end());

  return encode_media_ram(
      packed.data(), rgb_frames.size(), out_h, out_w,
      audio_f32.empty() ? nullptr : audio_f32.data(),
      audio_f32.size() / size_t(out_ch),
      out_sr, out_ch, fps, "mp4");
}

std::vector<uint8_t> transcode_audio_mp3_ram(const uint8_t* ptr, size_t len, const std::string& in_fmt) {
  auto [audio_f32, out_sr, out_ch] = [&]() {
    InputCtx in(ptr, len, in_fmt);
    int aidx = av_find_best_stream(in.fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (aidx < 0) throw std::runtime_error("no audio stream in input octets");
    AVStream* ias = in.fmt->streams[aidx];
    const AVCodec* adec_c = avcodec_find_decoder(ias->codecpar->codec_id);
    AVCodecContext* adec = avcodec_alloc_context3(adec_c);
    avcodec_parameters_to_context(adec, ias->codecpar);
    adec->err_recognition = AV_EF_IGNORE_ERR;
    if (avcodec_open2(adec, adec_c, nullptr) < 0) throw std::runtime_error("open audio decoder failed");

    std::vector<float> pcm;
    int sr = 48000, ch = 2;
    SwrContext* swr = nullptr;
    AVPacket* pkt = av_packet_alloc();
    AVFrame* fr = av_frame_alloc();

    auto pull = [&]() {
      while (avcodec_receive_frame(adec, fr) == 0) {
        if (!swr) {
          sr = fr->sample_rate > 0 ? fr->sample_rate : 48000;
          ch = fr->ch_layout.nb_channels > 0 ? fr->ch_layout.nb_channels : 2;
          AVChannelLayout out_lay{};
          av_channel_layout_default(&out_lay, ch);
          swr_alloc_set_opts2(&swr, &out_lay, AV_SAMPLE_FMT_FLT, sr,
                              &fr->ch_layout, AVSampleFormat(fr->format), sr, 0, nullptr);
          swr_init(swr);
          av_channel_layout_uninit(&out_lay);
        }
        const size_t base = pcm.size();
        pcm.resize(base + size_t(fr->nb_samples) * size_t(ch));
        uint8_t* dst_p[1] = {reinterpret_cast<uint8_t*>(pcm.data() + base)};
        int got = swr_convert(swr, dst_p, fr->nb_samples,
                              const_cast<const uint8_t**>(fr->extended_data), fr->nb_samples);
        pcm.resize(base + size_t(std::max(0, got)) * size_t(ch));
        av_frame_unref(fr);
      }
    };

    while (av_read_frame(in.fmt, pkt) >= 0) {
      if (pkt->stream_index == aidx && avcodec_send_packet(adec, pkt) >= 0) pull();
      av_packet_unref(pkt);
    }
    avcodec_send_packet(adec, nullptr); pull();
    av_frame_free(&fr);
    av_packet_free(&pkt);
    if (swr) swr_free(&swr);
    avcodec_free_context(&adec);
    if (pcm.empty()) throw std::runtime_error("no decodable audio samples in beam");
    return std::tuple<std::vector<float>, int, int>{std::move(pcm), sr, ch};
  }();
  return encode_media_ram(nullptr, 0, 0, 0, audio_f32.data(),
                          audio_f32.size() / size_t(out_ch), out_sr, out_ch, 1, "mp3");
}

std::tuple<std::vector<uint8_t>, int, int> decode_audio_f32_ram(
    const uint8_t* ptr, size_t len, const std::string& in_fmt) {
  InputCtx in(ptr, len, in_fmt);
  int aidx = av_find_best_stream(in.fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (aidx < 0) throw std::runtime_error("no audio stream in input octets");
  AVStream* ias = in.fmt->streams[aidx];
  const AVCodec* adec_c = avcodec_find_decoder(ias->codecpar->codec_id);
  AVCodecContext* adec = avcodec_alloc_context3(adec_c);
  avcodec_parameters_to_context(adec, ias->codecpar);
  adec->err_recognition = AV_EF_IGNORE_ERR;
  if (avcodec_open2(adec, adec_c, nullptr) < 0) throw std::runtime_error("open audio decoder failed");

  std::vector<float> pcm;
  int sr = 48000, ch = 2;
  SwrContext* swr = nullptr;
  AVPacket* pkt = av_packet_alloc();
  AVFrame* fr = av_frame_alloc();
  auto pull = [&]() {
    while (avcodec_receive_frame(adec, fr) == 0) {
      if (!swr) {
        sr = fr->sample_rate > 0 ? fr->sample_rate : 48000;
        ch = fr->ch_layout.nb_channels > 0 ? fr->ch_layout.nb_channels : 2;
        AVChannelLayout out_lay{};
        av_channel_layout_default(&out_lay, ch);
        swr_alloc_set_opts2(&swr, &out_lay, AV_SAMPLE_FMT_FLT, sr,
                            &fr->ch_layout, AVSampleFormat(fr->format), sr, 0, nullptr);
        swr_init(swr);
        av_channel_layout_uninit(&out_lay);
      }
      const size_t base = pcm.size();
      pcm.resize(base + size_t(fr->nb_samples) * size_t(ch));
      uint8_t* dst_p[1] = {reinterpret_cast<uint8_t*>(pcm.data() + base)};
      int got = swr_convert(swr, dst_p, fr->nb_samples,
                            const_cast<const uint8_t**>(fr->extended_data), fr->nb_samples);
      pcm.resize(base + size_t(std::max(0, got)) * size_t(ch));
      av_frame_unref(fr);
    }
  };
  while (av_read_frame(in.fmt, pkt) >= 0) {
    if (pkt->stream_index == aidx && avcodec_send_packet(adec, pkt) >= 0) pull();
    av_packet_unref(pkt);
  }
  avcodec_send_packet(adec, nullptr); pull();
  av_frame_free(&fr);
  av_packet_free(&pkt);
  if (swr) swr_free(&swr);
  avcodec_free_context(&adec);
  std::vector<uint8_t> raw(pcm.size() * sizeof(float));
  if (!raw.empty()) std::memcpy(raw.data(), pcm.data(), raw.size());
  return {std::move(raw), sr, ch};
}

std::vector<uint8_t> remux_audio_m4a_ram(const uint8_t* ptr, size_t len) {
  InputCtx in(ptr, len, "");
  int aidx = av_find_best_stream(in.fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (aidx < 0) throw std::runtime_error("no audio stream to remux");
  AVStream* ias = in.fmt->streams[aidx];

  OutputCtx out("mp4");
  AVStream* oas = avformat_new_stream(out.fmt, nullptr);
  avcodec_parameters_copy(oas->codecpar, ias->codecpar);
  oas->codecpar->codec_tag = 0;
  oas->time_base = ias->time_base;

  if (avformat_write_header(out.fmt, nullptr) < 0) {
    throw std::runtime_error("m4a write_header failed");
  }

  AVPacket* pkt = av_packet_alloc();
  while (av_read_frame(in.fmt, pkt) >= 0) {
    if (pkt->stream_index == aidx) {
      av_packet_rescale_ts(pkt, ias->time_base, oas->time_base);
      pkt->stream_index = oas->index;
      pkt->pos = -1;
      av_interleaved_write_frame(out.fmt, pkt);
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  out.finish();
  return std::move(out.state.buf);
}

py::bytes to_bytes(const std::vector<uint8_t>& v) {
  return py::bytes(reinterpret_cast<const char*>(v.data()), v.size());
}

} // namespace

PYBIND11_MODULE(_cca_media, m) {
  av_log_set_level(AV_LOG_QUIET);

  m.def("encode_media", [](py::buffer rgb_buf, size_t num_frames, int height, int width,
                           py::buffer pcm_buf, int sample_rate, int channels, int fps,
                           const std::string& container) {
    auto rb = rgb_buf.request();
    auto pb = pcm_buf.request();
    const uint8_t* rptr = rb.size ? static_cast<const uint8_t*>(rb.ptr) : nullptr;
    const float* pptr = pb.size ? static_cast<const float*>(pb.ptr) : nullptr;
    const size_t n_pcm_frames = (pb.size && channels > 0) ? size_t(pb.size * pb.itemsize) / (sizeof(float) * size_t(channels)) : 0;
    std::vector<uint8_t> out;
    {
      Unlock unlock;
      out = encode_media_ram(rptr, num_frames, height, width, pptr, n_pcm_frames, sample_rate, channels, fps, container);
    }
    return to_bytes(out);
  }, py::arg("rgb"), py::arg("num_frames"), py::arg("height"), py::arg("width"),
     py::arg("pcm"), py::arg("sample_rate") = 48000, py::arg("channels") = 2,
     py::arg("fps") = 6, py::arg("container") = "mp4");

  m.def("transcode_video_mp4", [](py::buffer data, const std::string& in_fmt, int fps_override, double max_secs) {
    auto b = data.request();
    std::vector<uint8_t> out;
    {
      Unlock unlock;
      out = transcode_video_mp4_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize), in_fmt, fps_override, max_secs);
    }
    return to_bytes(out);
  }, py::arg("data"), py::arg("in_fmt") = "", py::arg("fps_override") = 0, py::arg("max_secs") = 0.0);

  m.def("transcode_audio_mp3", [](py::buffer data, const std::string& in_fmt) {
    auto b = data.request();
    std::vector<uint8_t> out;
    {
      Unlock unlock;
      out = transcode_audio_mp3_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize), in_fmt);
    }
    return to_bytes(out);
  }, py::arg("data"), py::arg("in_fmt") = "");

  m.def("decode_audio_f32", [](py::buffer data, const std::string& in_fmt) {
    auto b = data.request();
    std::tuple<std::vector<uint8_t>, int, int> out;
    {
      Unlock unlock;
      out = decode_audio_f32_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize), in_fmt);
    }
    return py::make_tuple(to_bytes(std::get<0>(out)), std::get<1>(out), std::get<2>(out));
  }, py::arg("data"), py::arg("in_fmt") = "");

  m.def("remux_audio_m4a", [](py::buffer data) {
    auto b = data.request();
    std::vector<uint8_t> out;
    {
      Unlock unlock;
      out = remux_audio_m4a_ram(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize));
    }
    return to_bytes(out);
  }, py::arg("data"));
}
