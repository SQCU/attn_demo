// The original container has its own lossless observation. This view
// preserves the packets returned by the demuxer, including bytes that
// never occupied a single contiguous interval in the container.
#pragma once
#include "../ccctok.h"
#include "media_spans.h"
#include <memory>

namespace cca::media {
struct PacketView {
  std::vector<U8> bytes;
  std::vector<ByteSpan> spans;
  U32 seal(U32 parent,U32 tag) {
    const U32 id=U32(spans.size());
    spans.push_back({id?spans.back().hi:0,bytes.size(),parent,tag});
    return id;
  }
  void body(U32 parent,U32 tag,const U8* src,size_t n) {
    if (n) bytes.insert(bytes.end(),src,src+n);
    seal(parent,tag);
  }
  void number(U64 v) {append_varint(v,bytes);}
  void time(int64_t v) {number(zigzag_std_encode(v));}

  explicit PacketView(std::span<const U8> source) {
    InFmt in(source.data(),source.size(),"");
    bytes.reserve(source.size());
    bytes.insert(bytes.end(),{'P','K','0','1'});
    number(in.fmt->nb_streams);
    const U32 root=seal(kNoParent,fourcc('M','U','X',' '));
    for (U32 i=0;i<in.fmt->nb_streams;++i) {
      const auto* stream=in.fmt->streams[i];
      const auto* p=stream->codecpar;
      const char* name=avcodec_get_name(p->codec_id);
      const size_t name_len=std::strlen(name);
      number(i);number(name_len);bytes.insert(bytes.end(),name,name+name_len);
      number(p->codec_tag);time(stream->time_base.num);time(stream->time_base.den);
      number(p->width);number(p->height);number(p->sample_rate);number(p->ch_layout.nb_channels);
      number(p->extradata_size);
      const U32 h=seal(root,fourcc('S','T','R','M'));
      if (p->extradata_size) body(h,fourcc('I','N','I','T'),p->extradata,p->extradata_size);
    }
    auto drop=[](AVPacket* p){av_packet_free(&p);};
    std::unique_ptr<AVPacket,decltype(drop)> pkt(av_packet_alloc(),drop);
    if (!pkt) throw std::bad_alloc();
    int result;
    while ((result=av_read_frame(in.fmt,pkt.get()))>=0) {
      if (pkt->stream_index<0 || U32(pkt->stream_index)>=in.fmt->nb_streams) {
        av_packet_unref(pkt.get());
        continue;
      }
      const auto* p=in.fmt->streams[pkt->stream_index]->codecpar;
      number(pkt->stream_index);time(pkt->dts);time(pkt->pts);time(pkt->duration);
      number(pkt->flags);number(pkt->side_data_elems);number(pkt->size);
      auto e=seal(root,fourcc('T','I','C','K'));
      for (int i=0;i<pkt->side_data_elems;++i) {
        const auto& sd=pkt->side_data[i];
        number(sd.type);number(sd.size);
        body(e,fourcc('S','I','D','E'),sd.data,sd.size);
      }
      body(e,role(p->codec_type,pkt->flags&AV_PKT_FLAG_KEY),pkt->data,pkt->size);
      av_packet_unref(pkt.get());
    }
    if (result!=AVERROR_EOF) throw std::runtime_error("unfinished demux");
  }
};
} // namespace cca::media
