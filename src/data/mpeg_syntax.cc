// SPDX-License-Identifier: LGPL-2.1-or-later
// Bind FFmpeg's MPEG-1/2 Video syntax reader to sparse CCC relations. No
// sample or decoded frame is ever an input to the relation. The inverse
// uses FFmpeg's own H.262 code tables. Coded blocks and motion codes are
// removed, bit for bit, from the retained systems and slice syntax.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "enclosure_order.h"
#include "enclosure_block.h"
#include <cstring>
#include <limits>
#include <string_view>
extern "C" {
#include "libavcodec/avcodec.h"
#include "libavcodec/mpeg12data.h"
#include "libavcodec/mpegaudiodecheader.h"
#include "libavcodec/mpegaudiodata.h"
int ff_mpa_l2_select_table(int,int,int,int);
extern const uint8_t ff_zigzag_direct[64], ff_alternate_vertical_scan[64];
extern const uint16_t ff_mpeg1_vlc_table[113][2], ff_mpeg2_vlc_table[113][2];
extern const int8_t ff_mpeg12_level[111], ff_mpeg12_run[111];
}

namespace py=pybind11;
using namespace enclosure;
namespace {
using View=std::string_view;
constexpr U mv_slots=8;
constexpr U blocks=6;
constexpr U slots=mv_slots+blocks;

struct Bits {
    Bytes data;
    U used=0,pending=0;
    void put(unsigned k,unsigned code) {
        // At most 31 residual bits + 32 incoming bits. Keep low bits only
        // (also for negative signed amplitudes passed as unsigned codes).
        unsigned available=(used&31)+k;
        pending=(pending<<k)|(U(code)&((U(1)<<k)-1));
        used+=k;
        if (available>=32) {
            uint32_t word=uint32_t(pending>>(available-32));
            if constexpr (std::endian::native==std::endian::little) word=__builtin_bswap32(word);
            data.append(reinterpret_cast<const char*>(&word),4);
        }
    }
    void finish() {
        unsigned k=used&31;
        if (!k) return;
        auto word=uint32_t(pending<<(32-k));
        if constexpr (std::endian::native==std::endian::little) word=__builtin_bswap32(word);
        data.append(reinterpret_cast<const char*>(&word),(k+7)/8);
    }
    void copy(View s,U first,U stop) {
        if (first>stop || stop>s.size()*8)
            throw invalid_argument("MPEG syntax span outside input");
        while (stop-first>=32) {
            uint32_t word;
            std::memcpy(&word,s.data()+(first>>3),4);
            if constexpr (std::endian::native==std::endian::little) word=__builtin_bswap32(word);
            unsigned k=32-(first&7);
            put(k,word);
            first+=k;
        }
        while (first<stop) {
            unsigned available=8-(first&7);
            unsigned n=std::min<U>(available,stop-first);
            put(n,uint8_t(s[first>>3])>>(available-n));
            first+=n;
        }
    }
};

// In a program stream retain pack headers, PES headers and other packets.
// Video and audio payloads are separate streams. The PES lengths already
// specify how to put them back. A slice can straddle any number of packets.
struct Streams {
    Bytes mux,video,audio;

    void packets(View input,bool inverse) {
        size_t v=0,a=0;
        auto at=[&](size_t j) {return uint8_t(input.at(j));};
        for (size_t i=0;i<input.size();) {
            if (at(i) || at(i+1) || at(i+2)!=1)
                throw invalid_argument("invalid MPEG program stream start code");
            const int tag=at(i+3);
            size_t stop=i+4;
            if (tag==0xba)
                stop=i+((at(i+4)&0xc0)==0x40 ? 14+(at(i+13)&7) : 12);
            else if (tag!=0xb9) {
                size_t n=(at(i+4)<<8)+at(i+5);
                if (!n) throw invalid_argument("unbounded PES packet");
                stop=i+6+n;
            }
            size_t head=stop;
            bool picture=tag==0xe0, sound=tag==0xc0;
            if (picture || sound) {
                head=i+6;
                if ((at(head)&0xc0)==0x80) head+=3+at(head+2);
                else {
                    while (head<stop && at(head)==0xff) ++head;
                    if ((at(head)&0xc0)==0x40) head+=2;
                    unsigned stamp=at(head)>>4;
                    head+=stamp==2 ? 5 : stamp==3 ? 10 : 1;
                }
            }
            if (head>stop || head>input.size() || (!inverse && stop>input.size()))
                throw invalid_argument("short program stream packet");
            mux.append(input.substr(i,head-i));
            if (head<stop) {
                auto& payload=picture ? video : audio;
                auto& pos=picture ? v : a;
                if (inverse) {
                    if (stop-head>payload.size()-pos) throw invalid_argument("short PES payload");
                    mux.append(payload,pos,stop-head);
                    pos+=stop-head;
                } else payload.append(input.substr(head,stop-head));
            }
            i=inverse ? head : stop;
        }
        if (inverse && (v!=video.size() || a!=audio.size()))
            throw invalid_argument("unused elementary stream tail");
    }
};

int symbol(unsigned run,unsigned magnitude) {
    static const auto index=[] {
        std::array<std::array<int8_t,41>,64> lut;
        for (auto& a:lut) a.fill(-1);
        for (int j=0;j<111;++j) lut[ff_mpeg12_run[j]][ff_mpeg12_level[j]]=j;
        return lut;
    }();
    return magnitude<41 ? index[run][magnitude] : -1;
}

const auto& inverse_scan(int mode) {
    static const auto lut=[]{
        std::array<std::array<uint8_t,64>,2> inverse;
        for (unsigned j=0;j<64;++j) {
            inverse[0][ff_zigzag_direct[j]]=j;
            inverse[1][ff_alternate_vertical_scan[j]]=j;
        }
        return inverse;
    }();
    return lut[(mode&4)!=0];
}

struct Syntax {
    U pictures=0,width=0,height=0,offset=0,last=0,slot=0,macroblock=UINT64_MAX;
    unsigned version=0;
    const uint8_t *packet=nullptr;
    U packet_size=0;
    View es;
    Bits syntax;
    Collector layout,dct,motion,unusual;
    std::exception_ptr error;

    void event(const uint8_t *buf,int first,int stop,int x,int y,int w,int h,
               int chroma,int picture,int n,int mode,const int16_t *levels,
               uint64_t escapes,int mv) {
        if (picture!=3 || chroma!=1 || x<0 || x>=w || y<0 || y>=h)
            throw invalid_argument("expected MPEG-1/2 4:2:0 frame pictures");
        if (n>=0) {
            unsigned v=mode&8 ? 1 : 2;
            if (version && version!=v) throw invalid_argument("changed MPEG syntax");
            version=v;
            mode&=7;
        }
        if (!width) {width=w; height=h;}
        if (width!=U(w) || height!=U(h))
            throw invalid_argument("MPEG picture geometry changed during publication");
        U at=uintptr_t(buf)-uintptr_t(packet);
        if (first<0 || stop<=first || at>packet_size || U(stop)>8*(packet_size-at))
            throw invalid_argument("MPEG syntax outside parser packet");
        U base=(offset+at)*8;
        syntax.copy(es,last,base+first);
        U gap=base+first-last;
        last=base+stop;
        U mb=(pictures*height+y)*width+x;
        if (mb!=macroblock) {slot=0; macroblock=mb;}
        if ((n<0 && slot>=mv_slots) || n>=int(blocks) || mode<=0 || mode>15 ||
            gap>U(INT64_MAX)>>4)
            throw invalid_argument("unsupported MPEG macroblock syntax");
        U ordinal=mb*slots+(n<0 ? slot : mv_slots+n);
        if (!layout.entries.empty() && layout.entries.back().site>=ordinal)
            throw invalid_argument("non-monotone MPEG macroblock address");
        layout.entries.push_back({ordinal,I((gap<<4)|mode)});
        if (n<0) {
            if (mv) motion.entries.push_back({mb*mv_slots+slot,mv});
            ++slot;
            return;
        }
        const auto *scan=mode&4 ? ff_alternate_vertical_scan : ff_zigzag_direct;
        const auto& inverse=inverse_scan(mode);
        const U occupied=block_support(levels);
        U physical=0;
        for (U m=occupied;m;m&=m-1) physical|=U(1)<<scan[std::countr_zero(m)];
        // The parser has already ordered the blocks. Reorder only these 64
        // local slots so the output relation requires no clip-wide sort.
        for (;physical;physical&=physical-1) {
            unsigned local=std::countr_zero(physical),i=inverse[local];
            U where=(mb*blocks+n)*64+local;
            dct.entries.push_back({where,levels[i]});
            if ((escapes>>i)&1) {
                auto before=occupied&((U(1)<<i)-1);
                unsigned start=std::max<unsigned>((mode&3)!=1,std::bit_width(before));
                if (i>=start && symbol(i-start,std::abs(levels[i]))>=0)
                    unusual.entries.push_back({where,1});
            }
        }
    }
};

void av_result(int err) {
    if (err<0) {
        char s[AV_ERROR_MAX_STRING_SIZE]{};
        av_strerror(err,s,sizeof(s));
        throw invalid_argument(Bytes("MPEG video parser: ")+s);
    }
}

struct Parser {
    AVCodecParserContext *parser=av_parser_init(AV_CODEC_ID_MPEG2VIDEO);
    AVCodecContext *ctx=avcodec_alloc_context3(avcodec_find_decoder(AV_CODEC_ID_MPEG2VIDEO));
    AVPacket *packet=av_packet_alloc();
    AVFrame *frame=av_frame_alloc();
    ~Parser() {
        if (parser) av_parser_close(parser);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&ctx);
    }
    void walk(Syntax& data,Bytes& bytes) {
        if (!parser || !ctx || !packet || !frame) throw std::bad_alloc();
        ctx->opaque=&data;
        ctx->thread_count=1;
        ctx->err_recognition=AV_EF_EXPLODE;
        av_result(avcodec_open2(ctx,ctx->codec,nullptr));
        const U length=bytes.size();
        bytes.resize(length+AV_INPUT_BUFFER_PADDING_SIZE,0);
        data.es=View(bytes.data(),length);
        U i=0;
        while (true) {
            uint8_t *p=nullptr;
            int count=0;
            int advanced=av_parser_parse2(parser,ctx,&p,&count,
                reinterpret_cast<const uint8_t*>(bytes.data()+i),
                int(std::min<U>(length-i,INT_MAX)),AV_NOPTS_VALUE,AV_NOPTS_VALUE,i);
            av_result(advanced);
            i+=advanced;
            if (count) {
                if (U(count)>length-data.offset || std::memcmp(p,bytes.data()+data.offset,count))
                    throw invalid_argument("parser changed MPEG packet order");
                av_result(av_new_packet(packet,count));
                std::memcpy(packet->data,p,count);
                data.packet=packet->data;
                data.packet_size=count;
                int result=avcodec_send_packet(ctx,packet);
                if (data.error) std::rethrow_exception(data.error);
                av_result(result);
                while ((result=avcodec_receive_frame(ctx,frame))>=0) av_frame_unref(frame);
                if (result!=AVERROR(EAGAIN) && result!=AVERROR_EOF) av_result(result);
                av_packet_unref(packet);
                data.offset+=count;
                ++data.pictures;
            } else if (!advanced) break;
        }
        if (data.offset!=length || !data.width || !data.version)
            throw invalid_argument("expected a complete MPEG-1/2 video stream");
        data.syntax.copy(data.es,data.last,length*8);
    }
};
} // namespace

extern "C" void ccc_mpeg_syntax(void *ptr,const uint8_t *buf,int first,int stop,
    int x,int y,int width,int height,int chroma,int picture,int block,int mode,
    const int16_t *levels,uint64_t escapes,int mv) {
    if (!ptr) return;
    auto& data=*static_cast<Syntax*>(ptr);
    if (data.error) return;
    try {
        data.event(buf,first,stop,x,y,width,height,chroma,picture,block,mode,levels,escapes,mv);
    } catch (...) {data.error=std::current_exception();}
}

namespace {
// Re-spell a native motion differential and block without sample-domain
// reconstruction, quantization, motion estimation or an encoder search.
void write_motion(Bits& bits,unsigned f,int val) {
    int magnitude=std::abs(val);
    unsigned shift=f-1;
    unsigned code=magnitude ? 1+((magnitude-1)>>shift) : 0;
    if (code>16) throw invalid_argument("MPEG motion differential outside f_code");
    auto p=ff_mpeg12_mbMotionVectorTable[code];
    bits.put(p[1],p[0]);
    if (code) {
        bits.put(1,val<0);
        bits.put(shift,magnitude-1);
    }
}

void write_block(Bits& bits,int mode,int n,const int *values,U present,U escapes,bool mpeg1) {
    int selector=mode&3;
    if (!selector || mode>7 || (mpeg1 && mode>2)) throw invalid_argument("MPEG transform mode");
    const auto *codes=selector==3 ? ff_mpeg2_vlc_table : ff_mpeg1_vlc_table;
    auto vlc=[&](int j) {bits.put(codes[j][1],codes[j][0]);};
    int previous=-1;
    if (selector!=1) {
        int diff=values[0];
        unsigned k=std::bit_width(unsigned(std::abs(diff)));
        if (k>11) throw invalid_argument("MPEG DC differential out of range");
        if (n<4) bits.put(ff_mpeg12_vlc_dc_lum_bits[k],ff_mpeg12_vlc_dc_lum_code[k]);
        else bits.put(ff_mpeg12_vlc_dc_chroma_bits[k],ff_mpeg12_vlc_dc_chroma_code[k]);
        bits.put(k,diff-(diff<0));
        previous=0;
    } else if (std::abs(values[0])==1 && !(escapes&1)) {
        bits.put(2,2|(values[0]<0));
        previous=0;
    }
    if (previous==0) present&=~U(1);
    for (;present;present&=present-1) {
        int i=std::countr_zero(present),v=values[i];
        int run=i-previous-1;
        int code=symbol(run,std::abs(v));
        if (code>=0 && !((escapes>>i)&1)) {
            vlc(code);
            bits.put(1,v<0);
        } else {
            vlc(111);
            bits.put(6,run);
            if (mpeg1) {
                if (std::abs(v)>255) throw invalid_argument("invalid MPEG-1 escape level");
                if (std::abs(v)>=128) bits.put(8,v<0 ? 128 : 0);
                bits.put(8,v);
            } else bits.put(12,v);
        }
        previous=i;
    }
    if (previous<0) throw invalid_argument("empty inter block");
    vlc(112);
}

struct Sparse {
    const List& rows;
    size_t next=0;
    int read(U site,I lo,I hi) {
        if (next==rows.size() || rows[next].site!=site) return 0;
        I v=rows[next++].value;
        if (v<lo || v>hi) throw invalid_argument("invalid syntax operand");
        return int(v);
    }
    bool done() const {return next==rows.size();}
};

using Layout=std::array<U,8>;
struct Film {
    Layout shape;
    Bytes mux,audio,syntax;
    Sections rows;
};

Film parse(const Bytes& input) {
    Streams s;
    if (input.starts_with(View("\0\0\1\xba",4))) s.packets(input,false);
    else s.video=input;
    Syntax t;
    // The compressed payload bounds the number of coded AC symbols by
    // its bit count. Reserve by actual input bytes, never by frame volume.
    t.dct.entries.reserve(s.video.size());
    Parser parser;
    parser.walk(t,s.video);
    t.syntax.finish();
    Layout h{t.pictures,t.height,t.width,t.syntax.used,s.mux.size(),s.audio.size(),t.offset,t.version};
    return {h,std::move(s.mux),std::move(s.audio),std::move(t.syntax.data),
            {t.layout.finish(),t.motion.finish(),t.dct.finish(),t.unusual.finish()}};
}

Bytes restore(const Layout& h,Bytes mux,Bytes audio,const Bytes& syntax,const Sections& rows) {
    if (rows.size()!=4 || mux.size()!=h[4] || audio.size()!=h[5] ||
        (h[7]!=1 && h[7]!=2) || h[3]/8+bool(h[3]%8)!=syntax.size())
        throw invalid_argument("inconsistent MPEG description");
    Sparse mv{rows[1]->entries},dct{rows[2]->entries},extra{rows[3]->entries};
    Bits video;
    video.data.reserve(mux.size()+syntax.size()+dct.rows.size());
    U used=0;
    for (auto [site,value]:rows[0]->entries) {
        if (value<=0 || !(value&15)) throw invalid_argument("invalid syntax action");
        U mb=site/slots,slot=site%slots;
        if (mb>=h[0]*h[1]*h[2]) throw invalid_argument("invalid macroblock");
        auto mode=int(value&15);
        U gap=U(value)>>4;
        if (gap>h[3]-used) throw invalid_argument("syntax gap outside bit string");
        video.copy(syntax,used,used+gap);
        used+=gap;
        if (slot<mv_slots) {
            write_motion(video,mode,mv.read(mb*mv_slots+slot,-262144,262144));
        } else {
            int block=slot-mv_slots;
            U start=(mb*blocks+block)*64;
            const auto& inverse=inverse_scan(mode);
            int values[64];
            values[0]=0;
            U present=0,escapes=0;
            while (!dct.done() && dct.rows[dct.next].site<start+64) {
                U coord=dct.rows[dct.next].site;
                if (coord<start) throw invalid_argument("unplaced transform coefficient");
                unsigned i=inverse[coord-start];
                values[i]=dct.read(coord,-2048,2047);
                if (values[i]) present|=U(1)<<i;
                if (extra.read(coord,1,1)) escapes|=U(1)<<i;
            }
            write_block(video,mode,block,values,present,escapes,h[7]==1);
        }
    }
    if (!mv.done() || !dct.done() || !extra.done()) throw invalid_argument("unused MPEG operands");
    video.copy(syntax,used,h[3]);
    video.finish();
    if (video.used%8 || video.data.size()!=h[6])
        throw invalid_argument("coded fields disagree with original packet boundaries");
    if (mux.empty()) return std::move(video.data);
    Streams streams{{},std::move(video.data),std::move(audio)};
    streams.packets(mux,true);
    return std::move(streams.mux);
}
} // namespace

#include "mpeg_layer2.h"

PYBIND11_MODULE(_mpeg_syntax,m) {
    py::module_::import("_enclosure");
    bind_layer2(m);
    m.def("fields",[](const Bytes& s) {
        Film r;
        {py::gil_scoped_release unlock; r=parse(s);}
        return py::make_tuple(r.shape,py::bytes(r.mux),py::bytes(r.audio),
                              py::bytes(r.syntax),r.rows);
    });
    m.def("restore",[](const Layout& h,const Bytes& mux,const Bytes& audio,
                       const Bytes& syntax,const Sections& rows) {
        Bytes out;
        {py::gil_scoped_release unlock; out=restore(h,mux,audio,syntax,rows);}
        return py::bytes(out);
    });
}
