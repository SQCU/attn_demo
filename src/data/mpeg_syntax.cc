// SPDX-License-Identifier: LGPL-2.1-or-later
// Bind FFmpeg's MPEG-1/2 Video syntax reader to sparse CCC relations. No
// sample or decoded frame is ever an input to the relation. The inverse
// uses FFmpeg's own H.262 code tables. Coded blocks and motion codes are
// removed, bit for bit, from the retained systems and slice syntax.
#ifdef CCC_NATIVE
#include "enclosure_declaration.h"
#else
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py=pybind11;
#endif
#include "enclosure_frequency.h"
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

using namespace enclosure;
namespace {
using View=std::string_view;
constexpr U mv_slots=8;
constexpr U blocks=6;
constexpr U slots=mv_slots+blocks;

struct Bits {
    Bytes data;
    U used=0,pending=0;
    [[gnu::noinline]] void extend(size_t at) {
        data.resize(at+16384);
    }
    // Each syntax word has 1..32 significant bits. Combine it with the
    // at most seven uncommitted bits, then replace the partial byte and
    // the following bytes in one store. Only the occupied prefix escapes.
    [[gnu::always_inline]] void prefix(unsigned k,U code) {
        size_t at=used>>3;
        if (at+8>data.size()) extend(at);
        pending=(pending<<k)|code;
        U bits=pending<<(64-(used&7)-k);
        if constexpr (std::endian::native==std::endian::little) bits=__builtin_bswap64(bits);
        std::memcpy(data.data()+at,&bits,8);
        used+=k;
    }
    void put(unsigned k,unsigned code) {
        if (k) prefix(k,code&((U(1)<<k)-1));
    }
    void finish() {
        data.resize((used+7)>>3);
    }
    void copy(View s,U first,U stop) {
        if (first>stop || stop>s.size()*8)
            throw invalid_argument("MPEG syntax span outside input");
        if (first==stop) return;
        if (stop-first<=25 && (first>>3)+4<=s.size()) {
            uint32_t word;
            std::memcpy(&word,s.data()+(first>>3),4);
            if constexpr (std::endian::native==std::endian::little) word=__builtin_bswap32(word);
            put(unsigned(stop-first),word>>(32-(first&7)-unsigned(stop-first)));
            return;
        }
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

struct Codes {
    // Nonzero means this run/level has a non-escape spelling. Low five
    // bits give the width including the sign. Leave a gap for that sign.
    uint32_t item[41][64]{};
    explicit Codes(const uint16_t (*codes)[2]) {
        for (int j=0;j<111;++j)
            item[ff_mpeg12_level[j]][ff_mpeg12_run[j]]=
                (uint32_t(codes[j][0])<<6)|(codes[j][1]+1);
    }
    unsigned operator()(unsigned run,unsigned magnitude) const {
        return magnitude<41 ? item[magnitude][run] : 0;
    }
};
const Codes& symbols(unsigned which) {
    static const Codes lut[]={Codes(ff_mpeg1_vlc_table),Codes(ff_mpeg2_vlc_table)};
    return lut[which];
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
    // event() certifies strictly increasing actions. Motion is an ordered
    // subsequence, and overrides iterate increasing bits of each block.
    Rows layout=std::make_shared<Relation>(),motion=std::make_shared<Relation>(),
         unusual=std::make_shared<Relation>();
    FrequencyWriter dct;
    explicit Syntax(const Plane& suffix):dct(suffix) {}
    std::exception_ptr error;

    void event(const uint8_t *buf,int first,int stop,int x,int y,int w,int h,
               int chroma,int picture,int n,int mode,const int16_t *levels,
               uint64_t occupied,uint64_t escapes,int mv) {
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
        if (!layout->entries.empty() && layout->entries.back().site>=ordinal)
            throw invalid_argument("non-monotone MPEG macroblock address");
        layout->entries.push_back({ordinal,I((gap<<4)|mode)});
        if (n<0) {
            if (mv) motion->entries.push_back({mb*mv_slots+slot,mv});
            ++slot;
            return;
        }
        // Positions and levels are already physical. Omit a complete
        // scan permutation on the ordinary path. Only escapes need the
        // run length in the source scan to decide on a spelling override.
        U block=mb*blocks+n;
        dct.put(block,occupied,[&](unsigned x){return levels[x];});
        if (!escapes) return;
        const auto *scan=mode&4 ? ff_alternate_vertical_scan : ff_zigzag_direct;
        U explicit_sites=0;
        unsigned first_ac=(mode&3)!=1;
        for (U m=escapes;m;m&=m-1) {
            unsigned i=std::countr_zero(m);
            unsigned x=scan[i];
            if (i<first_ac || !(occupied&(U(1)<<x))) continue;
            unsigned start=i;
            while (start>first_ac && !(occupied&(U(1)<<scan[start-1]))) --start;
            if (symbols(0)(i-start,std::abs(levels[x]))) explicit_sites|=U(1)<<x;
        }
        for (U m=explicit_sites;m;m&=m-1)
            unusual->entries.emplace_back(block*64+std::countr_zero(m),1);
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
                if (U(count)>length-data.offset ||
                    (p!=reinterpret_cast<const uint8_t*>(bytes.data()+data.offset) &&
                     std::memcmp(p,bytes.data()+data.offset,count)))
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
    const int16_t *levels,uint64_t occupied,uint64_t escapes,int mv) {
    if (!ptr) return;
    auto& data=*static_cast<Syntax*>(ptr);
    if (data.error) return;
    try {
        data.event(buf,first,stop,x,y,width,height,chroma,picture,block,mode,
                   levels,occupied,escapes,mv);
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
    if (code) bits.put(p[1]+1+shift,((p[0]*2u+(val<0))<<shift)|((magnitude-1)&((1u<<shift)-1)));
    else bits.put(p[1],p[0]);
}

void write_block(Bits& bits,int mode,int n,const int *values,U present,U escapes,bool mpeg1) {
    int selector=mode&3;
    if (!selector || mode>7 || (mpeg1 && mode>2)) throw invalid_argument("MPEG transform mode");
    const auto *codes=selector==3 ? ff_mpeg2_vlc_table : ff_mpeg1_vlc_table;
    const auto& spell=symbols(selector==3);
    auto vlc=[&](int j) {bits.put(codes[j][1],codes[j][0]);};
    int previous=-1;
    if (selector!=1) {
        int diff=values[0];
        unsigned k=std::bit_width(unsigned(std::abs(diff)));
        if (k>11) throw invalid_argument("MPEG DC differential out of range");
        auto len=n<4 ? ff_mpeg12_vlc_dc_lum_bits[k] : ff_mpeg12_vlc_dc_chroma_bits[k];
        auto prefix=n<4 ? ff_mpeg12_vlc_dc_lum_code[k] : ff_mpeg12_vlc_dc_chroma_code[k];
        bits.put(len+k,(unsigned(prefix)<<k)|((diff-(diff<0))&((1u<<k)-1)));
        previous=0;
    } else if (std::abs(values[0])==1 && !(escapes&1)) {
        bits.put(2,2|(values[0]<0));
        previous=0;
    }
    if (previous==0) present&=~U(1);
    for (;present;present&=present-1) {
        int i=std::countr_zero(present),v=values[i];
        int run=i-previous-1;
        unsigned code=spell(run,std::abs(v));
        if (code && !((escapes>>i)&1)) {
            bits.prefix(code&31,(code>>5)|(v<0));
        } else {
            unsigned escape=(unsigned(codes[111][0])<<6)|run;
            if (mpeg1) {
                bits.put(codes[111][1]+6,escape);
                if (std::abs(v)>255) throw invalid_argument("invalid MPEG-1 escape level");
                if (std::abs(v)>=128) bits.put(8,v<0 ? 128 : 0);
                bits.put(8,v);
            } else bits.put(codes[111][1]+18,(escape<<12)|(v&4095));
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
    Rows action,motion;
    Sections dct;
    Rows overrides;
};

Film parse(View input,const Plane& suffix) {
    Streams s;
    if (input.starts_with(View("\0\0\1\xba",4))) s.packets(input,false);
    else s.video=input;
    Syntax t(suffix);
    // Reserve against actual compressed bytes. The vectors can grow
    // independently on particularly rich or skewed inputs.
    for (unsigned j=0;j<FrequencyMap::bands;++j)
        t.dct.columns[j]->entries.reserve(s.video.size()*(t.dct.width[j]+8)/80);
    t.layout->entries.reserve(s.video.size()/6);
    t.motion->entries.reserve(s.video.size()/64);
    t.syntax.data.reserve(s.video.size()/16);
    Parser parser;
    parser.walk(t,s.video);
    t.syntax.finish();
    Layout h{t.pictures,t.height,t.width,t.syntax.used,s.mux.size(),s.audio.size(),t.offset,t.version};
    return {h,std::move(s.mux),std::move(s.audio),std::move(t.syntax.data),
            t.layout,t.motion,std::move(t.dct.columns),t.unusual};
}

Bytes restore(const Layout& h,Bytes mux,Bytes audio,const Bytes& syntax,const Rows& action,
              const Rows& motion,const Sections& columns,const Rows& overrides,const Plane& suffix) {
    if (mux.size()!=h[4] || audio.size()!=h[5] ||
        (h[7]!=1 && h[7]!=2) || h[3]/8+bool(h[3]%8)!=syntax.size())
        throw invalid_argument("inconsistent MPEG description");
    Sparse mv{motion->entries},extra{overrides->entries};
    FrequencyReader dct(suffix,columns);
    Bits video;
    video.data.reserve(mux.size()+syntax.size()+dct.count);
    U used=0;
    for (auto [site,value]:action->entries) {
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
            dct.block(start/64,[&](unsigned x,I v) {
                if (v< -2048 || v>2047) throw invalid_argument("invalid syntax operand");
                unsigned i=inverse[x];
                values[i]=int(v);
                if (v) present|=U(1)<<i;
            });
            while (!extra.done() && extra.rows[extra.next].site<start+64) {
                U coord=extra.rows[extra.next].site;
                if (coord<start || !((present>>inverse[coord-start])&1))
                    throw invalid_argument("unplaced MPEG escape");
                if (extra.read(coord,1,1)) escapes|=U(1)<<inverse[coord-start];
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

#ifdef CCC_NATIVE
Parsed enclosure::mpeg_publication(View input) {
    auto film=parse(input,frequency_plane());
    auto [n,y,x,bits,pack,sound,extent,version]=film.shape;
    Axes grid{Axis::fixed("picture",n),Axis::fixed("mb_y",y),Axis::fixed("mb_x",x)};
    auto extend=[](Axes a,Axis b) {a.push_back(std::move(b));return a;};
    Axes spectral=extend(grid,Axis::fixed("block",6));
    for (auto a:frequencies()) spectral.push_back(a);
    std::vector<Product> roots{
        {version==2?"H262":"MPEG1",extend(grid,Axis::fixed("slot",14)),1,{"syntax"},INT64_MAX,0,1},
        {"MV",extend(grid,Axis::fixed("slot",8)),1,{"difference"},262144,262144,1,0,{0}},
        {"DCT",spectral,1,{"level"},2047,2048,1,0,{0}},
        {"escape",spectral,1,{"explicit"},1,0,1,0,{0}}};
    Bytes header;
    for (auto value:film.shape) header+=le(value,8);
    Headers layout{std::move(header)};
    Sections rows;
    auto octets=[&](Bytes name,const Bytes& b) {
        if (b.empty()) return;
        roots.push_back(Product::octets(std::move(name),b.size()));
        rows.push_back(byte_source(octet_view(b),0,{}));
    };
    octets("pack",film.mux);
    octets("syntax",film.syntax);
    const Sections empty;
    Layer2 audio(film.audio,empty,false);
    MPADecodeHeader h{};
    if (sound>=4 && layer2_header(h,audio.read(32))) {
        audio.pos=0;
        audio.transfer(sound);
        layout.push_back(le(audio.frames,8)+le(audio.output.used,8));
        auto time=Axis::fixed("audio_frame",audio.frames);
        auto band=Axis::fixed("subband",32),lane=Axis::fixed("lane",2);
        Axes axes{time,band,lane};
        U first=roots.size();
        octets("audio-syntax",audio.output.data);
        roots.push_back({"allocation",axes,1,{"code"},15,0,1,0,{first}});
        roots.push_back({"reuse",axes,1,{"code"},3,0,1,0,{first+1}});
        roots.push_back({"scale",extend(axes,Axis::fixed("part",3)),1,{"index"},63,0,1,0,{first+2}});
        Axes triples{time,Axis::fixed("group",12),band,lane,Axis::fixed("digit",3)};
        roots.push_back({"MP2",triples,1,{"centered"},32768,32767,1,0,{first+3}});
        for (auto& field:audio.values) rows.push_back(field.finish());
    } else octets("audio-pes",film.audio);
    Parsed doc("mpeg",std::move(layout),std::move(roots));
    doc.assign(0,film.action);
    doc.assign(1,film.motion);
    doc.assign(2,std::move(film.dct));
    // Explicit VLC escapes arrive as physical coefficient ordinals.
    // The parser has already partitioned the DCT values themselves.
    doc.assign(3,doc.plane(3).gather(film.overrides));
    for (size_t i=0;i<rows.size();++i) doc.assign(i+4,rows[i]);
    return doc;
}
Bytes enclosure::mpeg_source(const Parsed& doc) {
    Layout h;
    for (size_t i=0;i<h.size();++i) h[i]=word(doc.layout(0),8*i,8);
    U root=4;
    auto field=[&](U n) {return n?doc.octets(root++,n):Bytes{};};
    auto mux=field(h[4]);
    auto syntax=field(h[3]/8+bool(h[3]%8));
    Bytes sound;
    if (doc.layout_size==2) {
        U frames=word(doc.layout(1),0,8),bits=word(doc.layout(1),8,8);
        auto side=field(bits/8+bool(bits%8));
        Sections values;
        for (unsigned i=0;i<4;++i) values.push_back(doc.column(root++));
        Layer2 writer(side,values,true);
        writer.transfer(h[5]);
        if (writer.frames!=frames || writer.pos!=bits)
            throw invalid_argument("inconsistent MP2 parameters");
        sound=std::move(writer.output.data);
    } else sound=field(h[5]);
    if (root!=doc.chart.roots.size()) throw invalid_argument("extra MPEG fields");
    return restore(h,std::move(mux),std::move(sound),syntax,doc.column(0),doc.column(1),
                   doc.columns(2),doc.plane(3).scatter(doc.columns(3)),frequency_plane());
}
#else
PYBIND11_MODULE(_mpeg_syntax,m) {
    py::module_::import("_enclosure");
    bind_layer2(m);
    m.def("fields",[](py::buffer s,const Plane& suffix) {
        auto b=s.request();
        if (b.ndim!=1 || b.itemsize!=1 || b.strides[0]!=1)
            throw invalid_argument("expected a contiguous MPEG buffer");
        Film r;
        {py::gil_scoped_release unlock;
         r=parse({static_cast<const char*>(b.ptr),size_t(b.size)},suffix);}
        py::list rows;
        rows.append(r.action);
        rows.append(r.motion);
        rows.append(r.dct);
        rows.append(r.overrides);
        return py::make_tuple(r.shape,py::bytes(r.mux),py::bytes(r.audio),
                              py::bytes(r.syntax),rows);
    });
    m.def("restore",[](const Layout& h,const Bytes& mux,const Bytes& audio,
                       const Bytes& syntax,const Rows& action,const Rows& motion,
                       const Sections& dct,const Rows& overrides,const Plane& suffix) {
        Bytes out;
        {py::gil_scoped_release unlock; out=restore(h,mux,audio,syntax,action,motion,dct,overrides,suffix);}
        return py::bytes(out);
    });
}

#endif
