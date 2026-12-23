// Cold publication from verified v3 raster ranges or archived CHP1 and
// window acquisitions. No catalog parser or image library in the ID reader.
#import <Foundation/Foundation.h>
#include "ccc_files.h"
#include "ccc_producer.h"
#include "ccc_integrity.h"
#include <iomanip>
#include <png.h>
#include <iostream>

namespace fs=std::filesystem;
using namespace ccc;
namespace {
using files::Map;
// Export a transportable, regularly spaced panel from one publication.
// Byte intervals and closure charts come from Catalog. Rebase locations
// only, preserving the declared format, extents, split and every byte.
void panel(View kind,const fs::path& manifest,const fs::path& blob,const fs::path& out,U count) {
    files::Ranges inputs(manifest,blob,kind);
    if (!count || count>inputs.size() || !fs::create_directories(out))
        throw std::invalid_argument("expected a nonempty subset and fresh destination");
    std::ofstream table(out/"manifest.tsv"),raw(out/"source.bin",std::ios::binary);
    U i=0,selected=0;
    read_manifest(manifest,[&](const Columns& row) {
        auto j=i++;
        if (selected==count || j!=U(__uint128_t(selected)*inputs.size()/count)) return;
        if (!selected) {
            table<<"physical_offset\torigin_ordinal";
            for (auto key:row.names) if (key!="physical_offset" && key!="origin_ordinal") table<<'\t'<<key;
            table<<'\n';
        }
        auto bytes=inputs[j];
        const auto& m=inputs.index.items[j];
        if (!m.hash.empty() && digest(bytes.data(),bytes.size())!=m.hash)
            throw std::invalid_argument("source identity changed for "+m.name);
        table<<raw.tellp()<<'\t'<<m.ordinal;
        for (auto key:row.names) if (key!="physical_offset" && key!="origin_ordinal") {
            auto field=row(key);
            if (key=="chart" && !field.empty()) {
                auto chart=std::to_string(j)+".tsv";
                fs::copy_file(manifest.parent_path()/field,out/chart);
                table<<'\t'<<chart;
            } else table<<'\t'<<field;
        }
        table<<'\n';
        raw.write(bytes.data(),bytes.size());
        ++selected;
    });
    if (selected!=count || !raw.flush() || !table.flush()) throw std::runtime_error("incomplete panel");
    std::cout<<kind<<" "<<selected<<" of "<<inputs.size()<<" source bytes "<<raw.tellp()<<'\n';
}
NSDictionary* metadata(const fs::path& path) {
    NSData* b=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!b) throw std::runtime_error("missing "+path.string());
    NSDictionary* fields=[NSJSONSerialization JSONObjectWithData:b options:0 error:nullptr];
    if (![fields isKindOfClass:[NSDictionary class]]) throw std::invalid_argument("expected an object");
    return fields;
}
Bytes text(NSString* s) {
    if (![s isKindOfClass:[NSString class]]) throw std::invalid_argument("missing name");
    return s.UTF8String;
}
U number(NSNumber* n) {
    if (![n isKindOfClass:[NSNumber class]]) throw std::invalid_argument("missing number");
    return n.unsignedLongLongValue;
}
void require_blob(NSDictionary* descriptor,const fs::path& path,const Map& m) {
    for (NSDictionary* b in descriptor[@"blobs"])
        if (text(b[@"name"])==path.filename().string()) {
            if (number(b[@"byte_length"])!=m.size || text(b[@"sha256"])!=digest(m.p,m.size))
                throw std::invalid_argument("different immutable blob");
            return;
        }
    throw std::invalid_argument("unknown immutable blob");
}
void provenance(const fs::path& out,NSDictionary* descriptor) {
    fs::create_directories(out);
    std::ofstream f(out/"identity.tsv");
    f<<"identity\tdigest\n"<<text(descriptor[@"identity"])<<'\t'<<text(descriptor[@"digest"])<<'\n';
}
struct Block {
    U index,offset,bytes,height,width,raw;
    Bytes hash,decoded,full_hash;
    U bits=8,native=0;
};

struct Input {
    View bytes;
    static void pull(png_struct* png,png_bytep out,png_size_t n) {
        auto& v=static_cast<Input*>(png_get_io_ptr(png))->bytes;
        if (n>v.size()) png_error(png,"short input");
        std::memcpy(out,v.data(),n);
        v.remove_prefix(n);
    }
};
void image(const Block& b,View src,char* out) {
    Input input{src};
    std::vector<png_bytep> rows(b.height);
    for (U i=0;i<b.height;++i) rows[i]=reinterpret_cast<png_bytep>(out+3*i*b.width*(b.bits/8));
    auto png=png_create_read_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    if (!png) throw std::bad_alloc();
    auto info=png_create_info_struct(png);
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png,&info,nullptr);
        throw std::invalid_argument("invalid PNG member");
    }
    png_set_read_fn(png,&input,Input::pull);
    png_read_info(png,info);
    if (png_get_image_width(png,info)!=b.width || png_get_image_height(png,info)!=b.height ||
        png_get_color_type(png,info)!=PNG_COLOR_TYPE_RGB || png_get_bit_depth(png,info)!=b.bits ||
        png_get_rowbytes(png,info)!=3*b.width*(b.bits/8))
        png_error(png,"unexpected RGB layout");
    png_read_image(png,rows.data());
    png_read_end(png,info);
    png_destroy_read_struct(&png,&info,nullptr);
}

// Signature, chunk boundaries and the prerequisite chain of a single
// IDAT stream. CRC and length octets are physical data in this view.
void png_spans(const fs::path& file,View src) {
    std::ofstream chart(file);
    chart<<"signature\t0\t8\n";
    U prev=1,ordinal=1;
    for (U first=8;first<src.size();++ordinal) {
        if (src.size()-first<12) throw std::invalid_argument("short PNG chunk");
        U n=0;
        for (U i=0;i<4;++i) n=256*n+uint8_t(src[first+i]);
        auto type=src.substr(first+4,4);
        U stop=first+12+n;
        if (stop>src.size()) throw std::invalid_argument("invalid PNG chunk extent");
        chart<<type<<'\t'<<first<<'\t'<<stop<<'\t'<<(ordinal==1?0:type=="IDAT"?prev:1)<<'\n';
        if (type=="IDAT") prev=ordinal;
        first=stop;
    }
    if (!chart.flush()) throw std::runtime_error("cannot save PNG chart");
}

void raster(const fs::path& source,const fs::path& out,U jobs) {
    auto descriptor=metadata(source/"dataset_descriptor.json");
    Map catalog(source/"raster_catalog.json"),input(source/"raster_payload.bin");
    require_blob(descriptor,source/"raster_catalog.json",catalog);
    require_blob(descriptor,source/"raster_payload.bin",input);
    auto data=metadata(source/"raster_catalog.json");
    if (text(data[@"dataset_identity"])!=text(descriptor[@"identity"]) ||
        text(data[@"format"])!="attn_demo_immutable_raster_catalog_v3")
        throw std::invalid_argument("unexpected v3 catalog");
    provenance(out,descriptor);
    fs::create_directories(out/"spans");
    std::vector<Block> items;
    U total=0,full=0;
    for (NSDictionary* member in data[@"members"]) {
        NSDictionary* e=data[@"encodings"][number(member[@"encoding_ordinal"])];
        if (text(e[@"image_format"])!="PNG" || text(e[@"image_mode"])!="RGB" ||
            number(e[@"runtime_scalar_count"])!=3 || number(member[@"ordinal"])!=items.size())
            throw std::invalid_argument("need RGB members in ordinal order");
        Block b{items.size(),number(member[@"byte_offset"]),number(member[@"byte_length"]),
                number(member[@"height"]),number(member[@"width"]),total,text(member[@"sha256"])};
        b.bits=uint8_t(input.part(b.offset,25)[24]);
        if (b.bits!=8 && b.bits!=16) throw std::invalid_argument("expected RGB8 or RGB16");
        b.native=full;
        if (b.bits==16) full+=6*b.height*b.width;
        total+=3*b.height*b.width;
        items.push_back(std::move(b));
    }
    Map pixels(out/"image.bin",total);
    std::optional<Map> native;
    if (full) native.emplace(out/"full.bin",full);
    files::visit(jobs,items.size(),[&](size_t j) {
        auto& b=items[j];
        auto file=input.part(b.offset,b.bytes);
        if (digest(file.data(),file.size())!=b.hash) throw std::invalid_argument("source hash");
        if (b.bits==16) {
            auto* destination=native->p+b.native;
            image(b,file,destination);
            b.full_hash=digest(destination,6*b.width*b.height);
            // Retain the historical uint8 presentation independently.
            for (U k=0;k<3*b.width*b.height;++k) pixels.p[b.raw+k]=destination[2*k];
        } else image(b,file,pixels.p+b.raw);
        b.decoded=digest(pixels.p+b.raw,3*b.width*b.height);
        png_spans(out/"spans"/(std::to_string(j)+".tsv"),file);
    });
    std::ofstream png(out/"png.tsv"),rgb(out/"image.tsv");
    png<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tchart\n";
    rgb<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\twidth\theight\n";
    std::ofstream wide;
    if (full) {
        wide.open(out/"full.tsv");
        wide<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\twidth\theight\tbits\n";
    }
    for (auto& b:items) {
        if (b.bits==16)
            wide<<b.index<<'\t'<<b.native<<'\t'<<6*b.height*b.width<<'\t'<<b.full_hash<<'\t'
                <<b.width<<'\t'<<b.height<<"\t16\n";
        png<<b.index<<'\t'<<b.offset<<'\t'<<b.bytes<<'\t'<<b.hash<<"\tspans/"<<b.index<<".tsv\n";
        rgb<<b.index<<'\t'<<b.raw<<'\t'<<3*b.height*b.width<<'\t'<<b.decoded<<'\t'
           <<b.width<<'\t'<<b.height<<'\n';
    }
    std::cout<<text(descriptor[@"identity"])<<" files "<<items.size()<<" PNG "<<input.size<<" RGB8 "<<total<<" RGB16 "<<full<<'\n';
}

// Rejoin the *original* observation windows with the parameter tables
// by their archived digests. Do not use the previous GPT token blob.
void observations(const fs::path& source,const fs::path& windows,const fs::path& out) {
    auto descriptor=metadata(source/"dataset_descriptor.json");
    Map catalog(source/"catalog.json"),atoms(source/"descriptions.bin");
    require_blob(descriptor,source/"catalog.json",catalog);
    require_blob(descriptor,source/"descriptions.bin",atoms);
    auto data=metadata(source/"catalog.json");
    provenance(out,descriptor);
    std::ofstream f(out/"acquisitions.tsv"),raw(out/"acquisitions.bin",std::ios::binary);
    // These two manifests are projections of the same immutable ranges.
    // The old window chart stays replayable. The new audio declaration
    // comes from scripts/acquire_chirplet_media_windows.sh at e4b63639.
    std::ofstream wave(out/"sound.tsv"),motion(out/"motion.tsv"),atoms_index(out/"atoms.tsv");
    wave<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tkind\tchannels\tbits\trate\tsplit\n";
    motion<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tkind\twidth\theight\tframes\tfps\tsplit\n";
    atoms_index<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tkind\ttemporal_rank\tpresentation_law\tsplit\n";
    std::ofstream audio(out/"f32.tsv");
    // Two contiguous 4096-frame stereo binary32 windows from the archive.
    audio<<"window\t0\t32768\nwindow\t32768\t65536\t0\n";
    f<<"file\tphysical_bytes\tsource_sha256\tkind\tchart\twidth\theight\tframes\tfps\t"
       "temporal_rank\tpresentation_law\tsplit\n";
    U count=0;
    for (NSDictionary* m in data[@"members"]) {
        auto kind=text(m[@"source"]);
        auto split=text(m[@"split"]);
        auto name=std::to_string(number(m[@"anchor_ordinal"]));
        auto table=atoms.part(number(m[@"description_offset"]),number(m[@"description_bytes"]));
        auto hash=digest(table.data(),table.size());
        if (hash!=text(m[@"description_sha256"])) throw std::invalid_argument("CHP1 digest");
        f<<number(m[@"ordinal"])<<".chp\t"<<table.size()<<'\t'<<hash<<"\tchp\t\t\t\t\t\t"
         <<number(m[@"temporal_rank"])<<'\t'<<(kind=="still")<<'\t'<<split<<'\n';
        atoms_index<<number(m[@"ordinal"])<<".chp\t"<<raw.tellp()<<'\t'<<table.size()<<'\t'<<hash
                   <<"\tchp\t"<<number(m[@"temporal_rank"])<<'\t'<<(kind=="still")<<'\t'<<split<<'\n';
        raw.write(table.data(),table.size());
        ++count;
        if (kind=="still" || number(m[@"window_part"])!=0) continue;
        bool video=kind=="motion";
        auto file=kind+"_"+name+(video?".rgb24":".f32");
        Map bytes(windows/file);
        auto expected=text(m[@"source_window_sha256"]);
        if (digest(bytes.p,bytes.size)!=expected || bytes.size!=(video?8*54*96*3:2*4096*2*4))
            throw std::invalid_argument("window identity");
        f<<file<<'\t'<<bytes.size<<'\t'<<expected
         <<(video?"\tvideo\t\t96\t54\t8\t12":"\tf32\tf32.tsv\t\t\t\t")
         <<"\t\t\t"<<split<<'\n';
        auto& index=video?motion:wave;
        index<<file<<'\t'<<raw.tellp()<<'\t'<<bytes.size<<'\t'<<expected
             <<(video?"\tvideo\t96\t54\t8\t12":"\tf32le\t2\t32\t32000")<<'\t'<<split<<'\n';
        raw.write(bytes.p,bytes.size);
        ++count;
    }
    if (!raw.flush() || !wave.flush() || !motion.flush() || !atoms_index.flush() || !f.flush() || !audio.flush())
        throw std::runtime_error("short acquisition publication");
    std::cout<<text(descriptor[@"identity"])<<" tables and windows "<<count<<" bytes "<<raw.tellp()<<'\n';
}
// A new capture at each historical instant, keyed by the source digest.
// The Matroska input stays outside the publication. Each output is a
// distinct physical acquisition, with its own manifest and SHA-256.
struct Anchor {
    fs::path media;
    Bytes hash;
    U ordinal,w,h,frames;
    U fps,denominator;
    double start;
};
struct Channel {
    Bytes name;
    std::ofstream table,raw;
    Channel(const fs::path& out,Bytes kind):name(std::move(kind)),
        table(out/(name+".tsv")),raw(out/(name+".bin"),std::ios::binary) {
        table<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tkind\twidth\theight\tframes"
                "\tfps\tfps_den\tchannels\tbits\trate\taudio_frames\tmedia_sha256\tanchor\ttimestamp_s\n"
             <<std::setprecision(15);
    }
    void append(const fs::path& base,const Anchor& a) {
        auto path=base.string()+"."+name;
        Map data(path);
        auto begin=raw.tellp();
        Digest id;
        auto add=[&](View bytes) {
            id.append(bytes.data(),bytes.size());
            raw.write(bytes.data(),bytes.size());
        };
        add(data.part(0,data.size));
        bool av=name=="video",binary32=name=="f32le";
        U audio_frames=0;
        if (av) {
            Map sound(base.string()+".s16");
            if (data.size!=a.frames*a.w*a.h*3 || sound.size%4)
                throw std::invalid_argument("partial RGB picture or stereo pair at "+base.string());
            audio_frames=sound.size/4;
            add(sound.part(0,sound.size));
        }
        table<<a.ordinal<<'.'<<name<<'\t'<<begin<<'\t'<<raw.tellp()-begin<<'\t'<<id.finish()<<'\t'<<name;
        if (av) table<<'\t'<<a.w<<'\t'<<a.h<<'\t'<<a.frames
                     <<'\t'<<a.fps<<'\t'<<a.denominator<<"\t2\t16\t48000\t"<<audio_frames;
        else if (binary32) table<<"\t\t\t\t\t\t2\t32\t48000\t"<<data.size/8;
        else table<<"\t\t\t\t\t\t\t\t\t";
        table<<'\t'<<a.hash<<'\t'<<a.ordinal<<'\t'<<a.start<<'\n';
        if (!table || !raw) throw std::runtime_error("short publication");
        fs::remove(path);
        if (av) fs::remove(base.string()+".s16");
    }
};
void references(const fs::path& catalog,const fs::path& out,U jobs,U track,bool linear,std::span<char*> films) {
    auto data=metadata(catalog);
    if (text(data[@"format"])!="attn_demo_immutable_raster_catalog_v3")
        throw std::invalid_argument("need a v3 catalogue");
    if (!fs::create_directories(out)) throw std::invalid_argument("use a fresh destination");
    auto ff=std::getenv("FFMPEG");
    if (!ff) throw std::invalid_argument("supply FFMPEG");
    const auto audio="0:a:"+std::to_string(track);
    const auto sound=linear?"0:a:0":audio;
    std::vector<fs::path> temporary;
    std::vector<Anchor> windows;
    std::ofstream sources(out/"parents.tsv");
    sources<<"dataset\tcatalog_sha256\tmedia_sha256\tmedia_bytes\tanchors\taudio_track\tlinear_audio\n";
    Map manifest(catalog);
    auto chart=digest(manifest.p,manifest.size);
    for (auto file:films) {
        Map media(file);
        auto hash=digest(media.p,media.size);
        auto at=windows.size();
        for (NSDictionary* m in data[@"members"]) {
            NSDictionary* p=m[@"provenance"];
            if (text(p[@"media_sha256"])!=hash) continue;
            NSNumber* t=p[@"decoded_pts_seconds"]?:p[@"requested_timestamp_seconds"];
            if (!t) throw std::invalid_argument("missing film timestamp");
            auto i=number(m[@"ordinal"]);
            windows.push_back({file,hash,i,number(m[@"width"]),number(m[@"height"]),3+choose(20261222+i,5),0,0,t.doubleValue});
        }
        if (windows.size()==at) throw std::invalid_argument("no verified anchors in "+Bytes(file));
        sources<<text(data[@"dataset_identity"])<<'\t'<<chart<<'\t'<<hash<<'\t'<<media.size<<'\t'<<windows.size()-at<<'\t'<<track<<'\t'<<linear<<'\n';
        // The nominal picture clock and observed number of sound samples
        // are independent. Never change one to force agreement with the other.
        auto info=out/(hash+".framecrc");
        files::command({ff,"-nostdin","-xerror","-loglevel","error","-threads","2","-i",file,"-map","0:v:0",
                        "-frames:v","1","-fps_mode","passthrough","-f","framecrc",info.string()});
        std::ifstream meta(info);
        Bytes line;
        U num=0,den=0;
        while (std::getline(meta,line)) if (line.starts_with("#tb 0: ")) {
            auto tb=View(line).substr(7);
            auto slash=tb.find('/');
            den=natural(tb.substr(0,slash));
            num=natural(tb.substr(slash+1));
        }
        if (!num || !den) throw std::invalid_argument("expected a rational video time base");
        // Some predictive audio tracks require decoder state preceding
        // a random video seek. Decode from the beginning once. Preserve
        // packet times and copy compressed pictures without conversion.
        if (linear) {
            const auto& tmp=temporary.emplace_back(out/(hash+".pcm.mkv"));
            files::command({ff,"-nostdin","-xerror","-loglevel","error","-copyts","-start_at_zero",
                            "-i",file,"-map","0:v:0","-map",audio,"-c:v","copy","-c:a","pcm_f32le",
                            "-f","matroska",tmp.string()});
        }
        for (U i=at;i<windows.size();++i) {
            if (linear) windows[i].media=temporary.back();
            windows[i].fps=num;
            windows[i].denominator=den;
        }
    }
    if (!sources.flush()) throw std::runtime_error("incomplete parent identity");
    std::vector<Channel> channels;
    for (auto name:{"mpeg","jpeg","video","wav","f32le"}) channels.emplace_back(out,name);
    // Temporary files are bounded by the acquisition group. Only the
    // catalogue writer serializes offsets. No calls to ffmpeg on draws.
    const U group=std::max<U>(jobs*4,1);
    auto file=[&](U i) {return out/std::to_string(i);};
    for (U first=0;first<windows.size();first+=group) {
        U count=std::min<U>(group,windows.size()-first);
        files::visit(jobs,count,[&](size_t local) {
            U i=first+local;
            auto& w=windows[i];
            auto base=file(i).string();
            const auto duration=std::to_string(double(w.frames)*w.denominator/w.fps);
            files::command({ff,"-nostdin","-xerror","-loglevel","error","-filter_threads","1","-threads","2",
                "-ss",std::to_string(w.start),"-i",w.media.string(),
                "-map","0:v:0","-map",sound,"-t","1.501500","-c:v","mpeg2video",
                "-pix_fmt","yuv420p","-q:v","3","-bf","2","-g","12","-threads:v","3",
                "-maxrate:v","36M","-bufsize:v","4M","-ar","48000","-ac","2",
                "-c:a","mp2","-b:a","192k","-muxrate","48M","-f","vob",base+".mpeg",
                "-map","0:v:0","-frames:v","1","-c:v","mjpeg","-q:v","3","-threads:v","1",
                "-pix_fmt","yuvj420p","-f","mjpeg",base+".jpeg",
                "-map","0:v:0","-frames:v",std::to_string(w.frames),"-fps_mode","passthrough",
                "-enc_time_base:v","demux","-threads:v","1","-pix_fmt","rgb24","-f","rawvideo",base+".video",
                "-map",sound,"-t",duration,"-ar","48000","-ac","2","-f","s16le",base+".s16",
                "-map",sound,"-t","1.501500","-ar","48000","-ac","2","-f","wav",base+".wav",
                "-map",sound,"-t","1.501500","-ar","48000","-ac","2","-f","f32le",base+".f32le"});
        });
        for (U i=first;i<first+count;++i) for (auto& c:channels) c.append(file(i),windows[i]);
        std::cout<<"published "<<first+count<<"/"<<windows.size()<<" anchors"<<std::endl;
    }
    for (const auto& tmp:temporary) fs::remove(tmp);
    for (auto& c:channels) if (!c.table.flush() || !c.raw.flush()) throw std::runtime_error("short capture");
}
} // namespace

int main(int argc,char** argv) try {
    @autoreleasepool {
        if (argc==7 && View(argv[1])=="panel") {
            panel(argv[2],argv[3],argv[4],argv[5],natural(argv[6]));
            return 0;
        }
        if (argc>=6 && View(argv[1])=="references") {
            bool select=View(argv[5])=="--audio-track";
            if (select && argc<8) throw std::invalid_argument("expected --audio-track INDEX MOVIE...");
            auto start=select?7:5;
            bool linear=View(argv[start])=="--linear-audio";
            start+=linear;
            if (argc==start) throw std::invalid_argument("expected source movies");
            references(argv[2],argv[3],natural(argv[4]),select?natural(argv[6]):0,linear,{argv+start,size_t(argc-start)});
            return 0;
        }
        if (argc!=5) throw std::invalid_argument("ccc_archive panel KIND INDEX BLOB OUT COUNT | raster ROOT OUT JOBS | acquisitions ROOT OUT WINDOWS | references CATALOG OUT JOBS [--audio-track N] [--linear-audio] MOVIE...");
        if (View(argv[1])=="raster" && natural(argv[4])) raster(argv[2],argv[3],natural(argv[4]));
        else if (View(argv[1])=="acquisitions") observations(argv[2],argv[4],argv[3]);
        else throw std::invalid_argument("unknown acquisition");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
