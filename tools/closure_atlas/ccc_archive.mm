// Cold publication from verified v3 raster ranges or archived CHP1 and
// window acquisitions. No catalog parser or image library in the ID reader.
#import <Foundation/Foundation.h>
#include "ccc_catalog.h"
#include <png.h>
#include <atomic>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace fs=std::filesystem;
using namespace ccc;
namespace {
struct Map {
    size_t size;
    char* p;
    explicit Map(const fs::path& file,size_t create=0) {
        int fd=::open(file.c_str(),create?(O_CREAT|O_RDWR|O_EXCL):O_RDONLY,0600);
        if (fd<0) throw std::runtime_error("cannot open "+file.string());
        if (create && ftruncate(fd,off_t(create))) {
            ::close(fd);
            throw std::runtime_error("cannot size output");
        }
        size=create?create:fs::file_size(file);
        p=static_cast<char*>(mmap(nullptr,size,create?(PROT_READ|PROT_WRITE):PROT_READ,
                                  create?MAP_SHARED:MAP_PRIVATE,fd,0));
        ::close(fd);
        if (p==MAP_FAILED) throw std::runtime_error("cannot map "+file.string());
    }
    Map(Map&&)=delete;
    ~Map() {munmap(p,size);}
    View part(size_t start,size_t n) const {
        if (start>size || n>size-start) throw std::invalid_argument("incomplete archive");
        return {p+start,n};
    }
};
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
            throw std::invalid_argument("need native RGB8 members in ordinal order");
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
    std::atomic<size_t> next=0;
    std::vector<std::exception_ptr> errors(jobs);
    {
        std::vector<std::thread> pool;
        for (U i=0;i<jobs;++i) pool.emplace_back([&,i] {
            try {
                for (;;) {
                    auto j=next.fetch_add(1,std::memory_order_relaxed);
                    if (j>=items.size()) return;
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
                }
            } catch (...) {errors[i]=std::current_exception();}
        });
        for (auto& thread:pool) thread.join();
    }
    for (auto e:errors) if (e) std::rethrow_exception(e);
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
        raw.write(bytes.p,bytes.size);
        ++count;
    }
    std::cout<<text(descriptor[@"identity"])<<" tables and windows "<<count<<" bytes "<<raw.tellp()<<'\n';
}
} // namespace

int main(int argc,char** argv) try {
    @autoreleasepool {
        if (argc!=5) throw std::invalid_argument("ccc_archive raster ROOT OUT JOBS | acquisitions ROOT OUT WINDOWS");
        if (View(argv[1])=="raster" && natural(argv[4])) raster(argv[2],argv[3],natural(argv[4]));
        else if (View(argv[1])=="acquisitions") observations(argv[2],argv[4],argv[3]);
        else throw std::invalid_argument("unknown acquisition");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
