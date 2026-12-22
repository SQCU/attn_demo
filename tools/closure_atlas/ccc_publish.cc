// Cold, reproducible construction of immutable source packs. The input
// manifest already declares every member and its physical placement.
// No ranking, sample selection, codec or model participates.
#include "ccc_catalog.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef CCC_JPEG
#include <jpeglib.h>
#endif

extern char** environ;
namespace {
using namespace std;
using Path=std::filesystem::path;
namespace fs=std::filesystem;
constexpr size_t W=512,H=320,rgb=3*W*H,pcm=(48000/50)*4,ticks=144;
using Strings=vector<string>;
void command(Strings v,const Path& out="/dev/null") {
    vector<char*> args;
    for (auto& s:v) args.push_back(s.data());
    args.push_back(nullptr);
    posix_spawn_file_actions_t a;
    posix_spawn_file_actions_init(&a);
    posix_spawn_file_actions_addopen(&a,1,out.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0644);
    pid_t child;
    auto rc=posix_spawnp(&child,args[0],&a,nullptr,args.data(),environ);
    posix_spawn_file_actions_destroy(&a);
    if (rc) throw system_error(rc,generic_category(),v[0]);
    int status=0;
    while (waitpid(child,&status,0)<0) {
        if (errno!=EINTR) throw system_error(errno,generic_category(),"waitpid");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) throw runtime_error("producer failed "+v[0]);
}
string read(const Path& p,size_t at=0,size_t n=0) {
    ifstream file(p,ios::binary);
    if (!n) n=fs::file_size(p);
    string s(n,0);
    if (!file.seekg(at).read(s.data(),n)) throw runtime_error("missing source "+p.string());
    return s;
}
string two(int j) {
    ostringstream x;x<<setw(2)<<setfill('0')<<j;return x.str();
}
template<class F> void parallel(size_t n,int lanes,F fn) {
    atomic<size_t> next{0};
    vector<thread> team;
    vector<exception_ptr> errors(lanes);
    for (int k=0;k<lanes;++k) team.emplace_back([&,k]{
        try {
            for (;;) {
                auto j=next.fetch_add(1,memory_order_relaxed);
                if (j>=n) return;
                fn(j);
            }
        } catch (...) {errors[k]=current_exception();next.store(n);}
    });
    for (auto& t:team) t.join();
    for (auto e:errors) if (e) rethrow_exception(e);
}

struct Record {
    string name,hash,chart,chart_hash;
    size_t offset,size;
    Strings parts;
};
struct Pack {
    Path folder,output,reference;
    vector<Record> records;
    vector<string> hashes,chart_hashes;
    int fd=-1;
    Pack(const Path& base,const Path& manifest,string name)
        :folder(base/name),output(base/(name+".bin")),reference(manifest) {
        fs::create_directories(folder);
        string line;
        ifstream in(manifest);
        if (!getline(in,line)) throw runtime_error("missing manifest "+manifest.string());
        auto header=ccc::split(line);
        auto column=[&](string_view name){return find(header.begin(),header.end(),name)-header.begin();};
        auto file=column("file"),size=column("physical_bytes"),sha=column("source_sha256"),
             parts=column("parts"),chart=column("chart"),digest=column("chart_sha256");
        size_t offset=0;
        while (getline(in,line)) {
            auto fields=ccc::split(line);
            Record r{string(fields.at(file)),string(fields.at(sha)),{}, {},offset,ccc::natural(fields.at(size)),{}};
            if (parts<fields.size()) {
                istringstream s{string(fields[parts])};
                string part;
                while (getline(s,part,',')) r.parts.push_back(part);
            }
            if (chart<fields.size()) {
                r.chart=fields.at(chart);
                r.chart_hash=fields.at(digest);
            }
            offset+=r.size;
            records.push_back(move(r));
        }
        hashes.resize(records.size());
        chart_hashes.resize(records.size());
        fd=open((output.string()+".part").c_str(),O_CREAT|O_EXCL|O_RDWR,0644);
        if (fd<0 || ftruncate(fd,off_t(offset)))
            throw system_error(errno,generic_category(),output.string());
    }
    ~Pack() {if (fd>=0) close(fd);}
    void put(size_t j,const string& s) {
        auto& r=records[j];
        hashes[j]=ccc::digest(s.data(),s.size());
        if (!r.chart.empty()) {
            auto text=read(folder/r.chart);
            chart_hashes[j]=ccc::digest(text.data(),text.size());
        }
        if (s.size()!=r.size) return;
        for (size_t i=0;i<s.size();) {
            auto n=pwrite(fd,s.data()+i,s.size()-i,r.offset+i);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw system_error(errno,generic_category(),"pack write");
            i+=n;
        }
    }
    void finish() {
        ofstream receipt(folder/"publication.tsv");
        receipt<<"file\tsource_sha256\tchart_sha256\tequal\n";
        size_t same=0;
        for (size_t j=0;j<records.size();++j) {
            auto& r=records[j];
            bool good=r.hash==hashes[j] && r.chart_hash==chart_hashes[j];
            receipt<<r.name<<'\t'<<hashes[j]<<'\t'<<chart_hashes[j]<<'\t'<<good<<'\n';
            same+=good;
        }
        cout<<folder.filename().string()<<" matching "<<same<<"/"<<records.size()<<endl;
        if (same!=records.size()) throw runtime_error("source bytes differ, kept unpublished pack");
        fs::rename(output.string()+".part",output);
        fs::copy_file(reference,folder/"sources.tsv");
    }
};
string jpeg(const string& pixels,int cols,int rows) {
#ifdef CCC_JPEG
    jpeg_compress_struct c{};
    jpeg_error_mgr error{};
    c.err=jpeg_std_error(&error);
    jpeg_create_compress(&c);
    unsigned char* raw=nullptr;
    unsigned long size=0;
    jpeg_mem_dest(&c,&raw,&size);
    c.image_width=W*cols;c.image_height=H*rows;
    c.input_components=3;
    c.in_color_space=JCS_RGB;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c,98,TRUE);
    for (int j=0;j<3;++j) {
        c.comp_info[j].h_samp_factor=1;
        c.comp_info[j].v_samp_factor=1;
    }
    jpeg_start_compress(&c,TRUE);
    while (c.next_scanline<c.image_height) {
        auto* row=(JSAMPROW)(pixels.data()+3*c.image_width*c.next_scanline);
        jpeg_write_scanlines(&c,&row,1);
    }
    jpeg_finish_compress(&c);
    string encoded(reinterpret_cast<char*>(raw),size);
    jpeg_destroy_compress(&c);
    free(raw);
    return encoded;
#else
    throw invalid_argument("set JPEG_INCLUDE and JPEG_LIBRARY for libjpeg");
#endif
}

struct Publish {
    string kind;
    Path base,atlas,build,modules;
    int lanes;
    Path scratch,cccdir,manifests;
    string ffmpeg;
    vector<string> parts;
    string header;
    Path take(int j,const string& ext) const {return scratch/(to_string(j)+"."+ext);}
    void perform(int j) {
        bool still=kind=="image" || kind=="jpeg";
        auto a=take(j,"rgb"),b=take(j,"s16");
        command({(build/"scene").string(),to_string(j+1),still?"20":"0",still?"8":"144",
                 a.string(),still?"/dev/null":b.string()});
        if (kind=="mpeg") {
            command({ffmpeg,"-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                 "-s","512x320","-framerate","50","-i",a.string(),"-f","s16le","-ar","48000",
                 "-ac","2","-i",b.string(),"-map","0:v","-map","1:a","-c:v","mpeg2video",
                 "-pix_fmt","yuv420p","-q:v","2","-g","12","-bf","0","-sc_threshold","1000000000",
                 "-flags:v","+cgop","-threads:v","3","-maxrate:v","36M","-bufsize:v","4M",
                 "-c:a","mp2","-b:a","256k","-f","segment","-segment_format_options",
                 "muxrate=48000000","-segment_time","0.96","-segment_format","vob","-reset_timestamps",
                 "1",(scratch/("segment"+to_string(j)+"-%02d.mpg")).string()});
        }
    }
    void prepare() {
        if (kind=="text") {
            ifstream names(manifests/"modules.tsv");
            string line;
            while (getline(names,line)) parts.push_back(read(modules/string(ccc::split(line).at(1))));
        } else if (kind=="wav") {
            constexpr uint32_t half=pcm*ticks/2;
            for (int j=1;j<=10;++j) {
                auto clip=read(atlas/two(j)/"full.wav");
                auto offset=clip.find("data")+8;
                header=clip.substr(0,offset);
                const uint32_t data=half*4,extent=uint32_t(offset-8)+data;
                memcpy(header.data()+4,&extent,4);
                memcpy(header.data()+offset-4,&data,4);
                parts.push_back(clip.substr(offset,half));
                parts.push_back(clip.substr(offset+half,half));
            }
        } else if (kind!="llvm-bc") {
            parallel(10,min(3,lanes),[&](int j){perform(j);});
            if (kind=="image" || kind=="jpeg")
                for (int j=0;j<80;++j) parts.push_back(read(take(j/8,"rgb"),(j%8)*rgb,rgb));
        }
    }
    string produce(const Record& record,size_t j) const {
        auto& p=record.parts;
        if (kind=="text" || kind=="wav") {
            string result=header;
            result.reserve(record.size);
            for (size_t i=0;i<p.size();++i) {
                if (kind=="text" && i) result+='\n';
                result+=parts.at(stoi(p[i]));
            }
            return result;
        }
        if (kind=="video") {
            int scene=stoi(p[0])-1,first=stoi(p[1]),n=stoi(p[2]);
            return read(take(scene,"rgb"),first*rgb,n*rgb)+read(take(scene,"s16"),first*pcm,n*pcm);
        }
        if (kind=="mpeg") {
            auto list=take(j,"ffconcat"),dest=take(j,"mpg");
            {
                ofstream f(list);
                f<<"ffconcat version 1.0\n";
                for (auto& clip:p) f<<"file '"<<clip<<".mpg'\n";
            }
            command({ffmpeg,"-nostdin","-loglevel","error","-f","concat","-protocol_whitelist",
                     "file,pipe","-safe","0","-i",list.string(),"-map","0:v","-map","0:a",
                     "-c","copy","-muxrate","48M","-f","vob",dest.string()});
            auto result=read(dest);
            fs::remove(dest);
            return result;
        }
        int cols=kind=="image"?2:5,rows=int(p.size())/cols;
        string pixels(p.size()*rgb,0);
        for (int i=0;i<p.size();++i) {
            auto& cell=parts.at(stoi(p[i]));
            for (size_t y=0;y<H;++y) {
                auto* dst=pixels.data()+((H*(i/cols)+y)*cols+(i%cols))*W*3;
                memcpy(dst,cell.data()+y*W*3,W*3);
            }
        }
        if (kind=="image") return pixels;
        return jpeg(pixels,cols,rows);
    }
    void run() {
        if (!fs::create_directories(scratch)) throw invalid_argument("use a fresh output directory");
        Path source=kind=="image"?cccdir/"throughput/reference/image.tsv":manifests/(kind+".tsv");
        Pack pack(base,source,kind);
        prepare();
        if (kind=="llvm-bc") {
            Pack stack(base,manifests/"stack.tsv","stack");
            parallel(pack.records.size(),lanes,[&](size_t j){
                auto bc=take(j,"bc"),dump=take(j,"stack");
                command({(build/"ccc_programs").string(),(atlas/"bytes/llvm/score.bc").string(),
                         to_string(j),bc.string(),dump.string()});
                command({(build/"llvm_bitcode_spans").string(),bc.string()},pack.folder/pack.records[j].chart);
                pack.put(j,read(bc));
                stack.put(j,read(dump));
                fs::remove(bc);
                fs::remove(dump);
            });
            stack.finish();
        } else parallel(pack.records.size(),lanes,[&](size_t j){pack.put(j,produce(pack.records[j],j));});
        pack.finish();
        fs::remove_all(scratch);
    }
};
}
int main(int argc,char** argv) try {
    if (argc!=7) throw invalid_argument("ccc_publish kind output atlas build modules jobs");
    Path output=fs::absolute(argv[2]),atlas=fs::absolute(argv[3]);
    Path cccdir=atlas/"ccc";
    auto* ffmpeg=getenv("FFMPEG");
    Publish job{argv[1],output,atlas,fs::absolute(argv[4]),argv[5],stoi(argv[6]),
                output/(string(argv[1])+".work"),cccdir,cccdir/"actions/documents",
                ffmpeg?ffmpeg:"ffmpeg"};
    job.run();
    return 0;
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
