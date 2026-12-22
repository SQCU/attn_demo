// Bind the two physical channels of a capture to complete CL3 releases.
// Each call into the parser receives only the current RGB and PCM slices.
// The ordinary ccc_releases reader consumes the resulting u16 stream.
#include "ccc_files.h"
#include "ccc_integrity.h"
#include "ccc_releases.h"
#include <iostream>

namespace {
using namespace ccc;
namespace fs=std::filesystem;

struct Recording {
    files::Map rgb,sound;
    U w,h,fps,hz,picture,pcm,frames;
    explicit Recording(char** argv):rgb(argv[2]),sound(argv[3]),
        w(natural(argv[4])),h(natural(argv[5])),fps(natural(argv[6])),hz(natural(argv[7])) {
        if (!w || !h || w>rgb.size/h/3 || !fps || !hz || hz%fps || hz/fps>sound.size/4)
            throw std::invalid_argument("need whole RGB24 and stereo S16 polls");
        picture=w*h*3;
        pcm=4*(hz/fps);
        frames=rgb.size/picture;
        if (rgb.size%picture || sound.size%pcm || frames!=sound.size/pcm)
            throw std::invalid_argument("different channel durations");
    }
    View images(U start,U count) const {return rgb.part(start*picture,count*picture);}
    View samples(U start,U count) const {return sound.part(start*pcm,count*pcm);}
    U length(U rest,View schedule,U ordinal) const {
        if (schedule=="whole") return rest;
        // Draw uniformly among lengths leaving zero or at least three
        // polls for the following release. This replay schedule is public.
        if (rest<3) throw std::invalid_argument("short capture");
        U n=0;
        std::array<U,5> choices;
        for (U i=3;i<=7;++i) if (i==rest || i+3<=rest) choices[n++]=i;
        return choices[choose(natural(schedule)+ordinal,n)];
    }

    void send(const Codec& codec,View schedule,const fs::path& path) const {
        ReleaseWriter writer(codec);
        std::ofstream output(path,std::ios::binary);
        auto send=[&](const Tape& tape) {
            if (!output.write(reinterpret_cast<const char*>(tape.ids.data()),2*tape.ids.size()))
                throw std::runtime_error("short stream write");
        };
        std::cout<<"release\tstart\tframes\tphysical_bytes\tids\tcontrols\theader_cost"
                    "\tlayers\tI\tM\tA\tbytes_sha256\tids_sha256\n";
        for (U j=0,start=0;start<frames;++j) {
            U count=length(frames-start,schedule,j);
            Bytes raw(images(start,count));
            raw+=samples(start,count);
            auto doc=enclosure::video_publication(raw,w,h,count,hz,fps,false,8);
            U i=0,m=0,a=0;
            for (U k=0;k<doc.body.size();++k) {
                auto& role=doc.chart.roots[doc.section(k).root].family;
                U n=doc.body[k]->entries.size();
                if (role=="I") i+=n;
                if (role=="M") m+=n;
                if (role=="A") a+=n;
            }
            Accounting cost;
            auto tape=writer.publish(std::move(doc),&cost);
            send(tape);
            std::cout<<j<<'\t'<<start<<'\t'<<count<<'\t'<<raw.size()<<'\t'<<tape.ids.size()
                     <<'\t'<<cost.controls<<'\t'<<(cost.header_support+cost.header_values)
                     <<'\t'<<cost.layers.size()<<'\t'<<i<<'\t'<<m<<'\t'<<a<<'\t'
                     <<digest(raw.data(),raw.size())<<'\t'<<digest(tape.ids.data(),2*tape.ids.size())<<'\n';
            start+=count;
        }
        send(writer.finish());
        if (!output.flush()) throw std::runtime_error("incomplete ID stream");
    }

    // Compare the ordinary decoder's physically separate outputs with
    // the two source files. No release schedule is handed to this step.
    void compare(const fs::path& dir) const {
        U count=0,first=0,frames_equal=0,audio_equal=0;
        Digest v,a;
        while (first<frames) {
            files::Map file(dir/(std::to_string(count)+".bin"));
            U n=file.size/(picture+pcm);
            if (file.size%(picture+pcm) || !n || n>frames-first)
                throw std::invalid_argument("incomplete audiovisual release");
            auto x=file.part(0,n*picture),y=file.part(n*picture,n*pcm);
            frames_equal+=x==images(first,n);
            audio_equal+=y==samples(first,n);
            v.append(x.data(),x.size());
            a.append(y.data(),y.size());
            first+=n;
            ++count;
        }
        if (fs::exists(dir/(std::to_string(count)+".bin"))) throw std::invalid_argument("extra release");
        std::cout<<frames<<'\t'<<count<<'\t'<<frames_equal<<'\t'<<audio_equal<<'\t'
                 <<digest(rgb.p,rgb.size)<<'\t'<<v.finish()<<'\t'
                 <<digest(sound.p,sound.size)<<'\t'<<a.finish()<<'\n';
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc==3 && ccc::View(argv[1])=="length") {
        std::cout<<63+ccc::choose(ccc::natural(argv[2]),66)<<'\n';
    } else if (argc==9 && ccc::View(argv[1])=="compare") {
        Recording(argv).compare(argv[8]);
    } else if (argc==10) {
        ccc::Codec codec(argv[1]);
        enclosure::configure_spectral_workers();
        Recording(argv).send(codec,argv[8],argv[9]);
    } else throw std::invalid_argument(
        "ccc_arrivals DICT RGB S16 W H FPS HZ whole|SEED OUT.u16 | compare RGB S16 W H FPS HZ DIR | length SEED");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
