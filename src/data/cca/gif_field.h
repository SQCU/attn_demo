// Decode the actual GIF update stream into the common spatial tree.
// Only rasterization of the file's own LZW index scanline is required.
#pragma once
#include "field_wire.h"
#include <gif_lib.h>
#include <optional>

namespace cca::field {
struct GifReader {
    Bytes remaining;
    GifFileType* file=nullptr;
    int error=0;
    static int take(GifFileType* f,GifByteType* dst,int len) {
        auto& bytes=static_cast<GifReader*>(f->UserData)->remaining;
        const auto n=std::min<size_t>(bytes.size(),len);
        std::memcpy(dst,bytes.data(),n);
        bytes=bytes.subspan(n);
        return int(n);
    }
    explicit GifReader(Bytes source):remaining(source) {
        file=DGifOpen(this,take,&error);
        if (!file) throw invalid_argument("GIF header");
    }
    GifReader(const GifReader&)=delete;
    ~GifReader() {DGifCloseFile(file,&error);}
    static void step(int status) {
        if (status==GIF_ERROR) throw invalid_argument("GIF record");
    }
    static U32 color(const ColorMapObject* table,int i) {
        if (!table || i<0 || i>=table->ColorCount) throw invalid_argument("GIF color index");
        auto c=table->Colors[i];
        return 0xff000000|(U32(c.Red)<<16)|(U32(c.Green)<<8)|c.Blue;
    }
    static constexpr U32 clear=0x00ffffff;
    struct Control {int disposal=0,transparent=-1,delay=0;};
    struct Run {int y,left,right;U32 value;};
    struct Area {int left,right,top; U32 value;};
    struct Rect {int x,y,w,h; U32 fill;};
    struct Analysis {
        Clock clock;
        Planes events;
        explicit Analysis(const Shape& g):events(g) {}
        Work work;
        U decoded=0,discarded=0,restored=0,runs=0,holds=0;
    };
    Analysis analyze() {
        Layout plan(Shape(file->SHeight,file->SWidth,1));
        const auto& g=plan.g;
        U32 background=file->SColorMap && file->SBackGroundColor<file->SColorMap->ColorCount ?
                       color(file->SColorMap,file->SBackGroundColor) : clear;
        std::optional<Pyramid> pyramid;
        Analysis a(g);
        a.events.begin();
        a.clock.width=g.w; a.clock.height=g.h;
        RowChanges display(g,plan.space);
        std::vector<GifPixelType> row;
        // Merge exactly equal runs in consecutive scanlines. The worklist
        // spans at most two rows, even when a descriptor covers the canvas.
        std::vector<Area> active,incoming;
        Control control;
        Rect erase{};
        std::vector<Run> undo;
        U32 tick=0;
        GifRecordType type;
        for (;;) {
            step(DGifGetRecordType(file,&type));
            if (type==TERMINATE_RECORD_TYPE) break;
            if (type==EXTENSION_RECORD_TYPE) {
                int kind;
                GifByteType* b=nullptr;
                step(DGifGetExtension(file,&kind,&b));
                if (kind==GRAPHICS_EXT_FUNC_CODE && b && b[0]==4)
                    control={(b[1]>>2)&7,(b[1]&1)?int(b[4]):-1,b[2]+256*b[3]};
                if (kind==PLAINTEXT_EXT_FUNC_CODE) control={};
                if (kind==APPLICATION_EXT_FUNC_CODE && b && b[0]==11 &&
                   (!std::memcmp(b+1,"NETSCAPE2.0",11) || !std::memcmp(b+1,"ANIMEXTS1.0",11))) {
                    step(DGifGetExtensionNext(file,&b));
                    if (b && b[0]==3 && b[1]==1) a.clock.loops=b[2]+256*b[3];
                }
                while(b) step(DGifGetExtensionNext(file,&b));
                continue;
            }
            if (type!=IMAGE_DESC_RECORD_TYPE) continue;
            step(DGifGetImageHeader(file));
            const auto& d=file->Image;
            const auto* colors=d.ColorMap?d.ColorMap:file->SColorMap;
            a.clock.delay.push_back(control.delay);
            if (!pyramid) pyramid.emplace(g,control.transparent<0 ? background : clear);
            auto& tree=*pyramid;
            // Disposal and the next update form one transition. The temporary
            // cleared state has no display time and contributes no coefficient.
            if (erase.w) {
                tree.set(erase.x,erase.y,erase.x+erase.w,erase.y+erase.h,erase.fill);
                a.restored+=U(erase.w)*erase.h;
            }
            erase={};
            for (auto r:undo) {tree.set(r.y,r.left,r.right,r.value);a.restored+=r.right-r.left;}
            undo.clear();
            const int right=std::min<int>(g.w,d.Left+d.Width);
            const int bottom=std::min<int>(g.h,d.Top+d.Height);
            row.resize(d.Width);
            int next_y=-1;
            const auto drain=[&](size_t i) {
                for (;i<active.size();++i) {
                    auto& r=active[i];
                    tree.set(r.left,r.top,r.right,next_y,r.value);
                }
                active.clear();
            };
            auto line=[&](int scan) {
                step(DGifGetLine(file,row.data(),d.Width));
                a.decoded+=d.Width;
                int y=d.Top+scan;
                if (y>=bottom) return;
                if (next_y!=y) drain(0);
                size_t prev=0;
                incoming.clear();
                for (int x=d.Left,h;x<right;x=h) {
                    const int entry=row[x-d.Left];
                    h=x+1;
                    while(h<right && row[h-d.Left]==entry) ++h;
                    if (entry==control.transparent) {a.discarded+=h-x;continue;}
                    U32 value=color(colors,entry);
                    if (control.disposal==3) {
                        for (int i=x,j;i<h;i=j) {
                            U32 p=tree.at(i,y);
                            j=i+1;
                            while(j<h && tree.at(j,y)==p) ++j;
                            if (p!=value) undo.push_back({y,i,j,p});
                        }
                    }
                    while(prev<active.size() && active[prev].left<x) {
                        auto& r=active[prev++];
                        tree.set(r.left,r.top,r.right,y,r.value);
                    }
                    int top=y;
                    if (prev<active.size() && active[prev].left==x &&
                        active[prev].right==h && active[prev].value==value)
                        top=active[prev++].top;
                    incoming.push_back({x,h,top,value});
                    ++a.runs;
                }
                drain(prev);
                active.swap(incoming);
                next_y=y+1;
            };
            if (d.Interlace) {
                constexpr int first[]={0,4,2,1},stride[]={8,8,4,2};
                for(int i=0;i<4;++i) for(int y=first[i];y<d.Height;y+=stride[i]) line(y);
            } else for (int y=0;y<d.Height;++y) line(y);
            drain(0);
            if (control.disposal==2 && right>d.Left && bottom>d.Top)
                erase={d.Left,d.Top,right-d.Left,bottom-d.Top,control.transparent<0?background:clear};
            tree.finish(display);
            if (tick && display.empty()) ++a.holds;
            display.drain([&](U group,U rank,int value){a.events.push(group,tick,rank,value);});
            control={};
            ++tick;
        }
        if (!tick) throw invalid_argument("missing GIF display");
        a.events.finish();
        a.work=pyramid->work;
        a.work.events=a.events.count;
        return a;
    }
};
inline Buffer tokenize_gif(Bytes input,Count& count) {
    auto a=GifReader(input).analyze();
    return tokenize(a.clock,Layout(a.clock.shape()),std::move(a.events),count);
}
} // namespace cca::field
