// A frame owns views into its ordered sub-blocks and palette. Local LZW
// dictionaries reset at descriptor boundaries. Different frames need no
// shared cursor. See GIF89a sections 18-23 and appendices E and F.
#pragma once
#include "field_wire.h"

namespace cca::field {
struct GifReader {
    static constexpr U32 clear=0x00ffffff;
    static constexpr U32 stripe=32;
    struct Control {int disposal=0,transparent=-1,delay=0;};
    struct Span {U16 left,right,top,bottom;U32 color;};
    struct Piece {
        Piece* next;
        U32 used;
        static constexpr U size=128;
        Span values[size];
    };
    struct Changes {
        Piece *head,*tail;
        void push(tile::Arena& pool,Span x) {
            if(!tail || tail->used==Piece::size) {
                auto* p=pool.emit<Piece>();
                p->next=nullptr;p->used=0;
                if(tail) tail->next=p;
                else head=p;
                tail=p;
            }
            tail->values[tail->used++]=x;
        }
        template<class Fn> void each(Fn visit) const {
            for(auto* p=head;p;p=p->next)
                for(U32 i=0;i<p->used;++i) visit(p->values[i]);
        }
    };
    struct Frame {
        Bytes colors,data;
        Control ctrl;
        U32 x,y,w,h,right,bottom,first,stop;
        U bits;
        bool interlace;
        U offset;
        U decoded,discarded,runs;
    };
    struct Analysis {
        Clock clock;
        Planes events;
        explicit Analysis(const Shape& g):events(g) {}
        Work work;
        U decoded=0,discarded=0,restored=0,runs=0,holds=0;
    };
    struct Cursor {
        Bytes rest;
        Bytes take(U n) {
            if(rest.size()<n) throw invalid_argument("incomplete GIF field");
            auto x=rest.first(n);
            rest=rest.subspan(n);
            return x;
        }
        U8 byte() {return *take(1).data();}
        Bytes palette(U8 flags) {return flags&128?take(6u<<(flags&7)):Bytes{};}
        Bytes block() {return take(byte());}
        void skip() {while(!block().empty()) {}}
    };
    static U32 color(Bytes palette,U i) {
        if(i>=palette.size()/3) throw invalid_argument("GIF color index");
        const U8* p=palette.data()+3*i;
        return 0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
    }
    static U32 le(Bytes b,U i) {return b[i]+(U32(b[i+1])<<8);}
    tile::Owner memory=tile::local();
    tile::Buffer<Frame> frames{*memory};
    tile::Buffer<Changes> updates{*memory};
    U32 width,height,background;
    I64 loops=-1;
    explicit GifReader(Bytes source) {
        Cursor c{source};
        auto header=c.take(13);
        if(std::memcmp(header.data(),"GIF",3)) throw invalid_argument("GIF signature");
        width=le(header,6);height=le(header,8);
        auto palette=c.palette(header[10]);
        background=header[11]<palette.size()/3?color(palette,header[11]):clear;
        Control ctrl;
        U n=0;
        for(;;) {
            const auto mark=c.byte();
            if(mark==0x3b) break;
            if(mark==0x21) {
                const auto tag=c.byte();
                const auto b=c.block();
                if(tag==0xf9 && b.size()==4)
                    ctrl={(b[0]>>2)&7,(b[0]&1)?int(b[3]):-1,int(le(b,1))};
                if(tag==1) ctrl={};
                if(!b.empty()) {
                    if(tag==0xff && b.size()==11 &&
                       (!std::memcmp(b.data(),"NETSCAPE2.0",11) || !std::memcmp(b.data(),"ANIMEXTS1.0",11))) {
                        auto v=c.block();
                        if(v.empty()) continue;
                        if(v.size()==3 && v[0]==1) loops=le(v,1);
                    }
                    c.skip();
                }
                continue;
            }
            if(mark!=0x2c) throw invalid_argument("GIF record");
            auto d=c.take(9);
            Frame f{};
            f.ctrl=ctrl;ctrl={};
            f.x=le(d,0);f.y=le(d,2);f.w=le(d,4);f.h=le(d,6);
            if(!f.w||!f.h) throw invalid_argument("empty GIF descriptor");
            f.right=std::min(width,f.x+f.w);
            f.bottom=std::min(height,f.y+f.h);
            f.first=f.y/stripe;
            f.stop=std::max(f.first,(f.bottom+stripe-1)/stripe);
            f.offset=n;n+=f.stop-f.first;
            f.interlace=d[8]&64;
            f.colors=d[8]&128?c.palette(d[8]):palette;
            f.bits=c.byte();
            if(!f.bits || f.bits>8) throw invalid_argument("invalid GIF code size");
            const auto start=c.rest;
            c.skip();
            f.data=start.first(start.size()-c.rest.size());
            frames.push_back(f);
        }
        if(frames.empty()) throw invalid_argument("missing GIF display");
        for(auto& u:updates.resize(n)) u={};
    }

    // An entry denotes prefix ++ last. Constant entries can be consumed
    // as one run even when they cover many scanlines. Other expansions
    // use one bounded reverse stack. No canvas or full descriptor buffer.
    struct Decoder {
        struct Entry {U16 prev,size;U8 first,last;bool flat;};
        Entry entries[4096];
        U8 stack[4096];
        tile::Arena data;
        tile::Buffer<Span> rows[2];
        explicit Decoder(tile::Table& t):data(t),rows{tile::Buffer<Span>(t),tile::Buffer<Span>(t)} {}
        template<class Emit>
        void codes(const Frame& f,Emit run) {
            Cursor c{f.data};
            U bits=0,available=0;
            Bytes bytes;
            const U32 reset=1u<<f.bits,end=reset+1;
            U32 next=end+1,width=U32(f.bits)+1,prev=0;
            for(U32 i=0;i<reset;++i) entries[i]={0,1,U8(i),U8(i),true};
            U left=U(f.w)*f.h;
            bool first=true;
            while(left) {
                while(available<width) {
                    if(bytes.empty()) {
                        bytes=c.block();
                        if(bytes.empty()) throw invalid_argument("short GIF code stream");
                    }
                    bits|=U(bytes[0])<<available;available+=8;
                    bytes=bytes.subspan(1);
                }
                const auto code=U32(bits&((1u<<width)-1));
                bits>>=width;available-=width;
                if(code==reset) {next=end+1;width=U32(f.bits)+1;first=true;continue;}
                if(code==end || code>next || (first && code>=reset))
                    throw invalid_argument("incomplete GIF LZW sequence");
                if(!first && next<4096) {
                    const auto p=entries[prev];
                    const auto last=code==next ? p.first : entries[code].first;
                    entries[next++]={U16(prev),U16(p.size+1),p.first,last,p.flat&&p.first==last};
                    if(next>=(1u<<width) && width<12) ++width;
                }
                auto cur=entries[code];
                U n=std::min<U>(left,cur.size);
                if(cur.flat) run(cur.first,n);
                else {
                    U at=cur.size;
                    while(!cur.flat) {
                        stack[--at]=cur.last;
                        cur=entries[cur.prev];
                    }
                    run(cur.first,std::min(n,at));
                    for(U i=at;i<n;) {
                        const U8 v=stack[i++];
                        U j=i;
                        while(j<n&&stack[j]==v) ++j;
                        run(v,j-i+1);
                        i=j;
                    }
                }
                left-=n;prev=code;first=false;
            }
        }
        void decode(Frame& f,Changes* changes) {
            U32 colors[256];
            for(U i=0;i<f.colors.size()/3;++i) colors[i]=color(f.colors,i);
            auto& prev=rows[0];
            auto& curr=rows[1];
            prev.clear();curr.clear();
            U pos=0;
            U32 x=0,y=0,pass=0,active=0;
            constexpr U32 start[]={0,4,2,1},stride[]={8,8,4,2};
            auto export_run=[&](Span r) {
                changes[f.offset+r.top/stripe-f.first].push(data,r);
            };
            auto flush=[&] {
                for(;pos<prev.size();++pos) export_run(prev[pos]);
                prev.clear();pos=0;
            };
            auto accept=[&](U32 line,U32 entry,U32 start,U32 end) {
                if(start>=end || line>=f.bottom) return;
                if(int(entry)==f.ctrl.transparent) {f.discarded+=end-start;return;}
                if(entry>=f.colors.size()/3) throw invalid_argument("GIF color index");
                const auto value=colors[entry];
                while(pos<prev.size() && prev[pos].left<start) export_run(prev[pos++]);
                U16 top=U16(line);
                if(pos<prev.size()&&prev[pos].left==start&&prev[pos].right==end&&prev[pos].color==value)
                    top=prev[pos++].top;
                curr.push_back({U16(start),U16(end),top,U16(line+1),value});
                ++f.runs;
            };
            U32 left=0;
            codes(f,[&](U32 entry,U n) {
                while(n) {
                    const U32 line=f.y+y;
                    if(x && active!=entry) {
                        accept(line,active,f.x+left,std::min(f.right,f.x+x));
                        left=x;
                    }
                    active=entry;
                    auto take=std::min<U>(n,f.w-x);
                    x+=U32(take);n-=take;
                    if(x==f.w) {
                        accept(line,entry,f.x+left,f.right);
                        flush();
                        prev.swap(curr);
                        left=x=0;
                        if(f.interlace) {
                            y+=stride[pass];
                            while(y>=f.h&&pass<3) y=start[++pass];
                        } else ++y;
                        if(f.y+y!=line+1 || (line+1)%stripe==0) flush();
                    }
                }
            });
            flush();
            f.decoded=U(f.w)*f.h;
        }
    };

    Analysis analyze() {
        Shape g(height,width,frames.size());
        Analysis a(g);
        a.clock.width=g.w;a.clock.height=g.h;a.clock.loops=loops;
        const U n=tile::partitions(frames.size());
        std::vector<Decoder> decoders;
        decoders.reserve(n);
        for(U i=0;i<n;++i) decoders.emplace_back(*memory);
        tile::map_tiles({frames.size(),n,0,sizeof(Decoder)},[&](U i,U tick) {
            decoders[i].decode(frames[tick],updates.data());
        },[&](U i){
            const auto& last=frames.back();
            return U((i<frames.size()?frames[i].data.data():last.data.data()+last.data.size())-frames[0].data.data());
        });
        Pyramid tree(g,frames[0].ctrl.transparent<0?background:clear,a.events);
        a.clock.delay.reserve(frames.size());
        struct Update {U32 tick;U next;};
        tile::Buffer<U> first(*memory);
        tile::Buffer<Update> links(*memory);
        const U nrows=(height+stripe-1)/stripe;
        std::fill_n(first.resize(nrows).data(),nrows,UINT64_MAX);
        links.resize(updates.size());
        for(U32 t=0;t<frames.size();++t) {
            const auto& d=frames[t];
            a.clock.delay.push_back(d.ctrl.delay);
            a.decoded+=d.decoded;a.runs+=d.runs;a.discarded+=d.discarded;
        }
        // Only attach a stripe to descriptors that geometrically reach
        // it. Disposal is an event for the following tick on that stripe.
        for(U t=frames.size();t-->0;) {
            const auto& f=frames[t];
            for(U y=f.first;y<f.stop;++y) {
                const U at=f.offset+y-f.first;
                if(!updates[at].head && f.ctrl.disposal!=2) continue;
                links[at]={U32(t),std::exchange(first[y],at)};
            }
        }
        tree.map([&](U,U band,auto& owner) {
            tile::Buffer<Span> undo(*memory);
            const U32 lo=U32(band)*stripe,hi=lo+stripe;
            U32 due=UINT32_MAX;
            U at=first[band];
            while(at!=UINT64_MAX || due<frames.size()) {
                const U32 t=std::min(at!=UINT64_MAX?links[at].tick:UINT32_MAX,due);
                if(due==t) {
                    const auto& p=frames[t-1];
                    if(p.ctrl.disposal==2 && p.x<p.right && p.y<p.bottom) {
                        auto y=std::max(lo,p.y),end=std::min(hi,p.bottom);
                        owner.set(p.x,y,p.right,end,p.ctrl.transparent<0?background:clear);
                        owner.band.restored+=U(p.right-p.x)*(end-y);
                    }
                    for(auto s:undo) {
                        owner.set(s.left,s.top,s.right,s.bottom,s.color);
                        owner.band.restored+=s.right-s.left;
                    }
                    undo.clear();
                    due=UINT32_MAX;
                }
                if(at!=UINT64_MAX && links[at].tick==t) {
                    const auto disposal=frames[t].ctrl.disposal;
                    updates[at].each([&](Span r) {
                        if(disposal==3) for(U y=r.top;y<r.bottom;++y)
                            for(U x=r.left,j;x<r.right;x=j) {
                                U32 old=owner.grid.at(x,y);
                                j=x+1;
                                while(j<r.right&&owner.grid.at(j,y)==old) ++j;
                                if(old!=r.color) undo.push_back({U16(x),U16(j),U16(y),U16(y+1),old});
                            }
                        owner.set(r.left,r.top,r.right,r.bottom,r.color);
                    });
                    if(disposal==2 || !undo.empty()) due=t+1;
                    at=links[at].next;
                }
                owner.finish(t);
            }
        });
        a.restored=tree.restored;a.holds=tree.holds;
        a.work=tree.work;
        return a;
    }
};
inline Buffer tokenize_gif(Bytes input,Count& count) {
    auto a=GifReader(input).analyze();
    return tokenize(a.clock,Layout(a.clock.shape()),std::move(a.events),count);
}
} // namespace cca::field
