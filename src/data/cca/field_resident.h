// A resident square owns every 2x2 lift wholly inside it. The one low
// crossing the boundary is another sparse input to the same operation.
#pragma once
#include "field_project.h"

namespace cca::field::program {
constexpr U32 side=32,steps=5;
constexpr U32 root_slot=3*(side-1);
constexpr U32 first_row(U32 level) {return 3*(side-(side>>level));}
constexpr U32 row_number(U32 level,U32 y,U32 band) {
    return first_row(level)+(band?(side>>(level+1))+2*y+band-1:y);
}
constexpr U32 interval(U32 x,U32 n) {
    return (UINT32_MAX>>(32-n))<<x;
}

struct Low {
    Low* next;
    U32 tick,value;
};
struct Region {
    U32 column;
    Low* lows;
    Stream* fragment[root_slot+1];
    Arena records;
    Metrics tally;
};

struct State {
    // Unwritten coordinates always inherit the enclosing low. The bit
    // planes are local to one live view, independent of canvas extent.
    U32 occupied[63];
    U32 cells[1365];
    U32 seed;
    static constexpr U32 rows(U32 k) {return 64-(64>>k);}
    static constexpr U32 offset(U32 k) {return (4096-(4096>>(2*k)))/3;}
    U32 get(U32 k,U32 x,U32 y) const {
        return occupied[rows(k)+y]&(1u<<x)?cells[offset(k)+(side>>k)*y+x]:seed;
    }
    void set(U32 k,U32 x,U32 y,U32 value) {
        occupied[rows(k)+y]|=1u<<x;
        cells[offset(k)+(side>>k)*y+x]=value;
    }
};
struct Patch {
    U32 mask[side];
    U32 pixels[side][side];
    void reset() {std::fill_n(mask,side,0);}
    void set(U32 x,U32 y,U32 n,U32 color) {
        mask[y]|=interval(x,n);
        std::fill_n(pixels[y]+x,n,color);
    }
    U32 read(U32 x,U32 y,U32 old) const {
        return mask[y]&(1u<<x)?pixels[y][x]:old;
    }
};

struct Row {
    U16 valid,count;
    Quad data[side/2];
    void clear() {valid=count=0;}
    void put(U32 i,const Quad& value) {
        const U16 active=U16((value[0]!=0)+(value[1]!=0)+(value[2]!=0)+(value[3]!=0));
        data[count]=value;
        count+=bool(active);
        valid|=U16(bool(active)<<i);
    }
};

inline Quad unpack(U32 p) {
    return {U8(p),U8(p>>8),U8(p>>16),U8(p>>24)};
}
inline U32 pack(const Quad& p) {
    return U32(p[0])|(U32(p[1])<<8)|(U32(p[2])<<16)|(U32(p[3])<<24);
}
inline Quad opponent(Quad q) {
    const auto green=q[1];
    q[1]=q[0]-green;q[0]=green;q[2]-=green;
    return q;
}
inline Quad delta(Quad now,const Quad& prior) {
    for(int c=0;c<4;++c) now[c]-=prior[c];
    return now;
}
struct Bands {
    Quad low,x,y,xy;
    static Bands analyze(U32 a,U32 b,U32 c,U32 d) {
        const auto tl=unpack(a),tr=unpack(b),bl=unpack(c),br=unpack(d);
        Bands out;
        for(int i=0;i<4;++i) {
            const int left=(tl[i]+bl[i])>>1,right=(tr[i]+br[i])>>1;
            const int l=tl[i]-bl[i],r=tr[i]-br[i];
            out.low[i]=(left+right)>>1;
            out.x[i]=left-right;
            out.y[i]=(l+r)>>1;
            out.xy[i]=l-r;
        }
        return out;
    }
};

// Only these views escape a spatial owner. They live in the borrowed
// colour slot until the contraction has read its last input.
struct Signal {
    Samples history[root_slot+1];
    U64 base[root_slot+1];
    void receive(tiles::ColorSlot& slot,Metrics& m) {
        if(!slot.success) throw std::runtime_error("ANE colour projection failed");
        ++m.device.ane_calls;
        m.device.ane_ns+=slot.nanos;
        m.device.ane_color+=slot.used;
        m.device.ane_lanes+=slot.span;
        for(auto& h:history) for(auto* s=h.head;s;s=s->next) {
            if(s->offset==UINT32_MAX) continue;
            auto* p=s->values();
            for(int i=0,n=std::popcount(s->mask);i<n;++i) p[i]=slot.get(s->offset+i);
            s->count();
        }
    }
};
struct Resident {
    const Geometry& g;
    Worker& w;
    Region& result;
    U32 depth,left,top,levels;
    State state;
    Patch change;
    Arena& store;
    Signal& signal;
    tiles::ColorSlot* colour;
    U32 root;
    bool first;
    Resident(const Geometry& geometry,Worker& worker,Region& r,U32 d,U32 band,U32 background,
             Arena& a,Signal& signal,tiles::ColorSlot* slot):
        g(geometry),w(worker),result(r),depth(d),left(r.column*side),top(band*side),
        levels(std::min(d,steps)),store(a),signal(signal),colour(slot),root(0xff808080u),first(true) {
        state.seed=background;
        std::fill_n(state.occupied,63,0);
        change.reset();
    }
    void send(const Row& row,U32 index,U32 tick) {
        if(!row.valid) return;
        auto* s=signal.history[index].reserve(store,tick,row.valid);
        if(colour && colour->used+row.count<=colour->span) {
            s->offset=U32(colour->used);
            for(U32 i=0;i<row.count;++i) colour->put(row.data[i]);
        } else {
            result.tally.device.cpu_color+=row.count;
            for(U32 i=0;i<row.count;++i) s->values()[i]=opponent(row.data[i]);
            s->count();
        }
    }
    // Merge restore and paint claims at this clock before lifting.
    U32 inherited(U32 x,U32 y) const {return change.read(x,y,state.get(0,x,y));}
    void remember(Patch& undo,U32 x,U32 y,U32 n) const {
        undo.mask[y]|=interval(x,n);
        for(U32 k=x;k<x+n;++k) undo.pixels[y][k]=inherited(k,y);
    }
    void restore(const Patch& undo) {
        for(U32 y=0;y<side;++y) {
            auto m=undo.mask[y];
            change.mask[y]|=m;result.tally.restored+=std::popcount(m);
            while(m) {
                auto x=std::countr_zero(m);
                change.pixels[y][x]=undo.pixels[y][x];m&=m-1;
            }
        }
    }
    void terminal(U32 tick,U32 v) {
        if(v==root) return;
        Row row;
        row.clear();
        row.put(0,delta(unpack(v),unpack(root)));
        send(row,root_slot,tick);
        root=v;
    }
    void arrive(U32 t) {
        if(first && levels==depth && t) terminal(0,state.seed);
        first=false;
        bool live=true;
        for(U32 k=0;k<levels && live;++k) live=lift(k,t);
        if(levels==depth) {
            if(live && change.mask[0]) terminal(t,change.pixels[0][0]);
            else if(!t) terminal(0,state.seed);
        } else if(live && change.mask[0]) {
            result.lows=w.output.make<Low>(result.lows,t,change.pixels[0][0]);
        }
        change.mask[0]=0;
    }
    // In-place reduction. (y,x) in the new patch overwrites storage
    // whose last read is at most (2y+1,2x+1) in the old one.
    bool lift(U32 k,U32 t) {
        const auto& extent=g.axis[depth-k];
        const U32 span=side>>k;
        const U32 width=std::min(span,extent.x-(left>>k));
        const U32 rows=std::min(span,extent.y-(top>>k));
        U32 next=0;
        for(U32 j=0;j<rows;j+=2) {
            const U32 y=j/2,below=j+(j+1<rows);
            const U32 active=change.mask[j]|change.mask[below];
            U32 out=0;
            if(active) {
                Row horizontal,vertical,diagonal;
                horizontal.clear();vertical.clear();diagonal.clear();
                auto m=(active|(active>>1))&0x55555555u;
                result.tally.lifted+=std::popcount(m);
                for(;m;m&=m-1) {
                    const U32 i=std::countr_zero(m),x=i/2,right=i+(i+1<width);
                    U32 a=state.get(k,i,j),b=state.get(k,right,j);
                    U32 c=state.get(k,i,below),d=state.get(k,right,below);
                    U32 A=change.read(i,j,a),B=change.read(right,j,b);
                    U32 C=change.read(i,below,c),D=change.read(right,below,d);
                    if(!((A^a)|(B^b)|(C^c)|(D^d))) continue;
                    state.set(k,i,j,A);state.set(k,right,j,B);
                    state.set(k,i,below,C);state.set(k,right,below,D);
                    auto old=Bands::analyze(a,b,c,d),now=Bands::analyze(A,B,C,D);
                    horizontal.put(x,delta(now.x,old.x));
                    vertical.put(x,delta(now.y,old.y));
                    diagonal.put(x,delta(now.xy,old.xy));
                    if(now.low!=old.low) {
                        out|=1u<<x;
                        change.pixels[y][x]=pack(now.low);
                    }
                }
                send(horizontal,row_number(k,y,0),t);
                send(vertical,row_number(k,y,1),t);
                send(diagonal,row_number(k,y,2),t);
            }
            change.mask[j]=change.mask[below]=0;
            change.mask[y]=out;next|=out;
        }
        return next!=0;
    }
    void finish() {
        if(first && levels==depth) terminal(0,state.seed);
        auto send=[&](U32 i,U64 base) {signal.base[i]=base;};
        for(U32 k=0;k<levels;++k) {
            auto hi=g.axis[depth-k],lo=g.axis[depth-k-1];
            U32 x=left>>(k+1),y=top>>(k+1);
            const U32 count=std::min(side>>(k+1),lo.y-y);
            for(U32 i=0;i<count;++i) {
                const U64 start=U64(lo.y)*(hi.x-lo.x)+U64(y+i)*hi.x+x;
                send(row_number(k,i,0),U64(y+i)*(hi.x-lo.x)+x);
                send(row_number(k,i,1),start);
                send(row_number(k,i,2),start+lo.x);
            }
        }
        if(levels==depth) send(root_slot,0);
    }
};
} // namespace cca::field::program
