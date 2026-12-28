// Shared ABI for occupied lanes. Plane k is one machine word, independent
// of the number of live lanes. Mask and ordinal are always in logical order.
#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <utility>

namespace cca { namespace tiles {
enum class GeometryABI : uint8_t { Dictionary, Rows16, Spatial, BorrowedRows, Ranks32, Ranks16, Arrays, Paths, Probe };
enum class Contract : uint8_t { None, Prefix, Haar, Cover, Population, Ordinal, Rows, Offsets };
inline constexpr bool triangular(Contract x) {
    return x!=Contract::None && x!=Contract::Haar;
}
#define CCC_PHASE(...)
enum class Kernel : unsigned {
#define CCC_TILE(op,...) op,
#include "tile_program.def"
#undef CCC_TILE
    Basis, Count
};
struct Signature { const char* tag; GeometryABI layout; Contract contract; };
inline constexpr Signature signatures[]={
#define CCC_TILE(op,tag,view,tensor,...) {#tag,GeometryABI::view,Contract::tensor},
#include "tile_program.def"
#undef CCC_TILE
    {"basis",GeometryABI::Probe,Contract::Haar}
};
#undef CCC_PHASE
inline constexpr Signature signature(Kernel k) {return signatures[unsigned(k)];}

// A row with a fixed tensor shape supplies the extent directly from
// its signature. Variable domains provide the occupied width at issue.
inline constexpr unsigned columns_per_row(Kernel op) {
    switch(op) {
#define CCC_TILE(...)
#define CCC_PHASE(...)
#define CCC_PROJECT(kind,before,after,width) case Kernel::kind:return width;
#include "tile_program.def"
#undef CCC_PROJECT
#undef CCC_PHASE
#undef CCC_TILE
    default:return 0;
    }
}

using Slot16=uint16_t;
using Slot32=uint32_t;
using Slot64=uint64_t;

inline constexpr uint64_t SPLITMIX64_GAMMA = 0x9e3779b97f4a7c15ULL;
inline constexpr uint64_t SPLITMIX64_MUL1  = 0xbf58476d1ce4e5b9ULL;
inline constexpr uint64_t SPLITMIX64_MUL2  = 0x94d049bb133111ebULL;

template<class T> inline T scramble(T x) {
    x=x+SPLITMIX64_GAMMA;
    x=(x^(x>>30))*SPLITMIX64_MUL1;
    x=(x^(x>>27))*SPLITMIX64_MUL2;
    return x^(x>>31);
}

inline uint64_t hash_bytes(std::string_view bytes,uint64_t seed=0) {
    for(char b:bytes) seed=scramble(seed^uint8_t(b));
    return seed;
}

inline std::pair<double,double> chirp_sinusoid(double turn,double u) {
    return {std::cos(turn*u*u),std::sin(turn*(u-u*u))};
}

template<class T, unsigned N> struct Planes {
    T mask[N];
    enum : unsigned { width=8*sizeof(T) };
    static inline T below(unsigned n) {return n>=width ? T(~T(0)) : T((T(1)<<n)-1);}
    static inline unsigned rank(T occupied,unsigned i) {
        return std::popcount(T(occupied&below(i)));
    }
    static inline T lane(unsigned i) {return T(T(1)<<i);}
    template<class F> inline void each(F emit) const {
        for(unsigned p=0;p<N;++p) {
            unsigned k=0;
            for(auto live=mask[p];live;live=T(live&(live-1))) {
                emit(p,unsigned(std::countr_zero(live)),k++);
            }
        }
    }
};
using Sites=Planes<Slot16,4>;
// Before rank projection, index is a width statistic. Afterwards it
// is the first value rank of the word. next skips empty words, so a
// packed byte uses at most eight ranked reads even on a sparse field.
struct Presence {
    Slot64 mask,index,next;
};
enum CodeFlags : unsigned { ByteField=1, FixedSites=2, Zigzag=4, OmitZero=8 };
enum CodePlane : unsigned { SignBit=64, AllBits=65 };
template<class T> inline auto unsigned_zigzag(T v) {return (v<<1)^(0-(v>>63));}
template<class T> inline auto signed_unzigzag(T v) {return (v>>1)^(0-(v&1));}
template<class T> inline auto absolute_value(T v) {auto s=0-(v>>63);return (v^s)-s;}

// Concatenate the occupied 64-way trees and their dense destination
// views by independent ranks. Only the support words actually present
// in the wire have an ordinal, including the implicit one-site root.
// Flags mark tagged faults (bit 0) and a one-row root (bit 1).
// Only the root and the downward scan publish positions.
struct RankRun {Slot64 values,parents,count,flags;};
struct ByteRoot {
    Slot64 word,row,extent,wire,count,values,head,shift,target;
};
template<class T> inline T first_child(T rank,T root) {return rank-root+1;}

struct RankHeader:Sites {uint8_t more[4];};
// A sorted stream of occupied claims projects directly to any ancestor
// level. Inputs are positions, measured masks, aligned words, address-mask
// pairs or packed channel records. Every row owns its compact output.
enum class ClaimSource : Slot32 { Ordinals, Measured, Words, Pairs, Channel };
struct MaskColumn {
    Slot64 input,count,base,format;
    Slot64 destination,first,last,length,column;
    ClaimSource source() const {return ClaimSource((format>>8)&255);}
    unsigned channel() const {return unsigned(format>>16);}
    unsigned shift() const {return unsigned(format&255);}
};
struct OctetRow {Slot64 input,count,masks,used,column;};
struct ClaimPair {Slot64 site,bits;};
// Persistent display state contains ranked values for live sites.
// Offsets in the cursor slab are measured in bytes. The source word
// lives on the separate immutable pages of the temporal decoder.
struct DisplayCell {Slot64 mask,values,spare,room;};
struct DisplayLayer {Slot64 width,height,channel[4];};
struct DisplayDelta {Slot64 source,cell,prior;};
template<class T> inline T half_floor(T x) {return (x>>1)|(x&0x80000000u);}
template<class T> inline T haar_side(T delta,T odd) {
    return (delta&(odd-1))-half_floor(delta);
}
inline void s_transform_fwd(int64_t a,int64_t b,int64_t& lo,int64_t& hi) {
    hi=a-b;
    lo=b+(hi>>1);
}
inline void s_transform_inv(int64_t lo,int64_t hi,int64_t& a,int64_t& b) {
    b=lo-(hi>>1);
    a=b+hi;
}
template<class T> inline std::array<T,4> opponent(std::array<T,4> c) {
    return {c[1]+c[0],c[0],c[2]+c[0],c[3]};
}
struct LowPoint {Slot32 tick,site,colour;};
struct LowBand {
    Slot64 mask,values,ticks,target,quads,receipt;
    Slot32 site,stride,initial,root;
};
constexpr Slot32 neutral_bgra=0xff808080u;
struct CarryMap {
    Slot64 input,output,offsets;
    Slot32 count,clocks;
};
template<class T> inline T insert_carry(T mode,T tick,T next) {
    return ((mode==2)|(mode==3))&(tick+1<next);
}
struct ClaimRows {Slot64 points,lines,time,claims,index,words,maps;};
// Payload bytes produced by direct AIR or its tensor epilogue travel
// with the result to its existing channel reduction. They are never
// part of the order key, the sparse mask, or the canonical stream.
struct RankItem {Slot32 tick,air_bytes;Slot64 base,word;};
struct RankSegment {Slot64 offset,base,end;};
struct DirectoryMap {Slot64 source,output,parts,words,stride;};
// A presence ballot selects occupied results, then the beginnings
// of equal-key groups in their stable order. Each pass has one
// ordinal per 32 candidates and no per-candidate position array.
enum class HeadKey : Slot64 { Present, Tick, LowRow, LowTick };
struct RecordMap {
    Slot64 source,segments,positions,masks,bases,output,count;
    HeadKey key;
};
struct ChannelRow {
    Slot64 input,count,output;
    Slot32 digits[4],more[4];
    Slot64 column;
};
// Four channels, one digit and at most two excess bytes per channel.
template<class T> inline auto spatial_stride(T columns) {
    return sizeof(RankHeader)+12*columns;
}
using Register=Planes<Slot64,1>;
using Halves=Planes<Slot32,2>;

// The first four rows of each 32-site ballot. Remaining rows are
// the bit planes of max(0, longest matching length - 2). The count
// depends only on the installed dictionary.
enum : unsigned { Candidates, Crossed, Changes, Overhang, Extent };
inline unsigned relation_width(unsigned longest) {
    return Extent+std::bit_width(longest>2?longest-2:0u);
}
// The overhang of a single ballot is at most the maximum word width
// minus one. The unused high bits count locally eliminated alternatives.
constexpr unsigned reach_mask=255u;
template<class T> inline auto prefer_first(T a,T b) {return a>(b&~1u);}
// The low octet is the selected overhang. Two adjacent octets describe
// the input and output port ranges. Bit 31 marks unresolved overlap.
// The latter three fields expire as soon as an open leaf is scheduled.
struct Selection {
    Slot64 starts;
    Slot32 rank;
    Slot32 overhang;
};
// The first bitmap ranks a group of 32 octets. Its second bitmap
// selects the child in constant work regardless of the branch degree.
struct Arc {Slot32 child; Slot16 id,groups;};
struct Thirds {Slot64 word[8];};
constexpr unsigned pair_entries=1u<<16;
struct Successors {Slot32 bits,first;};
template<class Word,class Pop>
inline auto rank_before(Word mask,Word bit,Pop pop) {return pop(mask & (bit-1));}
// base names the fragment covering the first byte. Bit j marks a
// boundary after byte j inside the 64-byte word. Address addition
// is unsigned so a fragment may lie before its logical position.
struct SpanIndex {Slot64 base,ends;};
// Paths in a single seam have a common row, inner and column shape.
// The descriptor is broadcast to all its output cells.
struct PathProduct {
    Slot64 left,right,output,order;
    Slot32 rows,inner,cols,reserved;
};
// For a 64-byte transfer, PathProduct::left references this input,
// right is the logical start and inner is the owned width. Each start
// is followed through at most the immutable dictionary's maximum depth.
struct WordSource {
    Slot64 length,source,parts,index;
    Slot32 entries,reverse;
};
struct WordChoice {Slot64 starts,numeric;};
struct WordRank {
    Slot64 selection,choice;
    Slot32 count,base,overhang,resolved;
};
// A wire leaf and the occupied words recovered from it. The first
// active site in the intersection owns a word, even across a mask seam.
struct WireLeaf {Slot64 base,mask,rank,heads,escapes;};
struct WireSection {Slot64 begin,width;Slot32 group,first;};
struct WireWord {Slot64 key,base,mask,rank;};
struct WireTrack {Slot64 first,last,index,carry;};
struct WireTarget {Slot64 entries,escapes,marks,stops,runs,tracks;};
constexpr unsigned word_header_bytes=32;
template<class T> inline T wire_address(T j,T rank,T carry) {
    // Align independently. The subtraction of two rounded positions
    // can consume at most seven bytes of their distance.
    return ((word_header_bytes+7)*j+rank+carry)&~Slot64(7);
}
struct SpanView {Slot64 displacement,end;};
// Shape and strides of a physical view follow Mesh section 2.
// All offsets are byte offsets relative to the named storage, even when
// a smaller physical row is a slice of the original.
enum mesh_tile_dtype : uint8_t {TILE_U8,TILE_I16,TILE_I32,TILE_I64,TILE_F32,TILE_F64,TILE_BIT1,TILE_F16};
struct mesh_tile {
    Slot32 slab_idx,base_page;
    Slot64 byte_off;
    Slot32 rows,cols,stride_r,stride_c;
    uint8_t dtype,owner_rank;
    Slot16 flags;
};
// Transpose of a live pair of bit matrices. Rows are changes of two
// masks, columns are the beginnings of maximal common supports. There
// are popcount(starts) output pairs for this invocation, no empty tiles.
// A column owns at most 32 compressed sub-blocks. A link below 256
// is its own literal. All other links name an earlier phrase in the
// same reset interval, in the global ordinal coordinates of the frame.
struct CodeWindow {
    Slot64 lengths,source,links,blocks;
    Slot32 bits,minimum,epoch,head,capacity,carry,filled,reserved;
};
struct PhraseTable {
    Slot64 links,words,starts,hints;
    Slot32 count,extent,alpha,used,active,skipped;
};
template<class T> inline auto width_change(T width,T clear) {
    return ((clear*0+1)<<width)-(clear+1);
}
template<class T> inline auto code_link(T ordinal,T epoch,T symbol,T clear) {
    return ordinal-epoch+symbol+254-clear;
}
// Compressed phrase index. The last run length and phrase length occupy
// 12 bits each, followed by an eight-bit palette index. Both references
// name shorter prefixes in the same immutable index.
// AIR reads the (end,parent) and (term,jump) pairs as 64-bit units.
struct alignas(Slot64) IndexedWord {
    Slot32 end,parent,term,jump;
    Slot32 size() const {return (term>>12)&4095;}
    Slot32 tail() const {return term&4095;}
    Slot32 index() const {return term>>24;}
};
// Every 128 decoded positions share one hint into the monotone phrase
// ends. Only a nonempty intersection has an IndexedHit. Its destination
// is a prefix within one square, never an offset into an index plane.
struct IndexedShape {
    Slot64 words,hints,starts,hits,counts;
    Slot32 width,height,x,y,right,bottom,columns,interlace;
    static constexpr unsigned shift=7;
};
struct IndexedHit {
    Slot32 first,begin,shape;
    Slot32 left() const {return shape&31;}
    Slot32 length() const {return ((shape>>5)&31)+1;}
    Slot32 count() const {return ((shape>>10)&31)+1;}
    Slot32 line() const {return (shape>>15)&31;}
    Slot32 offset() const {return (shape>>20)&2047;}
};
struct IndexedGroup {Slot64 hits,output,offsets,base;};
struct IndexedRows {
    Slot64 words,palette,groups,spans;
    Slot32 alpha,colours;
};
// With field[0] the unsigned key, each row owns a contiguous run of
// records. The prefix array is in (key digit, input row) order.
struct DigitRun {
    Slot64 source,destination,prefix,rows,ordinal;
    Slot32 words,count,shift,wide;
    Slot64 column;
    static constexpr unsigned radix=32,depth=5;
};
// A sparse row domain is a mask and one page offset per set bit.
// Indexed input initially supplies unsorted source-row offsets. After
// rank projection every entry points to [draw, starts, colours...].
struct alignas(Slot64) PaintCounts {Slot32 rows,sites,runs,invalid;};
struct RowProjection {Slot64 source,destination;Slot32 count,pad;};
struct Epoch {
    Slot64 index;
    Slot32 rows,discard;
    Slot32 clear,pad;
};
struct StripMap {
    Slot64 events,steps,runs,summary;
    Slot32 bit;
    Slot16 count,ordinal;
};
struct alignas(Slot64) StripMask {Slot32 occupied,boundary;};
// Site order also orders refinement actions at that site. Refinement
// records borrow the significance run that established their addresses.
enum BindingMode : unsigned { BindingFold=8, BindingPrefix=16 };
struct BindingEntry {Slot64 target,value;};
struct Refinement {Slot64 sites,values,count,code;};
struct alignas(Slot64) StepBits {Slot32 draw,clear;};
struct TimeBits {Slot64 draw,clear;};
struct Incidence {Slot64 step,output;Slot32 starts;Slot16 count,column;};
// One cut through a 32-column display row. The map carries only view
// offsets and register masks. The result is a ballot and one (mask,
// offset) pair per retained run. Rank zero is the incoming display.
struct TimeView {
    Slot32 occupied,boundary,pieces,cuts;
    Slot64 times,runs,background,keep,restore;
    Slot32 seed,count;
};
struct PatchRow {
    Slot32 mask,starts;
    Slot64 colour;
    Slot32 edges() const {return starts|((mask<<1)&~mask);}
    Slot32 read(const uint8_t* base,Slot32 bit,Slot32 seed) const {
        if(!(mask&bit)) return seed;
        auto* values=reinterpret_cast<const Slot32*>(base+colour);
        return values[std::popcount(starts&(bit|(bit-1)))-1];
    }
};
struct BlendMap {Slot64 earlier,later,result;};
struct EndpointMap {TimeView view;Slot64 carry,shown;};
struct TimelineMap : TimeView {
    Slot32 shown,visible;
    Slot64 initial;
    Slot32 pass,carried;
    Slot64 carry;
    Slot64 heads,values,receipt;
};
template<class T> inline T change_times(T draw,T clear,T restore,T incoming,T valid) {
    return (draw|((clear|(draw&restore))<<1)|incoming)&valid;
}
// Each row selects one sorted subspan and one shared filter. The lower
// 16 bits describe occupied columns. Result is the cell of the reader.
struct Measurement {Slot32 start,count; Slot64 weights,output,result;};
struct FilterSpan {
    Slot64 weights;
    Slot32 begin,end,parent,taps;
    Slot32 bytes,pad;
};
constexpr Slot32 no_clock=~Slot32(0);
struct SampleRun {Slot64 points,count;};
struct ClockRow {
    Slot64 runs,parts,bound,filters,points,first;
    Slot64 sources,direct,targets,changes,products,operations,quads;
    Slot64 measures,results,storage,capacity,column;
};
struct ResultCell {Slot64 address;Slot32 tick,air_bytes;};
// A source holds the byte address in the high bits and occupied columns
// in the low 16. Each set start stores one quad, including for long runs.
// At release the packed input becomes its measured spill length. Once
// the entire panel is solved, the head of its incidence list becomes
// the target offset. Nothing can read that list after the last level.
struct UndoRow {
    Slot64 support,occupied,values;
    union {Slot64 first=0;Slot64 target;};
    Slot64 word;
};
struct UndoTerm {
    Slot64 support,values;
    int64_t weight;
    Slot64 next;
};
struct Point {
    Slot32 tick;
    Slot16 starts,channels;
    Slot64 source;
    Slot16 mask() const {return Slot16(source);}
    unsigned size() const {return std::popcount(mask());}
    unsigned rank(Slot32 bit) const {return std::popcount(starts&((bit<<1)-1))-1;}
};
constexpr int8_t opponent_matrix[16]={0,1,0,0, 1,-1,0,0, 0,-1,1,0, 0,0,0,1};
// The same sparse 4x4 product is evaluated over scalar, SIMD and AIR
// values. Only actual matrix entries introduce arithmetic instructions.
template<class T> inline auto opponent_product(const T (&input)[4],unsigned i) {
    auto value=input[0];
    bool empty=true;
    for(unsigned j=0;j<4;++j) {
        auto k=opponent_matrix[4*i+j];
        if(!k) continue;
        if(empty) {value=k>0?input[j]:0-input[j];empty=false;}
        else value=k>0?value+input[j]:value-input[j];
    }
    return value;
}
// The two endpoints share one spatial support. Input uses one packed
// pair of BGRA pixels per corner. One physical row covers up to 16
// columns at one time. Its three output bands are strided Point views,
// followed by compact runs of quads. Values is measured in quads.
// The incoming ballot and the union of live instants determine the
// next allocation. Footprint counts logical changed columns. Lifted
// counts touched input pairs, independently of changes in the low band.
struct BandRow {
    Slot32 active,starts;
    Slot64 instants;
    Slot32 footprint,lifted;
    Slot32 edges() const {return starts|((active<<1)&~active);}
};
struct Support {
    Slot32 active0,starts0,active1,starts1;
    Slot64 line0,line1;
    Slot32 pieces,cuts,width,stride;
    Slot64 empty,instants,ticks,runs,sites,heads,values,receipt;
    Slot64 independent;
};
// The receipt precedes the compact runs. Direct is indexed in those
// retained runs. It is independent of the width of the time panel.
struct LiftCounts {
    Slot64 direct;
    Slot16 count,sites,temporal,digit_units;
};
struct LiftLayout {
    Slot64 runs,labels,digits,front,back,direct;
    Slot32 left,right,count,column;
};
constexpr Slot32 digit_unit=3*sizeof(RankHeader);
struct SiteRun {
    Slot64 offset;
    Slot32 tick;
    Slot16 starts,columns;
    auto digit_bytes() const {return 3*spatial_stride(std::popcount(columns));}
};
struct LiftSite {Slot64 pair[4];};
// Arithmetic is componentwise floor mean on eight unsigned byte lanes.
// The two display endpoints occupy the low and high halves of a word.
template<class V> inline V mean_pair(V x,V y) {
    return (x&y)+(((x^y)&0xfefefefefefefefeULL)>>1);
}
template<class V,class Mean> inline auto square(const std::array<V,4>& p,Mean mean) {
    return std::array{mean(mean(p[0],p[2]),mean(p[1],p[3])),
                      (p[0]^p[1])|(p[2]^p[3])|(p[0]^p[2])};
}
struct LiftRun {
    Slot64 offset;
    Slot32 first;
    Slot16 starts,columns;
    Slot64 target;
    Slot32 tick;
    Slot16 stride,values;
};
constexpr int8_t spatial_matrix[16]={1,1,1,1, 1,-1,1,-1, 1,1,-1,-1, 1,-1,-1,1};
constexpr int8_t lift_entry(unsigned row,unsigned col) {
    return spatial_matrix[4*(row/4)+col/4]*opponent_matrix[4*(row%4)+col%4];
}
constexpr unsigned lift_nonzeros() {
    unsigned n=0;
    for(unsigned i=0;i<16;++i) for(unsigned j=0;j<16;++j) n+=lift_entry(i,j)!=0;
    return n;
}
// Separable lowering of H (spatial) tensor O (opponent). The tensor
// engine takes the identical matrix from lift_entry above.
template<class T> inline auto lift_linear(const std::array<T,16>& raw) {
    std::array<T,16> out;
    for(unsigned c=0;c<4;++c) {
        T v[4];
        for(unsigned j=0;j<4;++j) {
            auto* p=raw.data()+j*4;
            T src[]={p[0],p[1],p[2],p[3]};
            v[j]=opponent_product(src,c);
        }
        auto a=v[0]+v[2],b=v[1]+v[3],u=v[0]-v[2],w=v[1]-v[3];
        out[c]=a+b;out[c+4]=a-b;out[c+8]=u+w;out[c+12]=u-w;
    }
    return out;
}
// In the opponent basis floor(R/2^s)-floor(G/2^s) is exactly
// floor(((R-G) + (G mod 2^s))/2^s). H0 +/- H1 contain twice the
// column sums. H2 contains the vertical difference and H3 the diagonal.
template<class T,class Floor> inline auto lift_round(const std::array<T,16>& h,Floor floor) {
    std::array<T,12> detail;
    for(unsigned c=0;c<4;++c) {
        auto left=h[c]+h[4+c],right=h[c]-h[4+c],vertical=h[8+c];
        if(c==1 || c==2) {
            left=left+((h[0]+h[4])&3);
            right=right+((h[0]-h[4])&3);
            vertical=vertical+(h[8]&1);
        }
        detail[c]=floor(left,2)-floor(right,2);
        detail[4+c]=floor(vertical,1);
        detail[8+c]=h[12+c];
    }
    return detail;
}
// A strip borrows the previous ballot and the longest possible incoming
// word at that ballot. Round up to a complete pair of 32-site rows.
// The right side needs just one following ballot (rounded to a pair).
// Only the interior owns selections. No strip reads a neighbour's results.
template<class T> inline T predecessor_rows(T longest,T internal) {
    return internal*(((longest+31+63)>>6)<<1);
}
struct Stripe {
    Slot64 length,words;
    Slot32 leaf_shift,reverse,entries,fragmented;
    Slot64 first;
    Slot32 planes,extended,longest,pitch;
    Slot32 thread,group,column,stripes;
    Slot64 source,parts,index,selection,offsets,destination,counts;
    static constexpr unsigned fields=16;
};
} }

// Shared Engram vocabulary and pre-action histories. Host evaluation
// and direct AIR emission instantiate the same order of all 24 heads.
namespace cca::tiles::engram {
enum Field {X0,X1,X2,X3,S0,S1,S2,E1,E2};
struct Head {Slot64 salt;unsigned n;Field field[5];};
inline constexpr Head heads[]={
    {0x243f6a8885a308d3ULL,2,{X1,X0}},
    {0x13198a2e03707344ULL,2,{X1,X0}},
    {0xa4093822299f31d0ULL,2,{X1,X0}},
    {0x082efa98ec4e6c89ULL,2,{X1,X0}},
    {0x452821e638d01377ULL,3,{X2,X1,X0}},
    {0xbe5466cf34e90c6cULL,3,{X2,X1,X0}},
    {0xc0ac29b7c97c50ddULL,3,{X2,X1,X0}},
    {0x3f84d5b5b5470917ULL,3,{X2,X1,X0}},
    {0x9216d5d98979fb1bULL,4,{X3,X2,X1,X0}},
    {0xd1310ba698dfb5acULL,4,{X3,X2,X1,X0}},
    {0x2ffd72dbd01adfb7ULL,4,{X3,X2,X1,X0}},
    {0xb8e1afed6a267e96ULL,4,{X3,X2,X1,X0}},
    {0xba7c9045f12c7f99ULL,2,{S0,X0}},
    {0x24a19947b3916cf7ULL,2,{S0,X0}},
    {0x0801f2e2858efc16ULL,3,{S0,E1,X0}},
    {0x636920d871574e69ULL,3,{S0,E1,X0}},
    {0xa458fea3f4933d7eULL,4,{S0,E2,E1,X0}},
    {0x0d95748f728eb658ULL,4,{S0,E2,E1,X0}},
    {0x718bcd5882154aeeULL,3,{S1,S0,X0}},
    {0x7b54a41dc25a59b5ULL,3,{S1,S0,X0}},
    {0x9c30d5392af26013ULL,3,{S0,X1,X0}},
    {0xc5d1b023286085f0ULL,4,{S0,X2,X1,X0}},
    {0xca417918b8db38efULL,4,{S2,S1,S0,X0}},
    {0x8e79dcb0603a180eULL,5,{S0,X3,X2,X1,X0}},
};
template<class T,class Emit> inline void keys(const std::array<T,9>& history,Emit emit) {
    for(unsigned i=0;i<std::size(heads);++i) {
        const auto& h=heads[i];
        auto v=scramble(history[h.field[0]]^h.salt);
        for(unsigned j=1;j<h.n;++j) v=scramble(v^history[h.field[j]]);
        emit(i,v);
    }
}
} // namespace cca::tiles::engram

