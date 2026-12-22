// Shortest paths on declared byte segments. All input bytes are ordinary
// atoms. Nothing in this module knows how to parse a source or a CL record.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <bit>
#include <compare>
#include <deque>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "land_markers.h"
#include "enclosure_fields.h"
#ifdef CCC_MESH
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include "mesh-as4-ane.h"
#include "mesh-matrix-codec.h"
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace py = pybind11;
namespace {
using Id = uint32_t;
using Count = uint64_t;
using Bytes = std::string_view;
using std::vector;
using std::invalid_argument;
constexpr Id none = std::numeric_limits<Id>::max();

#include "piece_parallel.h"
#include "piece_trace.h"

struct Node {
    vector<std::pair<uint8_t,Id>> next;
    Id end = none;
};

struct Trie {
    vector<Node> nodes;
    // Most match walks end after the atom or a pair. Index the second
    // byte directly and keep the less common tails sparse.
    std::array<uint64_t,1024> pairs{};
    // Displaced rows share storage without a dependent rank lookup.
    // A row only owns cells with a matching tag.
    struct Pair {Id owner=none, child=none;};
    std::array<Id,256> base{};
    vector<Pair> links;
    size_t limit = 1;
    // Byte i is always node i. Most subsequent nodes have few outgoing edges.
    Trie(const vector<std::string>& words, bool backwards) : nodes(256) {
        for (Id i=0; i<words.size(); ++i) {
            const auto &s=words[i];
            if (s.empty()) throw invalid_argument("empty piece");
            limit=std::max(limit,s.size());
            auto byte=[&](size_t j){return uint8_t(s[backwards ? s.size()-1-j : j]);};
            Id v=byte(0);
            for (size_t j=1; j<s.size(); ++j) {
                auto b=byte(j);
                auto u=successor(v,b);
                if (u==none) {
                    u=nodes.size();
                    nodes[v].next.emplace_back(b,u);
                    nodes.emplace_back();
                }
                v=u;
            }
            if (nodes[v].end!=none) throw invalid_argument("duplicate piece");
            nodes[v].end=i;
        }
        std::array<Id,256> order;
        for (Id v=0;v<256;++v) order[v]=v;
        std::sort(order.begin(),order.end(),[&](Id a,Id b){
            return nodes[a].next.size()>nodes[b].next.size();
        });
        links.resize(256);
        size_t first=0;
        for (Id v:order) {
            const auto& edges=nodes[v].next;
            if (edges.empty()) break;
            while (first<links.size() && links[first].owner!=none) ++first;
            size_t offset=first>=255 ? first-255 : 0;
            for (;offset<links.size();++offset) {
                bool free=true;
                for (auto [b,u]:edges)
                    if (offset+b<links.size() && links[offset+b].owner!=none) {free=false;break;}
                if (free) break;
            }
            if (offset+256>links.size()) links.resize(offset+256);
            base[v]=offset;
            for (auto [b,u] : edges) {
                pairs[v*4+(b>>6)]|=uint64_t(1)<<(b&63);
                links[offset+b]={v,u};
            }
        }
        links.shrink_to_fit();
    }

    Id successor(Id v, uint8_t b) const {
        for (auto [c,u] : nodes[v].next) if (b==c) return u;
        return none;
    }
    Id child(Id v,uint8_t b) const {
        if (v>=256) return successor(v,b);
        auto link=links[base[v]+b];
        return link.owner==v ? link.child : none;
    }
    unsigned possible(Bytes s,size_t end) const {
        unsigned k=(unsigned(uint8_t(s[end-1]))<<8)|uint8_t(s[end-2]);
        return unsigned(pairs[k>>6]>>(k&63))&1;
    }
    // Estimate only the scratch layout. Either choice follows the same
    // edges and carries the same register across every input byte.
    bool sparse_trace(Bytes s) const {
        size_t count=std::min<size_t>(32,s.size());
        unsigned hits=0;
        for (size_t i=2;i<=count;++i) hits+=possible(s,i);
        return hits*sizeof(Trace::Match)<=count*sizeof(Id);
    }
    // Search the 8 KiB presence plane without following any trie edge.
    // A run without a pair can only have atom winners.
    size_t next_end(Bytes s,size_t i) const {
        i=std::max<size_t>(i,2);
        if (i>s.size()) return i;
        auto hit=[&](size_t j) {return possible(s,j);};
        while (i+3<=s.size()) {
            auto bits=hit(i)|(hit(i+1)<<1)|(hit(i+2)<<2)|(hit(i+3)<<3);
            if (bits) return i+std::countr_zero(bits);
            i+=4;
        }
        while (i<=s.size() && !hit(i)) ++i;
        return i;
    }
    template<bool reverse, class F>
    void visit(Bytes s, size_t border, F f) const {
        size_t max=std::min(limit,reverse ? border : s.size()-border);
        Id v=none;
        for (size_t w=1; w<=max; ++w) {
            auto c=uint8_t(s[reverse ? border-w : border+w-1]);
            v=w==1 ? Id(c) : child(v,c);
            if (v==none) break;
            if (nodes[v].end!=none) f(nodes[v].end,w);
        }
    }
};

#include "piece_frontier.h"

struct Cost {
    size_t count=0;
    // Use the precision of the serialized scores on every target.
    double score=0;
};

struct ActionStore;
class Pieces {
    vector<std::string> words;
    vector<double> scores;
    bool last;
    Trie trie;
    vector<Id> length;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    vector<std::array<uint8_t,16>> short_words;
    std::array<uint8_t,384> extras{};
#endif
    vector<uint8_t> numeric;
    bool integral_ties = true;
    std::array<uint64_t,1024> interior{};
    mutable std::once_flag built;
    mutable std::unique_ptr<LastMachine> machine;
    mutable std::once_flag prepared;
    mutable std::shared_ptr<ActionStore> store;
public:
    Pieces(vector<std::string> w,vector<double> s,bool pathpiece)
        : words(std::move(w)), scores(std::move(s)), last(pathpiece), trie(words,last) {
        if (words.size()<256 || words.size()!=scores.size() || words.size()>=none)
            throw invalid_argument("need all bytes and one score per piece");
        for (Id i=0;i<256;++i)
            if (words[i].size()!=1 || uint8_t(words[i][0])!=i)
                throw invalid_argument("the first 256 pieces must be literal bytes");
        for (double x:scores) if (!std::isfinite(x))
            throw invalid_argument("nonfinite token score");
        for (double x:scores) if (!last && x!=0) integral_ties=false;
        for (const auto& s : words) {
            if (s.size()>=none) throw invalid_argument("piece length outside CCV1");
            length.push_back(s.size());
            numeric.push_back(std::all_of(s.begin(),s.end(),
                [](uint8_t x){return x>='0' && x<='9';}));
            for (size_t j=1; j<s.size(); ++j) {
                auto b=uint8_t(s[j]);
                interior[uint8_t(s[j-1])*4+(b>>6)]|=uint64_t(1)<<(b&63);
            }
        }
        if (last && trie.limit>16) throw invalid_argument("PathPiece width exceeds 16");
#if defined(__aarch64__) && defined(__AARCH64EL__)
        if (trie.limit<=16 && words.size()<=UINT16_MAX) {
            short_words.resize(words.size());
            for (size_t i=0;i<words.size();++i) {
                std::memcpy(short_words[i].data(),words[i].data(),length[i]);
                if (trie.limit<16) short_words[i][15]=uint8_t(length[i]);
                if (i>=256 && words.size()<=1024)
                    extras[(i-256)/2]|=uint8_t((length[i]-1)<<(4*(i&1)));
            }
        }
#endif
    }

    const LastMachine& frontier() const {
        if (!last) throw invalid_argument("longest-last order required");
        std::call_once(built,[&]{ machine=std::make_unique<LastMachine>(words); });
        return *machine;
    }
    ActionStore& actions() const;

    // Sealed strings have both endpoints. The same recurrence visits ends
    // for PathPiece-L and starts for MinGram and Land. The online compiler
    // can therefore stay cold until the first request for live actions.
    template<bool reverse, bool scored, bool digit_ties, bool sparse=false>
    auto path(Bytes s) const {
        const size_t n=s.size(), slots=std::bit_ceil(std::min(n,trie.limit)+1);
        const size_t mask=slots-1;
        vector<Cost> ring;
        std::unique_ptr<Id[]> choice;
        Trace trace;
        Savings saved;
        if constexpr (!reverse) {
            ring.resize(slots);
        }
        if constexpr (!sparse) choice=std::make_unique_for_overwrite<Id[]>(n);
        Cost best{};
        for (size_t i=1;i<=n;++i) {
            if constexpr (sparse) {
                size_t j=trie.next_end(s,i);
                saved.skip(j-i);
                best.count+=j-i;
                i=j;
                if (j>n) break;
            }
            const size_t b=reverse ? i-1 : n-i,wmax=std::min(i,trie.limit);
            Id v=uint8_t(s[b]),selected=v;
            const size_t atom=++best.count;
            if constexpr (scored) best.score+=scores[v];
            for (size_t w=2; w<=wmax; ++w) {
                v=trie.child(v,uint8_t(s[reverse ? i-w : b+w-1]));
                if (v==none) break;
                Id k=trie.nodes[v].end;
                if (k==none) continue;
                Cost c;
                if constexpr (reverse) c.count=saved.candidate(atom,w);
                else {
                    c=ring[(i-w)&mask];
                    ++c.count;
                }
                if (c.count>best.count) continue;
                if constexpr (scored) c.score+=scores[k];
                // ctok visits longest first and replaces a tied all-digit
                // winner with the next shorter candidate. We visit shortest
                // first. Ignore a longer digit string on such a tie.
                if (c.count==best.count) {
                    if constexpr (scored) if (c.score<best.score) continue;
                    if constexpr (digit_ties) if (c.score==best.score && numeric[k]) continue;
                }
                best=c;
                selected=k;
            }
            if constexpr (reverse) saved.append(atom-best.count);
            else ring[i&mask]=best;
            if constexpr (!sparse) choice[b]=selected;
            else if (selected>=256) trace.winners.emplace_back(i,selected);
        }
        if constexpr (reverse) {
            trace.count=best.count;
            trace.choice=std::move(choice);
            return trace;
        } else {
            vector<Id> out(best.count);
            for (size_t i=n,j=0; i; ++j) {
                Id k=choice[n-i];
                out[j]=k;
                i-=k<256 ? 1 : length[k];
            }
            return out;
        }
    }

    bool longest_last() const {return last;}
    size_t pair_bytes() const {
        return sizeof(trie.pairs)+sizeof(trie.base)+sizeof(Trie::Pair)*trie.links.size();
    }
    const vector<Id>& widths() const {return length;}
    bool sparse_matches(Bytes s) const {return trie.sparse_trace(s);}
    Trace trace(Bytes s) const {
        return trie.sparse_trace(s) ? path<true,false,false,true>(s) : path<true,false,false>(s);
    }
    size_t size() const {return words.size();}
    vector<Id> encode(Bytes s, bool digit_ties=false) const {
        if (last) {
            auto links=trace(s);
            vector<Id> out(links.count);
            links.visit<false>(reinterpret_cast<char*>(out.data()),s,length);
            return out;
        }
        if (integral_ties) return digit_ties ? path<false,false,true>(s) : path<false,false,false>(s);
        return digit_ties ? path<false,true,true>(s) : path<false,true,false>(s);
    }

    Bytes word(Id i) const {return words.at(i);}
    size_t limit() const {return trie.limit;}
    bool splittable() const {return integral_ties;}
    const auto& interior_pairs() const {return interior;}
    bool possible_pair(Bytes s,size_t cut) const {
        auto b=uint8_t(s[cut]);
        return (interior[uint8_t(s[cut-1])*4+(b>>6)]>>(b&63))&1;
    }
    bool crossed(Bytes s, size_t cut) const {
        if (!possible_pair(s,cut)) return false;
        const size_t reach=last ? s.size()-cut : cut;
        for (size_t d=1; d<trie.limit && d<=reach; ++d) {
            bool hit=false;
            auto visit=[&](Id,size_t w){ hit|=w>d; };
            if (last) trie.visit<true>(s,cut+d,visit);
            else trie.visit<false>(s,cut-d,visit);
            if (hit) return true;
        }
        return false;
    }

    template<class Word=Id> size_t expanded_length(Bytes ids) const {
        size_t n=ids.size()/sizeof(Word);
        auto pay=[&](size_t i) {
            Id k=read_id<Word>(ids.data()+i);
            if (k>=length.size()) throw invalid_argument("unknown piece ID");
            n+=length[k]-1;
        };
        size_t i=0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        // With at most 3 pages of compound IDs and widths through 16,
        // three pairs of register tables encode every width minus one.
        // A low ID byte selects the byte and nibble. The next plane
        // selects a page. Literal atoms have zero extra width.
        if (length.size()<=1024 && !short_words.empty() && ids.size()>=16*sizeof(Word)) {
            auto p=extras.data();
            auto a=vld1q_u8_x4(p),b=vld1q_u8_x4(p+64);
            auto c=vld1q_u8_x4(p+128),d=vld1q_u8_x4(p+192);
            auto e=vld1q_u8_x4(p+256),f=vld1q_u8_x4(p+320);
            uint8x16_t invalid=vdupq_n_u8(0);
            const auto high=uint8_t((length.size()-1)>>8),low=uint8_t(length.size()-1);
            for (;i+16*sizeof(Word)<=ids.size();i+=16*sizeof(Word)) {
                auto q=planes<Word>(ids.data()+i);
                auto x=q.val[0],page=q.val[1];
                auto bad=vorrq_u8(q.val[2],q.val[3]);
                auto over=vcgtq_u8(page,vdupq_n_u8(high));
                auto tail=vandq_u8(vceqq_u8(page,vdupq_n_u8(high)),vcgtq_u8(x,vdupq_n_u8(low)));
                invalid=vorrq_u8(invalid,vorrq_u8(bad,vorrq_u8(over,tail)));
                auto ix=vshrq_n_u8(x,1),jx=vsubq_u8(ix,vdupq_n_u8(64));
                auto lookup=[&](uint8x16x4_t lo,uint8x16x4_t hi,uint8_t tag) {
                    auto word=vqtbx4q_u8(vqtbl4q_u8(lo,ix),hi,jx);
                    return vandq_u8(word,vceqq_u8(page,vdupq_n_u8(tag)));
                };
                auto paired=vorrq_u8(lookup(a,b,1),vorrq_u8(lookup(c,d,2),lookup(e,f,3)));
                auto odd=vtstq_u8(x,vdupq_n_u8(1));
                auto w=vbslq_u8(odd,vshrq_n_u8(paired,4),paired);
                n+=vaddlvq_u8(vandq_u8(w,vdupq_n_u8(15)));
            }
            if (vmaxvq_u8(invalid)) throw invalid_argument("unknown piece ID");
        }
        for (;i+16*sizeof(Word)<=ids.size();i+=16*sizeof(Word)) {
            auto q=planes<Word>(ids.data()+i);
            auto m=compounds(q);
            if (std::popcount(m)>2) {
                // Unroll a dense set of lookups. Independent loads overlap
                // instead of waiting for a predecessor to clear its bit.
                auto data=reinterpret_cast<const uint8_t*>(ids.data()+i);
                if constexpr (sizeof(Word)==2) {
                    auto v=vld1q_u8_x2(data);
                    auto hi=vmaxq_u16(vreinterpretq_u16_u8(v.val[0]),vreinterpretq_u16_u8(v.val[1]));
                    if (vmaxvq_u16(hi)>=length.size()) throw invalid_argument("unknown piece ID");
                } else {
                    auto v=vld1q_u8_x4(data);
                    auto maximum=[](uint8x16_t a,uint8x16_t b) {
                        return vmaxq_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b));
                    };
                    auto hi=vmaxq_u32(maximum(v.val[0],v.val[1]),maximum(v.val[2],v.val[3]));
                    if (vmaxvq_u32(hi)>=length.size()) throw invalid_argument("unknown piece ID");
                }
                size_t sum=0;
#pragma clang loop unroll(full)
                for (unsigned j=0;j<16;++j) {
                    Id k=read_id<Word>(ids.data()+i+j*sizeof(Word));
                    sum+=length[k];
                }
                n+=sum-16;
                continue;
            }
            for (;m;m&=m-1) {
                // Each nibble indexes one ID, independent of its storage.
                pay(i+(std::countr_zero(m)/4)*sizeof(Word));
            }
        }
#endif
        for (;i<ids.size();i+=sizeof(Word)) pay(i);
        return n;
    }

    template<class Word=Id> void expand(char* dst, Bytes ids) const {
#if defined(__aarch64__) && defined(__AARCH64EL__)
        if (!short_words.empty()) {
            static constexpr uint8_t order[32]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
                                               16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
            // Each following ID guarantees at least one private output
            // byte. Only make full SIMD stores when this job owns the
            // next 15 bytes too. The final fragment writes exact widths.
            while (ids.size()>=31*sizeof(Word)) {
                auto q=planes<Word>(ids.data());
                auto out=reinterpret_cast<uint8_t*>(dst);
                auto m=compounds(q);
                if (std::popcount(m)>2) {
                    // This thread owns enough following bytes for overlapping
                    // 16-byte stores. Each next word replaces only padding.
                    auto emit=[&]<bool embedded>() {
#pragma clang loop unroll(full)
                        for (unsigned j=0;j<16;++j) {
                            Id k=read_id<Word>(ids.data()+j*sizeof(Word));
                            auto bytes=vld1q_u8(short_words[k].data());
                            vst1q_u8(out,bytes);
                            // Below sixteen bytes the last lane is padding.
                            // Reuse it for the displacement to the next word.
                            out+=embedded ? vgetq_lane_u8(bytes,15) : length[k];
                        }
                    };
                    if (trie.limit<16) emit.template operator()<true>();
                    else emit.template operator()<false>();
                    dst=reinterpret_cast<char*>(out);
                    ids.remove_prefix(16*sizeof(Word));
                    continue;
                }
                vst1q_u8(out,q.val[0]);
                for (;m;m&=m-1) {
                    unsigned j=std::countr_zero(m)/4;
                    Id k=read_id<Word>(ids.data()+j*sizeof(Word));
                    vst1q_u8(out+j,vld1q_u8(short_words[k].data()));
                    out+=length[k]-1;
                    if (j<15) vst1q_u8(out+j+1,vqtbl1q_u8(q.val[0],vld1q_u8(order+j+1)));
                }
                dst=reinterpret_cast<char*>(out+16);
                ids.remove_prefix(16*sizeof(Word));
            }
        }
#endif
        for (size_t i=0; i<ids.size();) {
            size_t stop=std::min(ids.size(),i+16*sizeof(Word));
            if (stop-i==16*sizeof(Word) && literal_group<true,Word>(ids.data()+i,dst)) {
                i=stop;
                dst+=16;
                continue;
            }
            for (;i<stop;i+=sizeof(Word)) {
                Id k=read_id<Word>(ids.data()+i);
                if (k<256) *dst++=char(k);
                else {
                    size_t n=length[k];
                    std::memcpy(dst,words[k].data(),n);
                    dst+=n;
                }
            }
        }
    }

    // PathPiece eqs. 2-5. For each occurrence [a,b) account for every
    // alternative with a break inside it OR a strict covering edge.
    // The reverse trie also gives suffix distances by relaxing incoming
    // edges in decreasing order of their right endpoint.
    void increases(Bytes s,vector<Count>& total) const {
        if (!last) throw invalid_argument("PathPiece traversal required");
        const size_t n=s.size();
        vector<size_t> left(n+1,n+1),right(n+1,n+1);
        vector<Id> choice(n+1);
        left[0]=right[n]=0;
        for (size_t b=1;b<=n;++b)
            trie.visit<true>(s,b,[&](Id k,size_t w){
                if (left[b-w]+1<=left[b]) {
                    left[b]=left[b-w]+1;
                    choice[b]=k;
                }
            });
        for (size_t b=n;b;--b)
            trie.visit<true>(s,b,[&](Id,size_t w){
                right[b-w]=std::min(right[b-w],1+right[b]);
            });
        for (size_t b=n;b;) {
            Id k=choice[b];
            size_t a=b-words[k].size();
            if (k>=256) {
                size_t best=n;
                for (size_t j=a+1;j<b;++j) best=std::min(best,left[j]+right[j]);
                for (size_t j=b;j<=std::min(n,a+trie.limit) && best>left[n];++j)
                    trie.visit<true>(s,j,[&](Id,size_t w){
                        if (j-w<=a && (j>b || j-w<a))
                            best=std::min(best,left[j-w]+1+right[j]);
                    });
                total[k]+=best-left[n];
            }
            b=a;
        }
    }
};

#include "piece_actions.h"
#include "piece_batches.h"
#ifdef CCC_MESH
#include "piece_mesh.h"
#endif

struct Census {
    vector<Count> counts;
    std::mutex lock;
    const Pieces& model;
    explicit Census(const Pieces& p): counts(p.size()), model(p) {}
    void observe(Bytes s,bool cost) {
        std::lock_guard guard(lock);
        if (cost) model.increases(s,counts);
        else for (auto k : model.encode(s)) ++counts[k];
    }
};

Bytes bytes(py::bytes b) {
    return {PyBytes_AS_STRING(b.ptr()),size_t(PyBytes_GET_SIZE(b.ptr()))};
}
} // namespace

PYBIND11_MODULE(_reference_pieces,m) {
    py::class_<Actions>(m,"Actions")
        .def_property_readonly("remaining",[](const Actions& a){return a.remaining;})
        .def_property_readonly("complete",[](const Actions& a){return !a.remaining;})
        .def_property_readonly("plans",[](const Actions& a){return a.compiled;})
        .def_property_readonly("periods",[](const Actions& a){return a.field.difficult.size();})
        .def("allows",&Actions::allows)
        .def("bits",[](Actions& a){
            const auto& row=a.row();
            return py::bytes(reinterpret_cast<const char*>(row.bits.data()),(a.field.pieces.size()+7)/8);
        })
        .def("take",[](Actions& a,Id k){a.take(k);})
        .def("read",[](Actions& a,py::buffer ids){
            auto buffer=ids.request();
            with_words(buffer,[&]<class Word>() {
                auto data=id_view<Word>(buffer);
                py::gil_scoped_release unlock;
                a.read<Word>(data,nullptr);
            });
        })
        .def("profile",[](Actions& a,py::buffer ids,bool full,bool overlap) -> py::tuple {
            auto buffer=ids.request();
            U forced=0,alternatives=0,peak=0;
            U compared=0,omitted=0,extra=0;
            double bits=0;
            std::unordered_set<const LiveRow*> seen;
            auto visit=[&](Id,const LiveRow& row){
                forced+=row.count==1;
                alternatives+=row.count;
                peak=std::max<U>(peak,row.count);
                bits+=std::log2(double(row.count));
                if (!overlap) return;
                // On the interior plateau every occurrence has the same
                // predicates. Keep all boundary and periodic observations.
                if (a.remaining>a.field.pieces.limit() && a.field.difficult.empty()
                    && !seen.emplace(&row).second) return;
                ++compared;
                for (Id k=0;k<a.field.pieces.size();++k) {
                    bool member=a.allows(k);
                    omitted+=member && !row.has(k);
                    extra+=!member && row.has(k);
                }
            };
            size_t n=with_words(buffer,[&]<class Word>() {
                auto data=id_view<Word>(buffer);
                py::gil_scoped_release unlock;
                return full ? a.read<Word>(data,visit,true) : a.read<Word>(data,nullptr,true);
            });
            if (overlap) return py::make_tuple(n,forced,alternatives,peak,bits,compared,omitted,extra);
            return py::make_tuple(n,forced,alternatives,peak,bits);
        },py::arg("ids"),py::arg("full")=true,py::arg("overlap")=false);
    m.def("literals",[](py::bytes x,bool compact){
        auto s=bytes(x);
        auto write=[&]<class Word>(){
            auto ids=allocate_result(s.size()*sizeof(Word));
            char* dest=PyBytes_AS_STRING(ids.ptr());
            if (s.size()<16384) widen<Word>(dest,s);
            else { py::gil_scoped_release release; widen<Word>(dest,s); }
            return ids;
        };
        return compact ? write.operator()<uint16_t>() : write.operator()<Id>();
    },py::arg("value"),py::arg("compact")=false);
    // For existing uint32 consumers and historical tape hashes only.
    // No widening is needed by either the host inverse or the verifier.
    m.def("ids32",[](py::buffer ids){
        auto buf=ids.request();
        if (!short_ids(buf)) throw invalid_argument("expected uint16 IDs");
        auto src=id_view<uint16_t>(buf);
        auto out=allocate_result(2*src.size());
        char* dst=PyBytes_AS_STRING(out.ptr());
        py::gil_scoped_release release;
        for (size_t i=0;i<src.size();i+=2) store_id<Id>(dst+2*i,read_id<uint16_t>(src.data()+i));
        return out;
    });
    m.def("mark",[](py::bytes x,bool caps){
        auto s=bytes(x);
        std::string out;
        { py::gil_scoped_release release; out=land::mark(s,caps); }
        return py::bytes(out);
    });
    m.def("unmark",[](py::bytes x) {
        auto s=bytes(x);
        land::Unmarker reader(Bytes::npos);
        { py::gil_scoped_release release; reader.read(s,0); }
        return py::bytes(reader.out);
    });
    py::class_<land::Unmarker>(m,"Unmarker")
        .def(py::init<size_t>())
        .def("read",[](land::Unmarker& reader,py::bytes x,size_t pos) {
            auto s=bytes(x);
            size_t at;
            { py::gil_scoped_release release; at=reader.read(s,pos); }
            if (!reader.done) return py::make_tuple(at,py::object(py::none()));
            return py::make_tuple(at,py::object(py::bytes(reader.out)));
        });
    py::class_<Replay>(m,"Replay").def_readonly("wire",&Replay::wire);
    auto engine=py::class_<Pieces>(m,"Pieces");
#ifdef CCC_MESH
    mesh_bind(m,engine);
#endif
    engine
        .def(py::init<vector<std::string>,vector<double>,bool>())
        .def("compile_last",[](const Pieces& p){
            py::gil_scoped_release unlock;
            const auto& a=p.frontier();
            return std::make_pair(a.table.size(),a.uncached);
        })
        .def("compile_check",[](const Pieces& p){
            py::gil_scoped_release unlock;
            const auto& q=p.actions().verifier();
            return std::make_tuple(q.group.size(),q.count,q.rounds,q.links.size()*sizeof(CheckRows::State));
        })
        .def("check_agreement",[](const Pieces& p){
            py::gil_scoped_release unlock;
            return p.actions().verifier().agreement(p);
        })
        .def("actions",[](const Pieces& p,U n,uint8_t lo,uint8_t hi) {
            if (lo>hi) throw invalid_argument("empty byte alphabet");
            return std::make_unique<Actions>(p,n,Interval{lo,hi},true);
        },py::keep_alive<0,1>())
        .def("field",[](const Pieces& p,Session& r){
            return std::make_unique<Actions>(p,r);
        },py::keep_alive<0,1>(),py::keep_alive<0,2>())
        .def("encode",[](const Pieces& p,py::bytes x,bool digit_ties,bool compact) {
            auto s=bytes(x);
            vector<Id> ids;
            { py::gil_scoped_release unlock; ids=p.encode(s,digit_ties); }
            if (!compact) return py::bytes(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(Id));
            require_width<uint16_t>(p);
            auto out=allocate_result(ids.size()*sizeof(uint16_t));
            char* dst=PyBytes_AS_STRING(out.ptr());
            py::gil_scoped_release unlock;
            copy_words<uint16_t>(dst,ids);
            return out;
        },py::arg("value"),py::arg("digit_ties")=false,py::arg("compact")=false)
        .def("decode",&expand_tape,py::arg("ids"),py::arg("workers")=0,py::arg("indexed")=false)
        .def("pack",&pack_tape<Id>)
        .def("pack16",&pack_tape<uint16_t>)
        .def("pack_indexed",&pack_indexed<Id>)
        .def("pack_indexed16",&pack_indexed<uint16_t>)
        .def("verify",&verify_tape);
    py::class_<Census>(m,"Census")
        .def(py::init<const Pieces&>(),py::keep_alive<1,2>())
        .def_property_readonly("counts",[](Census& c){
            std::lock_guard guard(c.lock);
            return c.counts;
        })
        .def("observe",[](Census& c,py::bytes x,bool cost) {
            auto s=bytes(x);
            py::gil_scoped_release unlock;
            c.observe(s,cost);
        });
}
