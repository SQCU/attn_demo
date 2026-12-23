// Compile the parser's explicit products to the native CL3 envelope and
// product-minus-predecessor frontiers. No inference from storage order.
#pragma once
#include "enclosure_plane.h"
#include "enclosure_octets.h"
#include <cmath>
#include <limits>
#include <numeric>
#include <zlib.h>

namespace enclosure {
using View = std::string_view;
using OctetView = std::span<const uint8_t>;

inline OctetView octet_view(View src) {
    return {reinterpret_cast<const uint8_t*>(src.data()),src.size()};
}
inline Bytes le(U x,unsigned n) {
    Bytes s(n,0);
    for (unsigned i=0;i<n;++i) s[i]=char(x>>(8*i));
    return s;
}
inline U word(View src,size_t at,unsigned n) {
    if (at>src.size() || n>src.size()-at || n>8) throw invalid_argument("short field");
    U value=0;
    for (unsigned i=0;i<n;++i) value|=U(uint8_t(src[at+i]))<<(8*i);
    return value;
}
inline void varint(Bytes& s,U n) {
    while (n>=128) {s.push_back(char(n|128));n>>=7;}
    s.push_back(char(n));
}
inline void blob(Bytes& s,View text) {
    varint(s,text.size());
    s.append(text);
}
inline void series(Bytes& s,const Index& values) {
    varint(s,values.size());
    for (auto v:values) varint(s,v);
}

struct Axis {
    Bytes name;
    Index ends;
    Bytes law;
    U first=0,stop=0;
    Index links; // predecessor plus one
    bool operator==(const Axis&) const = default;
    U last() const {return stop ? stop : ends.back();}
    U end(size_t d) const {return std::clamp(ends[std::min(d,ends.size()-1)],first,last());}
    struct Branch {
        U depth,parent;
        enum Step : uint8_t {unchanged,next,child} step;
        U digit;
    };
    // Coordinates follow Section.context. Signed bins use their integer
    // rank until display. An unpaired tail skips the missing contrast.
    Branch context(U local,U x) const {
        U d=std::upper_bound(ends.begin(),ends.end(),x)-ends.begin();
        if (law=="chain" && x) return {d,x-1,Branch::next,0};
        if (!d || d!=local) return {d,x,Branch::unchanged,0};
        if (law=="tree") return {d,(x-1)/2,Branch::child,(x+1)&1};
        if (law=="band") return {d,x/2,Branch::child,x&1};
        if (law=="linked") {
            U prev=links.at(x);
            if (!prev || prev>x) throw invalid_argument("invalid linked predecessor");
            return {d,prev-1,Branch::child,x};
        }
        if (law=="signed") {
            U negative=x&1,magnitude=x/2+negative,q=magnitude/2;
            return {d,2*q-(q?negative:0),Branch::child,
                    negative?U(0)-(magnitude&1):(magnitude&1)};
        }
        if (law!="fold") throw invalid_argument("unknown axis law");
        U index=x-ends[d-1],digit=index&1;
        for (U k=d-1;k>0;--k) {
            index/=2;
            U parent=ends[k-1]+index;
            if (parent<ends[k]) return {d,parent,Branch::child,digit};
        }
        return {d,0,Branch::child,digit};
    }
    // Product intervals whose synthesis reaches any requested leaf.
    // Odd folded tails follow the carried node at its actual level.
    Intervals intersecting(U lo,U hi) const {
        hi=std::min(hi,last());
        if (lo>=hi) return {};
        if (law!="fold") return {{lo,hi}};
        Intervals result{{0,1}};
        for (size_t d=1;d<ends.size();++d) {
            auto shift=ends.size()-d;
            U a=ends[d-1]+(shift>=64?0:lo>>shift);
            U b=ends[d-1]+(shift>=64?0:(hi-1)>>shift)+1;
            b=std::min(b,ends[d]);
            if (a<b) result.emplace_back(a,b);
        }
        return result;
    }
    static Axis fixed(Bytes name,U n) {return {std::move(name),{n},"fixed"};}
    static Axis folded(Bytes name,U n) {
        Index widths{n};
        while (n>1) { n-=n/2; widths.push_back(n); }
        std::reverse(widths.begin(),widths.end());
        return {std::move(name),std::move(widths),"fold"};
    }
    static Axis centered(U n) {
        Index sizes;
        for (U v=1;v<n;v=v*2+1) sizes.push_back(v);
        sizes.push_back(n);
        return {"bin",std::move(sizes),"signed"};
    }
    void emit(Bytes& out,const Axis& q,bool last) const {
        unsigned mask=(name!=q.name)|((law!=q.law)<<1)|((first!=q.first)<<2)|
            ((stop!=q.stop)<<3)|((ends!=q.ends)<<4)|((links!=q.links)<<5)|
            (last<<6)|((ends!=q.ends && ends.size()!=1)<<7);
        out.push_back(char(mask));
        if (mask&1) blob(out,name);
        if (mask&2) blob(out,law);
        if (mask&4) varint(out,first);
        if (mask&8) varint(out,stop);
        if (mask&16) {
            if (mask&128) series(out,ends);
            else varint(out,ends[0]);
        }
        if (mask&32) series(out,links);
    }
};

using Axes=std::vector<Axis>;
struct Product {
    Bytes family;
    Axes axes;
    U channels=1;
    Headers components;
    U positive=0,negative=0,temporal=0,instance=0;
    Index parents;
    Bytes encoding="signed";
    bool operator==(const Product&) const = default;
    static Product octets(Bytes role,U n,U ordinal=0,Index needs={},Bytes name="byte") {
        return {std::move(role),{Axis::fixed(std::move(name),n)},1,{"value"},127,128,0,
                ordinal,std::move(needs),"octet"};
    }
    unsigned scalar() const {
        if (encoding=="signed") return 0;
        if (encoding=="observed") return 1;
        if (encoding=="octet") return 2;
        throw invalid_argument("unknown value representation");
    }
    unsigned emit(Bytes& out,U i,const Product& q) const {
        unsigned mask=(family!=q.family)|((instance!=i)<<1)|((parents!=q.parents)<<2)|
            ((encoding!=q.encoding || positive!=q.positive || negative!=q.negative)<<3)|
            ((channels!=q.channels)<<4)|((components!=q.components)<<5)|
            ((temporal!=q.temporal)<<6)|((axes!=q.axes)<<7);
        if (mask&1) blob(out,family);
        if (mask&2) varint(out,instance);
        if (mask&4) {
            varint(out,parents.size());
            for (auto j:parents) varint(out,i-j);
        }
        if (mask&8) {blob(out,encoding);varint(out,positive);varint(out,negative);}
        if (mask&16) varint(out,channels);
        if (mask&32) {
            varint(out,components.size());
            for (auto& s:components) blob(out,s);
        }
        if (mask&64) varint(out,temporal);
        if (mask&128) {
            for (size_t j=0;j<axes.size();++j)
                axes[j].emit(out,j<q.axes.size()?q.axes[j]:Axis{},j+1==axes.size());
        }
        return mask;
    }
    // The key identifies the enclosing product and the role at this depth.
    // No input ordinal among retained siblings, payload or tape length.
    uint16_t scope(U depth,U local) const {
        Bytes tag;
        blob(tag,family);
        varint(tag,axes.size());
        for (const auto& a:axes) {blob(tag,a.name);blob(tag,a.law);}
        varint(tag,components.size());
        for (auto& c:components) blob(tag,c);
        blob(tag,encoding);
        varint(tag,depth);
        varint(tag,local);
        return uint16_t(4+crc32(0,octet_view(tag).data(),uInt(tag.size()))%65532);
    }
};

struct Shell {
    U depth,root,local;
    Frontier frontier;
    uint16_t scope;
};

// The header is itself a sparse edit of the preceding product. Nothing
// below this boundary takes a source format, example, token count or chart.
struct HeaderInput {
    View rest;
    ReadEffects::Allowance* credit=nullptr;
    View take(U n) {
        if (n>rest.size()) throw invalid_argument("incomplete declaration");
        auto result=rest.substr(0,n);
        rest.remove_prefix(n);
        return result;
    }
    uint8_t byte() {return uint8_t(take(1)[0]);}
    U number() {
        U answer=0;
        for (unsigned shift=0;shift<64;shift+=7) {
            auto b=byte();
            if (shift==63 && b>1) break;
            answer|=U(b&127)<<shift;
            if (b<128) {
                if (shift && !b) throw invalid_argument("redundant declaration digit");
                return answer;
            }
        }
        throw invalid_argument("oversized declaration integer");
    }
    void finish() const {
        if (!rest.empty()) throw invalid_argument("trailing declaration bytes");
    }
    Bytes string() {return Bytes(take(number()));}
    Index numbers() {
        Index result;
        U n=number();
        if (credit) credit->take(n,sizeof(U));
        for (;n;--n) result.push_back(number());
        return result;
    }
    Axes axes(const Axes& prior) {
        Axes next;
        for (;;) {
            unsigned mask=byte();
            Axis a=next.size()<prior.size()?prior[next.size()]:Axis{};
            if (mask&1) a.name=string();
            if (mask&2) a.law=string();
            if (mask&4) a.first=number();
            if (mask&8) a.stop=number();
            if (mask&16) a.ends=(mask&128)?numbers():Index{number()};
            if (mask&32) a.links=numbers();
            if (a.ends.empty() || !a.ends[0] ||
                std::adjacent_find(a.ends.begin(),a.ends.end(),std::greater_equal<U>{})!=a.ends.end())
                throw invalid_argument("non-increasing axis");
            next.push_back(std::move(a));
            if (mask&64) return next;
        }
    }
    std::vector<Product> products() {
        std::vector<Product> out;
        Product p;
        for (uint8_t mask:take(number())) {
            if (mask&1) p.family=string();
            p.instance=(mask&2)?number():out.size();
            if (mask&4) {
                p.parents=numbers();
                for (auto& delta:p.parents) {
                    if (!delta || delta>out.size()) throw invalid_argument("non-prior prerequisite");
                    delta=out.size()-delta;
                }
            }
            if (mask&8) {p.encoding=string();p.positive=number();p.negative=number();}
            if (mask&16) p.channels=number();
            if (mask&32) {
                p.components.clear();
                U n=number();
                if (credit) credit->take(n,sizeof(Bytes));
                for (;n;--n) p.components.push_back(string());
            }
            if (mask&64) p.temporal=number();
            if (mask&128) p.axes=axes(p.axes);
            if (!p.channels || p.axes.empty() || p.temporal>p.axes.size() || p.components.empty() ||
                p.channels>UINT64_MAX/p.components.size())
                throw invalid_argument("invalid product arity");
            if (credit) {
                // A single mask may repeat a large inherited product.
                credit->take(sizeof(Product)+sizeof(Index)+p.family.size()+p.encoding.size());
                credit->take(p.parents.size(),sizeof(U));
                for (auto& s:p.components) credit->take(sizeof(Bytes)+s.size());
                for (auto& a:p.axes) {
                    credit->take(sizeof(Axis)+a.name.size()+a.law.size());
                    credit->take(a.ends.size()+a.links.size(),sizeof(U));
                }
            }
            out.push_back(p);
        }
        finish();
        return out;
    }
};

struct Declaration {
    std::vector<Product> roots;
    std::vector<Shell> sections;
    std::vector<Index> slots;
    Shape shape;
    Bytes field;
    explicit Declaration(std::vector<Product> products,ReadEffects::Allowance* credit=nullptr)
        :roots(std::move(products)),slots(roots.size()) {
        varint(field,roots.size());
        auto offset=field.size();
        field.resize(offset+roots.size());
        Index levels;
        Product empty;
        for (size_t j=0;j<roots.size();++j) {
            const auto& p=roots[j];
            U base=0,limit=0;
            for (auto parent:p.parents) base=std::max(base,levels.at(parent)+1);
            field[offset+j]=char(p.emit(field,j,j?roots[j-1]:empty));
            Index first,end;
            for (auto& a:p.axes) {
                if (a.ends.empty() || a.first>=a.last() || a.last()>a.ends.back())
                    throw invalid_argument("empty source axis");
                first.push_back(a.first);
                limit=std::max<U>(limit,a.ends.size());
            }
            if (credit) {
                U per=sizeof(Shell)+2*sizeof(Shape::value_type)+sizeof(Support)+sizeof(Relation)
                    +sizeof(Rows)+sizeof(Stage)+sizeof(Boundary)+5*sizeof(U)*p.axes.size();
                for (auto& a:p.axes) per+=a.name.size()+a.law.size();
                for (auto& s:p.components) per+=s.size()+sizeof(U);
                credit->take(limit,per+p.family.size()+p.encoding.size());
                if (p.scalar()!=2 && (p.positive>INT64_MAX || p.negative>U(INT64_MAX)+1 ||
                    (!p.scalar() && !p.positive && !p.negative)))
                    throw invalid_argument("unrepresentable value alphabet");
            }
            Index previous=first;
            for (U d=0;d<limit;++d) {
                end.clear();
                bool live=true;
                for (auto& a:p.axes) {
                    end.push_back(a.end(d));
                    live&=a.first<end.back();
                }
                if (live && end!=previous)
                    sections.push_back({base+d,j,d,Frontier(first,end,previous,
                        p.channels*p.components.size()),p.scope(base+d,d)});
                std::swap(end,previous);
            }
            if (sections.empty() || sections.back().root!=j) throw invalid_argument("empty product");
            levels.push_back(sections.back().depth);
        }
        std::stable_sort(sections.begin(),sections.end(),[](auto& a,auto& b){return a.depth<b.depth;});
        for (size_t i=0;i<sections.size();++i) {
            const auto& s=sections[i];
            slots[s.root].push_back(i);
            const auto& p=roots[s.root];
            shape.emplace_back(s.frontier.size,p.positive,p.negative,p.scalar(),s.depth);
        }
    }
};

struct Parsed {
    Declaration chart;
    Fields fields;
    Sections body;
    U layout_size=0,first=0,stop=0;
    Bytes key;
    bool partial() const {return !key.empty();}
    // Absolute indices belong to the whole declaration. The wire row
    // indices and owners are always local to the released interval.
    const Shell& section(U j) const {return chart.sections.at(first+j);}
    Shape schedule() const {
        if (!partial()) return chart.shape;
        return {chart.shape.begin()+first,chart.shape.begin()+stop};
    }
    Parsed interval(View name,U lo,U hi) const {
        if (partial() || name.empty() || lo>=hi || hi>body.size())
            throw invalid_argument("invalid release interval");
        auto part=*this;
        part.key=name;
        part.first=lo;
        part.stop=hi;
        Bytes encoded;
        blob(encoded,name);
        varint(encoded,lo);
        varint(encoded,hi);
        part.fields[3]=std::move(encoded);
        part.body.assign(body.begin()+lo,body.begin()+hi);
        return part;
    }
    explicit Parsed(Fields header,ReadEffects::Allowance* credit=nullptr)
        :chart(HeaderInput{std::get<Bytes>(header.at(1)),credit}.products(),credit),fields(std::move(header)) {
        if (chart.field!=field(1)) throw invalid_argument("redundant product edit");
        HeaderInput count{field(2)};
        layout_size=count.number();
        count.finish();
        if (fields.size()<4 || layout_size>fields.size()-4)
            throw invalid_argument("incomplete source layout");
        if (!field(3).empty()) {
            HeaderInput interval{field(3)};
            key=interval.string();
            first=interval.number();
            stop=interval.number();
            interval.finish();
            if (!partial() || first>=stop || stop>chart.sections.size())
                throw invalid_argument("invalid release interval");
        }
    }
    const Bytes& field(U i) const {return std::get<Bytes>(fields.at(i));}
    View kind() const {return field(0);}
    const Bytes& layout(U i) const {
        if (i>=layout_size) throw invalid_argument("missing layout field");
        return field(4+i);
    }
    const Bytes& metadata(U i) const {return field(4+layout_size+i);}
    Sections columns(U root) const {
        Sections result;
        for (U j:chart.slots.at(root)) result.push_back(body.at(j));
        return result;
    }
    Plane plane(U root) const {
        Index dims;
        std::vector<Frontier> parts;
        for (auto& axis:chart.roots.at(root).axes) dims.push_back(axis.ends.back());
        for (auto j:chart.slots.at(root)) parts.push_back(chart.sections[j].frontier);
        return Plane(std::move(dims),std::move(parts));
    }
    const Rows& column(U root) const {
        const auto& ids=chart.slots.at(root);
        if (ids.size()!=1) throw invalid_argument("need a single section");
        return body.at(ids.front());
    }
    Bytes octets(U root,U n) const {
        const auto& col=column(root);
        if (n!=chart.sections.at(chart.slots[root][0]).frontier.size)
            throw invalid_argument("inconsistent octet extent");
        Bytes out(n,0);
        restore_into(*col,reinterpret_cast<uint8_t*>(out.data()),n,0);
        return out;
    }
    Parsed(View kind,Headers layout,std::vector<Product> roots,Headers metadata={})
        :chart(std::move(roots)),body(chart.sections.size()),layout_size(layout.size()) {
        Bytes count;
        varint(count,layout.size());
        fields.reserve(4+layout.size()+metadata.size());
        fields.emplace_back(Bytes(kind));
        fields.emplace_back(std::move(chart.field));
        fields.emplace_back(std::move(count));
        fields.emplace_back(Bytes());
        for (auto& s:layout) fields.emplace_back(std::move(s));
        for (auto& s:metadata) fields.emplace_back(std::move(s));
    }
    void assign(U root,Rows rows) {
        auto& ids=chart.slots.at(root);
        if (ids.size()!=1) throw invalid_argument("unpartitioned spectral rows");
        body[ids.front()]=std::move(rows);
    }
    void assign(U root,Sections rows) {
        auto& ids=chart.slots.at(root);
        if (ids.size()!=rows.size()) throw invalid_argument("incomplete spectral rows");
        for (size_t i=0;i<ids.size();++i) body[ids[i]]=std::move(rows[i]);
    }
    // Same addressed facts with a one-element occupied alphabet.
    // Projection forgets amplitudes. It names a relation in its own
    // right and cannot be substituted for the original source.
    Parsed presence() const {
        if (partial()) throw invalid_argument("assemble before projecting");
        auto flags=chart.roots;
        for (auto& p:flags) {
            p.encoding="signed";
            p.positive=1;
            p.negative=0;
        }
        Parsed out("presence",{},std::move(flags));
        for (size_t j=0;j<body.size();++j) {
            auto r=std::make_shared<Relation>();
            r->entries.reserve(body[j]->entries.size());
            for (auto e:body[j]->entries) r->entries.emplace_back(e.site,1);
            out.body[j]=std::move(r);
        }
        return out;
    }
    void encode(Session& stream) {
        stream.fields=std::move(fields);
        stream.run(stream.envelope(stream.base.empty(),false));
        stream.shape=partial()?schedule():std::move(chart.shape);
        stream.rows=std::move(body);
        stream.run(stream.body());
    }
};

inline Axes frequencies() {
    return {{"v",{1,2,4,8},"band"},{"u",{1,2,4,8},"band"}};
}
inline const Plane& frequency_plane() {
    static const Plane plane=[] {
        Declaration d({Product{"DCT",frequencies(),1,{"level"},32767,32768}});
        std::vector<Frontier> parts;
        for (auto& s:d.sections) parts.push_back(std::move(s.frontier));
        return Plane({8,8},std::move(parts));
    }();
    return plane;
}

Parsed jpeg_publication(View bytes);
Parsed mpeg_publication(View bytes);
Parsed wave_publication(View bytes);
Parsed pcm_publication(View bytes,U channels,U bits,U hz,bool binary32=false);
Parsed video_publication(View bytes,U width,U height,U frames,U rate,U fps,bool motion,U image_bits=8,U denominator=1);
Bytes jpeg_source(const Parsed& doc);
Bytes mpeg_source(const Parsed& doc);
Bytes spectral_source(const Parsed& doc);
void configure_spectral_workers();
} // namespace enclosure
