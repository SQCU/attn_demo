// Opt-in byte rewrite over one complete field. No HTML rendering or normalization.
// The same unmodified CCV1 vocabulary spells this output and the literal control.
#pragma once
#include "homestuck_counts.h"

namespace hs::tags {
enum Mode { literal, delimiters, recent, nested, delta, label };
inline constexpr const char* names[]={"literal","delimiters","recent","nested","delta","label"};
inline constexpr U8 mark=0xfa, close=0xfe, escape=0xff;
inline constexpr std::array<std::string_view,5> patterns={"</"," />","/>","=\"","\">"};
struct Stats {
  U64 input=0,output=0,literals=0,open=0,paired=0,verbatim_close=0;
  U64 changed=0,copied=0,max_depth=0,escaped=0,distinct_bytes=0,tag_bytes=0,labels=0,reused_labels=0,label_bytes=0;
  std::array<U64,5> refs{};
};
struct Tag {
  size_t start=0,size=0,name=0;
  bool end=false,empty=false;
  Bytes bytes(Bytes x) const { return x.subspan(start,size); }
  Bytes key(Bytes x) const { return x.subspan(start+1+end,name); }
};
inline bool alpha(U8 x) { return (x>='a'&&x<='z')||(x>='A'&&x<='Z'); }
inline bool gap(U8 x) { return x==' '||x=='\n'||x=='\t'||x=='\r'; }
inline Tag scan(Bytes x, size_t i, Mode mode, Stats* meter=nullptr) {
  // An exact lexical subset. Nonmatches and unconventional closes stay literal.
  if (i>=x.size() || x[i]!='<') return {};
  const size_t a=i++;
  const bool end=i<x.size() && x[i]=='/';
  i+=end;
  const size_t name=i;
  if (i==x.size() || !alpha(x[i])) return {};
  while (i<x.size() && (alpha(x[i]) || (x[i]>='0' && x[i]<='9') || x[i]==':' ||
                        x[i]=='_' || x[i]=='-' || x[i]=='.')) ++i;
  const size_t n=i-name;
  if (i==x.size() || (x[i]!='>' && (end || (!gap(x[i]) && x[i]!='/')))) return {};
  U8 quote=0;
  for (;i<x.size();++i) {
    const U8 c=x[i];
    if (c=='<' || c>=mark) break;
    if (quote) { if (c==quote) quote=0; continue; }
    if (c=='\'' || c=='"') quote=c;
    if (c=='>') {
      const bool empty=x[i-1]=='/';
      const size_t start=i+1;
      Tag t{a,start-a,n,end,empty};
      // A separate value-spelling experiment. Bind a bounded colon prefix
      // to the tag that immediately precedes it, on the same TEXT payload.
      if (mode==label && !end && !empty && start<x.size() && alpha(x[start])) {
        size_t j=start+1;
        while (j<x.size() && j-start<32 && (alpha(x[j]) || (x[j]>='0' && x[j]<='9') ||
                                            x[j]=='_' || x[j]==' ')) ++j;
        if (j<x.size() && x[j]==':') {
          t.size+=j+1-start;
          if (meter) { ++meter->labels; meter->label_bytes+=j+1-start; }
        }
      }
      return t;
    }
  }
  return {};
}
struct State {
  std::array<Tag,4> cache{};
  std::vector<Tag> active;
  void put(Tag t, Mode mode, Stats& meter) {
    if (!t.empty) {
      if (mode==recent) active.clear();
      active.push_back(t);
      meter.max_depth=std::max<U64>(meter.max_depth,active.size());
    }
  }
  void promote(unsigned r,Tag t) {
    for (;r>0;--r) cache[r]=cache[r-1];
    cache[0]=t;
  }
};
inline void emit(Buffer& dst, Bytes src) { dst.insert(dst.end(),src.begin(),src.end()); }
inline void copy(Buffer& dst, size_t pos, size_t n) {
  const size_t start=dst.size();
  dst.resize(start+n);
  if (n) std::memcpy(dst.data()+start,dst.data()+pos,n);
}

struct Patch {
  unsigned slot=0;
  size_t left=0,right=0,middle=0;
  // Charge every byte, including the escape, slot and three lengths.
  void consider(unsigned r, Bytes prior, Bytes next) {
    size_t a=0,b=0,k=std::min(prior.size(),next.size());
    while (a<k && prior[a]==next[a]) ++a;
    while (a+b<k && prior[prior.size()-1-b]==next[next.size()-1-b]) ++b;
    const auto d=next.size()-a-b;
    if (std::max({a,b,d})<=121 && a+b>std::max<size_t>(5,left+right)) *this={r,a,b,d};
  }
};

inline Buffer encode(Bytes src,Mode mode,Stats& m) {
  m.input+=src.size();
  if (mode==literal) { m.output+=src.size(); return {src.begin(),src.end()}; }
  State st;
  Buffer out;
  out.reserve(src.size());
  for (size_t i=0;i<src.size();) {
    const U8 c=src[i];
    if (mode==delimiters && (c=='<' || c==' ' || c=='/' || c=='=' || c=='"')) {
      const std::string_view rest(reinterpret_cast<const char*>(src.data()+i),src.size()-i);
      unsigned r=0;
      while (r<patterns.size() && !rest.starts_with(patterns[r])) ++r;
      if (r<patterns.size()) {
        ++m.refs[r]; out.push_back(mark+r); i+=patterns[r].size(); continue;
      }
    } else if (mode>=recent && c=='<') {
      const auto tag=scan(src,i,mode,&m);
      if (tag.size) {
        m.tag_bytes+=tag.size;
        if (tag.end) {
          if (!st.active.empty() && std::ranges::equal(tag.key(src),st.active.back().key(src))) {
            out.push_back(close); st.active.pop_back(); ++m.paired;
          } else { emit(out,tag.bytes(src)); ++m.verbatim_close; }
        } else {
          ++m.open;
          const auto next=tag.bytes(src);
          unsigned r=0;
          Patch p;
          for (;r<st.cache.size() && st.cache[r].size;++r) {
            const auto old=st.cache[r].bytes(src);
            if (std::ranges::equal(old,next)) break;
            if (mode>=delta) p.consider(r,old,next);
          }
          if (r<st.cache.size() && st.cache[r].size) {
            out.push_back(mark+r); ++m.refs[r];
            m.reused_labels+=mode==label && next.back()==':';
          } else if (p.left+p.right) {
            out.insert(out.end(),{escape,U8(1+p.slot),U8(128+p.left),U8(128+p.right),U8(128+p.middle)});
            emit(out,next.subspan(p.left,p.middle));
            ++m.changed; m.copied+=p.left+p.right;
            m.distinct_bytes+=p.middle;
          } else { emit(out,next); ++m.literals; }
          st.promote(std::min<unsigned>(3,r),tag);
          st.put(tag,mode,m);
        }
        i+=tag.size;
        continue;
      }
    }
    if (c>=mark) { out.push_back(escape); ++m.escaped; }
    out.push_back(c); ++i;
  }
  m.output+=out.size();
  return out;
}

// Look up full spellings only in the already produced bytes. No future field,
// input page map, speaker labels, reference whitespace or vocabulary training.
inline Buffer decode(Bytes src,Mode mode) {
  if (mode==literal) return {src.begin(),src.end()};
  State st;
  Stats ignored;
  Buffer out;
  out.reserve(src.size());
  for (size_t i=0;i<src.size();) {
    const U8 c=src[i++];
    if (c==escape && i<src.size() && src[i]>=mark) { out.push_back(src[i++]); continue; }
    if (mode==delimiters) {
      if (c>=mark && c<=close) {
        const auto s=patterns[c-mark];
        out.insert(out.end(),s.begin(),s.end());
      } else out.push_back(c);
      continue;
    }
    Tag t;
    unsigned rank=3;
    const size_t pos=out.size();
    if (c=='<') {
      t=scan(src,i-1,mode);
      if (t.size) {
        emit(out,t.bytes(src)); i+=t.size-1;
        if (t.end) continue;
        t.start=pos;
      }
    } else if (c>=mark && c<close && st.cache[c-mark].size) {
      rank=c-mark;
      t=st.cache[rank]; copy(out,t.start,t.size); t.start=pos;
    } else if (c==close && !st.active.empty()) {
      const auto a=st.active.back(); st.active.pop_back();
      out.push_back('<'); out.push_back('/'); copy(out,a.start+1,a.name); out.push_back('>');
      continue;
    } else if (mode>=delta && c==escape && i+4<=src.size() && src[i]>=1 && src[i]<=4) {
      const auto from=st.cache[src[i]-1];
      const auto a=size_t(src[i+1])-128,b=size_t(src[i+2])-128,d=size_t(src[i+3])-128;
      if (std::max({a,b,d})<=121 && a+b<=from.size && d<=src.size()-i-4) {
        copy(out,from.start,a); emit(out,src.subspan(i+4,d)); copy(out,from.start+from.size-b,b);
        t=scan(out,pos,mode);
        if (t.size==a+b+d && !t.end) i+=4+d;
        else { t={}; out.resize(pos); }
      }
    }
    if (t.size) { st.promote(rank,t); st.put(t,mode,ignored); }
    else out.push_back(c);
  }
  return out;
}
} // namespace hs::tags
