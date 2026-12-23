#pragma once
#include "enclosure_entries.h"

namespace enclosure {
struct Alternatives {
  U positive, negative;
  U size() const { return positive+negative; }
  U index(I v) const {
    if (v == 0 || (v > 0 ? U(v) > positive : -U(v) > negative))
      throw invalid_argument("value is inherited or outside the alphabet");
    const U k = (v > 0 ? U(v) : -U(v))-1;
    return v > 0 ? k+std::min(k,negative) : k+std::min(k+1,positive);
  }
  I at(U rank) const {
    const U half = std::min(positive,negative);
    if (rank < 2*half) return (rank&1 ? -1 : 1)*I(1+rank/2);
    return positive > negative ? I(rank-half+1) : -I(rank-half)-1;
  }
};

// A mask is a sorted set of maximal intervals. No allocation depends on the
// largest absent ordinal. The same language describes changes of header
// fields, octets within them, occupied sections and sites within sections.
struct Support {
  std::vector<Run> runs;
  U size = 0;
  U detached=Cursor::none; // final pointer with an independent payload
  bool unbound=false;
  // Keep completed pairs in their original two bytes when the only
  // consumer is the subsequent value field. A high digit cannot start
  // a terminal pair. In this private cursor it points to one ordinary
  // run, in encounter order. No pointer to borrowed input survives.
  Bytes pairs;
  bool defer=false;

  template<class F,class Batch=std::nullptr_t> bool visit(F consume,Batch four=nullptr) const {
    if (pairs.empty()) {
      for (auto r:runs) if (!consume(r)) return false;
      return true;
    }
    U next=0;
    auto long_run=runs.begin();
    auto p=reinterpret_cast<const uint8_t*>(pairs.data());
    const auto end=p+pairs.size();
    for (;p<end;p+=2) {
      if constexpr (requires { consume.eight(p,next); }) {
        if (end-p>=16 && consume.eight(p,next)) {
          p+=14;
          continue;
        }
      }
      if constexpr (requires { four(p,next); }) {
        if (end-p>=8 && four(p,next)) {
          p+=6;
          continue;
        }
      }
      const Run r=p[0]<128 ? Run{next+p[0],U(p[1])+1} : *long_run++;
      if (!consume(r)) return false;
      next=r.stop()+1;
    }
    return true;
  }

  // A byte column is indexed only by the beginning of each run. The two
  // prefix sums are the site after the separator and the value offset
  // after the run. Their last lanes carry into the next group.
  void place(Octets& column) const {
    struct Place {
      Octets::Slice* dst;
      U at=0;
      bool operator()(Run r) {
        *dst++={uint32_t(r.first),uint32_t(at)};
        at+=r.count;
        return true;
      }
#if defined(__aarch64__) && defined(__AARCH64EL__)
      bool eight(const uint8_t* p,U& base) {
        auto digits=vld2_u8(p);
        if (vmaxv_u8(vorr_u8(digits.val[0],digits.val[1]))>=128) return false;
        auto prefix=[](uint16x8_t x) {
          const auto z=vdupq_n_u16(0);
          x=vaddq_u16(x,vextq_u16(z,x,7));
          x=vaddq_u16(x,vextq_u16(z,x,6));
          return vaddq_u16(x,vextq_u16(z,x,4));
        };
        const auto one=vdupq_n_u16(1);
        auto length=vaddq_u16(vmovl_u8(digits.val[1]),one);
        auto site=prefix(vaddq_u16(vaddq_u16(length,one),vmovl_u8(digits.val[0])));
        auto values=prefix(length);
        auto first=vsubq_u16(site,vaddq_u16(length,one));
        auto offset=vsubq_u16(values,length);
        auto write=[&](uint16x4_t x,uint16x4_t y) {
          uint32x4x2_t rows{vaddw_u16(vdupq_n_u32(uint32_t(base)),x),
                            vaddw_u16(vdupq_n_u32(uint32_t(at)),y)};
          vst2q_u32(reinterpret_cast<uint32_t*>(dst),rows);
          dst+=4;
        };
        write(vget_low_u16(first),vget_low_u16(offset));
        write(vget_high_u16(first),vget_high_u16(offset));
        base+=site[7];
        at+=values[7];
        return true;
      }
#endif
    };
    column.slices.resize(pairs.empty() ? runs.size() : pairs.size()/2);
    visit(Place{column.slices.data()});
  }

  void expose() {
    defer=false;
    if (pairs.empty()) return;
    std::vector<Run> ranges;
    ranges.reserve(pairs.size()/2);
    visit([&](Run r){ranges.push_back(r);return true;});
    runs.swap(ranges);
    Bytes().swap(pairs);
  }

  // The displacement site-i is constant throughout one maximal run.
  // Work is assigned by the INDEX OF THE HEAD. An end beyond stop is
  // only lookahead. Never split a run at a work boundary.
  template<class Put>
  static void emit_heads(const List& a,U extent,size_t start,size_t stop,
                         const Cursor& io,Put put) {
    const size_t n=a.size();
    auto emit=[&](size_t i,U s,U base,U count) {
      const U left=n-i, free=extent-base-left;
      if (s>=extent || s<base || left>extent || s>extent-left)
        throw invalid_argument("unordered or out-of-bounds support");
      if (free) {
        U gap=s-base,extra=count-1;
        if (gap<free && left>1 && (gap|extra)<128) {
          put(uint8_t(gap));
          put(uint8_t(extra));
        } else {
          io.spell_to(gap,{0,free},false,put);
          if (gap<free && left>1) io.spell_to(extra,{0,left-1},false,put);
        }
      }
    };
    if (const auto* col=a.octets()) {
      U base=0;
      const auto& slices=col->slices;
      if (slices.empty()) return;
      if (U(slices.back().site)+(n-slices.back().at)>extent)
        throw invalid_argument("octet run outside declared domain");
      for (size_t j=0;j<slices.size();) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
        if constexpr (requires {put.word(uint64_t());}) {
          // A later run witnesses a free site after all four runs.
          // Hence both gap and length really must be written for each.
          // Their differences fit in two registers, irrespective of
          // how far apart the source bytes of different records lie.
          if (j+4<slices.size() && !start && stop==n) {
            const auto p=vld2q_u32(reinterpret_cast<const uint32_t*>(slices.data()+j));
            const auto s=p.val[0],at=p.val[1],one=vdupq_n_u32(1);
            auto end=vextq_u32(at,vdupq_n_u32(slices[j+4].at),1);
            auto extra=vsubq_u32(vsubq_u32(end,at),one);
            auto next=vaddq_u32(vaddq_u32(s,extra),vdupq_n_u32(2));
            auto gap=vsubq_u32(s,vextq_u32(vdupq_n_u32(uint32_t(base)),next,3));
            if (vmaxvq_u32(vorrq_u32(extra,gap))<128) {
              auto packed=vorr_u16(vmovn_u32(gap),vshl_n_u16(vmovn_u32(extra),8));
              put.word(vget_lane_u64(vreinterpret_u64_u16(packed),0));
              j+=4;
              base=next[3];
              continue;
            }
          }
        }
#endif
        auto [s,i]=slices[j++];
        auto count=(j<slices.size() ? slices[j].at : n)-i;
        if (i>=start && i<stop) emit(i,s,base,count);
        base=U(s)+count+1;
      }
      return;
    }
    auto scan=[&](const auto& entries) {
      size_t i=start;
      if (i) while (i<stop && entries[i].site==U(entries[i-1].site)+1) ++i;
      while (i<stop) {
        U s=entries[i].site;
        const U displacement=s-i;
        size_t end=i+1;
        while (end<n && U(entries[end].site)-end==displacement) ++end;
        emit(i,s,i ? U(entries[i-1].site)+2 : 0,end-i);
        i=end;
      }
    };
    a.visit(scan);
  }

  static void write_heads(const List& a,U extent,Cursor& io) {
    // One run needs at most two ten-byte integers. Use the final
    // destination itself as the write window, extending it as needed.
    auto& wire=io.wire;
    size_t first=wire.size(),at=first;
    struct Sink {
      Bytes& wire;
      size_t& at;
      void operator()(uint8_t x) {
        if (at==wire.size()) wire.resize(at+16384);
        wire[at++]=char(x);
      }
      void word(uint64_t x) {
        if (wire.size()-at<8) wire.resize(at+16384);
        std::memcpy(wire.data()+at,&x,8);
        at+=8;
      }
    } put{wire,at};
    emit_heads(a,extent,0,a.size(),io,put);
    io.emitted(first,at);
  }

  void append(U site) {
    if (site==UINT64_MAX) throw invalid_argument("site outside every finite extent");
    if (!runs.empty() && site < runs.back().stop())
      throw invalid_argument("duplicated or unordered site");
    if (!runs.empty() && site == runs.back().stop()) ++runs.back().count;
    else runs.push_back({site,1});
    ++size;
  }

  // Only the final gap can have a failed pointer with a known one-value
  // body. An invalid count or length grants no new payload slots.
  void lift(const Cursor& io,Unenclose u) {
    unbound=true;
    if (std::string_view(io.question)!="gap") return;
    U due=size;
    for (auto run:runs) due-=run.count;
    if (due==1) detached=u.term;
  }

  // Given k remaining sites, if the remaining suffix has length k it is
  // forced. Otherwise give the next gap (excluding the mandatory separator)
  // and the run length less one when a choice of lengths remains.
  Flow transfer(Cursor& io, U extent, U lower=0, bool compact=false) {
    if (io.writing && !runs.empty() && runs.back().stop()>extent)
      throw invalid_argument("occupied site outside declared domain");
    if (extent || lower) size = co_await io.number(size,"count",{lower,extent});
    defer=compact && !io.writing && size>=4096 && io.available;
    if (defer)
      pairs.reserve(std::min({size*2,(extent-size+1)*2,U(io.available)}));
    else if (!io.writing && size>=4096 && io.available)
      runs.reserve(std::min({size,extent-size+1,U(io.available/2+1)}));
    size_t index = 0;
    U next = 0, remaining = size;
    while (remaining) {
      if (io.writing) {
        while (remaining>1) {
          auto run=runs[index];
          U gap=run.first-next,extra=run.count-1;
          if ((gap|extra)>=128 || gap>=extent-next-remaining) break;
          io.emit(uint8_t(gap));
          io.emit(uint8_t(extra));
          ++index;
          next=run.stop()+1;
          remaining-=run.count;
        }
        if (!remaining) break;
      }
      // Two adjacent terminal digits with both intervals non-singleton.
      // gap<free is essential. At equality the whole rest is forced and
      // the next byte can belong to a completely different question.
      if (!io.writing && io.available>=2 && !io.at_cut()) {
        const auto* p=io.incoming;
        const auto* stop=p+io.available;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        if (defer) while (stop-p>=32) {
          // Each run charges gap+1 free sites including the separator,
          // and extra+1 occupied sites. With a positive occupied suffix
          // the two sums prove every intermediate decision is explicit.
          auto q=vld2q_u8(p);
          if (vmaxvq_u8(vorrq_u8(q.val[0],q.val[1]))>=128) break;
          U empty=16+vaddlvq_u8(q.val[0]),used=16+vaddlvq_u8(q.val[1]);
          if (used>=remaining || empty>extent-next-remaining) break;
          next+=empty+used;
          remaining-=used;
          p+=32;
        }
#endif
        while (remaining>1 && stop-p>=2) {
          U gap=p[0];
          if (gap>=128 || gap>=extent-next-remaining) break;
          U extra=p[1];
          if (extra>=128 || extra>=remaining) break;
          U first=next+gap,count=extra+1;
          if (!defer) runs.emplace_back(first,count);
          next=first+count+1;
          remaining-=count;
          p+=2;
        }
        if (defer) pairs.append(reinterpret_cast<const char*>(io.incoming),p-io.incoming);
        io.advance_terminals(p);
        if (!remaining) break;
      }
      const Run proposed = io.writing ? runs[index] : Run{};
      const U free = extent-next-remaining;
      const U gap = free ? co_await io.number(proposed.first-next,"gap",{0,free},next) : 0;
      const U first = next+gap;
      U count = remaining;
      if (gap<free && remaining>1) {
        const U extra = co_await io.number(proposed.count-1,"length",{0,remaining-1},first);
        count = extra+1;
      }
      if (!io.writing) {
        if (defer) pairs.append(2,char(128));
        runs.push_back({first,count});
      }
      remaining -= count;
      if (remaining) next = first+count+1;
      ++index;
    }
  }
};
} // namespace enclosure
