// The continuation waits for one framing byte or one live digit choice.
// Bounded integers use the viable quotient interval from NextDigit.lean.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <coroutine>
#include <cstring>
#include <cstdint>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace enclosure {
using U = uint64_t;
using I = int64_t;
using Bytes = std::string;
using Headers = std::vector<Bytes>;
using std::invalid_argument;

// A literal answer which could not bind. Offsets address the expanded
// tape. A pointer can lose its referent while retaining a payload span.
struct LiteralTerm {
  const char *scope, *question;
  U owner,anchor,first,stop;
  U payload=UINT64_MAX,end=UINT64_MAX;
};

// Only observational reads install this effect. A failed answer returns
// control to its enclosing question. It has no numeric default.
struct Unenclose { size_t term; };
struct ReadEffects {
  U origin=0,begin=0;
  bool detached=false;
  std::vector<LiteralTerm> terms;

  // Untrusted declarations may request expansion without supplying any
  // corresponding bytes. Charge only actual declaration work. Sparse
  // site extents and the cardinalities of implicit runs are never charged.
  struct Exhausted {};
  struct Allowance {
    U left;
    void take(U n,U unit=1) {
      if (n>left/unit) throw Exhausted{};
      left-=n*unit;
    }
  };
  Allowance allowance;
  explicit ReadEffects(U credit):allowance{credit} {}
};
struct Flow {
  struct promise_type;
  using Handle = std::coroutine_handle<promise_type>;
  struct promise_type {
    std::coroutine_handle<> caller = std::noop_coroutine();
    std::exception_ptr error;
    Flow get_return_object() { return Flow(Handle::from_promise(*this)); }
    std::suspend_always initial_suspend() noexcept { return {}; }
    void return_void() noexcept {}
    void unhandled_exception() { error = std::current_exception(); }
    struct Finish : std::suspend_always {
      std::coroutine_handle<> await_suspend(Handle h) noexcept {
        return h.promise().caller;
      }
    };
    Finish final_suspend() noexcept { return {}; }
  };
  Handle h;
  explicit Flow(Handle f = {}) : h(f) {}
  Flow(const Flow&) = delete;
  Flow(Flow&& f) noexcept : h(std::exchange(f.h,{})) {}
  ~Flow() { if (h) h.destroy(); }
  bool await_ready() const noexcept { return false; }
  Handle await_suspend(std::coroutine_handle<> parent) noexcept {
    h.promise().caller = parent;
    return h;
  }
  void await_resume() const {
    if (h.promise().error) std::rethrow_exception(h.promise().error);
  }
};

struct Interval {
  U lo, hi;
  bool operator==(const Interval&) const = default;
  bool contains(U x) const { return lo<=x && x<=hi; }
  bool forced() const { return lo==hi; }

  // n=d+128q, q>=1. Avoid both hi-d underflow and lo+127 overflow.
  Interval child(uint8_t d) const {
    return {lo>d ? 1+((lo-d-1)>>7) : 1, hi>=d ? (hi-d)>>7 : 0};
  }
  enum Step { invalid, last, more, implied };
  Step consume(uint8_t b, bool raw, U version) {
    if (raw || b<128) return contains(b) ? last : invalid;
    const auto q=child(b&127);
    if (q.lo>q.hi) return invalid;
    *this=q;
    return version>=3 && forced() ? implied : more;
  }
  bool viable(uint8_t b, bool raw) const {
    auto copy=*this;
    return copy.consume(b,raw,3)!=invalid;
  }
};

struct Cursor {
  static constexpr U none=UINT64_MAX;
  const bool writing, retain;
  U octets = 0, recent = 0, partial = 0;
  size_t available = 0;  // bytes still in this fragment when resuming
  const uint8_t* incoming = nullptr;
  U stop_before=none;
  unsigned shift = 0;
  U version = 3;
  Interval domain{0,0};
  bool literal = false;
  Bytes wire;
  Flow root;
  std::coroutine_handle<> waiting;
  // The question is observable at suspension, before its next byte.
  // These names and ordinals are never serialized.
  const char *scope="stream", *question=nullptr;
  U owner=none, anchor=none;
  ReadEffects* effects=nullptr;

  void within(const char *name,U ordinal=none) {
    scope=name;
    owner=ordinal;
  }

  explicit Cursor(bool writing, bool retain) : writing(writing), retain(retain) {}

  void resume(std::coroutine_handle<> h) {
    h.resume();
    if (root.h.done()) root.await_resume();
  }
  bool ready() const { return !root.h || root.h.done(); }
  void run(Flow f) {
    if (!ready()) throw invalid_argument("unfinished field");
    std::swap(f.h,root.h);
    resume(root.h);
  }

  void observe(uint8_t b) {
    ++octets;
    recent = ((recent<<8) | b) & 0xffffff;
  }
  void emit(uint8_t b) {
    observe(b);
    if (retain) wire.push_back(char(b));
  }
  // The caller already has the complete legal answer. Advance only the
  // quotient interval needed for omission. Reassembling its value from
  // those same outgoing bytes serves no purpose.
  template<class Put>
  void spell_to(U n,Interval allowed,bool raw,Put put) const {
    if (!raw) {
      while (n>=128) {
        uint8_t b=uint8_t(n|128);
        put(b);
        allowed=allowed.child(b&127);
        if (version>=3 && allowed.forced()) return;
        n>>=7;
      }
    }
    put(uint8_t(n));
  }
  void spell(U n,Interval allowed,bool raw=false) {
    partial=n;
    spell_to(n,allowed,raw,[this](uint8_t b){emit(b);});
  }
  // A committed, untraced block cannot interrupt its own write. Observe
  // its last three bytes once, exactly as on the bulk input path.
  void emitted(size_t first,size_t stop) {
    size_t count=stop-first;
    wire.resize(stop);
    octets+=count;
    for (size_t j=stop-std::min<size_t>(3,count);j<stop;++j)
      recent=((recent<<8)|uint8_t(wire[j]))&0xffffff;
  }
  // The first digit continues. Only accept an explicit nonzero last
  // digit if a forced quotient could not have ended this integer sooner.
  static uint32_t unpack(uint32_t word,unsigned k) {
    const uint32_t digits=(word&127)|((word>>1)&0x3f80)|((word>>2)&0x1fc000)|((word>>3)&0xfe00000);
    return digits&((128u<<(7*k))-1);
  }
  unsigned continued(const uint8_t* p,const uint8_t* end,U hi,U& rank) const {
    if (std::endian::native==std::endian::little && end-p>=4) {
      uint32_t word;
      std::memcpy(&word,p,sizeof(word));
      const unsigned k=std::countr_zero(~word&0x80808080u)>>3;
      if (k<4) {
        const U scale=U(1)<<(7*k);
        rank=unpack(word,k);
        if (rank>=scale && rank<=hi &&
            (version<3 || hi-(rank&(scale-1))>=2*scale)) return k+1;
      }
    }
    // Partial window, long value or an implied quotient. The latter can
    // end *before* a visible terminal in the next field. Apply exactly
    // the original interval, keeping previously completed sites.
    Interval q{0,hi};
    rank=0;
    for (unsigned i=0;p+i<end;++i) {
      const auto b=p[i];
      auto step=q.consume(b,false,version);
      if (step==Interval::invalid) throw invalid_argument("digit outside field domain");
      rank|=U(b&127)<<(7*i);
      if (step==Interval::implied) rank|=q.lo<<(7*(i+1));
      if (step!=Interval::more) return i+1;
    }
    return 0;
  }
  // A contiguous span of fully determined terminal digits has no
  // intervening suspension. Only the last three bytes survive observe().
  void advance_terminals(const uint8_t* end) {
    size_t n=end-incoming;
    if (!n) return;
    available-=n;
    octets+=n;
    const auto* tail=end-std::min<size_t>(n,3);
    while (tail<end) recent=((recent<<8)|*tail++)&0xffffff;
    partial=end[-1];
    incoming=end;
  }

  // Advance the very same residual on read and write. A forced tail
  // completes the number without peeking into the following field.
  bool digit(uint8_t b) {
    const auto step=domain.consume(b,literal,version);
    if (step==Interval::invalid) {
      if (!effects) throw invalid_argument("digit outside field domain");
      effects->terms.push_back({scope,question,owner,anchor,
          effects->origin+effects->begin,effects->origin+octets+1});
      effects->detached=true;
      return true;
    }
    if (step==Interval::last) {
      partial |= U(b)<<shift;
      return true;
    }
    partial |= U(b&127)<<shift;
    shift += 7;
    if (step==Interval::implied) {
      partial |= domain.lo<<shift;
      return true;
    }
    return false;
  }

  // Only requested by an observer. The normal cursor stores two bounds.
  Bytes choices() const {
    Bytes result;
    if (!ready()) for (unsigned b=0;b<256;++b)
      if (domain.viable(uint8_t(b),literal)) result.push_back(char(b));
    return result;
  }
  // A suspension is a request for more input. Continue directly through
  // the same Field while a caller has supplied the next digit.
  bool at_cut() const {
    return stop_before!=none && owner>=stop_before && std::string_view(scope)=="value";
  }
  bool fill() {
    if (at_cut()) return false;
    while (available) {
      const uint8_t b=*incoming++;
      --available;
      const bool done=digit(b);
      observe(b);
      if (done) return true;
    }
    return false;
  }
  struct Field {
    Cursor& io;
    U answer;
    bool raw;
    const char* question;
    U anchor;
    Interval allowed;
    bool await_ready() const {
      if (io.effects) {
        io.effects->begin=io.octets;
        io.question=question;
        io.anchor=anchor;
      }
      if (allowed.lo>allowed.hi || (io.writing && !allowed.contains(answer)))
        throw invalid_argument("answer outside field domain");
      if (!raw && io.version>=3 && allowed.forced()) {
        io.partial=allowed.lo;
        return true;
      }
      if (io.writing) {
        io.spell(answer,allowed,raw);
        return true;
      }
      // A terminal digit in this fragment never needs a suspended interval.
      if (!io.effects && io.available && !io.at_cut() && (raw || *io.incoming<128)) {
        uint8_t b=*io.incoming++;
        --io.available;
        if (!allowed.contains(b)) throw invalid_argument("digit outside field domain");
        io.observe(b);
        io.partial=b;
        return true;
      }
      io.literal = raw;
      io.domain = allowed;
      io.shift = 0;
      io.partial = 0;
      return io.fill();
    }
    void await_suspend(std::coroutine_handle<> h) const noexcept {
      io.waiting=h;
      io.question=question;
      io.anchor=anchor;
    }
    U await_resume() const {
      // Deliver the effect inside the coroutine in both the suspended
      // and inline cases. fill() has consumed the incompatible byte once.
      if (io.effects && std::exchange(io.effects->detached,false))
        throw Unenclose{io.effects->terms.size()-1};
      return io.partial;
    }
  };
  Field number(U value,const char* name,Interval allowed,U start=none) {
    return {*this,value,false,name,start,allowed};
  }
  Field byte(uint8_t value,const char* name,Interval allowed,U start=none) {
    return {*this,value,true,name,start,allowed};
  }

  size_t read(std::span<const uint8_t> input) {
    return read_until(input,none);
  }
  // A leaf reader may need the declared support before expanding its
  // string. Skip empty sections without taking a digit of a later one.
  size_t read_until(std::span<const uint8_t> input, U first) {
    return consume(input,first,retain);
  }
  // A bulk action reader can deposit committed expansions straight into
  // the retained wire. Nothing observes this private span until return.
  size_t read_deposited() {
    return consume({reinterpret_cast<const uint8_t*>(wire.data()+octets),
                    wire.size()-octets},none,false);
  }
  size_t consume(std::span<const uint8_t> input,U first,bool copy) {
    if (ready() || input.empty()) return 0;
    struct Borrow {
      Cursor& io;
      ~Borrow() {io.available=0; io.incoming=nullptr; io.stop_before=none;}
    } borrow{*this};
    incoming=input.data();
    available=input.size();
    stop_before=first;
    if (fill()) resume(waiting);
    size_t n=input.size()-available;
    if (copy) wire.append(reinterpret_cast<const char*>(input.data()),n);
    return n;
  }
};
} // namespace enclosure
