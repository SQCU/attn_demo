// The Ask / Cut / Return continuation from metadata-bidirectional-ocaml.
// A coroutine frame owns the unfinished question. It is resumed by a rank
// supplied by the writer, a stream of bytes, or generated token digits.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <coroutine>
#include <cstdint>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace enclosure {
using U = uint64_t;
using I = int64_t;
using Bytes = std::string;
using Headers = std::vector<Bytes>;
using std::invalid_argument;
// The first layout digit carries its dialect in the high nibble of the
// ordinary layout byte. Old (four-bit kind) files never start with E or F.
enum Role : uint16_t { Text = 0, Layout = 256, File = 480, Release = 496,
                       Route = 512, Value = 768 };
constexpr uint16_t start_token = 1024;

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

struct Cursor {
  explicit Cursor(bool writing, bool retain) : writing(writing), retain(retain) {
    if (retain) ids.push_back(start_token);
  }
  const bool writing, retain;
  bool collect_values = true;
  // Position and a partial digit suffice to resume a pure inverse. Only
  // materialize either spelling when a caller wants to publish or inspect it.
  U id_count = 1, octets = 0;
  std::vector<uint16_t> ids;
  Bytes wire;
  U questions = 0, forced = 0, bits = 0;
  std::array<U,5> header_counts{};  // fields, changed, octets, edits, resized
  U section = 0, trace_limit = 0;
  bool trace_last = false;
  // The last three actual IDs fit in one word. A partial digit never
  // enters it. Carry the word, without another start, into a new release.
  U recent = (U(UINT32_MAX) << 16) | start_token;
  std::vector<std::tuple<U,U,U,U,I,U>> trace;
  U begin = 0, size = 0;
  unsigned width = 0, choices = 0, offset = 0;
  unsigned partial = 0, fill = 0, incoming = 0, available = 0;
  Flow root;
  std::coroutine_handle<> waiting;

  void resume(std::coroutine_handle<> h) {
    h.resume();
    if (root.h.done()) root.await_resume();
  }
  bool ready() const { return !root.h || root.h.done(); }
  void run(Flow f) {
    if (!ready()) throw invalid_argument("unfinished question");
    std::swap(f.h, root.h);
    resume(root.h);
  }
  void level() {
    choices = unsigned(std::min<U>(256,size));
    width = tagged() ? 8 : std::bit_width(choices-1);
  }
  bool tagged() const { return offset==File || offset==Release; }
  std::pair<unsigned,unsigned> legal() const {
    if (ready()) return {0,0};
    unsigned w = width-available;
    return {offset+(incoming<<w),offset+std::min((incoming+1)<<w,choices)};
  }
  void emit(unsigned b) {
    ++octets;
    if (retain) wire.push_back(char(b));
  }
  void digit(unsigned j) {
    if (j >= choices) throw invalid_argument("digit outside current domain");
    ++id_count;
    const auto id = uint16_t(offset+j);
    if (retain) ids.push_back(id);
    recent = ((recent & UINT32_MAX)<<16) | id;
    bits += width;
    partial = (partial << width) | (tagged() ? offset-Layout+j : j);
    fill += width;
    if (fill >= 8) {
      fill -= 8;
      emit(partial >> fill);
      partial &= (1u << fill)-1;
    }
    if (size <= 256) {
      begin += j;
      size = 1;
    } else {
      // floor(i*n/q) without overflow. q=256 at every internal node.
      const U lo = (static_cast<__uint128_t>(size)*j) >> 8;
      const U hi = (static_cast<__uint128_t>(size)*(j+1)) >> 8;
      begin += lo;
      size = hi-lo;
      if (size > 1) level();
    }
  }
  struct Ask {
    Cursor& io;
    Role role;
    U n, answer;
    bool await_ready() const {
      if (!n) throw invalid_argument("empty required domain");
      if (io.writing && answer >= n) throw invalid_argument("answer outside domain");
      io.begin = 0;
      io.size = n;
      if (n == 1) {
        ++io.forced;
        return true;
      }
      ++io.questions;
      io.offset = role;
      io.level();
      if (!io.writing) return false;
      while (io.size > 1) {
        U r = answer-io.begin;
        io.digit(io.size <= 256 ? unsigned(r)
                 : unsigned(((static_cast<__uint128_t>(r)+1)*256-1)/io.size));
      }
      return true;
    }
    void await_suspend(std::coroutine_handle<> f) const noexcept { io.waiting = f; }
    U await_resume() const noexcept { return io.begin; }
  };
  Ask ask(Role role, U n, U answer = 0) { return {*this,role,n,answer}; }

  void advance(unsigned j) {
    digit(j);
    if (size == 1) resume(waiting);
  }
  size_t consume(std::span<const uint16_t> input) {
    size_t count = 0;
    while (!ready() && count < input.size()) {
      auto [lo,hi] = legal();
      unsigned token = input[count++];
      if (token < lo || token >= hi) throw invalid_argument("illegal continuation");
      incoming = available = 0;
      advance(token-offset);
    }
    return count;
  }
  size_t read(std::span<const uint8_t> input) {
    size_t count = 0;
    while (!ready()) {
      if (available < width) {
        if (count == input.size()) break;
        incoming = (incoming<<8) | input[count++];
        available += 8;
      }
      available -= width;
      unsigned j = incoming>>available;
      incoming &= (1u<<available)-1;
      if (tagged()) j-=offset-Layout;
      advance(j);
    }
    return count;
  }
  void cut() {
    if (incoming) throw invalid_argument("nonzero alignment at cut");
    available = 0;
    if (fill) emit(partial << (8-fill));
    partial = fill = 0;
  }
};
}  // namespace enclosure
