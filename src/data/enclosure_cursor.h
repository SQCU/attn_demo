// The continuation waits for one raw octet or a minimal unsigned LEB128.
// No vocabulary, role offsets, lookahead or bit alignment at record cuts.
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
  static constexpr U none=UINT64_MAX;
  const bool writing, retain;
  U octets = 0, recent = 0, partial = 0;
  unsigned shift = 0;
  bool literal = false;
  Bytes wire;
  Flow root;
  std::coroutine_handle<> waiting;
  // The question is observable at suspension, before its next byte.
  // These names and ordinals are never serialized.
  const char *scope="stream", *question=nullptr;
  U owner=none, anchor=none;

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

  void emit(uint8_t b) {
    ++octets;
    if (retain) wire.push_back(char(b));
    recent = ((recent<<8) | b) & 0xffffff;
  }
  struct Field {
    Cursor& io;
    U answer;
    bool raw;
    const char* question;
    U anchor;
    bool await_ready() const {
      io.literal = raw;
      io.shift = 0;
      io.partial = 0;
      if (!io.writing) return false;
      io.partial = answer;
      if (raw) {
        io.emit(uint8_t(answer));
      } else {
        U n = answer;
        while (n >= 128) {
          io.emit(uint8_t(n)|128);
          n >>= 7;
        }
        io.emit(uint8_t(n));
      }
      return true;
    }
    void await_suspend(std::coroutine_handle<> h) const noexcept {
      io.waiting=h;
      io.question=question;
      io.anchor=anchor;
    }
    U await_resume() const noexcept { return io.partial; }
  };
  Field number(U value,const char* name,U start=none) { return {*this,value,false,name,start}; }
  Field byte(uint8_t value,const char* name,U start=none) { return {*this,value,true,name,start}; }

  size_t read(std::span<const uint8_t> input) {
    size_t n = 0;
    while (!ready() && n < input.size()) {
      const uint8_t b = input[n++];
      emit(b);
      if (literal) {
        partial = b;
      } else {
        if (shift == 63 && b>1) throw invalid_argument("integer exceeds 64 bits");
        partial |= U(b&127)<<shift;
        if (b>=128) {
          shift += 7;
          continue;
        }
        if (shift && !b) throw invalid_argument("nonminimal integer");
      }
      resume(waiting);
    }
    return n;
  }
};
} // namespace enclosure
