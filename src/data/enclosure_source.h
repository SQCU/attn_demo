#pragma once
#include <memory>

namespace enclosure {
// The native file reader publishes a page only after completion. Retaining
// its C++ owner pins the bytes even after the original view is released.
struct ImmutableSource {
  virtual ~ImmutableSource() = default;
  // Optional shared device allocation. Its lifetime is that of this pin.
  // The reader never needs to link the device runtime to keep bytes alive.
  virtual void* metal_buffer() const noexcept {return nullptr;}
};
using Storage=std::shared_ptr<const ImmutableSource>;
} // namespace enclosure
