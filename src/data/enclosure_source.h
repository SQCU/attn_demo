#pragma once
#include <memory>

namespace enclosure {
// The native file reader publishes a page only after completion. Retaining
// its C++ owner pins the bytes even after the original view is released.
struct ImmutableSource {
  virtual ~ImmutableSource() = default;
};
using Storage=std::shared_ptr<const void>;
} // namespace enclosure
