#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace attn_demo::video {

inline std::vector<std::uint8_t> remove_emulation_prevention(
    const std::uint8_t* bytes,
    std::size_t size) {
  std::vector<std::uint8_t> rbsp;
  rbsp.reserve(size);
  unsigned zero_count = 0;
  for (std::size_t index = 0; index < size; ++index) {
    const std::uint8_t value = bytes[index];
    if (zero_count >= 2 && value == 0x03) {
      zero_count = 0;
      continue;
    }
    rbsp.push_back(value);
    zero_count = value == 0 ? zero_count + 1 : 0;
  }
  return rbsp;
}

class RbspBitReader {
 public:
  explicit RbspBitReader(std::vector<std::uint8_t> bytes)
      : bytes_(std::move(bytes)), bit_(0) {}

  std::uint64_t read_bits(unsigned count) {
    if (count > 64 || bit_ + count > bytes_.size() * 8) {
      throw std::runtime_error("RBSP bit read exceeds input");
    }
    std::uint64_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 1) |
          ((bytes_[bit_ >> 3] >> (7 - (bit_ & 7))) & 1);
      ++bit_;
    }
    return value;
  }

  bool read_flag() { return read_bits(1) != 0; }

  std::uint64_t read_ue() {
    unsigned leading_zero_bits = 0;
    while (!read_flag()) {
      ++leading_zero_bits;
      if (leading_zero_bits > 63) {
        throw std::runtime_error("Exp-Golomb prefix is too wide");
      }
    }
    const std::uint64_t suffix = leading_zero_bits == 0
        ? 0
        : read_bits(leading_zero_bits);
    return ((std::uint64_t{1} << leading_zero_bits) - 1) + suffix;
  }

  std::int64_t read_se() {
    const std::uint64_t code = read_ue();
    const std::int64_t magnitude = static_cast<std::int64_t>((code + 1) >> 1);
    return (code & 1) != 0 ? magnitude : -magnitude;
  }

  bool more_rbsp_data() const {
    const std::size_t total = bytes_.size() * 8;
    if (bit_ >= total) {
      return false;
    }
    if (((bytes_[bit_ >> 3] >> (7 - (bit_ & 7))) & 1) == 0) {
      return true;
    }
    for (std::size_t probe = bit_ + 1; probe < total; ++probe) {
      if (((bytes_[probe >> 3] >> (7 - (probe & 7))) & 1) != 0) {
        return true;
      }
    }
    return false;
  }

  std::size_t bit_position() const { return bit_; }

  void consume_cabac_alignment() {
    while ((bit_ & 7) != 0) {
      if (!read_flag()) {
        throw std::runtime_error("CABAC alignment bit is not one");
      }
    }
  }

 private:
  std::vector<std::uint8_t> bytes_;
  std::size_t bit_;
};

inline void skip_avc_scaling_list(RbspBitReader* bits, unsigned size) {
  std::int64_t last_scale = 8;
  std::int64_t next_scale = 8;
  for (unsigned index = 0; index < size; ++index) {
    if (next_scale != 0) {
      const std::int64_t delta_scale = bits->read_se();
      next_scale = (last_scale + delta_scale + 256) & 255;
    }
    if (next_scale != 0) {
      last_scale = next_scale;
    }
  }
}

}  // namespace attn_demo::video
