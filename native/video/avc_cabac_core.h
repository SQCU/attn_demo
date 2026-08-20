#pragma once

#include "avc_cabac_contexts.h"
#include "avc_cabac_tables.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace attn_demo::video {

struct AvcCabacContext {
  std::uint8_t probability_state;
  std::uint8_t most_probable_symbol;
};

class AvcCabacDecoder {
 public:
  AvcCabacDecoder(
      const std::uint8_t* rbsp,
      std::size_t byte_size,
      std::size_t bit_offset)
      : bytes_(rbsp), byte_size_(byte_size), bit_(bit_offset), range_(510) {
    offset_ = read_bits(9);
  }

  std::uint8_t decode_bin(AvcCabacContext* context) {
    const std::uint32_t range_lps = kAvcCabacRangeLps[
        context->probability_state][(range_ >> 6) & 3];
    range_ -= range_lps;
    std::uint8_t symbol = context->most_probable_symbol;
    if (offset_ >= range_) {
      offset_ -= range_;
      range_ = range_lps;
      symbol ^= 1;
      if (context->probability_state == 0) {
        context->most_probable_symbol ^= 1;
      }
      context->probability_state =
          kAvcCabacTransitionLps[context->probability_state];
    } else {
      context->probability_state =
          kAvcCabacTransitionMps[context->probability_state];
    }
    renormalize();
    return symbol;
  }

  std::uint8_t decode_bypass() {
    offset_ = (offset_ << 1) | read_bit();
    if (offset_ < range_) {
      return 0;
    }
    offset_ -= range_;
    return 1;
  }

  std::uint8_t decode_terminate() {
    range_ -= 2;
    if (offset_ >= range_) {
      return 1;
    }
    renormalize();
    return 0;
  }

  std::size_t bit_position() const { return bit_; }

  void set_syntax_address(std::int64_t address) {
    syntax_address_ = address;
  }

  void set_syntax_phase(std::int64_t phase) {
    syntax_phase_ = phase;
  }

  void set_syntax_auxiliary(std::int64_t auxiliary) {
    syntax_auxiliary_ = auxiliary;
  }

 private:
  std::uint8_t read_bit() {
    if (bit_ >= byte_size_ * 8) {
      throw std::runtime_error(
          "CABAC read exceeds RBSP at syntax address " +
          std::to_string(syntax_address_) + " phase " +
          std::to_string(syntax_phase_) + " auxiliary " +
          std::to_string(syntax_auxiliary_) + " after bit " +
          std::to_string(bit_));
    }
    const std::uint8_t value =
        (bytes_[bit_ >> 3] >> (7 - (bit_ & 7))) & 1;
    ++bit_;
    return value;
  }

  std::uint32_t read_bits(unsigned count) {
    std::uint32_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 1) | read_bit();
    }
    return value;
  }

  void renormalize() {
    while (range_ < 256) {
      range_ <<= 1;
      offset_ = (offset_ << 1) | read_bit();
    }
  }

  const std::uint8_t* bytes_;
  std::size_t byte_size_;
  std::size_t bit_;
  std::uint32_t range_;
  std::uint32_t offset_;
  std::int64_t syntax_address_{-1};
  std::int64_t syntax_phase_{-1};
  std::int64_t syntax_auxiliary_{-1};
};

inline AvcCabacContext initialize_avc_cabac_context(
    std::int8_t slope,
    std::int8_t intercept,
    std::int64_t slice_qp) {
  const std::int64_t clipped_qp = slice_qp < 0 ? 0 : (slice_qp > 51 ? 51 : slice_qp);
  std::int64_t pre_context_state =
      ((static_cast<std::int64_t>(slope) * clipped_qp) >> 4) + intercept;
  pre_context_state = pre_context_state < 1
      ? 1
      : (pre_context_state > 126 ? 126 : pre_context_state);
  if (pre_context_state <= 63) {
    return AvcCabacContext{
        static_cast<std::uint8_t>(63 - pre_context_state), 0};
  }
  return AvcCabacContext{
      static_cast<std::uint8_t>(pre_context_state - 64), 1};
}

inline std::array<AvcCabacContext, kAvcCabacContextCount>
initialize_avc_cabac_contexts(
    std::int64_t normalized_slice_type,
    std::int64_t cabac_init_idc,
    std::int64_t slice_qp) {
  const std::size_t initialization =
      normalized_slice_type == 2 || normalized_slice_type == 4
      ? 0
      : static_cast<std::size_t>(cabac_init_idc + 1);
  if (initialization > 3) {
    throw std::runtime_error("AVC CABAC initialization index is invalid");
  }
  std::array<AvcCabacContext, kAvcCabacContextCount> contexts{};
  for (std::size_t index = 0; index < contexts.size(); ++index) {
    contexts[index] = initialize_avc_cabac_context(
        kAvcCabacContextInitialization[index].values[initialization][0],
        kAvcCabacContextInitialization[index].values[initialization][1],
        slice_qp);
  }
  return contexts;
}

}  // namespace attn_demo::video
