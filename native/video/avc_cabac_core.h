#pragma once

#include "avc_cabac_contexts.h"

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

inline constexpr std::array<std::array<std::uint8_t, 4>, 64>
    kAvcCabacRangeLps{{
        {{128, 176, 208, 240}}, {{128, 167, 197, 227}},
        {{128, 158, 187, 216}}, {{123, 150, 178, 205}},
        {{116, 142, 169, 195}}, {{111, 135, 160, 185}},
        {{105, 128, 152, 175}}, {{100, 122, 144, 166}},
        {{95, 116, 137, 158}}, {{90, 110, 130, 150}},
        {{85, 104, 123, 142}}, {{81, 99, 117, 135}},
        {{77, 94, 111, 128}}, {{73, 89, 105, 122}},
        {{69, 85, 100, 116}}, {{66, 80, 95, 110}},
        {{62, 76, 90, 104}}, {{59, 72, 86, 99}},
        {{56, 69, 81, 94}}, {{53, 65, 77, 89}},
        {{51, 62, 73, 85}}, {{48, 59, 69, 80}},
        {{46, 56, 66, 76}}, {{43, 53, 63, 72}},
        {{41, 50, 59, 69}}, {{39, 48, 56, 65}},
        {{37, 45, 54, 62}}, {{35, 43, 51, 59}},
        {{33, 41, 48, 56}}, {{32, 39, 46, 53}},
        {{30, 37, 43, 50}}, {{29, 35, 41, 48}},
        {{27, 33, 39, 45}}, {{26, 31, 37, 43}},
        {{24, 30, 35, 41}}, {{23, 28, 33, 39}},
        {{22, 27, 32, 37}}, {{21, 26, 30, 35}},
        {{20, 24, 29, 33}}, {{19, 23, 27, 31}},
        {{18, 22, 26, 30}}, {{17, 21, 25, 28}},
        {{16, 20, 23, 27}}, {{15, 19, 22, 25}},
        {{14, 18, 21, 24}}, {{14, 17, 20, 23}},
        {{13, 16, 19, 22}}, {{12, 15, 18, 21}},
        {{12, 14, 17, 20}}, {{11, 14, 16, 19}},
        {{11, 13, 15, 18}}, {{10, 12, 15, 17}},
        {{10, 12, 14, 16}}, {{9, 11, 13, 15}},
        {{9, 11, 12, 14}}, {{8, 10, 12, 14}},
        {{8, 9, 11, 13}}, {{7, 9, 11, 12}},
        {{7, 9, 10, 12}}, {{7, 8, 10, 11}},
        {{6, 8, 9, 11}}, {{6, 7, 9, 10}},
        {{6, 7, 8, 9}}, {{2, 2, 2, 2}},
    }};

inline constexpr std::array<std::uint8_t, 64> kAvcCabacTransitionLps{{
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
}};

inline constexpr std::array<std::uint8_t, 64> kAvcCabacTransitionMps{{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
}};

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
        kAvcCabacContextInitialization[index][initialization][0],
        kAvcCabacContextInitialization[index][initialization][1],
        slice_qp);
  }
  return contexts;
}

}  // namespace attn_demo::video
