#pragma once

#include "avc_cabac_contexts.h"
#include "avc_cabac_tables.h"

#include <cstdint>

namespace attn_demo::video {

// CABAC renormalization is allowed to read a bounded zero tail beyond the
// final encoded byte.  Keep the tail virtual: no padded packet carrier is
// materialized, and a lane that never observes end_of_slice_flag still fails
// at the picture boundary.  Sixty-four bytes matches the input-buffer tail
// required by the codec kernels that produce the packet relation.
inline constexpr std::int64_t kAvcCabacZeroPaddingBits = 64 * 8;

struct AvcCabacDeviceContext {
  std::uint8_t probability_state;
  std::uint8_t most_probable_symbol;
};

struct AvcCabacDeviceContextView {
  AvcCabacDeviceContext* base;
  std::int64_t stride;

  __device__ AvcCabacDeviceContext& operator[](std::int64_t index) const {
    return base[index * stride];
  }

  __device__ AvcCabacDeviceContextView operator+(
      std::int64_t offset) const {
    return AvcCabacDeviceContextView{base + offset * stride,stride};
  }
};

struct AvcCabacDevicePosition {
  std::uint16_t range;
  std::uint16_t offset;
};

struct AvcCabacDeviceDecoder {
  const std::uint8_t* bytes;
  std::int64_t byte_size;
  std::int64_t bit;
  std::uint32_t range;
  std::uint32_t offset;
  std::int32_t error;
  std::int32_t phase;

  __device__ void enter_phase(std::int32_t value) {
    if (error == 0) {
      phase = value;
    }
  }

  __device__ AvcCabacDevicePosition position() const {
    return AvcCabacDevicePosition{
        static_cast<std::uint16_t>(range),
        static_cast<std::uint16_t>(offset)};
  }

  __device__ void initialize(
      const std::uint8_t* input,
      std::int64_t size,
      std::int64_t bit_offset) {
    bytes = input;
    byte_size = size;
    bit = bit_offset;
    range = 510;
    phase = -1;
    offset = read_bits(9);
  }

  __device__ std::uint8_t read_bit() {
    if (bit >= byte_size * 8) {
      if (bit < byte_size * 8 + kAvcCabacZeroPaddingBits) {
        ++bit;
        return 0;
      }
      error = 1;
      return 0;
    }
    const std::uint8_t value =
        (bytes[bit >> 3] >> (7 - (bit & 7))) & 1;
    ++bit;
    return value;
  }

  __device__ std::uint32_t read_bits(unsigned count) {
    std::uint32_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 1) | read_bit();
    }
    return value;
  }

  __device__ void renormalize() {
    while (range < 256 && error == 0) {
      range <<= 1;
      offset = (offset << 1) | read_bit();
    }
  }

  __device__ std::uint8_t decode_bin(AvcCabacDeviceContextView context) {
    if (error != 0) {
      return 0;
    }
    AvcCabacDeviceContext current = context[0];
    const std::uint32_t range_lps = kAvcCabacRangeLps[
        current.probability_state][(range >> 6) & 3];
    range -= range_lps;
    std::uint8_t symbol = current.most_probable_symbol;
    if (offset >= range) {
      offset -= range;
      range = range_lps;
      symbol ^= 1;
      if (current.probability_state == 0) {
        current.most_probable_symbol ^= 1;
      }
      current.probability_state =
          kAvcCabacTransitionLps[current.probability_state];
    } else {
      current.probability_state =
          kAvcCabacTransitionMps[current.probability_state];
    }
    context[0] = current;
    renormalize();
    return symbol;
  }

  __device__ std::uint8_t decode_bypass() {
    if (error != 0) {
      return 0;
    }
    offset = (offset << 1) | read_bit();
    if (offset < range) {
      return 0;
    }
    offset -= range;
    return 1;
  }

  __device__ std::uint8_t decode_terminate() {
    if (error != 0) {
      return 0;
    }
    range -= 2;
    if (offset >= range) {
      return 1;
    }
    renormalize();
    return 0;
  }

  __device__ const std::uint8_t* begin_pcm_samples() {
    bit = (bit + 7) & ~std::int64_t{7};
    if (bit + 384 * 8 > byte_size * 8) {
      error = 1;
      return bytes;
    }
    return bytes + (bit >> 3);
  }

  __device__ void finish_pcm_samples() {
    bit += 384 * 8;
    range = 510;
    offset = read_bits(9);
  }
};

__device__ inline AvcCabacDeviceContext initialize_avc_cabac_device_context(
    int index,
    std::int64_t normalized_slice_type,
    std::int64_t cabac_init_idc,
    std::int64_t slice_qp) {
  const int initialization =
      normalized_slice_type == 2 || normalized_slice_type == 4
      ? 0
      : static_cast<int>(cabac_init_idc + 1);
  const std::int64_t clipped_qp =
      slice_qp < 0 ? 0 : (slice_qp > 51 ? 51 : slice_qp);
  const auto row = kAvcCabacContextInitialization[index];
  const std::int64_t slope = row.values[initialization][0];
  const std::int64_t intercept = row.values[initialization][1];
  std::int64_t state = ((slope * clipped_qp) >> 4) + intercept;
  state = state < 1 ? 1 : (state > 126 ? 126 : state);
  if (state <= 63) {
    return AvcCabacDeviceContext{
        static_cast<std::uint8_t>(63 - state), 0};
  }
  return AvcCabacDeviceContext{
      static_cast<std::uint8_t>(state - 64), 1};
}

}  // namespace attn_demo::video
