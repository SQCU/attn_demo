#pragma once

#include "avc_cabac_contexts.h"
#include "avc_cabac_tables.h"

#include <cstdint>

namespace attn_demo::video {

struct AvcCabacDeviceContext {
  std::uint8_t probability_state;
  std::uint8_t most_probable_symbol;
};

struct AvcCabacDeviceDecoder {
  const std::uint8_t* cursor;
  const std::uint8_t* end;
  std::uint64_t reservoir;
  std::int32_t available;
  std::uint32_t range;
  std::uint32_t offset;
  std::int32_t error;

  __device__ __forceinline__ void refill() {
    reservoir = 0;
    int loaded = 0;
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      if (cursor < end) {
        reservoir = (reservoir << 8) | *cursor++;
        ++loaded;
      }
    }
    available = loaded * 8;
    if (loaded == 0) {
      error = 1;
    }
  }

  __device__ __forceinline__ void initialize(
      const std::uint8_t* input,
      std::int64_t size,
      std::int64_t bit_offset) {
    cursor = input + (bit_offset >> 3);
    end = input + size;
    reservoir = 0;
    available = 0;
    error = 0;
    refill();
    available -= static_cast<std::int32_t>(bit_offset & 7);
    range = 510;
    offset = read_bits(9);
  }

  __device__ __forceinline__ std::uint8_t read_bit() {
    if (available == 0) {
      refill();
    }
    if (error != 0) return 0;
    --available;
    return static_cast<std::uint8_t>((reservoir >> available) & 1ull);
  }

  __device__ __forceinline__ std::uint32_t read_bits(unsigned count) {
    if (available >= static_cast<std::int32_t>(count)) {
      available -= static_cast<std::int32_t>(count);
      return static_cast<std::uint32_t>(
          (reservoir >> available) & ((1ull << count) - 1ull));
    }
    std::uint32_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 1) | read_bit();
    }
    return value;
  }

  __device__ __forceinline__ void renormalize() {
    if (range < 256 && error == 0) {
      const unsigned shifts = static_cast<unsigned>(__clz(range) - 23);
      range <<= shifts;
      offset = (offset << shifts) | read_bits(shifts);
    }
  }

  __device__ __forceinline__ std::uint8_t decode_bin(
      AvcCabacDeviceContext* context) {
    const std::uint32_t range_lps = kAvcCabacRangeLps[
        context->probability_state][(range >> 6) & 3];
    range -= range_lps;
    std::uint8_t symbol = context->most_probable_symbol;
    if (offset >= range) {
      offset -= range;
      range = range_lps;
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

  __device__ __forceinline__ std::uint8_t decode_bypass() {
    offset = (offset << 1) | read_bit();
    if (offset < range) {
      return 0;
    }
    offset -= range;
    return 1;
  }

  __device__ __forceinline__ std::uint8_t decode_terminate() {
    range -= 2;
    if (offset >= range) {
      return 1;
    }
    renormalize();
    return 0;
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
