#pragma once

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcMacroblockProgramWidthDevice = 12;
constexpr int kAvcPredictionProgramWidthDevice = 14;
constexpr int kAvcTransformProgramWidthDevice = 9;

enum AvcDeviceMacroblockKind : std::uint8_t {
  avc_mb_intra4 = 0,
  avc_mb_intra8 = 1,
  avc_mb_intra16 = 2,
  avc_mb_inter = 3,
  avc_mb_direct = 4,
  avc_mb_skip = 5,
};

struct AvcMacroblockDeviceState {
  std::uint8_t decoded;
  std::uint8_t kind;
  std::uint8_t syntax_type;
  std::uint8_t skipped;
  std::uint8_t direct;
  std::uint8_t coded_block_pattern;
  std::uint8_t transform_8x8;
  std::uint8_t chroma_prediction_mode;
  std::int8_t luma_prediction_modes[16];
  std::uint8_t dc_nonzero[3];
  std::uint8_t ac_nonzero[24];
  std::int8_t reference_index[2][16];
  std::int16_t motion_difference[2][16][2];
  std::uint8_t direct_cell[16];
};

struct AvcProgramDeviceOutput {
  std::int64_t* macroblocks;
  std::int64_t macroblock_capacity;
  std::int64_t* predictions;
  std::int64_t prediction_capacity;
  std::int64_t* transforms;
  std::int64_t transform_capacity;
  std::uint8_t* coefficient_positions;
  std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
  std::int64_t* logical_counts;
};

__device__ inline std::int64_t avc_program_reserve(
    std::int64_t* counter,
    std::int64_t count,
    std::int64_t capacity,
    std::int32_t* status) {
  const std::int64_t begin = atomicAdd(
      reinterpret_cast<unsigned long long*>(counter),
      static_cast<unsigned long long>(count));
  if (begin + count > capacity) {
    *status = -20;
    return -1;
  }
  return begin;
}

__device__ inline std::int64_t avc_macroblock_identity(
    std::int64_t nal,
    std::int64_t address) {
  return (nal << 32) | (address & 0xffffffffll);
}

__device__ inline void publish_avc_macroblock(
    AvcProgramDeviceOutput* output,
    std::int32_t* status,
    std::int64_t packet,
    std::int64_t nal,
    std::int64_t address,
    std::int64_t x,
    std::int64_t y,
    std::int64_t slice_type,
    const AvcMacroblockDeviceState& state,
    std::int64_t qp) {
  const std::int64_t row = avc_program_reserve(
      output->logical_counts,
      1,
      output->macroblock_capacity,
      status);
  if (row < 0) {
    return;
  }
  std::int64_t* values =
      output->macroblocks + row * kAvcMacroblockProgramWidthDevice;
  values[0] = avc_macroblock_identity(nal, address);
  values[1] = packet;
  values[2] = nal;
  values[3] = address;
  values[4] = x;
  values[5] = y;
  values[6] = slice_type;
  values[7] = state.kind;
  values[8] = state.syntax_type;
  values[9] = state.coded_block_pattern;
  values[10] = qp;
  values[11] = state.transform_8x8;
}

__device__ inline void publish_avc_prediction(
    AvcProgramDeviceOutput* output,
    std::int32_t* status,
    std::int64_t macroblock_identity,
    std::int64_t kind,
    std::int64_t x4,
    std::int64_t y4,
    std::int64_t width4,
    std::int64_t height4,
    std::int64_t list_mask,
    std::int64_t reference0,
    std::int64_t reference1,
    std::int64_t mvd_x0,
    std::int64_t mvd_y0,
    std::int64_t mvd_x1,
    std::int64_t mvd_y1,
    std::int64_t mode) {
  const std::int64_t row = avc_program_reserve(
      output->logical_counts + 1,
      1,
      output->prediction_capacity,
      status);
  if (row < 0) {
    return;
  }
  std::int64_t* values =
      output->predictions + row * kAvcPredictionProgramWidthDevice;
  values[0] = macroblock_identity;
  values[1] = kind;
  values[2] = x4;
  values[3] = y4;
  values[4] = width4;
  values[5] = height4;
  values[6] = list_mask;
  values[7] = reference0;
  values[8] = reference1;
  values[9] = mvd_x0;
  values[10] = mvd_y0;
  values[11] = mvd_x1;
  values[12] = mvd_y1;
  values[13] = mode;
}

}  // namespace attn_demo::video
