#pragma once

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcMacroblockProgramWidthDevice = 12;
constexpr int kAvcPredictionProgramWidthDevice = 14;
constexpr int kAvcTransformProgramWidthDevice = 9;
constexpr int kAvcProgramPageRows = 64;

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
  std::int64_t* page_counts;
  std::int32_t* macroblock_page_lengths;
  std::int32_t* prediction_page_lengths;
  std::int32_t* transform_page_lengths;
  std::int32_t* coefficient_page_lengths;
};

struct AvcProgramDeviceWriter {
  AvcProgramDeviceOutput* output;
  std::int32_t* status;
  std::int64_t page[4];
  std::int32_t used[4];
  std::int64_t count[4];
};

__device__ inline std::int64_t avc_program_capacity(
    const AvcProgramDeviceOutput& output,
    int kind) {
  if (kind == 0) return output.macroblock_capacity;
  if (kind == 1) return output.prediction_capacity;
  if (kind == 2) return output.transform_capacity;
  return output.coefficient_capacity;
}

__device__ inline std::int32_t* avc_program_page_lengths(
    const AvcProgramDeviceOutput& output,
    int kind) {
  if (kind == 0) return output.macroblock_page_lengths;
  if (kind == 1) return output.prediction_page_lengths;
  if (kind == 2) return output.transform_page_lengths;
  return output.coefficient_page_lengths;
}

__device__ inline void initialize_avc_program_writer(
    AvcProgramDeviceWriter* writer,
    AvcProgramDeviceOutput* output,
    std::int32_t* status) {
  writer->output = output;
  writer->status = status;
  for (int kind = 0; kind < 4; ++kind) {
    writer->page[kind] = -1;
    writer->used[kind] = 0;
    writer->count[kind] = 0;
  }
}

__device__ inline std::int64_t avc_program_reserve(
    AvcProgramDeviceWriter* writer,
    int kind,
    int count) {
  if (count > kAvcProgramPageRows) {
    *writer->status = -21;
    return -1;
  }
  if (writer->page[kind] < 0 ||
      writer->used[kind] + count > kAvcProgramPageRows) {
    if (writer->page[kind] >= 0) {
      avc_program_page_lengths(*writer->output,kind)[writer->page[kind]] =
          writer->used[kind];
    }
    const std::int64_t page = atomicAdd(
        reinterpret_cast<unsigned long long*>(
            writer->output->page_counts + kind),1ull);
    const std::int64_t page_capacity =
        avc_program_capacity(*writer->output,kind) / kAvcProgramPageRows;
    if (page >= page_capacity) {
      *writer->status = -20;
      return -1;
    }
    writer->page[kind] = page;
    writer->used[kind] = 0;
  }
  const std::int64_t row =
      writer->page[kind] * kAvcProgramPageRows + writer->used[kind];
  writer->used[kind] += count;
  writer->count[kind] += count;
  return row;
}

__device__ inline void finalize_avc_program_writer(
    AvcProgramDeviceWriter* writer) {
  for (int kind = 0; kind < 4; ++kind) {
    if (writer->page[kind] >= 0) {
      avc_program_page_lengths(*writer->output,kind)[writer->page[kind]] =
          writer->used[kind];
    }
    if (writer->count[kind] != 0) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(
              writer->output->logical_counts + kind),
          static_cast<unsigned long long>(writer->count[kind]));
    }
  }
}

__device__ inline std::int64_t avc_macroblock_identity(
    std::int64_t nal,
    std::int64_t address) {
  return (nal << 32) | (address & 0xffffffffll);
}

__device__ inline void publish_avc_macroblock(
    AvcProgramDeviceWriter* writer,
    std::int64_t packet,
    std::int64_t nal,
    std::int64_t address,
    std::int64_t x,
    std::int64_t y,
    std::int64_t slice_type,
    const AvcMacroblockDeviceState& state,
    std::int64_t qp) {
  const std::int64_t row = avc_program_reserve(writer,0,1);
  if (row < 0) {
    return;
  }
  std::int64_t* values =
      writer->output->macroblocks + row * kAvcMacroblockProgramWidthDevice;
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
    AvcProgramDeviceWriter* writer,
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
  const std::int64_t row = avc_program_reserve(writer,1,1);
  if (row < 0) {
    return;
  }
  std::int64_t* values =
      writer->output->predictions + row * kAvcPredictionProgramWidthDevice;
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
