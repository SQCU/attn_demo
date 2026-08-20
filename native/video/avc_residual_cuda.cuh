#pragma once

#include "avc_cabac_cuda.cuh"
#include "avc_program_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcNeighborDeviceState {
  const AvcMacroblockDeviceState* left;
  const AvcMacroblockDeviceState* top;
  const AvcMacroblockDeviceState* top_right;
  const AvcMacroblockDeviceState* top_left;
  const AvcMotionVectorDeviceState* left_motion;
  AvcMotionVectorDeviceView top_motion;
  AvcMotionVectorDeviceView top_right_motion;
  const AvcMotionVectorDeviceState* top_left_motion;
};

struct AvcResidualDeviceScratch {
  std::uint8_t positions[64];
  std::int32_t values[64];
};

__device__ __constant__ std::int8_t kAvcMaximumScanPositionDevice[11] = {
    -1, 15, 14, 15, 3, 14, 63, 3, 3, 14, 14};
__device__ __constant__ std::int8_t kAvcCodedBlockFlagOffsetDevice[11] = {
    -1, 0, 4, 8, 12, 16, 0, 12, 12, 16, 16};
__device__ __constant__ std::int8_t kAvcSignificantMapOffsetDevice[11] = {
    -1, 0, 15, 29, 44, 47, 0, 44, 44, 47, 47};
__device__ __constant__ std::int8_t kAvcLevelContextOffsetDevice[11] = {
    -1, 0, 10, 20, 30, 39, 0, 30, 30, 39, 39};
__device__ __constant__ std::uint8_t kAvcLevelOneContextDevice[8] = {
    1, 2, 3, 4, 0, 0, 0, 0};
__device__ __constant__ std::uint8_t kAvcLevelGreaterOneContextDevice[8] = {
    5, 5, 5, 5, 6, 7, 8, 9};
__device__ __constant__ std::uint8_t kAvcLevelOneTransitionDevice[8] = {
    1, 2, 3, 3, 4, 5, 6, 7};
__device__ __constant__ std::uint8_t kAvcLevelGreaterOneTransitionDevice[8] = {
    4, 4, 4, 4, 5, 6, 7, 7};
__device__ __constant__ std::uint8_t kAvcSignificant8x8ContextDevice[64] = {
    0,1,2,3,4,5,5,4,4,3,3,4,4,4,5,5,
    4,4,4,4,3,3,6,7,7,7,8,9,10,9,8,7,
    7,6,11,12,13,11,6,7,8,9,14,10,9,8,6,11,
    12,13,11,6,9,14,10,9,11,12,13,11,14,10,12,14};
__device__ __constant__ std::uint8_t kAvcLast8x8ContextDevice[64] = {
    0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,
    5,5,5,5,6,6,6,6,7,7,7,7,8,8,8,8};

__device__ inline int avc_luma_xy_block(int x, int y) {
  const int group = 2 * (y >> 1) + (x >> 1);
  const int within = 2 * (y & 1) + (x & 1);
  return 4 * group + within;
}

__device__ inline void avc_luma_block_xy(int block, int* x, int* y) {
  const int group = block >> 2;
  const int within = block & 3;
  *x = 2 * (group & 1) + (within & 1);
  *y = 2 * (group >> 1) + (within >> 1);
}

__device__ inline bool avc_neighbor_ac_nonzero(
    const AvcMacroblockDeviceState& current,
    const AvcNeighborDeviceState& neighbor,
    int block,
    bool top,
    bool current_intra) {
  int x = 0;
  int y = 0;
  int plane_base = 0;
  int width = 4;
  int height = 4;
  if (block < 16) {
    avc_luma_block_xy(block, &x, &y);
  } else {
    plane_base = block < 20 ? 16 : 20;
    const int local = block - plane_base;
    x = local & 1;
    y = local >> 1;
    width = 2;
    height = 2;
  }
  if (top && y != 0) {
    const int local = plane_base == 0
        ? avc_luma_xy_block(x, y - 1)
        : plane_base + (y - 1) * width + x;
    return current.ac_nonzero[local] != 0;
  }
  if (!top && x != 0) {
    const int local = plane_base == 0
        ? avc_luma_xy_block(x - 1, y)
        : plane_base + y * width + (x - 1);
    return current.ac_nonzero[local] != 0;
  }
  const AvcMacroblockDeviceState* external = top ? neighbor.top : neighbor.left;
  if (external == nullptr) {
    return current_intra;
  }
  const int external_block = plane_base == 0
      ? (top ? avc_luma_xy_block(x, height - 1)
             : avc_luma_xy_block(width - 1, y))
      : (top ? plane_base + (height - 1) * width + x
             : plane_base + y * width + (width - 1));
  return external->ac_nonzero[external_block] != 0;
}

__device__ inline bool avc_neighbor_dc_nonzero(
    const AvcNeighborDeviceState& neighbor,
    int plane,
    bool top,
    bool current_intra) {
  const AvcMacroblockDeviceState* external = top ? neighbor.top : neighbor.left;
  return external == nullptr
      ? current_intra
      : external->dc_nonzero[plane] != 0;
}

__device__ inline std::uint32_t avc_decode_exp_bypass(
    AvcCabacDeviceDecoder* decoder) {
  std::uint32_t base = 0;
  unsigned suffix_bits = 0;
  while (decoder->decode_bypass() != 0 && decoder->error == 0) {
    if (suffix_bits == 15) {
      decoder->error = 8;
      return 0;
    }
    base += std::uint32_t{1} << suffix_bits;
    ++suffix_bits;
  }
  std::uint32_t suffix = 0;
  for (unsigned bit = 0; bit < suffix_bits; ++bit) {
    suffix = (suffix << 1) | decoder->decode_bypass();
  }
  return base + suffix;
}

__device__ inline bool avc_decode_coded_block_flag(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    int category,
    bool left_coded,
    bool top_coded) {
  const int context = 85 + kAvcCodedBlockFlagOffsetDevice[category] +
      static_cast<int>(left_coded) + 2 * static_cast<int>(top_coded);
  return decoder->decode_bin(contexts + context) != 0;
}

__device__ inline int avc_decode_residual_values(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    int category,
    bool coded,
    std::uint8_t* positions,
    std::int32_t* values) {
  if (!coded) {
    return 0;
  }
  const int maximum = kAvcMaximumScanPositionDevice[category];
  const bool is_8x8 = category == 6;
  const int map_base = (is_8x8 ? 402 : 105) +
      kAvcSignificantMapOffsetDevice[category];
  const int last_base = (is_8x8 ? 417 : 166) +
      kAvcSignificantMapOffsetDevice[category];
  std::uint8_t significant[64]{};
  bool last_found = false;
  int count = 0;
  for (int position = 0; position < maximum; ++position) {
    const int map_context = is_8x8
        ? kAvcSignificant8x8ContextDevice[position]
        : position;
    if (decoder->decode_bin(contexts + map_base + map_context) == 0) {
      continue;
    }
    significant[position] = 1;
    const int last_context = is_8x8
        ? kAvcLast8x8ContextDevice[position]
        : position;
    if (decoder->decode_bin(contexts + last_base + last_context) != 0) {
      last_found = true;
      break;
    }
  }
  if (!last_found) {
    significant[maximum] = 1;
  }
  const int level_base = (is_8x8 ? 426 : 227) +
      kAvcLevelContextOffsetDevice[category];
  int node_context = 0;
  for (int position = maximum; position >= 0; --position) {
    if (significant[position] == 0) {
      continue;
    }
    std::int32_t magnitude = 1;
    AvcCabacDeviceContextView level_context = contexts + level_base +
        kAvcLevelOneContextDevice[node_context];
    if (decoder->decode_bin(level_context) == 0) {
      node_context = kAvcLevelOneTransitionDevice[node_context];
    } else {
      magnitude = 2;
      level_context = contexts + level_base +
          kAvcLevelGreaterOneContextDevice[node_context];
      node_context = kAvcLevelGreaterOneTransitionDevice[node_context];
      while (magnitude < 15 && decoder->decode_bin(level_context) != 0) {
        ++magnitude;
      }
      if (magnitude >= 15) {
        magnitude = 15 + static_cast<std::int32_t>(
            avc_decode_exp_bypass(decoder));
      }
    }
    if (decoder->decode_bypass() != 0) {
      magnitude = -magnitude;
    }
    positions[count] = static_cast<std::uint8_t>(position);
    values[count] = magnitude;
    ++count;
  }
  return count;
}

__device__ inline void avc_decode_and_publish_residual(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    AvcProgramDeviceWriter* writer,
    AvcResidualDeviceScratch* scratch,
    AvcMacroblockDeviceState* current,
    const AvcNeighborDeviceState& neighbor,
    std::int64_t macroblock_identity,
    int plane,
    int block,
    int transform_log2,
    int qp,
    int category,
    bool implicit_coded,
    bool current_intra) {
  decoder->enter_phase(100 + category);
  const std::uint32_t entropy_bit_begin =
      static_cast<std::uint32_t>(decoder->bit);
  const std::uint16_t entropy_range_begin =
      static_cast<std::uint16_t>(decoder->range);
  const std::uint16_t entropy_offset_begin =
      static_cast<std::uint16_t>(decoder->offset);
  const std::uint8_t entropy_context_404_begin = static_cast<std::uint8_t>(
      contexts[404].probability_state * 2 +
      contexts[404].most_probable_symbol);
  const bool dc = category == 1 || category == 7 || category == 8;
  const bool left = dc
      ? avc_neighbor_dc_nonzero(neighbor, plane, false, current_intra)
      : avc_neighbor_ac_nonzero(
          *current, neighbor, block, false, current_intra);
  const bool top = dc
      ? avc_neighbor_dc_nonzero(neighbor, plane, true, current_intra)
      : avc_neighbor_ac_nonzero(
          *current, neighbor, block, true, current_intra);
  const bool coded = implicit_coded || avc_decode_coded_block_flag(
      decoder, contexts, category, left, top);
  const int count = avc_decode_residual_values(
      decoder,contexts,category,coded,scratch->positions,scratch->values);
  if (dc) {
    current->dc_nonzero[plane] = count != 0;
  } else if (transform_log2 == 3) {
    for (int index = 0; index < 4; ++index) {
      current->ac_nonzero[block * 4 + index] = count != 0;
    }
  } else {
    current->ac_nonzero[block] = count != 0;
  }
  if (count == 0 || *writer->status != 0) {
    return;
  }
  const std::int64_t coefficient_begin = avc_program_reserve(writer,3,count);
  const std::int64_t transform_row = avc_program_reserve(writer,2,1);
  if (coefficient_begin < 0 || transform_row < 0) {
    return;
  }
  for (int index = 0; index < count; ++index) {
    writer->output->coefficient_positions[coefficient_begin + index] =
        scratch->positions[index];
    writer->output->coefficient_values[coefficient_begin + index] =
        scratch->values[index];
  }
  writer->output->transforms[transform_row] = AvcTransformProgramRow{
      macroblock_identity,coefficient_begin,static_cast<std::int16_t>(block),
      static_cast<std::int16_t>(qp),static_cast<std::uint8_t>(plane),
      static_cast<std::uint8_t>(transform_log2),
      static_cast<std::uint8_t>(category),static_cast<std::uint8_t>(count),
      static_cast<std::uint8_t>(kAvcMaximumScanPositionDevice[category] + 1),
      entropy_context_404_begin,
      static_cast<std::uint16_t>(entropy_bit_begin),
      entropy_range_begin,entropy_offset_begin};
}

}  // namespace attn_demo::video
