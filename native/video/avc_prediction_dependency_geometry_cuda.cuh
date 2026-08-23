#pragma once

#include "avc_sparse_sample_storage_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

__device__ inline int avc_floor_divide4(int value) {
  return value >= 0 ? value >> 2 : -((-value + 3) >> 2);
}

template <typename Consumer>
__device__ inline void emit_avc_filter_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    int macroblock_y,
    int macroblock_x,
    int macroblock_height,
    int macroblock_width,
    int disable_deblocking_filter_idc,
    std::int64_t packet,
    const AvcMacroblockTopologyRow* topology_macroblocks,
    std::int64_t topology_macroblock_capacity,
    std::int64_t topology_macroblocks_per_packet,
    Consumer* consumer) {
  // One filter task owns the current macroblock's internal edges and its
  // external left/top edges.  The left/top filter predecessors impose AVC's
  // raster deblocking order; each of them transitively owns reconstruction.
  consumer->emit(
      packet,macroblock_y,macroblock_x,kAvcPredeblockSamples);
  if (disable_deblocking_filter_idc == 1) return;
  constexpr int offsets[2][2] = {{0,-1},{-1,0}};
  for (int neighbor = 0; neighbor < 2; ++neighbor) {
    const int row = macroblock_y + offsets[neighbor][0];
    const int column = macroblock_x + offsets[neighbor][1];
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      continue;
    }
    const std::int64_t address =
        static_cast<std::int64_t>(row) * macroblock_width + column;
    const std::int64_t topology_row =
        packet * topology_macroblocks_per_packet + address;
    if (topology_row < 0 ||
        topology_row >= topology_macroblock_capacity) {
      continue;
    }
    const AvcMacroblockTopologyRow adjacent =
        topology_macroblocks[topology_row];
    if (adjacent.valid == 0 ||
        (disable_deblocking_filter_idc == 2 &&
         adjacent.nal != macroblock.nal)) {
      continue;
    }
    consumer->emit(packet,row,column,kAvcFilterSamples);
  }
}

template <typename Consumer>
__device__ inline void emit_avc_finalization_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    int macroblock_y,
    int macroblock_x,
    int macroblock_height,
    int macroblock_width,
    int disable_deblocking_filter_idc,
    std::int64_t packet,
    const AvcMacroblockTopologyRow* topology_macroblocks,
    std::int64_t topology_macroblock_capacity,
    std::int64_t topology_macroblocks_per_packet,
    Consumer* consumer) {
  // The current filter task owns left/top edges.  Right and bottom edges are
  // subsequently mutated by their neighboring owners, so a reference sample
  // becomes final only after those tasks retire as well.
  consumer->emit(packet,macroblock_y,macroblock_x,kAvcFilterSamples);
  if (disable_deblocking_filter_idc == 1) return;
  constexpr int offsets[2][2] = {{0,1},{1,0}};
  for (int neighbor = 0; neighbor < 2; ++neighbor) {
    const int row = macroblock_y + offsets[neighbor][0];
    const int column = macroblock_x + offsets[neighbor][1];
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      continue;
    }
    const std::int64_t address =
        static_cast<std::int64_t>(row) * macroblock_width + column;
    const std::int64_t topology_row =
        packet * topology_macroblocks_per_packet + address;
    if (topology_row < 0 ||
        topology_row >= topology_macroblock_capacity) {
      continue;
    }
    const AvcMacroblockTopologyRow adjacent =
        topology_macroblocks[topology_row];
    if (adjacent.valid == 0 ||
        (disable_deblocking_filter_idc == 2 &&
         adjacent.nal != macroblock.nal)) {
      continue;
    }
    consumer->emit(packet,row,column,kAvcFilterSamples);
  }
}

template <typename Consumer>
__device__ inline void emit_avc_intra_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    int address,
    int image_height,
    int image_width,
    std::int64_t packet,
    Consumer* consumer) {
  bool needs_left = false;
  bool needs_top = false;
  bool needs_top_left = false;
  bool needs_top_right = false;
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = predictions[item];
    const int mode = prediction.mode;
    const bool vertical = mode == 0;
    const bool horizontal = mode == 1;
    const bool dc = mode == 2;
    const bool diagonal_left = mode == 3 || mode == 7;
    const bool diagonal_right = mode == 4 || mode == 5 || mode == 6;
    const bool horizontal_up = mode == 8;
    needs_top |= prediction.y4 == 0 &&
        (vertical || dc || diagonal_left || diagonal_right);
    needs_left |= prediction.x4 == 0 &&
        (horizontal || dc || diagonal_right || horizontal_up);
    needs_top_left |= prediction.x4 == 0 && prediction.y4 == 0 &&
        diagonal_right;
    needs_top_right |= prediction.y4 == 0 &&
        prediction.x4 + prediction.width4 == 4 && diagonal_left;
  }
  const int chroma = macroblock.chroma_prediction_mode;
  needs_left |= chroma == 0 || chroma == 1 || chroma == 3;
  needs_top |= chroma == 0 || chroma == 2 || chroma == 3;
  needs_top_left |= chroma == 3;
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  const int y = address / macroblock_width;
  const int x = address - y * macroblock_width;
  if (needs_left) consumer->emit(
      packet,y,x - 1,kAvcPredeblockSamples);
  if (needs_top) consumer->emit(
      packet,y - 1,x,kAvcPredeblockSamples);
  if (needs_top_left) consumer->emit(
      packet,y - 1,x - 1,kAvcPredeblockSamples);
  if (needs_top_right) consumer->emit(
      packet,y - 1,x + 1,kAvcPredeblockSamples);
}

template <typename Consumer>
__device__ inline void emit_avc_inter_dependencies(
    const AvcPredictionProgramRow& prediction,
    int list,
    std::int64_t reference_packet,
    int macroblock_x,
    int macroblock_y,
    int image_height,
    int image_width,
    Consumer* consumer) {
  const int motion_x = list == 0 ? prediction.motion_x0 : prediction.motion_x1;
  const int motion_y = list == 0 ? prediction.motion_y0 : prediction.motion_y1;
  const int x0 = macroblock_x * 16 + prediction.x4 * 4;
  const int y0 = macroblock_y * 16 + prediction.y4 * 4;
  const int x1 = x0 + prediction.width4 * 4 - 1;
  const int y1 = y0 + prediction.height4 * 4 - 1;
  const int source_x0 = avc_floor_divide4(x0 * 4 + motion_x);
  const int source_y0 = avc_floor_divide4(y0 * 4 + motion_y);
  const int source_x1 = avc_floor_divide4(x1 * 4 + motion_x);
  const int source_y1 = avc_floor_divide4(y1 * 4 + motion_y);
  int left = source_x0 - 2;
  int top = source_y0 - 2;
  int right = source_x1 + 3;
  int bottom = source_y1 + 3;
  left = left < 0 ? 0 : (left >= image_width ? image_width - 1 : left);
  top = top < 0 ? 0 : (top >= image_height ? image_height - 1 : top);
  right = right < 0 ? 0 :
      (right >= image_width ? image_width - 1 : right);
  bottom = bottom < 0 ? 0 :
      (bottom >= image_height ? image_height - 1 : bottom);
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  for (int row = top >> 4; row <= (bottom >> 4); ++row) {
    for (int column = left >> 4; column <= (right >> 4); ++column) {
      consumer->emit(
          reference_packet,row,column,
          kAvcDeblockedSamples);
    }
  }
}

}  // namespace attn_demo::video
