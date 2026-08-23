#pragma once

#include "avc_sparse_sample_storage_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcMomentChannels = 3;

struct AvcQueryChildMomentProgram {
  const std::int64_t* query_document_ids;
  const std::int64_t* query_work_ids;
  const std::int32_t* query_cells;
  const std::int32_t* query_quadrants;
  const std::int32_t* query_bounds;
  std::int64_t query_capacity;
  const std::int64_t* contribution_query_ids;
  const std::int64_t* contribution_unique_rows;
  const std::int32_t* contribution_bounds;
  const std::int64_t* query_unique_keys;
  std::int64_t query_unique_capacity;
  const float* color_transform;
  std::int64_t work_capacity;
  std::int64_t document_capacity;
  int cells_per_brick;
  float* child_sums;
  float* pixel_square_sums;
  std::int64_t* pixel_counts;
};

__device__ inline void avc_accumulate_query_child_moment_warp(
    const AvcQueryChildMomentProgram& program,
    AvcSparseSampleStorage storage,
    std::int64_t contribution,
    int lane) {
  const std::int64_t query = program.contribution_query_ids[contribution];
  const std::int64_t query_unique =
      program.contribution_unique_rows[contribution];
  if (query < 0 || query >= program.query_capacity || query_unique < 0 ||
      query_unique >= program.query_unique_capacity) {
    if (lane == 0) atomicCAS(storage.status,0,2);
    return;
  }
  const std::int64_t work = program.query_work_ids[query];
  const int cell = program.query_cells[query];
  const int quadrant = program.query_quadrants[query];
  if (work < 0 || work >= program.work_capacity || cell < 0 ||
      cell >= program.cells_per_brick || quadrant < 0 || quadrant >= 4) {
    if (lane == 0) atomicCAS(storage.status,0,3);
    return;
  }
  const std::int64_t key = program.query_unique_keys[query_unique];
  const std::int64_t packet = key >> 32;
  const int address = static_cast<int>(key & 0xffffffffll);
  const std::int64_t sample = avc_sample_storage_row(storage,packet,address);
  const std::int64_t document = program.query_document_ids[query];
  if (sample < 0 || sample >= storage.row_capacity ||
      storage.states[sample] < kAvcSampleFinal || packet < 0 ||
      packet >= storage.packet_capacity || document < 0 ||
      document >= program.document_capacity) {
    if (lane == 0) atomicCAS(storage.status,0,4);
    return;
  }
  const int macroblock_width =
      (static_cast<int>(storage.image_sizes[packet * 2 + 1]) + 15) >> 4;
  if (macroblock_width < 1) {
    if (lane == 0) atomicCAS(storage.status,0,5);
    return;
  }
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const int row_begin = program.contribution_bounds[contribution * 4];
  const int column_begin =
      program.contribution_bounds[contribution * 4 + 1];
  const int row_terminal =
      program.contribution_bounds[contribution * 4 + 2];
  const int column_terminal =
      program.contribution_bounds[contribution * 4 + 3];
  const int height = max(row_terminal - row_begin,0);
  const int width = max(column_terminal - column_begin,0);
  const int area = height * width;
  float channel_sum[kAvcMomentChannels] = {0.0f,0.0f,0.0f};
  float square_sum = 0.0f;
  const std::uint8_t* values =
      storage.values + sample * kAvcMacroblockSampleCount;
  for (int pixel = lane; pixel < area; pixel += 32) {
    const int y = row_begin + pixel / width;
    const int x = column_begin + pixel % width;
    const int local_y = y - macroblock_y * 16;
    const int local_x = x - macroblock_x * 16;
    const float luma = static_cast<float>(values[local_y * 16 + local_x]);
    const int chroma_y = local_y >> 1;
    const int chroma_x = local_x >> 1;
    const float cb = static_cast<float>(
        values[avc_sample_plane_offset(1) + chroma_y * 8 + chroma_x]);
    const float cr = static_cast<float>(
        values[avc_sample_plane_offset(2) + chroma_y * 8 + chroma_x]);
    for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
      const float* transform = program.color_transform +
          (document * kAvcMomentChannels + channel) * 4;
      const float value = transform[0] * luma + transform[1] * cb +
          transform[2] * cr + transform[3];
      channel_sum[channel] += value;
      square_sum += value * value;
    }
  }
  for (int stride = 16; stride > 0; stride >>= 1) {
    for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
      channel_sum[channel] += __shfl_down_sync(
          0xffffffffu,channel_sum[channel],stride);
    }
    square_sum += __shfl_down_sync(0xffffffffu,square_sum,stride);
  }
  if (lane == 0) {
    const std::int64_t child =
        ((work * program.cells_per_brick + cell) * 4 + quadrant) *
        kAvcMomentChannels;
    for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
      atomicAdd(program.child_sums + child + channel,channel_sum[channel]);
    }
    const std::int64_t moment = work * program.cells_per_brick + cell;
    atomicAdd(program.pixel_square_sums + moment,square_sum);
    atomicAdd(
        reinterpret_cast<unsigned long long*>(program.pixel_counts + moment),
        static_cast<unsigned long long>(area * kAvcMomentChannels));
  }
}

}  // namespace attn_demo::video
