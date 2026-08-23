#pragma once

#include "avc_program_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"
#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcLumaSampleCount = 256;
constexpr int kAvcChromaSampleCount = 64;
constexpr int kAvcMacroblockSampleCount = 384;
constexpr int kAvcPredeblockSamples = 1;
constexpr int kAvcDeblockedSamples = 2;
constexpr int kAvcFilterSamples = 4;
constexpr int kAvcSampleTaskPhases = 3;
constexpr int kAvcReconstructPhase = 0;
constexpr int kAvcFilterPhase = 1;
constexpr int kAvcFinalizePhase = 2;
constexpr std::uint8_t kAvcSampleAbsent = 0;
constexpr std::uint8_t kAvcSampleReconstructed = 1;
constexpr std::uint8_t kAvcSampleFilterApplied = 2;
constexpr std::uint8_t kAvcSampleFinal = 3;

__host__ __device__ inline std::uint8_t avc_sample_required_state(
    int requirement) {
  return requirement == kAvcPredeblockSamples
      ? kAvcSampleReconstructed
      : (requirement == kAvcFilterSamples
             ? kAvcSampleFilterApplied : kAvcSampleFinal);
}

struct AvcSparseSampleStorage {
  const std::int64_t* hash_keys;
  const std::int64_t* hash_rows;
  std::int64_t hash_capacity;
  const std::int64_t* unique_keys;
  const std::int32_t* requirements;
  std::int64_t unique_capacity;
  std::uint8_t* values;
  std::uint8_t* states;
  const AvcMacroblockTopologyRow* topology;
  std::int64_t topology_capacity;
  std::int64_t macroblocks_per_packet;
  const std::int64_t* image_sizes;
  std::int64_t packet_capacity;
  std::int32_t* status;
};

__device__ inline bool avc_sample_dependency_address(
    const AvcSparseSampleStorage& storage,
    std::int64_t packet,
    int row,
    int column,
    int* address,
    std::int64_t* topology_row) {
  if (packet < 0 || packet >= storage.packet_capacity) return false;
  const int macroblock_height =
      (static_cast<int>(storage.image_sizes[packet * 2]) + 15) >> 4;
  const int macroblock_width =
      (static_cast<int>(storage.image_sizes[packet * 2 + 1]) + 15) >> 4;
  if (row < 0 || row >= macroblock_height ||
      column < 0 || column >= macroblock_width) {
    return false;
  }
  *address = row * macroblock_width + column;
  *topology_row = packet * storage.macroblocks_per_packet + *address;
  if (*topology_row < 0 || *topology_row >= storage.topology_capacity) {
    atomicMax(storage.status,35);
    return false;
  }
  return storage.topology[*topology_row].valid != 0;
}

__device__ inline std::int64_t avc_sample_storage_row(
    const AvcSparseSampleStorage& storage,
    std::int64_t packet,
    int address) {
  if (packet < 0 || packet >= storage.packet_capacity || address < 0 ||
      address >= storage.macroblocks_per_packet) {
    return -1;
  }
  return avc_sparse_demand_find(
      (packet << 32) | (static_cast<std::int64_t>(address) & 0xffffffffll),
      storage.hash_keys,storage.hash_rows,storage.hash_capacity);
}

__device__ inline bool avc_sample_macroblock_available(
    const AvcSparseSampleStorage& storage,
    std::int64_t packet,
    int address,
    std::int64_t nal,
    bool constrained_intra,
    bool require_deblocked) {
  const std::int64_t row = avc_sample_storage_row(storage,packet,address);
  if (row < 0 || row >= storage.unique_capacity) return false;
  const int required_state = require_deblocked
      ? kAvcSampleFinal : kAvcSampleReconstructed;
  if (storage.states[row] < required_state) return false;
  const std::int64_t topology_row =
      packet * storage.macroblocks_per_packet + address;
  if (topology_row < 0 || topology_row >= storage.topology_capacity) {
    return false;
  }
  const AvcMacroblockTopologyRow item = storage.topology[topology_row];
  if (item.valid == 0 || (!require_deblocked && item.nal != nal)) return false;
  return !constrained_intra || item.kind <= avc_mb_intra16 ||
      item.kind == avc_mb_pcm;
}

__device__ inline int avc_sample_plane_width(int plane) {
  return plane == 0 ? 16 : 8;
}

__device__ inline int avc_sample_plane_offset(int plane) {
  return plane == 0 ? 0 : (plane == 1 ? 256 : 320);
}

__device__ inline int avc_sample_storage_fetch(
    const AvcSparseSampleStorage& storage,
    std::int64_t packet,
    int plane,
    int x,
    int y,
    bool require_deblocked) {
  if (packet < 0 || packet >= storage.packet_capacity) return 0;
  const int luma_height = static_cast<int>(storage.image_sizes[packet * 2]);
  const int luma_width = static_cast<int>(storage.image_sizes[packet * 2 + 1]);
  const int height = plane == 0 ? luma_height : ((luma_height + 1) >> 1);
  const int width = plane == 0 ? luma_width : ((luma_width + 1) >> 1);
  x = x < 0 ? 0 : (x >= width ? width - 1 : x);
  y = y < 0 ? 0 : (y >= height ? height - 1 : y);
  const int block_x = x / avc_sample_plane_width(plane);
  const int block_y = y / avc_sample_plane_width(plane);
  const int macroblock_width = (luma_width + 15) >> 4;
  const int address = block_y * macroblock_width + block_x;
  const std::int64_t row = avc_sample_storage_row(storage,packet,address);
  if (row < 0 || row >= storage.unique_capacity ||
      storage.states[row] < (require_deblocked
          ? kAvcSampleFinal : kAvcSampleReconstructed)) {
    atomicCAS(storage.status,0,2);
    return 0;
  }
  const int local_x = x - block_x * avc_sample_plane_width(plane);
  const int local_y = y - block_y * avc_sample_plane_width(plane);
  return storage.values[
      row * kAvcMacroblockSampleCount + avc_sample_plane_offset(plane) +
      local_y * avc_sample_plane_width(plane) + local_x];
}

__device__ inline bool avc_intra_sample_available(
    const AvcSparseSampleStorage& storage,
    std::int64_t packet,
    int plane,
    int x,
    int y,
    int current_address,
    std::int64_t nal,
    bool constrained_intra) {
  if (packet < 0 || packet >= storage.packet_capacity || x < 0 || y < 0) {
    return false;
  }
  const int luma_height = static_cast<int>(storage.image_sizes[packet * 2]);
  const int luma_width = static_cast<int>(storage.image_sizes[packet * 2 + 1]);
  const int height = plane == 0 ? luma_height : ((luma_height + 1) >> 1);
  const int width = plane == 0 ? luma_width : ((luma_width + 1) >> 1);
  if (x >= width || y >= height) return false;
  const int plane_block = avc_sample_plane_width(plane);
  const int macroblock_x = x / plane_block;
  const int macroblock_y = y / plane_block;
  const int macroblock_width = (luma_width + 15) >> 4;
  const int address = macroblock_y * macroblock_width + macroblock_x;
  if (address == current_address) return true;
  return avc_sample_macroblock_available(
      storage,packet,address,nal,constrained_intra,false);
}

}  // namespace attn_demo::video
