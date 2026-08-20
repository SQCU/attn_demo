#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSampleScheduleThreads = 256;
constexpr std::int64_t kAvcMacroblocksPerScheduleTile = 4096;

__global__ void count_avc_sample_schedule_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t tile_count,
    std::int64_t* tile_counts,
    std::int32_t* status) {
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       unique < terminal;
       unique += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const std::int64_t address = key & 0xffffffffll;
    if (packet < 0 || packet >= packet_capacity ||
        address < 0 || address >= macroblocks_per_packet) {
      atomicExch(status,1);
      continue;
    }
    const std::int64_t tile = address / kAvcMacroblocksPerScheduleTile;
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            tile_counts + packet * tile_count + tile),
        1ull);
  }
}

__global__ void finish_avc_sample_schedule_scan_kernel(
    const std::int64_t* tile_counts,
    std::int64_t* tile_offsets,
    std::int64_t* tile_cursors,
    std::int64_t bucket_count) {
  for (std::int64_t bucket =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       bucket < bucket_count;
       bucket += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    tile_cursors[bucket] = tile_offsets[bucket];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    tile_offsets[bucket_count] =
        tile_offsets[bucket_count - 1] + tile_counts[bucket_count - 1];
  }
}

__global__ void scatter_avc_sample_schedule_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t tile_count,
    std::int64_t* tile_cursors,
    std::int64_t* tile_rows) {
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       unique < terminal;
       unique += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const std::int64_t address = key & 0xffffffffll;
    if (packet < 0 || packet >= packet_capacity ||
        address < 0 || address >= macroblocks_per_packet) {
      continue;
    }
    const std::int64_t tile = address / kAvcMacroblocksPerScheduleTile;
    const std::int64_t bucket = packet * tile_count + tile;
    const std::int64_t destination = atomicAdd(
        reinterpret_cast<unsigned long long*>(tile_cursors + bucket),1ull);
    if (destination < unique_capacity) tile_rows[destination] = unique;
  }
}

std::size_t avc_sample_schedule_scan_bytes(
    std::int64_t bucket_count,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),bucket_count,stream);
  return bytes;
}

std::int64_t avc_sample_schedule_workspace_bytes_cuda(
    const at::Tensor& tile_counts) {
  const auto guard = c10::cuda::CUDAGuard(tile_counts.device());
  return static_cast<std::int64_t>(avc_sample_schedule_scan_bytes(
      tile_counts.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_sample_schedule_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& tile_counts,
    const at::Tensor& tile_offsets,
    const at::Tensor& tile_cursors,
    const at::Tensor& tile_rows,
    const at::Tensor& scan_workspace,
    const at::Tensor& status) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong,
      "AVC sample schedule requires one counted CUDA key relation");
  TORCH_CHECK(
      packet_capacity > 0 && macroblocks_per_packet > 0 &&
          tile_counts.is_cuda() && tile_counts.scalar_type() == at::kLong &&
          tile_offsets.is_cuda() && tile_offsets.scalar_type() == at::kLong &&
          tile_offsets.numel() == tile_counts.numel() + 1 &&
          tile_cursors.is_cuda() && tile_cursors.scalar_type() == at::kLong &&
          tile_cursors.numel() == tile_counts.numel() &&
          tile_rows.is_cuda() && tile_rows.scalar_type() == at::kLong &&
          tile_rows.numel() == unique_keys.numel(),
      "AVC sample schedule outputs must share one capacity");
  TORCH_CHECK(
      scan_workspace.is_cuda() && scan_workspace.scalar_type() == at::kByte &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC sample schedule workspace/status operands are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t tile_count =
      (macroblocks_per_packet + kAvcMacroblocksPerScheduleTile - 1) /
      kAvcMacroblocksPerScheduleTile;
  const std::int64_t bucket_count = packet_capacity * tile_count;
  TORCH_CHECK(
      tile_counts.numel() == bucket_count,
      "AVC sample schedule geometry disagrees with its allocated relation");
  const int blocks = static_cast<int>(
      (unique_keys.numel() + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  C10_CUDA_CHECK(cudaMemsetAsync(
      tile_counts.data_ptr(),0,
      tile_counts.numel() * tile_counts.element_size(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,sizeof(std::int32_t),stream));
  count_avc_sample_schedule_kernel<<<
      blocks,kAvcSampleScheduleThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      packet_capacity,macroblocks_per_packet,tile_count,
      tile_counts.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  std::size_t scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,
      tile_counts.data_ptr<std::int64_t>(),
      tile_offsets.data_ptr<std::int64_t>(),bucket_count,stream);
  const int bucket_blocks = static_cast<int>(
      (bucket_count + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  finish_avc_sample_schedule_scan_kernel<<<
      bucket_blocks,kAvcSampleScheduleThreads,0,stream>>>(
      tile_counts.data_ptr<std::int64_t>(),
      tile_offsets.data_ptr<std::int64_t>(),
      tile_cursors.data_ptr<std::int64_t>(),bucket_count);
  scatter_avc_sample_schedule_kernel<<<
      blocks,kAvcSampleScheduleThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      packet_capacity,macroblocks_per_packet,tile_count,
      tile_cursors.data_ptr<std::int64_t>(),tile_rows.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sample_schedule_workspace_bytes(Tensor tile_counts) -> int");
  library.def(
      "compile_avc_sample_schedule_out(Tensor unique_count, "
      "Tensor unique_keys, int packet_capacity, "
      "int macroblocks_per_packet, Tensor(a!) tile_counts, "
      "Tensor(b!) tile_offsets, Tensor(c!) tile_cursors, "
      "Tensor(d!) tile_rows, Tensor scan_workspace, Tensor(e!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sample_schedule_workspace_bytes",
      &attn_demo::video::avc_sample_schedule_workspace_bytes_cuda);
  library.impl(
      "compile_avc_sample_schedule_out",
      &attn_demo::video::compile_avc_sample_schedule_cuda_out);
}
