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

__global__ void measure_avc_sample_schedule_depth_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    std::int64_t packet_capacity,
    std::int64_t* maximum_packet_depth,
    std::int32_t* status) {
  for (std::int64_t demand =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       demand < demand_count;
       demand += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t begin = demand_offsets[demand];
    const std::int64_t terminal = demand_offsets[demand + 1];
    if (begin < 0 || terminal < begin || terminal > packet_capacity) {
      atomicExch(status,1);
      continue;
    }
    atomicMax(
        reinterpret_cast<unsigned long long*>(maximum_packet_depth),
        static_cast<unsigned long long>(terminal - begin));
  }
}

__global__ void count_avc_sample_schedule_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t wave_count,
    std::int64_t* wave_counts,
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
      atomicExch(status,2);
      continue;
    }
    const std::int64_t macroblock_height =
        (image_sizes[packet * 2] + 15) >> 4;
    const std::int64_t macroblock_width =
        (image_sizes[packet * 2 + 1] + 15) >> 4;
    if (macroblock_height <= 0 || macroblock_width <= 0 ||
        address >= macroblock_height * macroblock_width) {
      atomicExch(status,3);
      continue;
    }
    const std::int64_t row = address / macroblock_width;
    const std::int64_t column = address - row * macroblock_width;
    const std::int64_t wave = 2 * row + column;
    if (wave < 0 || wave >= wave_count) {
      atomicExch(status,4);
      continue;
    }
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            wave_counts + packet * wave_count + wave),
        1ull);
  }
}

__global__ void finish_avc_sample_schedule_scan_kernel(
    const std::int64_t* wave_counts,
    std::int64_t* wave_offsets,
    std::int64_t* wave_cursors,
    std::int64_t bucket_count) {
  for (std::int64_t bucket =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       bucket < bucket_count;
       bucket += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    wave_cursors[bucket] = wave_offsets[bucket];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    wave_offsets[bucket_count] =
        wave_offsets[bucket_count - 1] + wave_counts[bucket_count - 1];
  }
}

__global__ void scatter_avc_sample_schedule_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t wave_count,
    std::int64_t* wave_cursors,
    std::int64_t* wave_rows) {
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
    const std::int64_t macroblock_width =
        (image_sizes[packet * 2 + 1] + 15) >> 4;
    if (macroblock_width <= 0) continue;
    const std::int64_t row = address / macroblock_width;
    const std::int64_t column = address - row * macroblock_width;
    const std::int64_t wave = 2 * row + column;
    if (wave < 0 || wave >= wave_count) continue;
    const std::int64_t bucket = packet * wave_count + wave;
    const std::int64_t destination = atomicAdd(
        reinterpret_cast<unsigned long long*>(wave_cursors + bucket),1ull);
    if (destination < unique_capacity) wave_rows[destination] = unique;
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
    const at::Tensor& wave_counts) {
  const auto guard = c10::cuda::CUDAGuard(wave_counts.device());
  return static_cast<std::int64_t>(avc_sample_schedule_scan_bytes(
      wave_counts.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_sample_schedule_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& demand_offsets,
    const at::Tensor& image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t wave_count,
    const at::Tensor& wave_counts,
    const at::Tensor& wave_offsets,
    const at::Tensor& wave_cursors,
    const at::Tensor& wave_rows,
    const at::Tensor& scan_workspace,
    const at::Tensor& maximum_packet_depth,
    const at::Tensor& status) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong,
      "AVC sample schedule requires one counted CUDA key relation");
  TORCH_CHECK(
      demand_offsets.is_cuda() && demand_offsets.scalar_type() == at::kLong &&
          demand_offsets.numel() > 1 && image_sizes.is_cuda() &&
          image_sizes.scalar_type() == at::kLong && image_sizes.dim() == 2 &&
          image_sizes.size(1) == 2 && image_sizes.size(0) >= packet_capacity,
      "AVC sample schedule geometry operands are invalid");
  TORCH_CHECK(
      packet_capacity > 0 && macroblocks_per_packet > 0 && wave_count > 0 &&
          wave_counts.is_cuda() && wave_counts.scalar_type() == at::kLong &&
          wave_offsets.is_cuda() && wave_offsets.scalar_type() == at::kLong &&
          wave_offsets.numel() == wave_counts.numel() + 1 &&
          wave_cursors.is_cuda() && wave_cursors.scalar_type() == at::kLong &&
          wave_cursors.numel() == wave_counts.numel() &&
          wave_rows.is_cuda() && wave_rows.scalar_type() == at::kLong &&
          wave_rows.numel() == unique_keys.numel(),
      "AVC sample schedule outputs must share one capacity");
  TORCH_CHECK(
      scan_workspace.is_cuda() && scan_workspace.scalar_type() == at::kByte &&
          maximum_packet_depth.is_cuda() &&
          maximum_packet_depth.scalar_type() == at::kLong &&
          maximum_packet_depth.numel() == 1 &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC sample schedule workspace/status operands are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t bucket_count = packet_capacity * wave_count;
  TORCH_CHECK(
      wave_counts.numel() == bucket_count,
      "AVC sample schedule geometry disagrees with its allocated relation");
  const int blocks = static_cast<int>(
      (unique_keys.numel() + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  C10_CUDA_CHECK(cudaMemsetAsync(
      wave_counts.data_ptr(),0,
      wave_counts.numel() * wave_counts.element_size(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      maximum_packet_depth.data_ptr(),0,sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,sizeof(std::int32_t),stream));
  const std::int64_t demand_count = demand_offsets.numel() - 1;
  const int demand_blocks = static_cast<int>(
      (demand_count + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  measure_avc_sample_schedule_depth_kernel<<<
      demand_blocks,kAvcSampleScheduleThreads,0,stream>>>(
      demand_offsets.data_ptr<std::int64_t>(),demand_count,packet_capacity,
      maximum_packet_depth.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  count_avc_sample_schedule_kernel<<<
      blocks,kAvcSampleScheduleThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      image_sizes.data_ptr<std::int64_t>(),packet_capacity,
      macroblocks_per_packet,wave_count,
      wave_counts.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  std::size_t scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,
      wave_counts.data_ptr<std::int64_t>(),
      wave_offsets.data_ptr<std::int64_t>(),bucket_count,stream);
  const int bucket_blocks = static_cast<int>(
      (bucket_count + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  finish_avc_sample_schedule_scan_kernel<<<
      bucket_blocks,kAvcSampleScheduleThreads,0,stream>>>(
      wave_counts.data_ptr<std::int64_t>(),
      wave_offsets.data_ptr<std::int64_t>(),
      wave_cursors.data_ptr<std::int64_t>(),bucket_count);
  scatter_avc_sample_schedule_kernel<<<
      blocks,kAvcSampleScheduleThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      image_sizes.data_ptr<std::int64_t>(),packet_capacity,
      macroblocks_per_packet,wave_count,
      wave_cursors.data_ptr<std::int64_t>(),wave_rows.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sample_schedule_workspace_bytes(Tensor wave_counts) -> int");
  library.def(
      "compile_avc_sample_schedule_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor demand_offsets, Tensor image_sizes, "
      "int packet_capacity, int macroblocks_per_packet, int wave_count, "
      "Tensor(a!) wave_counts, Tensor(b!) wave_offsets, "
      "Tensor(c!) wave_cursors, Tensor(d!) wave_rows, "
      "Tensor scan_workspace, Tensor(e!) maximum_packet_depth, "
      "Tensor(f!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sample_schedule_workspace_bytes",
      &attn_demo::video::avc_sample_schedule_workspace_bytes_cuda);
  library.impl(
      "compile_avc_sample_schedule_out",
      &attn_demo::video::compile_avc_sample_schedule_cuda_out);
}
