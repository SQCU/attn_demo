#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kPackedTaskThreads = 256;
__global__ void compile_packet_depths_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    std::int64_t packet_capacity,
    std::int64_t maximum_packet_depth,
    std::int64_t* packet_depths,
    std::int32_t* status) {
  for (std::int64_t packet =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       packet < packet_capacity;
       packet += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    std::int64_t lower = 0;
    std::int64_t upper = demand_count;
    while (lower < upper) {
      const std::int64_t middle = (lower + upper) >> 1;
      if (demand_offsets[middle + 1] <= packet) {
        lower = middle + 1;
      } else {
        upper = middle;
      }
    }
    std::int64_t depth = -1;
    if (lower < demand_count && packet >= demand_offsets[lower] &&
        packet < demand_offsets[lower + 1]) {
      depth = packet - demand_offsets[lower];
      if (depth >= maximum_packet_depth) {
        atomicExch(status,2);
        depth = -1;
      }
    }
    packet_depths[packet] = depth;
  }
}

__device__ inline std::int64_t packed_task_level(
    std::int64_t key,
    const std::int64_t* packet_depths,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t maximum_packet_depth,
    std::int64_t wave_count,
    std::int32_t* status) {
  const std::int64_t packet = key >> 32;
  const std::int64_t address = key & 0xffffffffll;
  if (packet < 0 || packet >= packet_capacity ||
      address < 0 || address >= macroblocks_per_packet) {
    atomicExch(status,3);
    return -1;
  }
  const std::int64_t depth = packet_depths[packet];
  const std::int64_t macroblock_height =
      (image_sizes[packet * 2] + 15) >> 4;
  const std::int64_t macroblock_width =
      (image_sizes[packet * 2 + 1] + 15) >> 4;
  if (depth < 0 || depth >= maximum_packet_depth ||
      macroblock_height < 1 || macroblock_width < 1 ||
      address >= macroblock_height * macroblock_width) {
    atomicExch(status,4);
    return -1;
  }
  const std::int64_t row = address / macroblock_width;
  const std::int64_t column = address - row * macroblock_width;
  const std::int64_t wave = 2 * row + column;
  if (wave < 0 || wave >= wave_count) {
    atomicExch(status,5);
    return -1;
  }
  return depth * wave_count + wave;
}

__global__ void count_packed_wave_tasks_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    const std::int32_t* unique_requirements,
    std::int64_t unique_capacity,
    const std::int64_t* packet_depths,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t maximum_packet_depth,
    std::int64_t wave_count,
    std::int64_t* level_counts,
    std::int32_t* status) {
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       unique < terminal;
       unique += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t level = packed_task_level(
        unique_keys[unique],packet_depths,image_sizes,packet_capacity,
        macroblocks_per_packet,maximum_packet_depth,wave_count,status);
    if (level < 0) continue;
    const std::int64_t depth = level / wave_count;
    const std::int64_t wave = level - depth * wave_count;
    const std::int64_t reconstruction_level =
        2 * depth * wave_count + wave;
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            level_counts + reconstruction_level),
        1ull);
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            level_counts + reconstruction_level + wave_count),
        1ull);
  }
}

__global__ void finish_packed_wave_task_scan_kernel(
    const std::int64_t* level_counts,
    std::int64_t* level_offsets,
    std::int64_t* level_cursors,
    std::uint8_t* level_flags,
    std::int64_t level_capacity,
    std::int64_t* maximum_level_width) {
  for (std::int64_t level =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       level < level_capacity;
       level += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t count = level_counts[level];
    level_cursors[level] = level_offsets[level];
    level_flags[level] = static_cast<std::uint8_t>(count != 0);
    atomicMax(
        reinterpret_cast<unsigned long long*>(maximum_level_width),
        static_cast<unsigned long long>(count));
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    level_offsets[level_capacity] =
        level_offsets[level_capacity - 1] + level_counts[level_capacity - 1];
  }
}

__global__ void scatter_packed_wave_tasks_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    const std::int32_t* unique_requirements,
    std::int64_t unique_capacity,
    const std::int64_t* packet_depths,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t maximum_packet_depth,
    std::int64_t wave_count,
    std::int64_t* level_cursors,
    std::int64_t* task_rows,
    std::int64_t task_capacity,
    std::int32_t* status) {
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       unique < terminal;
       unique += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t level = packed_task_level(
        unique_keys[unique],packet_depths,image_sizes,packet_capacity,
        macroblocks_per_packet,maximum_packet_depth,wave_count,status);
    if (level < 0) continue;
    const std::int64_t depth = level / wave_count;
    const std::int64_t wave = level - depth * wave_count;
    const std::int64_t reconstruction_level =
        2 * depth * wave_count + wave;
    const std::int64_t reconstruction = atomicAdd(
        reinterpret_cast<unsigned long long*>(
            level_cursors + reconstruction_level),
        1ull);
    if (reconstruction < task_capacity) {
      task_rows[reconstruction] = unique;
    } else {
      atomicExch(status,6);
    }
    const std::int64_t deblock_level =
        reconstruction_level + wave_count;
    const std::int64_t deblock = atomicAdd(
        reinterpret_cast<unsigned long long*>(
            level_cursors + deblock_level),
        1ull);
    if (deblock < task_capacity) {
      task_rows[deblock] = unique;
    } else {
      atomicExch(status,6);
    }
  }
}

__global__ void prepare_active_level_scan_kernel(
    const std::uint8_t* level_flags,
    std::int64_t* active_counts,
    std::int64_t level_capacity) {
  for (std::int64_t level =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       level < level_capacity;
       level += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    active_counts[level] = static_cast<std::int64_t>(level_flags[level] != 0);
  }
}

__global__ void scatter_active_levels_kernel(
    const std::uint8_t* level_flags,
    const std::int64_t* active_offsets,
    std::int64_t level_capacity,
    std::int64_t* active_levels,
    std::int64_t* active_level_count) {
  for (std::int64_t level =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       level < level_capacity;
       level += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (level_flags[level] != 0) {
      active_levels[active_offsets[level]] = level;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *active_level_count = active_offsets[level_capacity - 1] +
        static_cast<std::int64_t>(level_flags[level_capacity - 1] != 0);
  }
}

std::size_t packed_task_workspace_bytes(
    std::int64_t level_capacity,
    cudaStream_t stream) {
  std::size_t scan_bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,scan_bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),level_capacity,stream);
  return scan_bytes;
}

std::int64_t avc_packed_wave_task_workspace_bytes_cuda(
    const at::Tensor& level_counts,
    const at::Tensor& level_flags) {
  TORCH_CHECK(
      level_counts.is_cuda() && level_counts.scalar_type() == at::kLong &&
          level_flags.is_cuda() && level_flags.scalar_type() == at::kByte &&
          level_flags.numel() == level_counts.numel(),
      "AVC packed task levels require matching CUDA count/flag carriers");
  const auto guard = c10::cuda::CUDAGuard(level_counts.device());
  return static_cast<std::int64_t>(packed_task_workspace_bytes(
      level_counts.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_packed_wave_tasks_cuda_out(
    const at::Tensor& demand_offsets,
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_requirements,
    const at::Tensor& image_sizes,
    std::int64_t macroblocks_per_packet,
    std::int64_t maximum_packet_depth,
    std::int64_t wave_count,
    const at::Tensor& packet_depths,
    const at::Tensor& level_counts,
    const at::Tensor& level_offsets,
    const at::Tensor& level_cursors,
    const at::Tensor& level_flags,
    const at::Tensor& active_levels,
    const at::Tensor& active_level_count,
    const at::Tensor& task_rows,
    const at::Tensor& maximum_level_width,
    const at::Tensor& scan_workspace,
    const at::Tensor& status) {
  TORCH_CHECK(
      demand_offsets.is_cuda() && demand_offsets.scalar_type() == at::kLong &&
          demand_offsets.numel() > 1 && unique_count.is_cuda() &&
          unique_count.scalar_type() == at::kLong && unique_count.numel() == 1 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_keys.numel(),
      "AVC packed task input relations are invalid");
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          packet_depths.is_cuda() && packet_depths.scalar_type() == at::kLong &&
          image_sizes.size(0) == packet_depths.numel(),
      "AVC packed task geometry is invalid");
  const std::int64_t level_capacity =
      2 * maximum_packet_depth * wave_count;
  TORCH_CHECK(
      macroblocks_per_packet > 0 && maximum_packet_depth > 0 && wave_count > 0 &&
          level_counts.is_cuda() && level_counts.scalar_type() == at::kLong &&
          level_counts.numel() == level_capacity &&
          level_offsets.is_cuda() && level_offsets.scalar_type() == at::kLong &&
          level_offsets.numel() == level_capacity + 1 &&
          level_cursors.is_cuda() && level_cursors.scalar_type() == at::kLong &&
          level_cursors.numel() == level_capacity &&
          level_flags.is_cuda() && level_flags.scalar_type() == at::kByte &&
          level_flags.numel() == level_capacity &&
          active_levels.is_cuda() && active_levels.scalar_type() == at::kLong &&
          active_levels.numel() == level_capacity,
      "AVC packed task level carriers disagree with compiled properties");
  TORCH_CHECK(
      active_level_count.is_cuda() &&
          active_level_count.scalar_type() == at::kLong &&
          active_level_count.numel() == 1 && task_rows.is_cuda() &&
          task_rows.scalar_type() == at::kLong &&
          task_rows.numel() >= 2 * unique_keys.numel() &&
          maximum_level_width.is_cuda() &&
          maximum_level_width.scalar_type() == at::kLong &&
          maximum_level_width.numel() == 1 && scan_workspace.is_cuda() &&
          scan_workspace.scalar_type() == at::kByte && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC packed task output carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t packet_capacity = packet_depths.numel();
  const std::int64_t demand_count = demand_offsets.numel() - 1;
  const int packet_blocks = static_cast<int>(
      (packet_capacity + kPackedTaskThreads - 1) / kPackedTaskThreads);
  const int row_blocks = static_cast<int>(
      (unique_keys.numel() + kPackedTaskThreads - 1) / kPackedTaskThreads);
  const int level_blocks = static_cast<int>(
      (level_capacity + kPackedTaskThreads - 1) / kPackedTaskThreads);
  C10_CUDA_CHECK(cudaMemsetAsync(
      level_counts.data_ptr(),0,level_counts.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      maximum_level_width.data_ptr(),0,maximum_level_width.nbytes(),stream));
  compile_packet_depths_kernel<<<
      packet_blocks,kPackedTaskThreads,0,stream>>>(
      demand_offsets.data_ptr<std::int64_t>(),demand_count,packet_capacity,
      maximum_packet_depth,packet_depths.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  count_packed_wave_tasks_kernel<<<
      row_blocks,kPackedTaskThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      packet_depths.data_ptr<std::int64_t>(),image_sizes.data_ptr<std::int64_t>(),
      packet_capacity,macroblocks_per_packet,maximum_packet_depth,wave_count,
      level_counts.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  std::size_t workspace_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),workspace_bytes,
      level_counts.data_ptr<std::int64_t>(),
      level_offsets.data_ptr<std::int64_t>(),level_capacity,stream);
  finish_packed_wave_task_scan_kernel<<<
      level_blocks,kPackedTaskThreads,0,stream>>>(
      level_counts.data_ptr<std::int64_t>(),
      level_offsets.data_ptr<std::int64_t>(),
      level_cursors.data_ptr<std::int64_t>(),
      level_flags.data_ptr<std::uint8_t>(),level_capacity,
      maximum_level_width.data_ptr<std::int64_t>());
  scatter_packed_wave_tasks_kernel<<<
      row_blocks,kPackedTaskThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      packet_depths.data_ptr<std::int64_t>(),image_sizes.data_ptr<std::int64_t>(),
      packet_capacity,macroblocks_per_packet,maximum_packet_depth,wave_count,
      level_cursors.data_ptr<std::int64_t>(),task_rows.data_ptr<std::int64_t>(),
      task_rows.numel(),status.data_ptr<std::int32_t>());
  prepare_active_level_scan_kernel<<<
      level_blocks,kPackedTaskThreads,0,stream>>>(
      level_flags.data_ptr<std::uint8_t>(),
      level_cursors.data_ptr<std::int64_t>(),level_capacity);
  workspace_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),workspace_bytes,
      level_cursors.data_ptr<std::int64_t>(),
      level_counts.data_ptr<std::int64_t>(),level_capacity,stream);
  scatter_active_levels_kernel<<<
      level_blocks,kPackedTaskThreads,0,stream>>>(
      level_flags.data_ptr<std::uint8_t>(),
      level_counts.data_ptr<std::int64_t>(),level_capacity,
      active_levels.data_ptr<std::int64_t>(),
      active_level_count.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_packed_wave_task_workspace_bytes(Tensor level_counts, "
      "Tensor level_flags) -> int");
  library.def(
      "compile_avc_packed_wave_tasks_out(Tensor demand_offsets, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor image_sizes, int macroblocks_per_packet, "
      "int maximum_packet_depth, int wave_count, Tensor(a!) packet_depths, "
      "Tensor(b!) level_counts, Tensor(c!) level_offsets, "
      "Tensor(d!) level_cursors, Tensor(e!) level_flags, "
      "Tensor(f!) active_levels, Tensor(g!) active_level_count, "
      "Tensor(h!) task_rows, Tensor(i!) maximum_level_width, "
      "Tensor scan_workspace, Tensor(j!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_packed_wave_task_workspace_bytes",
      &attn_demo::video::avc_packed_wave_task_workspace_bytes_cuda);
  library.impl(
      "compile_avc_packed_wave_tasks_out",
      &attn_demo::video::compile_avc_packed_wave_tasks_cuda_out);
}
