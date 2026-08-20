#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcReconstructionScheduleThreads = 256;
constexpr std::int64_t kAvcDeblockRowsPerTile = 8;

__device__ inline std::int64_t avc_schedule_demand_for_packet(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    std::int64_t packet) {
  std::int64_t first = 0;
  std::int64_t terminal = demand_count;
  while (first < terminal) {
    const std::int64_t middle = first + ((terminal - first) >> 1);
    if (demand_offsets[middle + 1] <= packet) {
      first = middle + 1;
    } else {
      terminal = middle;
    }
  }
  return first;
}

__global__ void mark_avc_reconstruction_tasks_kernel(
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    std::int64_t virtual_task_count,
    std::int64_t* task_valid) {
  for (std::int64_t task =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       task < virtual_task_count;
       task += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t phase_wave = task % (2 * wave_count);
    const std::int64_t packet = task / (2 * wave_count);
    const std::int64_t wave = phase_wave % wave_count;
    const std::int64_t bucket = packet * wave_count + wave;
    task_valid[task] = wave_offsets[bucket + 1] > wave_offsets[bucket];
  }
}

__global__ void count_avc_reconstruction_round_tiles_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    const std::int64_t* task_valid,
    const std::int64_t* task_prefix,
    std::int64_t virtual_task_count,
    std::int64_t round_capacity,
    std::int64_t* round_tile_counts,
    std::int64_t* round_count,
    std::int32_t* status) {
  for (std::int64_t task =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       task < virtual_task_count;
       task += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (task_valid[task] == 0) continue;
    const std::int64_t phase_wave = task % (2 * wave_count);
    const std::int64_t packet = task / (2 * wave_count);
    const std::int64_t demand = avc_schedule_demand_for_packet(
        demand_offsets,demand_count,packet);
    if (demand >= demand_count || packet < demand_offsets[demand] ||
        packet >= demand_offsets[demand + 1]) {
      atomicCAS(status,0,2);
      continue;
    }
    const std::int64_t demand_task_begin =
        demand_offsets[demand] * 2 * wave_count;
    const std::int64_t round =
        task_prefix[task] - task_prefix[demand_task_begin];
    if (round < 0 || round >= round_capacity) {
      atomicCAS(status,0,3);
      continue;
    }
    const std::int64_t wave = phase_wave % wave_count;
    const std::int64_t bucket = packet * wave_count + wave;
    const std::int64_t rows =
        wave_offsets[bucket + 1] - wave_offsets[bucket];
    const std::int64_t tiles = phase_wave < wave_count
        ? rows
        : (rows + kAvcDeblockRowsPerTile - 1) / kAvcDeblockRowsPerTile;
    atomicAdd(
        reinterpret_cast<unsigned long long*>(round_tile_counts + round),
        static_cast<unsigned long long>(tiles));
    atomicMax(
        reinterpret_cast<unsigned long long*>(round_count),
        static_cast<unsigned long long>(round + 1));
  }
}

__global__ void finish_avc_reconstruction_scans_kernel(
    const std::int64_t* task_valid,
    const std::int64_t* round_tile_counts,
    std::int64_t virtual_task_count,
    std::int64_t round_capacity,
    std::int64_t* task_prefix,
    std::int64_t* round_tile_offsets,
    std::int64_t* round_tile_cursors) {
  for (std::int64_t round =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       round < round_capacity;
       round += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    round_tile_cursors[round] = round_tile_offsets[round];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    task_prefix[virtual_task_count] =
        task_prefix[virtual_task_count - 1] +
        task_valid[virtual_task_count - 1];
    round_tile_offsets[round_capacity] =
        round_tile_offsets[round_capacity - 1] +
        round_tile_counts[round_capacity - 1];
  }
}

__global__ void scatter_avc_reconstruction_tiles_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    const std::int64_t* task_valid,
    const std::int64_t* task_prefix,
    std::int64_t virtual_task_count,
    std::int64_t* round_tile_cursors,
    std::int64_t* tile_tasks,
    std::int64_t tile_capacity,
    std::int32_t* status) {
  for (std::int64_t task =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       task < virtual_task_count;
       task += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (task_valid[task] == 0) continue;
    const std::int64_t phase_wave = task % (2 * wave_count);
    const std::int64_t packet = task / (2 * wave_count);
    const std::int64_t demand = avc_schedule_demand_for_packet(
        demand_offsets,demand_count,packet);
    if (demand >= demand_count) continue;
    const std::int64_t demand_task_begin =
        demand_offsets[demand] * 2 * wave_count;
    const std::int64_t round =
        task_prefix[task] - task_prefix[demand_task_begin];
    const std::int64_t wave = phase_wave % wave_count;
    const std::int64_t bucket = packet * wave_count + wave;
    const std::int64_t rows =
        wave_offsets[bucket + 1] - wave_offsets[bucket];
    const std::int64_t tiles = phase_wave < wave_count
        ? rows
        : (rows + kAvcDeblockRowsPerTile - 1) / kAvcDeblockRowsPerTile;
    const std::int64_t destination = atomicAdd(
        reinterpret_cast<unsigned long long*>(round_tile_cursors + round),
        static_cast<unsigned long long>(tiles));
    if (task > 0xffffffffll || tiles > 0xffffffffll ||
        destination < 0 || destination + tiles > tile_capacity) {
      atomicCAS(status,0,4);
      continue;
    }
    for (std::int64_t tile = 0; tile < tiles; ++tile) {
      tile_tasks[destination + tile] = (task << 32) | tile;
    }
  }
}

std::size_t avc_reconstruction_schedule_scan_bytes(
    std::int64_t count,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),count,stream);
  return bytes;
}

std::int64_t avc_reconstruction_schedule_workspace_bytes_cuda(
    const at::Tensor& task_valid,
    const at::Tensor& round_tile_counts) {
  TORCH_CHECK(task_valid.is_cuda() && round_tile_counts.is_cuda(),
              "AVC reconstruction schedule capacities must be CUDA tensors");
  const auto guard = c10::cuda::CUDAGuard(task_valid.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::size_t task_bytes = avc_reconstruction_schedule_scan_bytes(
      task_valid.numel(),stream);
  const std::size_t round_bytes = avc_reconstruction_schedule_scan_bytes(
      round_tile_counts.numel(),stream);
  return static_cast<std::int64_t>(
      task_bytes > round_bytes ? task_bytes : round_bytes);
}

void compile_avc_reconstruction_schedule_cuda_out(
    const at::Tensor& demand_offsets,
    const at::Tensor& wave_offsets,
    std::int64_t wave_count,
    const at::Tensor& task_valid,
    const at::Tensor& task_prefix,
    const at::Tensor& round_tile_counts,
    const at::Tensor& round_tile_offsets,
    const at::Tensor& round_tile_cursors,
    const at::Tensor& tile_tasks,
    const at::Tensor& round_count,
    const at::Tensor& scan_workspace,
    const at::Tensor& status) {
  TORCH_CHECK(
      demand_offsets.is_cuda() && demand_offsets.scalar_type() == at::kLong &&
          demand_offsets.numel() > 1 && wave_offsets.is_cuda() &&
          wave_offsets.scalar_type() == at::kLong && wave_count > 0,
      "AVC reconstruction schedule requires counted CUDA demand/wave relations");
  TORCH_CHECK(
      task_valid.is_cuda() && task_valid.scalar_type() == at::kLong &&
          task_prefix.is_cuda() && task_prefix.scalar_type() == at::kLong &&
          task_prefix.numel() == task_valid.numel() + 1 &&
          round_tile_counts.is_cuda() &&
          round_tile_counts.scalar_type() == at::kLong &&
          round_tile_offsets.is_cuda() &&
          round_tile_offsets.scalar_type() == at::kLong &&
          round_tile_offsets.numel() == round_tile_counts.numel() + 1 &&
          round_tile_cursors.is_cuda() &&
          round_tile_cursors.scalar_type() == at::kLong &&
          round_tile_cursors.numel() == round_tile_counts.numel(),
      "AVC reconstruction task/round relations are inconsistent");
  TORCH_CHECK(
      tile_tasks.is_cuda() && tile_tasks.scalar_type() == at::kLong &&
          round_count.is_cuda() && round_count.scalar_type() == at::kLong &&
          round_count.numel() == 1 && scan_workspace.is_cuda() &&
          scan_workspace.scalar_type() == at::kByte && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC reconstruction schedule output storage is invalid");
  const std::int64_t packet_capacity =
      (wave_offsets.numel() - 1) / wave_count;
  const std::int64_t virtual_task_count = packet_capacity * 2 * wave_count;
  TORCH_CHECK(
      wave_offsets.numel() == packet_capacity * wave_count + 1 &&
          task_valid.numel() == virtual_task_count &&
          round_tile_counts.numel() >= virtual_task_count,
      "AVC reconstruction schedule capacities disagree with wave geometry");
  const auto guard = c10::cuda::CUDAGuard(wave_offsets.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      round_tile_counts.data_ptr(),0,round_tile_counts.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      round_count.data_ptr(),0,sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,sizeof(std::int32_t),stream));
  const int task_blocks = static_cast<int>(
      (virtual_task_count + kAvcReconstructionScheduleThreads - 1) /
      kAvcReconstructionScheduleThreads);
  mark_avc_reconstruction_tasks_kernel<<<
      task_blocks,kAvcReconstructionScheduleThreads,0,stream>>>(
      wave_offsets.data_ptr<std::int64_t>(),wave_count,virtual_task_count,
      task_valid.data_ptr<std::int64_t>());
  std::size_t scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,task_valid.data_ptr<std::int64_t>(),
      task_prefix.data_ptr<std::int64_t>(),virtual_task_count,stream);
  count_avc_reconstruction_round_tiles_kernel<<<
      task_blocks,kAvcReconstructionScheduleThreads,0,stream>>>(
      demand_offsets.data_ptr<std::int64_t>(),demand_offsets.numel() - 1,
      wave_offsets.data_ptr<std::int64_t>(),wave_count,
      task_valid.data_ptr<std::int64_t>(),task_prefix.data_ptr<std::int64_t>(),
      virtual_task_count,round_tile_counts.numel(),
      round_tile_counts.data_ptr<std::int64_t>(),
      round_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,
      round_tile_counts.data_ptr<std::int64_t>(),
      round_tile_offsets.data_ptr<std::int64_t>(),
      round_tile_counts.numel(),stream);
  const int round_blocks = static_cast<int>(
      (round_tile_counts.numel() + kAvcReconstructionScheduleThreads - 1) /
      kAvcReconstructionScheduleThreads);
  finish_avc_reconstruction_scans_kernel<<<
      round_blocks,kAvcReconstructionScheduleThreads,0,stream>>>(
      task_valid.data_ptr<std::int64_t>(),
      round_tile_counts.data_ptr<std::int64_t>(),virtual_task_count,
      round_tile_counts.numel(),task_prefix.data_ptr<std::int64_t>(),
      round_tile_offsets.data_ptr<std::int64_t>(),
      round_tile_cursors.data_ptr<std::int64_t>());
  scatter_avc_reconstruction_tiles_kernel<<<
      task_blocks,kAvcReconstructionScheduleThreads,0,stream>>>(
      demand_offsets.data_ptr<std::int64_t>(),demand_offsets.numel() - 1,
      wave_offsets.data_ptr<std::int64_t>(),wave_count,
      task_valid.data_ptr<std::int64_t>(),task_prefix.data_ptr<std::int64_t>(),
      virtual_task_count,round_tile_cursors.data_ptr<std::int64_t>(),
      tile_tasks.data_ptr<std::int64_t>(),tile_tasks.numel(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_reconstruction_schedule_workspace_bytes(Tensor task_valid, "
      "Tensor round_tile_counts) -> int");
  library.def(
      "compile_avc_reconstruction_schedule_out(Tensor demand_offsets, "
      "Tensor wave_offsets, int wave_count, Tensor(a!) task_valid, "
      "Tensor(b!) task_prefix, Tensor(c!) round_tile_counts, "
      "Tensor(d!) round_tile_offsets, Tensor(e!) round_tile_cursors, "
      "Tensor(f!) tile_tasks, Tensor(g!) round_count, Tensor scan_workspace, "
      "Tensor(h!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_reconstruction_schedule_workspace_bytes",
      &attn_demo::video::avc_reconstruction_schedule_workspace_bytes_cuda);
  library.impl(
      "compile_avc_reconstruction_schedule_out",
      &attn_demo::video::compile_avc_reconstruction_schedule_cuda_out);
}
