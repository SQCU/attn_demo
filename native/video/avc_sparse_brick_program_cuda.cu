#include "avc_sparse_brick_geometry_cuda.cuh"
#include "avc_sparse_brick_sample_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseBrickThreads = 256;
constexpr int kAvcSparseBrickWarps = kAvcSparseBrickThreads / 32;

__global__ void initialize_avc_sparse_demand_kernel(
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int32_t* processed_requirements,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::uint8_t* sample_states,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *unique_count = 0;
    *status = 0;
  }
  if (row < hash_capacity) {
    hash_keys[row] = kAvcSparseDemandEmptyKey;
    hash_rows[row] = -1;
  }
  if (row < unique_capacity) {
    unique_keys[row] = kAvcSparseDemandEmptyKey;
    unique_program_rows[row] = -1;
    unique_requirements[row] = 0;
    processed_requirements[row] = 0;
    sample_states[row] = kAvcSampleAbsent;
  }
}

void initialize_avc_sparse_demand_cuda_out(
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_requirements,
    const at::Tensor& processed_requirements,
    const at::Tensor& unique_count,
    const at::Tensor& sample_states,
    const at::Tensor& status) {
  const std::int64_t hash_capacity = hash_keys.numel();
  const std::int64_t unique_capacity = unique_keys.numel();
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_capacity && hash_capacity > 0 &&
          (hash_capacity & (hash_capacity - 1)) == 0 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong &&
          unique_program_rows.numel() == unique_capacity &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_capacity &&
          processed_requirements.is_cuda() &&
          processed_requirements.scalar_type() == at::kInt &&
          processed_requirements.numel() == unique_capacity &&
          sample_states.is_cuda() &&
          sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == unique_capacity &&
          unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC resident sparse demand storage is invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t capacity = std::max(hash_capacity,unique_capacity);
  initialize_avc_sparse_demand_kernel<<<
      static_cast<unsigned>((capacity + 255) / 256),256,0,stream>>>(
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_capacity,unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),
      processed_requirements.data_ptr<std::int32_t>(),unique_capacity,
      unique_count.data_ptr<std::int64_t>(),
      sample_states.data_ptr<std::uint8_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void count_avc_sparse_brick_contributions_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    std::int64_t* brick_lengths) {
  const std::int64_t work = blockIdx.x;
  if (work >= work_capacity) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __shared__ unsigned long long total;
  if (threadIdx.x == 0) total = 0;
  __syncthreads();
  const int children_per_brick = cells_per_brick * 4;
  if (lane == 0) {
    for (int local_child = warp; local_child < children_per_brick;
         local_child += kAvcSparseBrickWarps) {
      const AvcSparseBrickChild child = avc_sparse_brick_child(
          image_sizes,levels,active_document_count,active_scale_count,
          work_group_ids,work_local_units,work_capacity,document_capacity,
          cells_per_brick,work,local_child);
      atomicAdd(
          &total,
          static_cast<unsigned long long>(
              avc_sparse_brick_child_macroblock_count(child)));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    brick_lengths[work] = static_cast<std::int64_t>(total);
  }
}

__global__ void finish_avc_sparse_brick_count_kernel(
    const std::int64_t* brick_lengths,
    std::int64_t* brick_offsets,
    std::int64_t work_capacity,
    std::int64_t contribution_capacity,
    std::int64_t* contribution_count,
    std::int32_t* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const std::int64_t total = work_capacity == 0
      ? 0
      : brick_offsets[work_capacity - 1] + brick_lengths[work_capacity - 1];
  brick_offsets[work_capacity] = total;
  *contribution_count = total;
  if (total > contribution_capacity) atomicCAS(status,0,3601);
}

__global__ void emit_avc_sparse_brick_contributions_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    const std::int64_t* document_packet_ids,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    const std::int64_t* brick_offsets,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t unique_capacity,
    std::int32_t* contribution_local_children,
    std::int64_t* contribution_unique_rows,
    std::int32_t* contribution_bounds,
    std::int64_t contribution_capacity,
    std::int32_t* status) {
  const std::int64_t work = blockIdx.x;
  if (work >= work_capacity) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int children_per_brick = cells_per_brick * 4;
  __shared__ std::int64_t child_prefix[kAvcSparseBrickThreads];
  __shared__ std::int64_t tile_base;
  if (threadIdx.x == 0) tile_base = 0;
  __syncthreads();

  for (int child_tile = 0; child_tile < children_per_brick;
       child_tile += kAvcSparseBrickThreads) {
    const int local_child = child_tile + threadIdx.x;
    std::int64_t child_count = 0;
    if (local_child < children_per_brick) {
      const AvcSparseBrickChild child = avc_sparse_brick_child(
          image_sizes,levels,active_document_count,active_scale_count,
          work_group_ids,work_local_units,work_capacity,document_capacity,
          cells_per_brick,work,local_child);
      child_count = avc_sparse_brick_child_macroblock_count(child);
    }
    child_prefix[threadIdx.x] = child_count;
    __syncthreads();
    for (int offset = 1; offset < kAvcSparseBrickThreads; offset <<= 1) {
      const std::int64_t addend = threadIdx.x >= offset
          ? child_prefix[threadIdx.x - offset] : 0;
      __syncthreads();
      if (threadIdx.x >= offset) child_prefix[threadIdx.x] += addend;
      __syncthreads();
    }
    const std::int64_t current_tile_base = tile_base;

    for (int child_id = child_tile + warp;
         child_id < min(
             child_tile + kAvcSparseBrickThreads,children_per_brick);
         child_id += kAvcSparseBrickWarps) {
      const AvcSparseBrickChild child = avc_sparse_brick_child(
          image_sizes,levels,active_document_count,active_scale_count,
          work_group_ids,work_local_units,work_capacity,document_capacity,
          cells_per_brick,work,child_id);
      const std::int64_t count =
          avc_sparse_brick_child_macroblock_count(child);
      if (count == 0) continue;
      const int child_in_tile = child_id - child_tile;
      const std::int64_t child_begin = brick_offsets[work] +
          current_tile_base +
          (child_in_tile == 0 ? 0 : child_prefix[child_in_tile - 1]);
      for (std::int64_t local = lane; local < count; local += 32) {
        const std::int64_t target = child_begin + local;
        if (target >= contribution_capacity) continue;
        const AvcSparseBrickSample sample = avc_sparse_brick_sample(
            child,local,document_packet_ids,packet_image_sizes,
            packet_capacity,macroblocks_per_packet);
        if (!sample.valid) {
          atomicCAS(status,0,3603);
          continue;
        }
        const std::int64_t unique = avc_sparse_demand_find(
            (sample.packet << 32) |
                (static_cast<std::int64_t>(sample.address) & 0xffffffffll),
            hash_keys,hash_rows,hash_capacity);
        if (unique < 0 || unique >= unique_capacity) {
          atomicCAS(status,0,3604);
          continue;
        }
        contribution_local_children[target] = child_id;
        contribution_unique_rows[target] = unique;
        contribution_bounds[target * 4] = sample.bounds[0];
        contribution_bounds[target * 4 + 1] = sample.bounds[1];
        contribution_bounds[target * 4 + 2] = sample.bounds[2];
        contribution_bounds[target * 4 + 3] = sample.bounds[3];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      tile_base += child_prefix[kAvcSparseBrickThreads - 1];
    }
    __syncthreads();
  }
}

__global__ void append_avc_sparse_brick_demands_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    const std::int64_t* document_packet_ids,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int32_t* status) {
  const std::int64_t work = blockIdx.x;
  if (work >= work_capacity) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int children_per_brick = cells_per_brick * 4;
  for (int child_id = warp; child_id < children_per_brick;
       child_id += kAvcSparseBrickWarps) {
    const AvcSparseBrickChild child = avc_sparse_brick_child(
        image_sizes,levels,active_document_count,active_scale_count,
        work_group_ids,work_local_units,work_capacity,document_capacity,
        cells_per_brick,work,child_id);
    const std::int64_t count =
        avc_sparse_brick_child_macroblock_count(child);
    for (std::int64_t local = lane; local < count; local += 32) {
      const AvcSparseBrickSample sample = avc_sparse_brick_sample(
          child,local,document_packet_ids,packet_image_sizes,
          packet_capacity,macroblocks_per_packet);
      if (!sample.valid) {
        atomicCAS(status,0,3611);
        continue;
      }
      bool inserted = false;
      const std::int64_t unique = avc_sparse_demand_insert(
          (sample.packet << 32) |
              (static_cast<std::int64_t>(sample.address) & 0xffffffffll),
          hash_keys,hash_rows,hash_capacity,
          unique_keys,unique_program_rows,unique_count,unique_capacity,
          nullptr,status,&inserted);
      if (unique < 0) continue;
      if (inserted) {
        unique_program_rows[unique] =
            sample.packet * macroblocks_per_packet + sample.address;
      }
      atomicOr(
          unique_requirements + unique,
          kAvcPredeblockSamples | kAvcDeblockedSamples);
    }
  }
}

std::size_t avc_sparse_brick_scan_workspace_bytes(
    std::int64_t capacity,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,
      static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<int>(capacity),stream);
  return bytes;
}

void append_avc_sparse_brick_demands_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& document_packet_ids,
    const at::Tensor& packet_image_sizes,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_requirements,
    const at::Tensor& unique_count,
    const at::Tensor& status) {
  const std::int64_t work_capacity = work_group_ids.numel();
  const std::int64_t hash_capacity = hash_keys.numel();
  const std::int64_t unique_capacity = unique_keys.numel();
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          levels.is_cuda() && levels.scalar_type() == at::kLong &&
          levels.numel() == document_capacity &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 &&
          work_group_ids.is_cuda() &&
          work_group_ids.scalar_type() == at::kLong &&
          work_local_units.is_cuda() &&
          work_local_units.scalar_type() == at::kLong &&
          work_local_units.numel() == work_capacity &&
          document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          document_packet_ids.numel() == document_capacity &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2 &&
          macroblocks_per_packet > 0 && cells_per_brick > 0,
      "AVC resident sparse brick geometry is invalid");
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_capacity && hash_capacity > 0 &&
          (hash_capacity & (hash_capacity - 1)) == 0 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong &&
          unique_program_rows.numel() == unique_capacity &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_capacity &&
          unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC resident sparse demand relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  append_avc_sparse_brick_demands_kernel<<<
      static_cast<unsigned>(work_capacity),kAvcSparseBrickThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_capacity,
      document_capacity,static_cast<int>(cells_per_brick),
      document_packet_ids.data_ptr<std::int64_t>(),
      packet_image_sizes.data_ptr<std::int64_t>(),packet_image_sizes.size(0),
      macroblocks_per_packet,hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_capacity,
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),
      unique_count.data_ptr<std::int64_t>(),unique_capacity,
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_sparse_brick_program_workspace_bytes_cuda(
    const at::Tensor& brick_lengths) {
  const auto guard = c10::cuda::CUDAGuard(brick_lengths.device());
  return static_cast<std::int64_t>(avc_sparse_brick_scan_workspace_bytes(
      brick_lengths.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_sparse_brick_program_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& document_packet_ids,
    const at::Tensor& packet_image_sizes,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& brick_lengths,
    const at::Tensor& brick_offsets,
    const at::Tensor& scan_workspace,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    std::int64_t unique_capacity,
    const at::Tensor& contribution_local_children,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& contribution_bounds,
    const at::Tensor& contribution_count,
    const at::Tensor& status) {
  const std::int64_t work_capacity = work_group_ids.numel();
  const std::int64_t hash_capacity = hash_keys.numel();
  const std::int64_t contribution_capacity =
      contribution_local_children.numel();
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          levels.is_cuda() && levels.scalar_type() == at::kLong &&
          levels.numel() == document_capacity &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 &&
          work_group_ids.is_cuda() &&
          work_group_ids.scalar_type() == at::kLong &&
          work_local_units.is_cuda() &&
          work_local_units.scalar_type() == at::kLong &&
          work_local_units.numel() == work_capacity,
      "AVC sparse brick geometry relation is invalid");
  TORCH_CHECK(
      document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          document_packet_ids.numel() == document_capacity &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2 &&
          macroblocks_per_packet > 0 && cells_per_brick > 0,
      "AVC sparse brick packet relation is invalid");
  TORCH_CHECK(
      brick_lengths.is_cuda() && brick_lengths.scalar_type() == at::kLong &&
          brick_lengths.numel() == work_capacity &&
          brick_offsets.is_cuda() && brick_offsets.scalar_type() == at::kLong &&
          brick_offsets.numel() == work_capacity + 1 &&
          scan_workspace.is_cuda() && scan_workspace.scalar_type() == at::kByte,
      "AVC sparse brick counted storage is invalid");
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_capacity && hash_capacity > 0 &&
          (hash_capacity & (hash_capacity - 1)) == 0 &&
          unique_capacity > 0,
      "AVC sparse brick demand storage is invalid");
  TORCH_CHECK(
      contribution_local_children.is_cuda() &&
          contribution_local_children.scalar_type() == at::kInt &&
          contribution_unique_rows.is_cuda() &&
          contribution_unique_rows.scalar_type() == at::kLong &&
          contribution_unique_rows.numel() == contribution_capacity &&
          contribution_bounds.is_cuda() &&
          contribution_bounds.scalar_type() == at::kInt &&
          contribution_bounds.dim() == 2 &&
          contribution_bounds.size(0) == contribution_capacity &&
          contribution_bounds.size(1) == 4 &&
          contribution_count.is_cuda() &&
          contribution_count.scalar_type() == at::kLong &&
          contribution_count.numel() == 1 && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC sparse brick contribution storage is invalid");

  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  count_avc_sparse_brick_contributions_kernel<<<
      static_cast<unsigned>(work_capacity),kAvcSparseBrickThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_capacity,
      document_capacity,static_cast<int>(cells_per_brick),
      brick_lengths.data_ptr<std::int64_t>());
  std::size_t workspace_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),workspace_bytes,
      brick_lengths.data_ptr<std::int64_t>(),
      brick_offsets.data_ptr<std::int64_t>(),
      static_cast<int>(work_capacity),stream);
  finish_avc_sparse_brick_count_kernel<<<1,1,0,stream>>>(
      brick_lengths.data_ptr<std::int64_t>(),
      brick_offsets.data_ptr<std::int64_t>(),work_capacity,
      contribution_capacity,contribution_count.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  emit_avc_sparse_brick_contributions_kernel<<<
      static_cast<unsigned>(work_capacity),kAvcSparseBrickThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_capacity,
      document_capacity,static_cast<int>(cells_per_brick),
      document_packet_ids.data_ptr<std::int64_t>(),
      packet_image_sizes.data_ptr<std::int64_t>(),packet_image_sizes.size(0),
      macroblocks_per_packet,brick_offsets.data_ptr<std::int64_t>(),
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_capacity,unique_capacity,
      contribution_local_children.data_ptr<std::int32_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_bounds.data_ptr<std::int32_t>(),contribution_capacity,
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "initialize_avc_sparse_demand_out(Tensor(a!) hash_keys, "
      "Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_requirements, "
      "Tensor(f!) processed_requirements, Tensor(g!) unique_count, "
      "Tensor(h!) sample_states, Tensor(i!) status) -> ()");
  library.def(
      "append_avc_sparse_brick_demands_out(Tensor image_sizes, "
      "Tensor levels, Tensor active_document_count, "
      "Tensor active_scale_count, Tensor work_group_ids, "
      "Tensor work_local_units, int document_capacity, "
      "int cells_per_brick, Tensor document_packet_ids, "
      "Tensor packet_image_sizes, int macroblocks_per_packet, "
      "Tensor(a!) hash_keys, Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_requirements, "
      "Tensor(f!) unique_count, Tensor(g!) status) -> ()");
  library.def(
      "avc_sparse_brick_program_workspace_bytes(Tensor brick_lengths) -> int");
  library.def(
      "compile_avc_sparse_brick_program_out(Tensor image_sizes, Tensor levels, "
      "Tensor active_document_count, Tensor active_scale_count, "
      "Tensor work_group_ids, Tensor work_local_units, int document_capacity, "
      "int cells_per_brick, Tensor document_packet_ids, "
      "Tensor packet_image_sizes, int macroblocks_per_packet, "
      "Tensor(a!) brick_lengths, Tensor(b!) brick_offsets, "
      "Tensor scan_workspace, Tensor(c!) hash_keys, Tensor(d!) hash_rows, "
      "int unique_capacity, Tensor(e!) contribution_local_children, "
      "Tensor(f!) contribution_unique_rows, Tensor(g!) contribution_bounds, "
      "Tensor(h!) contribution_count, Tensor(i!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "initialize_avc_sparse_demand_out",
      &attn_demo::video::initialize_avc_sparse_demand_cuda_out);
  library.impl(
      "append_avc_sparse_brick_demands_out",
      &attn_demo::video::append_avc_sparse_brick_demands_cuda_out);
  library.impl(
      "avc_sparse_brick_program_workspace_bytes",
      &attn_demo::video::avc_sparse_brick_program_workspace_bytes_cuda);
  library.impl(
      "compile_avc_sparse_brick_program_out",
      &attn_demo::video::compile_avc_sparse_brick_program_cuda_out);
}
