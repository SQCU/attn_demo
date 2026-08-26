#include "avc_sparse_demand_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseBrickThreads = 256;

__global__ void expand_avc_sparse_brick_work_kernel(
    const std::int64_t* group_offsets,
    std::int64_t group_count,
    std::int64_t work_count,
    std::int64_t* work_group_ids,
    std::int64_t* work_local_units) {
  for (std::int64_t work =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       work < work_count;
       work += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    std::int64_t low = 0;
    std::int64_t high = group_count;
    while (low + 1 < high) {
      const std::int64_t middle = (low + high) >> 1;
      if (group_offsets[middle] <= work) low = middle;
      else high = middle;
    }
    work_group_ids[work] = low;
    work_local_units[work] = work - group_offsets[low];
  }
}

void expand_avc_sparse_brick_work_cuda_out(
    const at::Tensor& group_offsets,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units) {
  const std::int64_t group_count = group_offsets.numel() - 1;
  const std::int64_t work_count = work_group_ids.numel();
  TORCH_CHECK(
      group_offsets.is_cuda() && group_offsets.scalar_type() == at::kLong &&
          group_count > 0 && work_group_ids.is_cuda() &&
          work_group_ids.scalar_type() == at::kLong &&
          work_local_units.is_cuda() &&
          work_local_units.scalar_type() == at::kLong &&
          work_local_units.numel() == work_count,
      "AVC sparse brick work relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(group_offsets.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(std::max<std::int64_t>(
      1,(work_count + kAvcSparseBrickThreads - 1) /
          kAvcSparseBrickThreads));
  expand_avc_sparse_brick_work_kernel<<<
      blocks,kAvcSparseBrickThreads,0,stream>>>(
      group_offsets.data_ptr<std::int64_t>(),group_count,work_count,
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    std::uint8_t* sample_states) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) *unique_count = 0;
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
    const at::Tensor& sample_states) {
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
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == unique_capacity && unique_count.is_cuda() &&
          unique_count.scalar_type() == at::kLong && unique_count.numel() == 1,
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
      sample_states.data_ptr<std::uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "expand_avc_sparse_brick_work_out(Tensor group_offsets, "
      "Tensor(a!) work_group_ids, Tensor(b!) work_local_units) -> ()");
  library.def(
      "initialize_avc_sparse_demand_out(Tensor(a!) hash_keys, "
      "Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_requirements, "
      "Tensor(f!) processed_requirements, Tensor(g!) unique_count, "
      "Tensor(h!) sample_states) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "expand_avc_sparse_brick_work_out",
      &attn_demo::video::expand_avc_sparse_brick_work_cuda_out);
  library.impl(
      "initialize_avc_sparse_demand_out",
      &attn_demo::video::initialize_avc_sparse_demand_cuda_out);
}
