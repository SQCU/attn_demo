#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace attn_demo::video {
namespace {

constexpr int kAvcSampleScheduleThreads = 256;

__global__ void encode_avc_sample_schedule_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t wave_count,
    std::int64_t* bucket_keys,
    std::int64_t* rows,
    std::int32_t* status) {
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       unique < unique_capacity;
       unique += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (unique >= terminal) {
      bucket_keys[unique] = std::numeric_limits<std::int64_t>::max();
      rows[unique] = -1;
      continue;
    }
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const std::int64_t address = key & 0xffffffffll;
    if (packet < 0 || packet >= packet_capacity ||
        address < 0 || address >= macroblocks_per_packet) {
      atomicExch(status,2);
      bucket_keys[unique] = std::numeric_limits<std::int64_t>::max();
      rows[unique] = -1;
      continue;
    }
    const std::int64_t macroblock_height =
        (image_sizes[packet * 2] + 15) >> 4;
    const std::int64_t macroblock_width =
        (image_sizes[packet * 2 + 1] + 15) >> 4;
    if (macroblock_height <= 0 || macroblock_width <= 0 ||
        address >= macroblock_height * macroblock_width) {
      atomicExch(status,3);
      bucket_keys[unique] = std::numeric_limits<std::int64_t>::max();
      rows[unique] = -1;
      continue;
    }
    const std::int64_t row = address / macroblock_width;
    const std::int64_t column = address - row * macroblock_width;
    const std::int64_t wave = 2 * row + column;
    if (wave < 0 || wave >= wave_count) {
      atomicExch(status,4);
      bucket_keys[unique] = std::numeric_limits<std::int64_t>::max();
      rows[unique] = -1;
      continue;
    }
    bucket_keys[unique] = packet * wave_count + wave;
    rows[unique] = unique;
  }
}

__device__ inline std::int64_t avc_epoch_lower_bound(
    const std::int64_t* epoch_keys,
    std::int64_t epoch_count,
    std::int64_t key) {
  std::int64_t begin = 0;
  std::int64_t terminal = epoch_count;
  while (begin < terminal) {
    const std::int64_t middle = begin + ((terminal - begin) >> 1);
    if (epoch_keys[middle] < key) {
      begin = middle + 1;
    } else {
      terminal = middle;
    }
  }
  return begin;
}

__global__ void trim_invalid_avc_sample_epoch_kernel(
    std::int64_t* epoch_keys,
    std::int64_t* epoch_lengths,
    std::int64_t* epoch_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  std::int64_t count = *epoch_count;
  if (count > 0 &&
      epoch_keys[count - 1] == std::numeric_limits<std::int64_t>::max()) {
    epoch_lengths[count - 1] = 0;
    *epoch_count = count - 1;
  }
}

__global__ void finish_avc_sample_epochs_kernel(
    std::int64_t capacity,
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    std::int64_t wave_count,
    const std::int64_t* epoch_keys,
    std::int64_t* epoch_offsets,
    std::int64_t* epoch_count,
    std::int64_t* demand_epoch_offsets) {
  const std::int64_t count = *epoch_count;
  if (threadIdx.x == 0 && count == capacity) {
    epoch_offsets[count] = capacity;
  }
  __syncthreads();
  for (std::int64_t demand = threadIdx.x;
       demand <= demand_count;
       demand += blockDim.x) {
    demand_epoch_offsets[demand] = avc_epoch_lower_bound(
        epoch_keys,count,demand_offsets[demand] * wave_count);
  }
}

std::size_t avc_sample_schedule_workspace_bytes(
    std::int64_t capacity,
    cudaStream_t stream) {
  std::size_t sort_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr,sort_bytes,
      static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<int>(capacity),0,64,stream);
  std::size_t encode_bytes = 0;
  cub::DeviceRunLengthEncode::Encode(
      nullptr,encode_bytes,
      static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<int>(capacity),stream);
  std::size_t scan_bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,scan_bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<int>(capacity),stream);
  return std::max(sort_bytes,std::max(encode_bytes,scan_bytes));
}

std::int64_t avc_sample_schedule_workspace_bytes_cuda(
    const at::Tensor& keys) {
  const auto guard = c10::cuda::CUDAGuard(keys.device());
  return static_cast<std::int64_t>(avc_sample_schedule_workspace_bytes(
      keys.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_sample_schedule_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& image_sizes,
    const at::Tensor& demand_offsets,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet,
    std::int64_t wave_count,
    const at::Tensor& unsorted_bucket_keys,
    const at::Tensor& unsorted_rows,
    const at::Tensor& sorted_bucket_keys,
    const at::Tensor& wave_rows,
    const at::Tensor& epoch_keys,
    const at::Tensor& epoch_lengths,
    const at::Tensor& epoch_offsets,
    const at::Tensor& epoch_count,
    const at::Tensor& demand_epoch_offsets,
    const at::Tensor& workspace,
    const at::Tensor& status) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong,
      "AVC sample schedule requires one counted CUDA key relation");
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 &&
          image_sizes.size(1) == 2 && image_sizes.size(0) >= packet_capacity,
      "AVC sample schedule geometry operands are invalid");
  TORCH_CHECK(
      packet_capacity > 0 && macroblocks_per_packet > 0 && wave_count > 0 &&
          demand_offsets.is_cuda() &&
          demand_offsets.scalar_type() == at::kLong &&
          demand_offsets.numel() > 1 &&
          unsorted_bucket_keys.is_cuda() &&
          unsorted_bucket_keys.scalar_type() == at::kLong &&
          unsorted_rows.is_cuda() &&
          unsorted_rows.scalar_type() == at::kLong &&
          sorted_bucket_keys.is_cuda() &&
          sorted_bucket_keys.scalar_type() == at::kLong &&
          wave_rows.is_cuda() && wave_rows.scalar_type() == at::kLong &&
          epoch_keys.is_cuda() && epoch_keys.scalar_type() == at::kLong &&
          epoch_lengths.is_cuda() &&
          epoch_lengths.scalar_type() == at::kLong &&
          epoch_offsets.is_cuda() &&
          epoch_offsets.scalar_type() == at::kLong &&
          epoch_count.is_cuda() && epoch_count.scalar_type() == at::kLong &&
          epoch_count.numel() == 1 && demand_epoch_offsets.is_cuda() &&
          demand_epoch_offsets.scalar_type() == at::kLong &&
          demand_epoch_offsets.numel() == demand_offsets.numel(),
      "AVC sample schedule outputs must share one capacity");
  const std::int64_t capacity = unique_keys.numel();
  TORCH_CHECK(
      unsorted_bucket_keys.numel() == capacity &&
          unsorted_rows.numel() == capacity &&
          sorted_bucket_keys.numel() == capacity &&
          wave_rows.numel() == capacity && epoch_keys.numel() == capacity &&
          epoch_lengths.numel() == capacity &&
          epoch_offsets.numel() == capacity + 1 &&
          capacity <= std::numeric_limits<int>::max() &&
          workspace.is_cuda() && workspace.scalar_type() == at::kByte &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC sample schedule workspace/status operands are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(
      (capacity + kAvcSampleScheduleThreads - 1) /
      kAvcSampleScheduleThreads);
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,sizeof(std::int32_t),stream));
  encode_avc_sample_schedule_kernel<<<
      blocks,kAvcSampleScheduleThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),capacity,
      image_sizes.data_ptr<std::int64_t>(),packet_capacity,
      macroblocks_per_packet,wave_count,
      unsorted_bucket_keys.data_ptr<std::int64_t>(),
      unsorted_rows.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  std::size_t temporary_bytes = workspace.numel();
  cub::DeviceRadixSort::SortPairs(
      workspace.data_ptr(),temporary_bytes,
      unsorted_bucket_keys.data_ptr<std::int64_t>(),
      sorted_bucket_keys.data_ptr<std::int64_t>(),
      unsorted_rows.data_ptr<std::int64_t>(),
      wave_rows.data_ptr<std::int64_t>(),
      static_cast<int>(capacity),0,64,stream);
  C10_CUDA_CHECK(cudaMemsetAsync(
      epoch_lengths.data_ptr(),0,
      epoch_lengths.numel() * epoch_lengths.element_size(),stream));
  temporary_bytes = workspace.numel();
  cub::DeviceRunLengthEncode::Encode(
      workspace.data_ptr(),temporary_bytes,
      sorted_bucket_keys.data_ptr<std::int64_t>(),
      epoch_keys.data_ptr<std::int64_t>(),
      epoch_lengths.data_ptr<std::int64_t>(),
      epoch_count.data_ptr<std::int64_t>(),static_cast<int>(capacity),stream);
  trim_invalid_avc_sample_epoch_kernel<<<1,1,0,stream>>>(
      epoch_keys.data_ptr<std::int64_t>(),
      epoch_lengths.data_ptr<std::int64_t>(),
      epoch_count.data_ptr<std::int64_t>());
  temporary_bytes = workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      workspace.data_ptr(),temporary_bytes,
      epoch_lengths.data_ptr<std::int64_t>(),
      epoch_offsets.data_ptr<std::int64_t>(),capacity,stream);
  finish_avc_sample_epochs_kernel<<<
      1,kAvcSampleScheduleThreads,0,stream>>>(
      capacity,demand_offsets.data_ptr<std::int64_t>(),
      demand_offsets.numel() - 1,wave_count,
      epoch_keys.data_ptr<std::int64_t>(),
      epoch_offsets.data_ptr<std::int64_t>(),
      epoch_count.data_ptr<std::int64_t>(),
      demand_epoch_offsets.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sample_schedule_workspace_bytes(Tensor keys) -> int");
  library.def(
      "compile_avc_sample_schedule_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor image_sizes, Tensor demand_offsets, "
      "int packet_capacity, int macroblocks_per_packet, int wave_count, "
      "Tensor(a!) unsorted_bucket_keys, Tensor(b!) unsorted_rows, "
      "Tensor(c!) sorted_bucket_keys, Tensor(d!) wave_rows, "
      "Tensor(e!) epoch_keys, Tensor(f!) epoch_lengths, "
      "Tensor(g!) epoch_offsets, Tensor(h!) epoch_count, "
      "Tensor(i!) demand_epoch_offsets, Tensor workspace, "
      "Tensor(j!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sample_schedule_workspace_bytes",
      &attn_demo::video::avc_sample_schedule_workspace_bytes_cuda);
  library.impl(
      "compile_avc_sample_schedule_out",
      &attn_demo::video::compile_avc_sample_schedule_cuda_out);
}
