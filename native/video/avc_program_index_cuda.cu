#include "avc_program_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/device/device_radix_sort.cuh>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kIndexThreads = 256;
constexpr std::uint64_t kEmptySortedKey = ~std::uint64_t{0};
constexpr std::int64_t kEmptyHashKey = -1;

__device__ inline bool avc_program_row_live(
    std::int64_t row,
    const std::int64_t* page_counts,
    const std::int32_t* page_lengths,
    int kind) {
  const std::int64_t page = row / kAvcProgramPageRows;
  const int within = static_cast<int>(row % kAvcProgramPageRows);
  return page < page_counts[kind] && within < page_lengths[page];
}

__device__ inline std::uint64_t avc_packet_address_key(
    std::int64_t packet,
    std::int64_t identity) {
  return (static_cast<std::uint64_t>(packet) << 32) |
      (static_cast<std::uint64_t>(identity) & 0xffffffffull);
}

__device__ inline std::uint64_t avc_hash64(std::uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ull;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebull;
  return value ^ (value >> 31);
}

__device__ inline std::int64_t avc_identity_hash_find(
    const std::int64_t* keys,
    const std::int64_t* rows,
    std::int64_t capacity,
    std::int64_t identity) {
  const std::uint64_t mask = static_cast<std::uint64_t>(capacity - 1);
  std::uint64_t slot = avc_hash64(static_cast<std::uint64_t>(identity)) & mask;
  for (std::int64_t probe = 0; probe < capacity; ++probe) {
    const std::int64_t key = keys[slot];
    if (key == identity) return rows[slot];
    if (key == kEmptyHashKey) return -1;
    slot = (slot + 1) & mask;
  }
  return -1;
}

__global__ void initialize_avc_program_index_kernel(
    std::uint64_t* unsorted_keys,
    std::int64_t* unsorted_rows,
    std::int64_t macroblock_capacity,
    std::int64_t* identity_keys,
    std::int64_t* identity_rows,
    std::int64_t identity_capacity,
    std::int64_t* prediction_heads,
    std::int64_t* prediction_next,
    std::int64_t prediction_capacity,
    std::int64_t* transform_heads,
    std::int64_t* transform_next,
    std::int64_t transform_capacity,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) *status = 0;
  if (row < macroblock_capacity) {
    unsorted_keys[row] = kEmptySortedKey;
    unsorted_rows[row] = -1;
    prediction_heads[row] = -1;
    transform_heads[row] = -1;
  }
  if (row < identity_capacity) {
    identity_keys[row] = kEmptyHashKey;
    identity_rows[row] = -1;
  }
  if (row < prediction_capacity) prediction_next[row] = -1;
  if (row < transform_capacity) transform_next[row] = -1;
}

__global__ void publish_avc_macroblock_index_kernel(
    const AvcMacroblockProgramRow* macroblocks,
    std::int64_t macroblock_capacity,
    const std::int64_t* page_counts,
    const std::int32_t* page_lengths,
    std::uint64_t* keys,
    std::int64_t* rows,
    std::int64_t* identity_keys,
    std::int64_t* identity_rows,
    std::int64_t identity_capacity,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= macroblock_capacity ||
      !avc_program_row_live(row,page_counts,page_lengths,0)) return;
  const AvcMacroblockProgramRow value = macroblocks[row];
  keys[row] = avc_packet_address_key(value.packet,value.identity);
  rows[row] = row;
  const std::uint64_t mask = static_cast<std::uint64_t>(identity_capacity - 1);
  std::uint64_t slot =
      avc_hash64(static_cast<std::uint64_t>(value.identity)) & mask;
  for (std::int64_t probe = 0; probe < identity_capacity; ++probe) {
    const auto prior = atomicCAS(
        reinterpret_cast<unsigned long long*>(identity_keys + slot),
        static_cast<unsigned long long>(kEmptyHashKey),
        static_cast<unsigned long long>(value.identity));
    if (static_cast<std::int64_t>(prior) == kEmptyHashKey ||
        static_cast<std::int64_t>(prior) == value.identity) {
      identity_rows[slot] = row;
      return;
    }
    slot = (slot + 1) & mask;
  }
  atomicExch(status,1);
}

__global__ void link_avc_prediction_index_kernel(
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int64_t* page_counts,
    const std::int32_t* page_lengths,
    const std::int64_t* identity_keys,
    const std::int64_t* identity_rows,
    std::int64_t identity_capacity,
    std::int64_t* heads,
    std::int64_t* next,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prediction_capacity ||
      !avc_program_row_live(row,page_counts,page_lengths,1)) return;
  const std::int64_t macroblock = avc_identity_hash_find(
      identity_keys,identity_rows,identity_capacity,
      predictions[row].macroblock_identity);
  if (macroblock < 0) {
    atomicExch(status,2);
    return;
  }
  next[row] = atomicExch(
      reinterpret_cast<unsigned long long*>(heads + macroblock),
      static_cast<unsigned long long>(row));
}

__global__ void link_avc_transform_index_kernel(
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int64_t* page_counts,
    const std::int32_t* page_lengths,
    const std::int64_t* identity_keys,
    const std::int64_t* identity_rows,
    std::int64_t identity_capacity,
    std::int64_t* heads,
    std::int64_t* next,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= transform_capacity ||
      !avc_program_row_live(row,page_counts,page_lengths,2)) return;
  const std::int64_t macroblock = avc_identity_hash_find(
      identity_keys,identity_rows,identity_capacity,
      transforms[row].macroblock_identity);
  if (macroblock < 0) {
    atomicExch(status,3);
    return;
  }
  next[row] = atomicExch(
      reinterpret_cast<unsigned long long*>(heads + macroblock),
      static_cast<unsigned long long>(row));
}

std::int64_t avc_program_index_sort_workspace_bytes(std::int64_t capacity) {
  TORCH_CHECK(capacity > 0, "AVC program index capacity must be positive");
  std::size_t bytes = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr,bytes,
      static_cast<std::uint64_t*>(nullptr),
      static_cast<std::uint64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),capacity,0,64));
  return static_cast<std::int64_t>(bytes);
}

void index_avc_program_cuda_out(
    const at::Tensor& macroblocks,
    const at::Tensor& predictions,
    const at::Tensor& transforms,
    const at::Tensor& page_counts,
    const at::Tensor& macroblock_page_lengths,
    const at::Tensor& prediction_page_lengths,
    const at::Tensor& transform_page_lengths,
    const at::Tensor& unsorted_keys,
    const at::Tensor& unsorted_rows,
    const at::Tensor& sorted_keys,
    const at::Tensor& sorted_rows,
    const at::Tensor& identity_keys,
    const at::Tensor& identity_rows,
    const at::Tensor& prediction_heads,
    const at::Tensor& prediction_next,
    const at::Tensor& transform_heads,
    const at::Tensor& transform_next,
    const at::Tensor& status,
    const at::Tensor& sort_workspace) {
  TORCH_CHECK(macroblocks.is_cuda() && macroblocks.scalar_type() == at::kByte &&
                  macroblocks.size(1) == sizeof(AvcMacroblockProgramRow),
              "AVC macroblock index input is invalid");
  TORCH_CHECK(predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
                  predictions.size(1) == sizeof(AvcPredictionProgramRow),
              "AVC prediction index input is invalid");
  TORCH_CHECK(transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
                  transforms.size(1) == sizeof(AvcTransformProgramRow),
              "AVC transform index input is invalid");
  TORCH_CHECK(page_counts.is_cuda() && page_counts.scalar_type() == at::kLong,
              "AVC page counts must be CUDA int64");
  TORCH_CHECK(unsorted_keys.scalar_type() == at::kLong &&
                  unsorted_rows.scalar_type() == at::kLong &&
                  sorted_keys.scalar_type() == at::kLong &&
                  sorted_rows.scalar_type() == at::kLong,
              "AVC sorted index carriers must be int64");
  TORCH_CHECK(identity_keys.scalar_type() == at::kLong &&
                  identity_rows.scalar_type() == at::kLong &&
                  identity_keys.numel() == identity_rows.numel() &&
                  (identity_keys.numel() & (identity_keys.numel() - 1)) == 0,
              "AVC identity index must be a power-of-two int64 relation");
  TORCH_CHECK(status.is_cuda() && status.scalar_type() == at::kInt &&
                  sort_workspace.is_cuda() &&
                  sort_workspace.scalar_type() == at::kByte,
              "AVC index status/workspace carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t macroblock_capacity = macroblocks.size(0);
  const std::int64_t prediction_capacity = predictions.size(0);
  const std::int64_t transform_capacity = transforms.size(0);
  const std::int64_t maximum_capacity = std::max(
      std::max(macroblock_capacity,prediction_capacity),
      std::max(transform_capacity,identity_keys.numel()));
  initialize_avc_program_index_kernel<<<
      static_cast<unsigned>((maximum_capacity + kIndexThreads - 1) /
                            kIndexThreads),kIndexThreads,0,stream>>>(
      reinterpret_cast<std::uint64_t*>(unsorted_keys.data_ptr<std::int64_t>()),
      unsorted_rows.data_ptr<std::int64_t>(),macroblock_capacity,
      identity_keys.data_ptr<std::int64_t>(),identity_rows.data_ptr<std::int64_t>(),
      identity_keys.numel(),prediction_heads.data_ptr<std::int64_t>(),
      prediction_next.data_ptr<std::int64_t>(),prediction_capacity,
      transform_heads.data_ptr<std::int64_t>(),
      transform_next.data_ptr<std::int64_t>(),transform_capacity,
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  publish_avc_macroblock_index_kernel<<<
      static_cast<unsigned>((macroblock_capacity + kIndexThreads - 1) /
                            kIndexThreads),kIndexThreads,0,stream>>>(
      reinterpret_cast<const AvcMacroblockProgramRow*>(
          macroblocks.data_ptr<std::uint8_t>()),macroblock_capacity,
      page_counts.data_ptr<std::int64_t>(),
      macroblock_page_lengths.data_ptr<std::int32_t>(),
      reinterpret_cast<std::uint64_t*>(unsorted_keys.data_ptr<std::int64_t>()),
      unsorted_rows.data_ptr<std::int64_t>(),identity_keys.data_ptr<std::int64_t>(),
      identity_rows.data_ptr<std::int64_t>(),identity_keys.numel(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  std::size_t workspace_bytes = sort_workspace.numel();
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      sort_workspace.data_ptr(),workspace_bytes,
      reinterpret_cast<std::uint64_t*>(unsorted_keys.data_ptr<std::int64_t>()),
      reinterpret_cast<std::uint64_t*>(sorted_keys.data_ptr<std::int64_t>()),
      unsorted_rows.data_ptr<std::int64_t>(),sorted_rows.data_ptr<std::int64_t>(),
      macroblock_capacity,0,64,stream));
  link_avc_prediction_index_kernel<<<
      static_cast<unsigned>((prediction_capacity + kIndexThreads - 1) /
                            kIndexThreads),kIndexThreads,0,stream>>>(
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),prediction_capacity,
      page_counts.data_ptr<std::int64_t>(),
      prediction_page_lengths.data_ptr<std::int32_t>(),
      identity_keys.data_ptr<std::int64_t>(),identity_rows.data_ptr<std::int64_t>(),
      identity_keys.numel(),prediction_heads.data_ptr<std::int64_t>(),
      prediction_next.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  link_avc_transform_index_kernel<<<
      static_cast<unsigned>((transform_capacity + kIndexThreads - 1) /
                            kIndexThreads),kIndexThreads,0,stream>>>(
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transform_capacity,
      page_counts.data_ptr<std::int64_t>(),
      transform_page_lengths.data_ptr<std::int32_t>(),
      identity_keys.data_ptr<std::int64_t>(),identity_rows.data_ptr<std::int64_t>(),
      identity_keys.numel(),transform_heads.data_ptr<std::int64_t>(),
      transform_next.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_program_index_sort_workspace_bytes(int capacity) -> int");
  library.def(
      "index_avc_program_out(Tensor macroblocks, Tensor predictions, "
      "Tensor transforms, Tensor page_counts, Tensor macroblock_page_lengths, "
      "Tensor prediction_page_lengths, Tensor transform_page_lengths, "
      "Tensor(a!) unsorted_keys, Tensor(b!) unsorted_rows, "
      "Tensor(c!) sorted_keys, Tensor(d!) sorted_rows, "
      "Tensor(e!) identity_keys, Tensor(f!) identity_rows, "
      "Tensor(g!) prediction_heads, Tensor(h!) prediction_next, "
      "Tensor(i!) transform_heads, Tensor(j!) transform_next, "
      "Tensor(k!) status, Tensor(l!) sort_workspace) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "index_avc_program_out",&attn_demo::video::index_avc_program_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_program_index_sort_workspace_bytes",
      &attn_demo::video::avc_program_index_sort_workspace_bytes);
}
