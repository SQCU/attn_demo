#include "avc_sparse_demand_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseDemandThreads = 256;

__device__ inline std::int64_t avc_compact_rectangular_morton_rank(
    std::int64_t row,
    std::int64_t column,
    std::int64_t height,
    std::int64_t width) {
  std::int64_t rank = 0;
  const auto extent = static_cast<unsigned long long>(max(height,width) - 1);
  int bit = extent == 0 ? 0 : 63 - __clzll(extent);
  for (; bit >= 0; --bit) {
    const std::int64_t half = std::int64_t{1} << bit;
    const std::int64_t upper = min(height,half);
    const std::int64_t lower = max(height - half,std::int64_t{0});
    const std::int64_t left = min(width,half);
    const std::int64_t right = max(width - half,std::int64_t{0});
    const bool down = row >= half;
    const bool rightward = column >= half;
    const std::int64_t upper_left = upper * left;
    const std::int64_t upper_right = upper * right;
    const std::int64_t lower_left = lower * left;
    if (!down && rightward) {
      rank += upper_left;
    } else if (down && !rightward) {
      rank += upper_left + upper_right;
    } else if (down && rightward) {
      rank += upper_left + upper_right + lower_left;
    }
    if (down) row -= half;
    if (rightward) column -= half;
    height = down ? lower : upper;
    width = rightward ? right : left;
  }
  return rank;
}

__device__ inline bool avc_macroblock_selected_by_brick_prefix(
    std::int64_t document,
    int address,
    int macroblock_width,
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_scale_count,
    const std::int64_t* group_offsets,
    std::int64_t document_capacity,
    std::int64_t scale_capacity,
    int cells_per_brick) {
  const std::int64_t height = image_sizes[document * 2];
  const std::int64_t width = image_sizes[document * 2 + 1];
  const std::int64_t level = levels[document];
  const std::int64_t source_row = (address / macroblock_width) * 16ll;
  const std::int64_t source_column = (address % macroblock_width) * 16ll;
  for (std::int64_t scale = 1; scale < scale_capacity; ++scale) {
    if (scale >= *active_scale_count || scale > level) break;
    const std::int64_t group = scale * document_capacity + document;
    const std::int64_t selected_bricks =
        group_offsets[group + 1] - group_offsets[group];
    if (selected_bricks <= 0) continue;
    const std::int64_t exponent =
        scale <= 1 ? level : level - scale + 1;
    const std::int64_t span =
        std::int64_t{1} << (exponent > 0 ? exponent : 0);
    const std::int64_t plane_height = (height + span - 1) / span;
    const std::int64_t plane_width = (width + span - 1) / span;
    const std::int64_t plane_cells = plane_height * plane_width;
    const std::int64_t available_bricks =
        (plane_cells + cells_per_brick - 1) / cells_per_brick;
    if (selected_bricks >= available_bricks) return true;
    const std::int64_t coefficient_row = source_row / span;
    const std::int64_t coefficient_column = source_column / span;
    const std::int64_t first_rank = avc_compact_rectangular_morton_rank(
        coefficient_row,coefficient_column,plane_height,plane_width);
    if (first_rank < selected_bricks * cells_per_brick) return true;
  }
  return false;
}

__global__ void append_avc_sparse_brick_demands_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* group_offsets,
    std::int64_t document_capacity,
    std::int64_t scale_capacity,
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
  const std::int64_t capacity = document_capacity * macroblocks_per_packet;
  for (std::int64_t candidate =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       candidate < capacity;
       candidate += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t document = candidate / macroblocks_per_packet;
    const int address = static_cast<int>(
        candidate - document * macroblocks_per_packet);
    if (document >= *active_document_count) continue;
    const std::int64_t packet = document_packet_ids[document];
    if (packet < 0 || packet >= packet_capacity) {
      atomicCAS(status,0,3611);
      continue;
    }
    const int image_height =
        static_cast<int>(packet_image_sizes[packet * 2]);
    const int image_width =
        static_cast<int>(packet_image_sizes[packet * 2 + 1]);
    const int macroblock_height = (image_height + 15) >> 4;
    const int macroblock_width = (image_width + 15) >> 4;
    if (address >= macroblock_height * macroblock_width ||
        !avc_macroblock_selected_by_brick_prefix(
            document,address,macroblock_width,image_sizes,levels,
            active_scale_count,group_offsets,document_capacity,
            scale_capacity,cells_per_brick)) {
      continue;
    }
    bool inserted = false;
    const std::int64_t unique = avc_sparse_demand_insert(
        (packet << 32) |
            (static_cast<std::int64_t>(address) & 0xffffffffll),
        hash_keys,hash_rows,hash_capacity,
        unique_keys,unique_program_rows,unique_count,unique_capacity,
        nullptr,status,&inserted);
    if (unique < 0) continue;
    if (inserted) {
      unique_program_rows[unique] =
          packet * macroblocks_per_packet + address;
    }
    atomicOr(
        unique_requirements + unique,
        kAvcPredeblockSamples | kAvcDeblockedSamples);
  }
}

void append_avc_sparse_brick_demands_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& group_offsets,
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
  const std::int64_t hash_capacity = hash_keys.numel();
  const std::int64_t unique_capacity = unique_keys.numel();
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          image_sizes.size(0) == document_capacity && levels.is_cuda() &&
          levels.scalar_type() == at::kLong &&
          levels.numel() == document_capacity &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 && group_offsets.is_cuda() &&
          group_offsets.scalar_type() == at::kLong &&
          group_offsets.numel() > 1 &&
          (group_offsets.numel() - 1) % document_capacity == 0 &&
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
  const std::int64_t capacity = document_capacity * macroblocks_per_packet;
  const int blocks = static_cast<int>(
      (capacity + kAvcSparseDemandThreads - 1) /
      kAvcSparseDemandThreads);
  append_avc_sparse_brick_demands_kernel<<<
      blocks,kAvcSparseDemandThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      group_offsets.data_ptr<std::int64_t>(),document_capacity,
      (group_offsets.numel() - 1) / document_capacity,
      static_cast<int>(cells_per_brick),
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

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "append_avc_sparse_brick_demands_out(Tensor image_sizes, "
      "Tensor levels, Tensor active_document_count, "
      "Tensor active_scale_count, Tensor group_offsets, "
      "int document_capacity, int cells_per_brick, "
      "Tensor document_packet_ids, Tensor packet_image_sizes, "
      "int macroblocks_per_packet, Tensor(a!) hash_keys, "
      "Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_requirements, "
      "Tensor(f!) unique_count, Tensor(g!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "append_avc_sparse_brick_demands_out",
      &attn_demo::video::append_avc_sparse_brick_demands_cuda_out);
}
