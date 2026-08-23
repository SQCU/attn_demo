#include "avc_sparse_demand_cuda.cuh"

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

constexpr int kQueryCompileThreads = 256;

__device__ inline void inverse_compact_rectangular_morton(
    std::int64_t rank,
    std::int64_t height,
    std::int64_t width,
    std::int64_t* row,
    std::int64_t* column) {
  std::int64_t output_row = 0;
  std::int64_t output_column = 0;
  std::int64_t remaining = rank;
  for (int bit = 30; bit >= 0; --bit) {
    const std::int64_t half = std::int64_t{1} << bit;
    const std::int64_t upper = height < half ? height : half;
    const std::int64_t lower = height > half ? height - half : 0;
    const std::int64_t left = width < half ? width : half;
    const std::int64_t right = width > half ? width - half : 0;
    const std::int64_t upper_left = upper * left;
    const std::int64_t upper_right = upper * right;
    const std::int64_t lower_left = lower * left;
    const bool choose_right = remaining >= upper_left;
    const std::int64_t after_left = remaining - upper_left;
    const bool choose_lower_left = choose_right && after_left >= upper_right;
    const std::int64_t after_upper = after_left - upper_right;
    const bool choose_lower_right =
        choose_lower_left && after_upper >= lower_left;
    const bool down = choose_lower_left;
    const bool rightward =
        (choose_right && !choose_lower_left) || choose_lower_right;
    if (choose_right) {
      remaining = !choose_lower_left
          ? after_left
          : (!choose_lower_right ? after_upper : after_upper - lower_left);
    }
    if (down) output_row += half;
    if (rightward) output_column += half;
    height = down ? lower : upper;
    width = rightward ? right : left;
  }
  *row = output_row;
  *column = output_column;
}

__global__ void initialize_avc_moment_query_kernel(
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_sample_requirements,
    std::int32_t* processed_sample_requirements,
    std::int64_t unique_capacity,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::uint8_t* query_valid,
    std::int64_t* query_contribution_begins,
    std::int64_t* query_contribution_lengths,
    std::int64_t query_capacity,
    std::int64_t* contribution_count,
    std::int64_t* unique_count,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *contribution_count = 0;
    *unique_count = 0;
    *status = 0;
  }
  if (row < unique_capacity) {
    unique_keys[row] = kAvcSparseDemandEmptyKey;
    unique_program_rows[row] = -1;
    unique_sample_requirements[row] = 0;
    processed_sample_requirements[row] = 0;
  }
  if (row < hash_capacity) {
    hash_keys[row] = kAvcSparseDemandEmptyKey;
    hash_rows[row] = -1;
  }
  if (row < query_capacity) {
    query_valid[row] = 0;
    query_contribution_begins[row] = 0;
    query_contribution_lengths[row] = 0;
  }
}

__global__ void initialize_avc_sample_demand_kernel(
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_sample_requirements,
    std::int32_t* processed_sample_requirements,
    std::int64_t unique_capacity,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_count,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *unique_count = 0;
    *status = 0;
  }
  if (row < unique_capacity) {
    unique_keys[row] = kAvcSparseDemandEmptyKey;
    unique_program_rows[row] = -1;
    unique_sample_requirements[row] = 0;
    processed_sample_requirements[row] = 0;
  }
  if (row < hash_capacity) {
    hash_keys[row] = kAvcSparseDemandEmptyKey;
    hash_rows[row] = -1;
  }
}

__global__ void compile_avc_sample_demand_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* document_packet_ids,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_sample_requirements,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    const std::uint8_t* publish_topology,
    std::int64_t topology_macroblocks_per_packet,
    std::int32_t* status) {
  const std::int64_t query =
      (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int queries_per_work = cells_per_brick * 4;
  const std::int64_t query_capacity = work_capacity * queries_per_work;
  if (query >= query_capacity) return;
  const std::int64_t work = query / queries_per_work;
  const int within = static_cast<int>(query - work * queries_per_work);
  const int cell = within >> 2;
  const int quadrant = within & 3;
  const std::int64_t group = work_group_ids[work];
  const std::int64_t scale = group / document_capacity;
  const std::int64_t document = group - scale * document_capacity;
  bool live = document >= 0 && document < *active_document_count &&
      scale >= 1 && scale < *active_scale_count && scale <= levels[document];
  std::int64_t row0 = 0;
  std::int64_t column0 = 0;
  std::int64_t row1 = 0;
  std::int64_t column1 = 0;
  if (live) {
    const std::int64_t level = levels[document];
    const std::int64_t height = image_sizes[document * 2];
    const std::int64_t width = image_sizes[document * 2 + 1];
    const std::int64_t exponent = scale <= 1 ? level : level - scale + 1;
    const std::int64_t span =
        std::int64_t{1} << (exponent > 0 ? exponent : 0);
    const std::int64_t plane_height = (height + span - 1) / span;
    const std::int64_t plane_width = (width + span - 1) / span;
    const std::int64_t local_cell =
        work_local_units[work] * cells_per_brick + cell;
    live = local_cell < plane_height * plane_width;
    if (live) {
      std::int64_t coefficient_row;
      std::int64_t coefficient_column;
      inverse_compact_rectangular_morton(
          local_cell,plane_height,plane_width,
          &coefficient_row,&coefficient_column);
      const std::int64_t half = span >> 1;
      row0 = coefficient_row * span + (quadrant >> 1) * half;
      column0 = coefficient_column * span + (quadrant & 1) * half;
      row1 = min(row0 + half,height);
      column1 = min(column0 + half,width);
      live = row0 < row1 && column0 < column1;
    }
  }
  if (!live) return;
  const std::int64_t image_width = image_sizes[document * 2 + 1];
  const std::int64_t macroblock_width = (image_width + 15) >> 4;
  const std::int64_t row_begin = row0 >> 4;
  const std::int64_t row_terminal = (row1 + 15) >> 4;
  const std::int64_t column_begin = column0 >> 4;
  const std::int64_t column_terminal = (column1 + 15) >> 4;
  const std::int64_t column_count = column_terminal - column_begin;
  const std::int64_t count = (row_terminal - row_begin) * column_count;
  const std::int64_t packet = document_packet_ids[document];
  for (std::int64_t local = lane; local < count; local += 32) {
    const std::int64_t row = row_begin + local / column_count;
    const std::int64_t column = column_begin + local % column_count;
    const std::int64_t address = row * macroblock_width + column;
    const std::int64_t key = (packet << 32) | (address & 0xffffffffll);
    const std::int64_t unique = avc_sparse_demand_insert(
        key,hash_keys,hash_rows,hash_capacity,unique_keys,nullptr,unique_count,
        unique_capacity,nullptr,status);
    if (unique >= 0) {
      atomicOr(unique_sample_requirements + unique,3);
      if (*publish_topology != 0) {
        unique_program_rows[unique] =
            packet * topology_macroblocks_per_packet + address;
      }
    }
  }
}

__global__ void compile_avc_moment_queries_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* document_packet_ids,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    std::int64_t query_capacity,
    std::int64_t* query_document_ids,
    std::int64_t* query_work_ids,
    std::int32_t* query_cells,
    std::int32_t* query_quadrants,
    std::int32_t* query_bounds,
    float* query_normalization_spans,
    std::uint8_t* query_valid,
    std::int64_t* query_contribution_lengths) {
  const std::int64_t query =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (query >= query_capacity) return;
  const int queries_per_work = cells_per_brick * 4;
  const std::int64_t work = query / queries_per_work;
  const int within = static_cast<int>(query - work * queries_per_work);
  const int cell = within >> 2;
  const int quadrant = within & 3;
  bool live = work < work_capacity;
  std::int64_t document = 0;
  std::int64_t scale = 0;
  std::int64_t height = 0;
  std::int64_t width = 0;
  std::int64_t span = 1;
  std::int64_t row0 = 0;
  std::int64_t column0 = 0;
  std::int64_t row1 = 0;
  std::int64_t column1 = 0;
  if (live) {
    const std::int64_t group = work_group_ids[work];
    scale = group / document_capacity;
    document = group - scale * document_capacity;
    live = document < *active_document_count &&
        scale >= 1 && scale < *active_scale_count &&
        scale <= levels[document];
  }
  if (live) {
    const std::int64_t level = levels[document];
    height = image_sizes[document * 2];
    width = image_sizes[document * 2 + 1];
    const std::int64_t exponent = scale <= 1 ? level : level - scale + 1;
    span = std::int64_t{1} << (exponent > 0 ? exponent : 0);
    const std::int64_t plane_height = (height + span - 1) / span;
    const std::int64_t plane_width = (width + span - 1) / span;
    const std::int64_t local_cell =
        work_local_units[work] * cells_per_brick + cell;
    live = local_cell < plane_height * plane_width;
    if (live) {
      std::int64_t coefficient_row;
      std::int64_t coefficient_column;
      inverse_compact_rectangular_morton(
          local_cell,plane_height,plane_width,
          &coefficient_row,&coefficient_column);
      const std::int64_t half = span >> 1;
      row0 = coefficient_row * span + (quadrant >> 1) * half;
      column0 = coefficient_column * span + (quadrant & 1) * half;
      row1 = row0 + half;
      column1 = column0 + half;
      if (row1 > height) row1 = height;
      if (column1 > width) column1 = width;
      live = row0 < row1 && column0 < column1;
    }
  }
  query_document_ids[query] = document;
  query_work_ids[query] = work;
  query_cells[query] = cell;
  query_quadrants[query] = quadrant;
  query_bounds[query * 4] = static_cast<std::int32_t>(row0);
  query_bounds[query * 4 + 1] = static_cast<std::int32_t>(column0);
  query_bounds[query * 4 + 2] = static_cast<std::int32_t>(row1);
  query_bounds[query * 4 + 3] = static_cast<std::int32_t>(column1);
  query_normalization_spans[query] = static_cast<float>(span);
  query_valid[query] = static_cast<std::uint8_t>(live);
  std::int64_t count = 0;
  std::int64_t column_begin = 0;
  std::int64_t column_count = 0;
  std::int64_t row_begin = 0;
  if (live) {
    row_begin = row0 >> 4;
    const std::int64_t row_terminal = (row1 + 15) >> 4;
    column_begin = column0 >> 4;
    const std::int64_t column_terminal = (column1 + 15) >> 4;
    column_count = column_terminal - column_begin;
    count = (row_terminal - row_begin) * column_count;
  }
  query_contribution_lengths[query] = count;
}

__global__ void finish_avc_moment_query_scan_kernel(
    const std::int64_t* contribution_lengths,
    std::int64_t query_capacity,
    std::int64_t contribution_capacity,
    std::int64_t* contribution_begins,
    std::int64_t* contribution_count,
    std::int32_t* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const std::int64_t count = query_capacity == 0
      ? 0
      : contribution_begins[query_capacity - 1] +
          contribution_lengths[query_capacity - 1];
  contribution_begins[query_capacity] = count;
  *contribution_count = count;
  if (count > contribution_capacity) atomicExch(status,1);
}

__global__ void scatter_avc_moment_contributions_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* document_packet_ids,
    const std::int64_t* query_document_ids,
    const std::int32_t* query_bounds,
    const std::uint8_t* query_valid,
    const std::int64_t* query_contribution_begins,
    const std::int64_t* query_contribution_lengths,
    std::int64_t query_capacity,
    std::int64_t* contribution_unique_rows,
    std::int64_t* contribution_query_ids,
    std::int64_t contribution_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_sample_requirements,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    const std::uint8_t* publish_topology,
    std::int64_t topology_macroblocks_per_packet,
    std::int32_t* status) {
  const std::int64_t warp =
      (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= query_capacity || query_valid[warp] == 0) return;
  const std::int64_t document = query_document_ids[warp];
  const std::int64_t width = image_sizes[document * 2 + 1];
  const std::int64_t row_begin = query_bounds[warp * 4] >> 4;
  const std::int64_t column_begin = query_bounds[warp * 4 + 1] >> 4;
  const std::int64_t column_terminal =
      (static_cast<std::int64_t>(query_bounds[warp * 4 + 3]) + 15) >> 4;
  const std::int64_t column_count = column_terminal - column_begin;
  const std::int64_t count = query_contribution_lengths[warp];
  const std::int64_t begin = query_contribution_begins[warp];
  const std::int64_t packet = document_packet_ids[document];
  const std::int64_t macroblock_width = (width + 15) >> 4;
  for (std::int64_t local = lane; local < count; local += 32) {
    const std::int64_t row = row_begin + local / column_count;
    const std::int64_t column = column_begin + local % column_count;
    const std::int64_t address = row * macroblock_width + column;
    const std::int64_t key = (packet << 32) | (address & 0xffffffffll);
    const std::int64_t unique = avc_sparse_demand_insert(
        key,hash_keys,hash_rows,hash_capacity,
        unique_keys,nullptr,unique_count,unique_capacity,nullptr,status);
    if (unique >= 0) {
      atomicOr(unique_sample_requirements + unique,3);
      if (*publish_topology != 0) {
        unique_program_rows[unique] =
            packet * topology_macroblocks_per_packet + address;
      }
    }
    const std::int64_t target = begin + local;
    if (target < contribution_capacity) {
      contribution_unique_rows[target] = unique;
      contribution_query_ids[target] = warp;
    }
  }
}

__global__ void finalize_avc_query_program_rows_kernel(
    const std::int64_t* unique_count,
    std::int64_t unique_capacity,
    const std::int64_t* unique_program_rows,
    std::int32_t* status) {
  const std::int64_t unique =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (unique >= unique_capacity || unique >= *unique_count) return;
  if (unique_program_rows[unique] < 0) atomicExch(status,4);
}

void compile_avc_moment_demand_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& document_packet_ids,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& query_document_ids,
    const at::Tensor& query_work_ids,
    const at::Tensor& query_cells,
    const at::Tensor& query_quadrants,
    const at::Tensor& query_bounds,
    const at::Tensor& query_normalization_spans,
    const at::Tensor& query_valid,
    const at::Tensor& query_contribution_begins,
    const at::Tensor& query_contribution_lengths,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& contribution_query_ids,
    const at::Tensor& contribution_count,
    const at::Tensor& contribution_scan_workspace,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_sample_requirements,
    const at::Tensor& processed_sample_requirements,
    const at::Tensor& unique_count,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& publish_topology,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& status) {
  TORCH_CHECK(image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
                  image_sizes.dim() == 2 && image_sizes.size(1) == 2,
              "AVC moment image sizes must be CUDA int64 pairs");
  TORCH_CHECK(levels.is_cuda() && levels.scalar_type() == at::kLong &&
                  document_packet_ids.scalar_type() == at::kLong,
              "AVC moment document operands must be CUDA int64");
  TORCH_CHECK(work_group_ids.scalar_type() == at::kLong &&
                  work_local_units.scalar_type() == at::kLong &&
                  work_group_ids.numel() == work_local_units.numel(),
              "AVC moment work relation is invalid");
  TORCH_CHECK(query_bounds.scalar_type() == at::kInt &&
                  query_bounds.dim() == 2 && query_bounds.size(1) == 4,
              "AVC moment query bounds must be int32 quads");
  TORCH_CHECK(query_valid.scalar_type() == at::kByte &&
                  query_normalization_spans.scalar_type() == at::kFloat,
              "AVC moment query metadata carriers are invalid");
  TORCH_CHECK(contribution_unique_rows.scalar_type() == at::kLong &&
                  contribution_query_ids.scalar_type() == at::kLong &&
                  contribution_query_ids.numel() ==
                      contribution_unique_rows.numel() &&
                  unique_keys.scalar_type() == at::kLong &&
                  unique_program_rows.scalar_type() == at::kLong &&
                  unique_sample_requirements.scalar_type() == at::kInt &&
                  processed_sample_requirements.scalar_type() == at::kInt &&
                  unique_sample_requirements.numel() == unique_keys.numel() &&
                  processed_sample_requirements.numel() == unique_keys.numel(),
              "AVC moment sparse identity/requirement carriers are invalid");
  TORCH_CHECK(
      query_contribution_begins.scalar_type() == at::kLong &&
          query_contribution_begins.numel() == query_valid.numel() + 1 &&
          query_contribution_lengths.scalar_type() == at::kLong &&
          query_contribution_lengths.numel() == query_valid.numel() &&
          contribution_scan_workspace.is_cuda() &&
          contribution_scan_workspace.scalar_type() == at::kByte,
      "AVC moment contribution scan carriers are invalid");
  TORCH_CHECK(hash_keys.scalar_type() == at::kLong &&
                  hash_rows.scalar_type() == at::kLong &&
                  hash_keys.numel() == hash_rows.numel() &&
                  (hash_keys.numel() & (hash_keys.numel() - 1)) == 0,
              "AVC moment query hash must have power-of-two capacity");
  TORCH_CHECK(
      publish_topology.is_cuda() &&
          publish_topology.scalar_type() == at::kByte &&
          publish_topology.numel() == 1 &&
          topology_macroblocks_per_packet > 0,
      "AVC moment topology publication operand is invalid");
  const std::int64_t query_capacity = query_valid.numel();
  TORCH_CHECK(query_capacity ==
                  work_group_ids.numel() * cells_per_brick * 4,
              "AVC moment query capacity disagrees with its work relation");
  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t initialize_capacity = std::max(
      std::max(unique_keys.numel(),hash_keys.numel()),query_capacity);
  initialize_avc_moment_query_kernel<<<
      static_cast<unsigned>((initialize_capacity + 255) / 256),256,0,stream>>>(
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),
      processed_sample_requirements.data_ptr<std::int32_t>(),
      unique_keys.numel(),
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),query_valid.data_ptr<std::uint8_t>(),
      query_contribution_begins.data_ptr<std::int64_t>(),
      query_contribution_lengths.data_ptr<std::int64_t>(),query_capacity,
      contribution_count.data_ptr<std::int64_t>(),
      unique_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  compile_avc_moment_queries_kernel<<<
      static_cast<unsigned>(
          (query_capacity + kQueryCompileThreads - 1) /
          kQueryCompileThreads),
      kQueryCompileThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      document_packet_ids.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_group_ids.numel(),
      document_capacity,static_cast<int>(cells_per_brick),query_capacity,
      query_document_ids.data_ptr<std::int64_t>(),
      query_work_ids.data_ptr<std::int64_t>(),query_cells.data_ptr<std::int32_t>(),
      query_quadrants.data_ptr<std::int32_t>(),query_bounds.data_ptr<std::int32_t>(),
      query_normalization_spans.data_ptr<float>(),query_valid.data_ptr<std::uint8_t>(),
      query_contribution_lengths.data_ptr<std::int64_t>());
  std::size_t scan_bytes = contribution_scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      contribution_scan_workspace.data_ptr(),scan_bytes,
      query_contribution_lengths.data_ptr<std::int64_t>(),
      query_contribution_begins.data_ptr<std::int64_t>(),query_capacity,stream);
  finish_avc_moment_query_scan_kernel<<<1,1,0,stream>>>(
      query_contribution_lengths.data_ptr<std::int64_t>(),query_capacity,
      contribution_unique_rows.numel(),
      query_contribution_begins.data_ptr<std::int64_t>(),
      contribution_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  constexpr int kContributionScatterThreads = 128;
  constexpr int kContributionWarps = kContributionScatterThreads / 32;
  scatter_avc_moment_contributions_kernel<<<
      static_cast<unsigned>((query_capacity + kContributionWarps - 1) /
          kContributionWarps),
      kContributionScatterThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),
      document_packet_ids.data_ptr<std::int64_t>(),
      query_document_ids.data_ptr<std::int64_t>(),
      query_bounds.data_ptr<std::int32_t>(),query_valid.data_ptr<std::uint8_t>(),
      query_contribution_begins.data_ptr<std::int64_t>(),
      query_contribution_lengths.data_ptr<std::int64_t>(),query_capacity,
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_query_ids.data_ptr<std::int64_t>(),
      contribution_unique_rows.numel(),
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      unique_count.data_ptr<std::int64_t>(),hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_keys.numel(),
      publish_topology.data_ptr<std::uint8_t>(),
      topology_macroblocks_per_packet,
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compile_avc_sample_demand_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& document_packet_ids,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_sample_requirements,
    const at::Tensor& processed_sample_requirements,
    const at::Tensor& unique_count,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& publish_topology,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& status) {
  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t initialize_capacity =
      std::max(unique_keys.numel(),hash_keys.numel());
  initialize_avc_sample_demand_kernel<<<
      static_cast<unsigned>((initialize_capacity + 255) / 256),256,0,stream>>>(
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),
      processed_sample_requirements.data_ptr<std::int32_t>(),
      unique_keys.numel(),hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_keys.numel(),
      unique_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  constexpr int kDemandThreads = 128;
  constexpr int kDemandWarps = kDemandThreads / 32;
  const std::int64_t query_capacity =
      work_group_ids.numel() * cells_per_brick * 4;
  compile_avc_sample_demand_kernel<<<
      static_cast<unsigned>((query_capacity + kDemandWarps - 1) /
          kDemandWarps),kDemandThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      document_packet_ids.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_group_ids.numel(),
      document_capacity,static_cast<int>(cells_per_brick),
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      unique_count.data_ptr<std::int64_t>(),hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_keys.numel(),
      publish_topology.data_ptr<std::uint8_t>(),
      topology_macroblocks_per_packet,status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_moment_query_scan_workspace_bytes_cuda(
    const at::Tensor& contribution_lengths) {
  TORCH_CHECK(
      contribution_lengths.is_cuda() &&
          contribution_lengths.scalar_type() == at::kLong,
      "AVC moment scan sizing requires CUDA int64 lengths");
  const auto guard = c10::cuda::CUDAGuard(contribution_lengths.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),contribution_lengths.numel(),stream);
  return static_cast<std::int64_t>(bytes);
}

void resolve_avc_moment_queries_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_program_rows,
    const at::Tensor& status) {
  const auto guard = c10::cuda::CUDAGuard(unique_program_rows.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  finalize_avc_query_program_rows_kernel<<<
      static_cast<unsigned>((unique_program_rows.numel() + 255) / 256),
      256,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),unique_program_rows.numel(),
      unique_program_rows.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_moment_query_scan_workspace_bytes(Tensor contribution_lengths) "
      "-> int");
  library.def(
      "compile_avc_moment_demand_out(Tensor image_sizes, Tensor levels, "
      "Tensor document_packet_ids, Tensor active_document_count, "
      "Tensor active_scale_count, Tensor work_group_ids, "
      "Tensor work_local_units, int document_capacity, int cells_per_brick, "
      "Tensor(a!) query_document_ids, Tensor(b!) query_work_ids, "
      "Tensor(c!) query_cells, Tensor(d!) query_quadrants, "
      "Tensor(e!) query_bounds, Tensor(f!) query_normalization_spans, "
      "Tensor(g!) query_valid, Tensor(h!) query_contribution_begins, "
      "Tensor(i!) query_contribution_lengths, "
      "Tensor(j!) contribution_unique_rows, "
      "Tensor(k!) contribution_query_ids, Tensor(l!) contribution_count, "
      "Tensor contribution_scan_workspace, "
      "Tensor(m!) unique_keys, Tensor(n!) unique_program_rows, "
      "Tensor(o!) unique_sample_requirements, "
      "Tensor(p!) processed_sample_requirements, Tensor(q!) unique_count, "
      "Tensor(r!) hash_keys, Tensor(s!) hash_rows, Tensor publish_topology, "
      "int topology_macroblocks_per_packet, Tensor(t!) status) -> ()");
  library.def(
      "compile_avc_sample_demand_out(Tensor image_sizes, Tensor levels, "
      "Tensor document_packet_ids, Tensor active_document_count, "
      "Tensor active_scale_count, Tensor work_group_ids, "
      "Tensor work_local_units, int document_capacity, int cells_per_brick, "
      "Tensor(a!) unique_keys, Tensor(b!) unique_program_rows, "
      "Tensor(c!) unique_sample_requirements, "
      "Tensor(d!) processed_sample_requirements, Tensor(e!) unique_count, "
      "Tensor(f!) hash_keys, Tensor(g!) hash_rows, Tensor publish_topology, "
      "int topology_macroblocks_per_packet, Tensor(h!) status) -> ()");
  library.def(
      "resolve_avc_moment_queries_out(Tensor unique_count, "
      "Tensor unique_program_rows, Tensor(a!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_moment_query_scan_workspace_bytes",
      &attn_demo::video::avc_moment_query_scan_workspace_bytes_cuda);
  library.impl(
      "compile_avc_moment_demand_out",
      &attn_demo::video::compile_avc_moment_demand_cuda_out);
  library.impl(
      "compile_avc_sample_demand_out",
      &attn_demo::video::compile_avc_sample_demand_cuda_out);
  library.impl(
      "resolve_avc_moment_queries_out",
      &attn_demo::video::resolve_avc_moment_queries_cuda_out);
}
