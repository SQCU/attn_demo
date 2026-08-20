#include "avc_program_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kQueryThreads = 128;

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
    std::int64_t unique_capacity,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::uint8_t* query_valid,
    std::int64_t* query_contribution_begins,
    std::int32_t* query_contribution_lengths,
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

__device__ inline std::int64_t insert_avc_query_key(
    std::int64_t key,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int32_t* status) {
  const std::uint64_t mask = static_cast<std::uint64_t>(hash_capacity - 1);
  std::uint64_t slot =
      avc_sparse_demand_hash(static_cast<std::uint64_t>(key)) & mask;
  for (std::int64_t probe = 0; probe < hash_capacity; ++probe) {
    const auto prior = atomicCAS(
        reinterpret_cast<unsigned long long*>(hash_keys + slot),
        static_cast<unsigned long long>(kAvcSparseDemandEmptyKey),
        static_cast<unsigned long long>(key));
    const std::int64_t prior_key = static_cast<std::int64_t>(prior);
    if (prior_key == kAvcSparseDemandEmptyKey) {
      const std::int64_t row = atomicAdd(
          reinterpret_cast<unsigned long long*>(unique_count),1ull);
      if (row >= unique_capacity) {
        atomicExch(status,2);
        hash_rows[slot] = -2;
        return -1;
      }
      unique_keys[row] = key;
      __threadfence();
      hash_rows[slot] = row;
      return row;
    }
    if (prior_key == key) {
      std::int64_t row;
      do {
        row = *reinterpret_cast<volatile std::int64_t*>(hash_rows + slot);
      } while (row == -1);
      return row >= 0 ? row : -1;
    }
    slot = (slot + 1) & mask;
  }
  atomicExch(status,3);
  return -1;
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
    std::int64_t* query_contribution_begins,
    std::int32_t* query_contribution_lengths,
    std::int64_t* contribution_unique_rows,
    std::int64_t contribution_capacity,
    std::int64_t* contribution_count,
    std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int32_t* status) {
  const std::int64_t query = blockIdx.x;
  const int thread = threadIdx.x;
  if (query >= query_capacity) return;
  const int queries_per_work = cells_per_brick * 4;
  const std::int64_t work = query / queries_per_work;
  const int within = static_cast<int>(query - work * queries_per_work);
  const int cell = within >> 2;
  const int quadrant = within & 3;
  __shared__ std::int64_t contribution_begin;
  __shared__ std::int64_t macroblock_count;
  __shared__ std::int64_t packet;
  __shared__ std::int64_t macroblock_column_begin;
  __shared__ std::int64_t macroblock_column_count;
  __shared__ std::int64_t macroblock_row_begin;
  __shared__ std::int64_t macroblock_width;
  if (thread == 0) {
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
    const std::int64_t begin = count == 0 ? 0 : atomicAdd(
        reinterpret_cast<unsigned long long*>(contribution_count),
        static_cast<unsigned long long>(count));
    query_contribution_begins[query] = begin;
    query_contribution_lengths[query] = static_cast<std::int32_t>(count);
    if (begin + count > contribution_capacity) atomicExch(status,1);
    contribution_begin = begin;
    macroblock_count = count;
    packet = live ? document_packet_ids[document] : 0;
    macroblock_column_begin = column_begin;
    macroblock_column_count = column_count;
    macroblock_row_begin = row_begin;
    macroblock_width = (width + 15) >> 4;
  }
  __syncthreads();
  for (std::int64_t local = thread;
       local < macroblock_count;
       local += blockDim.x) {
    const std::int64_t row =
        macroblock_row_begin + local / macroblock_column_count;
    const std::int64_t column =
        macroblock_column_begin + local % macroblock_column_count;
    const std::int64_t address = row * macroblock_width + column;
    const std::int64_t key = (packet << 32) | (address & 0xffffffffll);
    const std::int64_t unique = insert_avc_query_key(
        key,hash_keys,hash_rows,hash_capacity,
        unique_keys,unique_count,unique_capacity,status);
    const std::int64_t target = contribution_begin + local;
    if (target < contribution_capacity) {
      contribution_unique_rows[target] = unique;
    }
  }
}

__global__ void resolve_avc_query_program_rows_kernel(
    const std::int64_t* unique_keys,
    const std::int64_t* unique_count,
    std::int64_t unique_capacity,
    const std::uint64_t* sorted_macroblock_keys,
    const std::int64_t* sorted_macroblock_rows,
    std::int64_t macroblock_capacity,
    const AvcMacroblockProgramRow* macroblocks,
    std::int64_t* unique_program_rows,
    std::int32_t* status) {
  const std::int64_t unique =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (unique >= unique_capacity || unique >= *unique_count) return;
  const std::uint64_t key = static_cast<std::uint64_t>(unique_keys[unique]);
  std::int64_t lower = 0;
  std::int64_t upper = macroblock_capacity;
  while (lower < upper) {
    const std::int64_t middle = lower + ((upper - lower) >> 1);
    if (sorted_macroblock_keys[middle] <= key) lower = middle + 1;
    else upper = middle;
  }
  if (lower == 0) {
    atomicExch(status,4);
    return;
  }
  const std::int64_t program_row = sorted_macroblock_rows[lower - 1];
  if (program_row < 0) {
    atomicExch(status,4);
    return;
  }
  const AvcMacroblockProgramRow value = macroblocks[program_row];
  const std::int64_t packet = static_cast<std::int64_t>(key >> 32);
  const std::int64_t address = static_cast<std::int64_t>(key & 0xffffffffull);
  const std::int64_t value_address = value.identity & 0xffffffffll;
  if (value.packet != packet || address < value_address ||
      address >= value_address + value.run_length) {
    atomicExch(status,4);
    return;
  }
  unique_program_rows[unique] = program_row;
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
    const at::Tensor& contribution_count,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_count,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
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
                  unique_keys.scalar_type() == at::kLong &&
                  unique_program_rows.scalar_type() == at::kLong,
              "AVC moment sparse identity carriers must be int64");
  TORCH_CHECK(hash_keys.scalar_type() == at::kLong &&
                  hash_rows.scalar_type() == at::kLong &&
                  hash_keys.numel() == hash_rows.numel() &&
                  (hash_keys.numel() & (hash_keys.numel() - 1)) == 0,
              "AVC moment query hash must have power-of-two capacity");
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
      unique_program_rows.data_ptr<std::int64_t>(),unique_keys.numel(),
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),query_valid.data_ptr<std::uint8_t>(),
      query_contribution_begins.data_ptr<std::int64_t>(),
      query_contribution_lengths.data_ptr<std::int32_t>(),query_capacity,
      contribution_count.data_ptr<std::int64_t>(),
      unique_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  compile_avc_moment_queries_kernel<<<
      static_cast<unsigned>(query_capacity),kQueryThreads,0,stream>>>(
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
      query_contribution_begins.data_ptr<std::int64_t>(),
      query_contribution_lengths.data_ptr<std::int32_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_unique_rows.numel(),contribution_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      unique_count.data_ptr<std::int64_t>(),hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_keys.numel(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void resolve_avc_moment_queries_cuda_out(
    const at::Tensor& unique_keys,
    const at::Tensor& unique_count,
    const at::Tensor& unique_program_rows,
    const at::Tensor& status,
    const at::Tensor& macroblock_keys,
    const at::Tensor& macroblock_rows,
    const at::Tensor& macroblocks) {
  TORCH_CHECK(macroblocks.scalar_type() == at::kByte &&
                  macroblocks.size(1) == sizeof(AvcMacroblockProgramRow) &&
                  macroblock_keys.scalar_type() == at::kLong &&
                  macroblock_rows.scalar_type() == at::kLong,
              "AVC moment query program index is invalid");
  const auto guard = c10::cuda::CUDAGuard(macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  resolve_avc_query_program_rows_kernel<<<
      static_cast<unsigned>((unique_keys.numel() + 255) / 256),256,0,stream>>>(
      unique_keys.data_ptr<std::int64_t>(),unique_count.data_ptr<std::int64_t>(),
      unique_keys.numel(),
      reinterpret_cast<const std::uint64_t*>(macroblock_keys.data_ptr<std::int64_t>()),
      macroblock_rows.data_ptr<std::int64_t>(),macroblock_keys.numel(),
      reinterpret_cast<const AvcMacroblockProgramRow*>(
          macroblocks.data_ptr<std::uint8_t>()),
      unique_program_rows.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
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
      "Tensor(j!) contribution_unique_rows, Tensor(k!) contribution_count, "
      "Tensor(l!) unique_keys, Tensor(m!) unique_program_rows, "
      "Tensor(n!) unique_count, Tensor(o!) hash_keys, Tensor(p!) hash_rows, "
      "Tensor(q!) status) -> ()");
  library.def(
      "resolve_avc_moment_queries_out(Tensor unique_keys, "
      "Tensor unique_count, Tensor(a!) unique_program_rows, "
      "Tensor(b!) status, Tensor macroblock_keys, Tensor macroblock_rows, "
      "Tensor macroblocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_moment_demand_out",
      &attn_demo::video::compile_avc_moment_demand_cuda_out);
  library.impl(
      "resolve_avc_moment_queries_out",
      &attn_demo::video::resolve_avc_moment_queries_cuda_out);
}
