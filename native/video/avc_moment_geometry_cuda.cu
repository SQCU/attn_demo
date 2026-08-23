#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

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

__global__ void initialize_avc_moment_geometry_kernel(
    std::uint8_t* query_valid,
    std::int64_t* query_contribution_begins,
    std::int64_t* query_contribution_lengths,
    std::int64_t query_capacity,
    std::int64_t* contribution_count,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *contribution_count = 0;
    *status = 0;
  }
  if (row < query_capacity) {
    query_valid[row] = 0;
    query_contribution_begins[row] = 0;
    query_contribution_lengths[row] = 0;
  }
  if (row == query_capacity) query_contribution_begins[row] = 0;
}

__global__ void compile_avc_moment_geometry_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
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
    std::uint8_t* query_valid) {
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
    live = document >= 0 && document < *active_document_count &&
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
      std::int64_t coefficient_row = 0;
      std::int64_t coefficient_column = 0;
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

void compile_avc_moment_geometry_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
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
    const at::Tensor& contribution_count,
    const at::Tensor& status) {
  const std::int64_t query_capacity = query_document_ids.numel();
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
          work_group_ids.is_cuda() && work_group_ids.scalar_type() == at::kLong &&
          work_local_units.is_cuda() &&
          work_local_units.scalar_type() == at::kLong &&
          work_group_ids.numel() == work_local_units.numel() &&
          cells_per_brick > 0 && document_capacity > 0,
      "AVC moment geometry input relation is invalid");
  TORCH_CHECK(
      query_document_ids.is_cuda() &&
          query_document_ids.scalar_type() == at::kLong &&
          query_capacity >= work_group_ids.numel() * cells_per_brick * 4 &&
          query_work_ids.is_cuda() && query_work_ids.scalar_type() == at::kLong &&
          query_work_ids.numel() == query_capacity &&
          query_cells.is_cuda() && query_cells.scalar_type() == at::kInt &&
          query_cells.numel() == query_capacity &&
          query_quadrants.is_cuda() && query_quadrants.scalar_type() == at::kInt &&
          query_quadrants.numel() == query_capacity &&
          query_bounds.is_cuda() && query_bounds.scalar_type() == at::kInt &&
          query_bounds.dim() == 2 &&
          query_bounds.size(0) == query_capacity &&
          query_bounds.size(1) == 4 &&
          query_normalization_spans.is_cuda() &&
          query_normalization_spans.scalar_type() == at::kFloat &&
          query_normalization_spans.numel() == query_capacity &&
          query_valid.is_cuda() && query_valid.scalar_type() == at::kByte &&
          query_valid.numel() == query_capacity &&
          query_contribution_begins.is_cuda() &&
          query_contribution_begins.scalar_type() == at::kLong &&
          query_contribution_begins.numel() == query_capacity + 1 &&
          query_contribution_lengths.is_cuda() &&
          query_contribution_lengths.scalar_type() == at::kLong &&
          query_contribution_lengths.numel() == query_capacity &&
          contribution_count.is_cuda() && contribution_count.numel() == 1 &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC moment geometry output relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  initialize_avc_moment_geometry_kernel<<<
      static_cast<unsigned>((query_capacity + 1 + 255) / 256),256,0,stream>>>(
      query_valid.data_ptr<std::uint8_t>(),
      query_contribution_begins.data_ptr<std::int64_t>(),
      query_contribution_lengths.data_ptr<std::int64_t>(),query_capacity,
      contribution_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  compile_avc_moment_geometry_kernel<<<
      static_cast<unsigned>((query_capacity + kQueryCompileThreads - 1) /
          kQueryCompileThreads),kQueryCompileThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),work_group_ids.numel(),
      document_capacity,static_cast<int>(cells_per_brick),query_capacity,
      query_document_ids.data_ptr<std::int64_t>(),
      query_work_ids.data_ptr<std::int64_t>(),query_cells.data_ptr<std::int32_t>(),
      query_quadrants.data_ptr<std::int32_t>(),query_bounds.data_ptr<std::int32_t>(),
      query_normalization_spans.data_ptr<float>(),query_valid.data_ptr<std::uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
      "compile_avc_moment_geometry_out(Tensor image_sizes, Tensor levels, "
      "Tensor active_document_count, Tensor active_scale_count, "
      "Tensor work_group_ids, Tensor work_local_units, "
      "int document_capacity, int cells_per_brick, "
      "Tensor(a!) query_document_ids, Tensor(b!) query_work_ids, "
      "Tensor(c!) query_cells, Tensor(d!) query_quadrants, "
      "Tensor(e!) query_bounds, Tensor(f!) query_normalization_spans, "
      "Tensor(g!) query_valid, Tensor(h!) query_contribution_begins, "
      "Tensor(i!) query_contribution_lengths, "
      "Tensor(j!) contribution_count, Tensor(k!) status) -> ()");
  library.def(
      "resolve_avc_moment_queries_out(Tensor unique_count, "
      "Tensor unique_program_rows, Tensor(a!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_moment_geometry_out",
      &attn_demo::video::compile_avc_moment_geometry_cuda_out);
  library.impl(
      "resolve_avc_moment_queries_out",
      &attn_demo::video::resolve_avc_moment_queries_cuda_out);
}
