#pragma once

#include <cstdint>

namespace attn_demo::video {

struct AvcSparseBrickChild {
  std::int64_t document;
  std::int64_t scale;
  std::int64_t work;
  int cell;
  int quadrant;
  int bounds[4];
  float normalization_span;
  bool valid;
};

__device__ inline void avc_inverse_compact_rectangular_morton(
    std::int64_t rank,
    std::int64_t height,
    std::int64_t width,
    std::int64_t* row,
    std::int64_t* column) {
  std::int64_t output_row = 0;
  std::int64_t output_column = 0;
  std::int64_t remaining = rank;
#pragma unroll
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

__device__ inline AvcSparseBrickChild avc_sparse_brick_child_from_group(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    std::int64_t document_capacity,
    int cells_per_brick,
    std::int64_t work,
    std::int64_t group,
    std::int64_t local_unit,
    int local_child) {
  AvcSparseBrickChild output{};
  output.document = -1;
  output.scale = -1;
  output.work = work;
  output.cell = local_child >> 2;
  output.quadrant = local_child & 3;
  output.normalization_span = 1.0f;
  output.valid = false;
  if (work < 0 || output.cell < 0 || output.cell >= cells_per_brick) {
    return output;
  }
  const std::int64_t scale = group / document_capacity;
  const std::int64_t document = group - scale * document_capacity;
  output.document = document;
  output.scale = scale;
  if (document < 0 || document >= *active_document_count ||
      scale < 1 || scale >= *active_scale_count ||
      scale > levels[document]) {
    return output;
  }
  const std::int64_t level = levels[document];
  const std::int64_t height = image_sizes[document * 2];
  const std::int64_t width = image_sizes[document * 2 + 1];
  const std::int64_t exponent =
      scale <= 1 ? level : level - scale + 1;
  const std::int64_t span =
      std::int64_t{1} << (exponent > 0 ? exponent : 0);
  const std::int64_t plane_height = (height + span - 1) / span;
  const std::int64_t plane_width = (width + span - 1) / span;
  const std::int64_t local_cell =
      local_unit * cells_per_brick + output.cell;
  if (local_cell < 0 || local_cell >= plane_height * plane_width) {
    return output;
  }
  std::int64_t coefficient_row = 0;
  std::int64_t coefficient_column = 0;
  avc_inverse_compact_rectangular_morton(
      local_cell,plane_height,plane_width,
      &coefficient_row,&coefficient_column);
  const std::int64_t half = span >> 1;
  const std::int64_t row0 =
      coefficient_row * span + (output.quadrant >> 1) * half;
  const std::int64_t column0 =
      coefficient_column * span + (output.quadrant & 1) * half;
  const std::int64_t row1 = min(row0 + half,height);
  const std::int64_t column1 = min(column0 + half,width);
  output.bounds[0] = static_cast<int>(row0);
  output.bounds[1] = static_cast<int>(column0);
  output.bounds[2] = static_cast<int>(row1);
  output.bounds[3] = static_cast<int>(column1);
  output.normalization_span = static_cast<float>(span);
  output.valid = row0 < row1 && column0 < column1;
  return output;
}

__device__ inline AvcSparseBrickChild avc_sparse_brick_child(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    std::int64_t work,
    int local_child) {
  if (work < 0 || work >= work_capacity) return AvcSparseBrickChild{};
  return avc_sparse_brick_child_from_group(
      image_sizes,levels,active_document_count,active_scale_count,
      document_capacity,cells_per_brick,work,work_group_ids[work],
      work_local_units[work],local_child);
}

__device__ inline std::int64_t avc_sparse_brick_child_macroblock_count(
    const AvcSparseBrickChild& child) {
  if (!child.valid) return 0;
  return static_cast<std::int64_t>(
      ((child.bounds[2] + 15) >> 4) - (child.bounds[0] >> 4)) *
      (((child.bounds[3] + 15) >> 4) - (child.bounds[1] >> 4));
}

}  // namespace attn_demo::video
