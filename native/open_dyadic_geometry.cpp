#include <ATen/ATen.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

uint64_t mix64(uint64_t value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL);
  value = ((value ^ (value >> 27)) * 0x94D049BB133111EBULL);
  return value ^ (value >> 31);
}

uint64_t geometry_draw(uint64_t identity, uint64_t seed, uint64_t stream) {
  return mix64(identity ^ seed ^ (stream * 0xD1B54A32D192ED03ULL));
}

void open_dyadic_geometry_by_kind_out(
    const at::Tensor& sample_ids,
    const at::Tensor& kind_ids,
    const at::Tensor& integer_parameters,
    const at::Tensor& float_parameters,
    int64_t maximum_scale_count,
    at::Tensor& sizes,
    at::Tensor& levels) {
  TORCH_CHECK(sample_ids.device().is_cpu(), "sample_ids must be CPU-resident");
  TORCH_CHECK(sample_ids.scalar_type() == at::kLong, "sample_ids must be int64");
  TORCH_CHECK(sample_ids.dim() == 1, "sample_ids must be one-dimensional");
  TORCH_CHECK(sample_ids.is_contiguous(), "sample_ids must be contiguous");
  TORCH_CHECK(kind_ids.is_contiguous(), "kind_ids must be contiguous");
  TORCH_CHECK(integer_parameters.is_contiguous(), "integer parameters must be contiguous");
  TORCH_CHECK(float_parameters.is_contiguous(), "float parameters must be contiguous");
  const auto* values = sample_ids.const_data_ptr<int64_t>();
  const auto* kinds = kind_ids.const_data_ptr<int64_t>();
  const auto* integers = integer_parameters.const_data_ptr<int64_t>();
  const auto* floats = float_parameters.const_data_ptr<double>();
  auto* size_values = sizes.mutable_data_ptr<int64_t>();
  auto* level_values = levels.mutable_data_ptr<int64_t>();
  const auto maximum_levels = maximum_scale_count - 1;
  int64_t required_minimum_levels = 0;
  for (int64_t kind = 0; kind < integer_parameters.size(0); ++kind) {
    required_minimum_levels = std::max(
        required_minimum_levels,
        integers[kind * 4 + 2]);
  }
  TORCH_CHECK(
      maximum_levels >= required_minimum_levels,
      "the active scale frontier is below the source minimum");
  for (int64_t index = 0; index < sample_ids.numel(); ++index) {
    const int64_t kind = kinds[index];
    const int64_t sampling_seed = integers[kind * 4];
    const int64_t target_coarsest_dimension = integers[kind * 4 + 1];
    const int64_t minimum_levels = integers[kind * 4 + 2];
    const int64_t aspect_mode = integers[kind * 4 + 3];
    const double minimum_aspect_ratio = floats[kind * 3];
    const double maximum_aspect_ratio = floats[kind * 3 + 1];
    const double depth_step_probability = floats[kind * 3 + 2];
    const auto threshold = static_cast<uint64_t>(
        depth_step_probability * std::ldexp(1.0, 64));
    const auto identity = static_cast<uint64_t>(values[index]);
    int64_t steps = 0;
    while (geometry_draw(identity, sampling_seed, steps) < threshold) {
      ++steps;
    }
    const auto level = std::max(minimum_levels, maximum_levels - steps);
    const double aspect_draw = static_cast<double>(
        geometry_draw(identity, sampling_seed, steps + 1))
        / std::ldexp(1.0, 64);
    const double log_aspect = std::log(minimum_aspect_ratio)
        + aspect_draw
        * std::log(maximum_aspect_ratio / minimum_aspect_ratio);
    const double aspect = std::exp(log_aspect);
    int64_t root_height;
    int64_t root_width;
    if (aspect_mode == 1) {
      // constant_budget: roots stay within the D-per-side arena that
      // sizes the root ordinal stride and the Morton bit budget; the
      // aspect-induced area loss is compensated with bonus depth
      // (one extra level per factor-of-four area deficit, rounded),
      // clamped to the configured maximum level.
      const double symmetric_aspect = aspect >= 1.0 ? aspect : 1.0 / aspect;
      const auto level_bonus = static_cast<int64_t>(
          std::nearbyint(std::log2(symmetric_aspect) / 2.0));
      if (aspect >= 1.0) {
        root_width = target_coarsest_dimension;
        root_height = std::max<int64_t>(
            1, std::nearbyint(target_coarsest_dimension / aspect));
      } else {
        root_height = target_coarsest_dimension;
        root_width = std::max<int64_t>(
            1, std::nearbyint(target_coarsest_dimension * aspect));
      }
      level_values[index] = std::min(
          maximum_levels, level + level_bonus);
      size_values[index * 2] = root_height << level_values[index];
      size_values[index * 2 + 1] = root_width << level_values[index];
      continue;
    } else if (aspect >= 1.0) {
      // constant_long_side: the long side holds the target dimension.
      root_width = target_coarsest_dimension;
      root_height = std::max<int64_t>(
          1, std::nearbyint(target_coarsest_dimension / aspect));
    } else {
      root_height = target_coarsest_dimension;
      root_width = std::max<int64_t>(
          1, std::nearbyint(target_coarsest_dimension * aspect));
    }
    level_values[index] = level;
    size_values[index * 2] = root_height << level;
    size_values[index * 2 + 1] = root_width << level;
  }
}

void assign_source_identities_out(
    const at::Tensor& sample_ids,
    const at::Tensor& member_kind_ids,
    const at::Tensor& member_weights,
    int64_t assignment_seed,
    bool mixture,
    at::Tensor& output_kind_ids,
    at::Tensor& member_local_ids) {
  const auto* identities = sample_ids.const_data_ptr<int64_t>();
  const auto* kind_ids = member_kind_ids.const_data_ptr<int64_t>();
  const auto* weights = member_weights.const_data_ptr<int64_t>();
  int64_t total_weight = 0;
  for (int64_t member = 0; member < member_weights.numel(); ++member) {
    total_weight += weights[member];
  }
  auto* output_kinds = output_kind_ids.mutable_data_ptr<int64_t>();
  auto* local_ids = member_local_ids.mutable_data_ptr<int64_t>();
  for (int64_t document = 0; document < sample_ids.numel(); ++document) {
    if (!mixture) {
      output_kinds[document] = kind_ids[0];
      local_ids[document] = identities[document];
      continue;
    }
    const uint64_t key = mix64(
        static_cast<uint64_t>(identities[document])
        ^ static_cast<uint64_t>(assignment_seed));
    const uint64_t cycle = key / static_cast<uint64_t>(total_weight);
    const int64_t slot = key % static_cast<uint64_t>(total_weight);
    int64_t member_start = 0;
    for (int64_t member = 0; member < member_weights.numel(); ++member) {
      const int64_t member_stop = member_start + weights[member];
      if (slot < member_stop) {
        output_kinds[document] = kind_ids[member];
        local_ids[document] = static_cast<int64_t>(
            cycle * static_cast<uint64_t>(weights[member])
            + static_cast<uint64_t>(slot - member_start));
        break;
      }
      member_start = member_stop;
    }
  }
}

}  // namespace

TORCH_LIBRARY(attn_demo_source_sampling, library) {
  library.def(
      "open_dyadic_geometry_by_kind_out(Tensor sample_ids, Tensor kind_ids, "
      "Tensor integer_parameters, Tensor float_parameters, "
      "int maximum_scale_count, Tensor(a!) sizes, Tensor(b!) levels) -> ()");
  library.def(
      "assign_source_identities_out(Tensor sample_ids, Tensor member_kind_ids, "
      "Tensor member_weights, int assignment_seed, bool mixture, "
      "Tensor(a!) output_kind_ids, Tensor(b!) member_local_ids) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_source_sampling, CPU, library) {
  library.impl("open_dyadic_geometry_by_kind_out", open_dyadic_geometry_by_kind_out);
  library.impl("assign_source_identities_out", assign_source_identities_out);
}
