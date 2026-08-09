#include <ATen/ATen.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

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

std::tuple<at::Tensor, at::Tensor> open_dyadic_geometry(
    const at::Tensor& sample_ids,
    int64_t sampling_seed,
    int64_t maximum_scale_count,
    int64_t target_coarsest_dimension,
    int64_t minimum_levels,
    double minimum_aspect_ratio,
    double maximum_aspect_ratio,
    double depth_step_probability) {
  TORCH_CHECK(sample_ids.device().is_cpu(), "sample_ids must be CPU-resident");
  TORCH_CHECK(sample_ids.scalar_type() == at::kLong, "sample_ids must be int64");
  TORCH_CHECK(sample_ids.dim() == 1, "sample_ids must be one-dimensional");
  auto identities = sample_ids.contiguous();
  const auto* values = identities.const_data_ptr<int64_t>();
  auto options = at::TensorOptions()
      .dtype(at::kLong).device(at::kCPU).pinned_memory(true);
  auto sizes = at::empty({identities.numel(), 2}, options);
  auto levels = at::empty({identities.numel()}, options);
  auto* size_values = sizes.mutable_data_ptr<int64_t>();
  auto* level_values = levels.mutable_data_ptr<int64_t>();
  const auto threshold = static_cast<uint64_t>(
      depth_step_probability * std::ldexp(1.0, 64));
  const auto maximum_levels = maximum_scale_count - 1;
  for (int64_t index = 0; index < identities.numel(); ++index) {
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
    if (aspect >= 1.0) {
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
  return {sizes, levels};
}

}  // namespace

TORCH_LIBRARY(attn_demo_source_sampling, library) {
  library.def(
      "open_dyadic_geometry(Tensor sample_ids, int sampling_seed, "
      "int maximum_scale_count, int target_coarsest_dimension, "
      "int minimum_levels, float minimum_aspect_ratio, "
      "float maximum_aspect_ratio, float depth_step_probability) "
      "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(attn_demo_source_sampling, CPU, library) {
  library.impl("open_dyadic_geometry", open_dyadic_geometry);
}
