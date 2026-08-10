#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <torch/library.h>

#include <cstdint>
#include <cmath>
#include <vector>

namespace {

uint64_t stream_seed(uint64_t base, uint64_t sample, uint64_t stream) {
  uint64_t value = base
      + 0x9E3779B97F4A7C15ULL * (sample + 1ULL)
      + 0xD1B54A32D192ED03ULL * (stream + 1ULL);
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
  return (value ^ (value >> 31)) & ((1ULL << 63) - 1ULL);
}

void draw_one(at::Tensor row, int64_t sheet_count, uint64_t seed) {
  auto generator = at::detail::createCPUGenerator(seed);
  auto sheet = row.narrow(0, 0, 1);
  auto quaternion = row.narrow(0, 1, 4);
  auto offset = row.narrow(0, 5, 1);
  auto angle = row.narrow(0, 6, 1);
  auto scale = row.narrow(0, 7, 2);
  auto shear = row.narrow(0, 9, 1);
  auto translation = row.narrow(0, 10, 2);
  auto colors = row.narrow(0, 12, 12);
  auto phase = row.narrow(0, 24, 1);
  auto frequency = row.narrow(0, 25, 2);
  at::randint_out(sheet, sheet_count, {1}, generator);
  at::randn_out(quaternion, {4}, generator);
  at::rand_out(offset, {1}, generator).mul_(0.5).sub_(0.25);
  at::rand_out(angle, {1}, generator).mul_(2.0 * M_PI);
  at::rand_out(scale, {2}, generator).mul_(0.9).sub_(0.45).exp_();
  at::rand_out(shear, {1}, generator).mul_(0.5).sub_(0.25);
  at::rand_out(translation, {2}, generator).mul_(0.7).sub_(0.35);
  at::rand_out(colors, {12}, generator);
  at::rand_out(phase, {1}, generator).mul_(2.0 * M_PI);
  at::randn_out(frequency, {2}, generator);
}

void dragon_draw_params_out(
    const at::Tensor& sample_ids,
    const at::Tensor& kind_ids,
    int64_t dragon_kind,
    int64_t sheet_count,
    int64_t sampling_seed,
    at::Tensor& output) {
  TORCH_CHECK(sample_ids.device().is_cpu(), "sample_ids must be CPU-resident");
  TORCH_CHECK(sample_ids.scalar_type() == at::kLong, "sample_ids must be int64");
  TORCH_CHECK(sample_ids.dim() == 1, "sample_ids must be one-dimensional");
  TORCH_CHECK(sample_ids.is_contiguous(), "sample_ids must be contiguous");
  const auto* values = sample_ids.const_data_ptr<int64_t>();
  const auto* kinds = kind_ids.const_data_ptr<int64_t>();
  for (int64_t index = 0; index < sample_ids.numel(); ++index) {
    if (kinds[index] != dragon_kind) continue;
    draw_one(
        output[index],
        sheet_count,
        stream_seed(
            static_cast<uint64_t>(sampling_seed),
            static_cast<uint64_t>(values[index]),
            1ULL));
  }
}

}  // namespace

TORCH_LIBRARY(attn_demo_dragon, library) {
  library.def(
      "draw_params_out(Tensor sample_ids, Tensor kind_ids, int dragon_kind, "
      "int sheet_count, int sampling_seed, "
      "Tensor(a!) output) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_dragon, CPU, library) {
  library.impl("draw_params_out", dragon_draw_params_out);
}
