#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>

namespace {

uint64_t mix64(uint64_t value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL);
  value = ((value ^ (value >> 27)) * 0x94D049BB133111EBULL);
  return value ^ (value >> 31);
}

uint64_t draw(uint64_t identity, uint64_t seed, uint64_t stream) {
  return mix64(identity ^ seed ^ (stream * 0xD1B54A32D192ED03ULL));
}

void select_and_gather(
    const at::Tensor& mirror_bytes,
    const at::Tensor& rewrite_bytes,
    const at::Tensor& mirror_spans,
    const at::Tensor& rewrite_spans,
    const at::Tensor& mirror_identities,
    const at::Tensor& rewrite_identities,
    const at::Tensor& rewrite_variants_source,
    const at::Tensor& rewrite_depths_source,
    const at::Tensor& sample_ids,
    const at::Tensor& kind_ids,
    int64_t text_kind,
    int64_t sampling_seed,
    at::Tensor& output_bytes,
    at::Tensor& output_offsets,
    at::Tensor& family_ids,
    at::Tensor& family_indices,
    at::Tensor& rewrite_variants,
    at::Tensor& rewrite_depths,
    at::Tensor& content_identities,
    at::Tensor& required_bytes,
    at::Tensor& capacity_overflow) {
  const int64_t documents = sample_ids.numel();
  const auto* identities = sample_ids.const_data_ptr<int64_t>();
  const auto* kinds = kind_ids.const_data_ptr<int64_t>();
  const auto* mirror_ranges = mirror_spans.const_data_ptr<int64_t>();
  const auto* rewrite_ranges = rewrite_spans.const_data_ptr<int64_t>();
  auto* offsets = output_offsets.mutable_data_ptr<int64_t>();
  auto* families = family_ids.mutable_data_ptr<int64_t>();
  auto* indices = family_indices.mutable_data_ptr<int64_t>();
  auto* variants = rewrite_variants.mutable_data_ptr<int32_t>();
  auto* depths = rewrite_depths.mutable_data_ptr<int32_t>();

  offsets[0] = 0;
  for (int64_t document = 0; document < documents; ++document) {
    if (kinds[document] != text_kind) {
      families[document] = 0;
      indices[document] = 0;
      offsets[document + 1] = offsets[document];
      continue;
    }
    const uint64_t identity = static_cast<uint64_t>(identities[document]);
    const int64_t family = draw(identity, sampling_seed, 0) & 1;
    const int64_t count = family == 0 ? mirror_spans.size(0) : rewrite_spans.size(0);
    const int64_t index = draw(identity, sampling_seed, 1) % count;
    const int64_t* ranges = family == 0 ? mirror_ranges : rewrite_ranges;
    const int64_t start = ranges[index * 2];
    const int64_t stop = ranges[index * 2 + 1];
    families[document] = family;
    indices[document] = index;
    offsets[document + 1] = offsets[document] + stop - start;
  }

  const int64_t required = offsets[documents];
  required_bytes.mutable_data_ptr<int64_t>()[0] = required;
  const bool overflow = required > output_bytes.numel();
  capacity_overflow.mutable_data_ptr<bool>()[0] = overflow;
  if (overflow) {
    return;
  }

  const auto* mirror = mirror_bytes.const_data_ptr<uint8_t>();
  const auto* rewrites = rewrite_bytes.const_data_ptr<uint8_t>();
  const auto* mirror_ids = mirror_identities.const_data_ptr<uint8_t>();
  const auto* rewrite_ids = rewrite_identities.const_data_ptr<uint8_t>();
  const auto* source_variants = rewrite_variants_source.const_data_ptr<int32_t>();
  const auto* source_depths = rewrite_depths_source.const_data_ptr<int32_t>();
  auto* target = output_bytes.mutable_data_ptr<uint8_t>();
  auto* target_ids = content_identities.mutable_data_ptr<uint8_t>();

  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) {
        variants[document] = -1;
        depths[document] = -1;
        std::memset(target_ids + document * 32, 0, 32);
        continue;
      }
      const int64_t family = families[document];
      const int64_t index = indices[document];
      const int64_t* ranges = family == 0 ? mirror_ranges : rewrite_ranges;
      const int64_t start = ranges[index * 2];
      const int64_t stop = ranges[index * 2 + 1];
      const uint8_t* source = family == 0 ? mirror : rewrites;
      std::memcpy(target + offsets[document], source + start, stop - start);
      variants[document] = family == 0 ? -1 : source_variants[index];
      depths[document] = family == 0 ? -1 : source_depths[index];
      const uint8_t* source_id = family == 0
          ? mirror_ids + index * 32
          : rewrite_ids + index * 32;
      std::memcpy(target_ids + document * 32, source_id, 32);
    }
  });
}

}  // namespace

TORCH_LIBRARY(attn_demo_tinystories, library) {
  library.def("select_and_gather(Tensor mirror_bytes, Tensor rewrite_bytes, Tensor mirror_spans, Tensor rewrite_spans, Tensor mirror_identities, Tensor rewrite_identities, Tensor rewrite_variants_source, Tensor rewrite_depths_source, Tensor sample_ids, Tensor kind_ids, int text_kind, int sampling_seed, Tensor(a!) output_bytes, Tensor(b!) output_offsets, Tensor(c!) family_ids, Tensor(d!) family_indices, Tensor(e!) rewrite_variants, Tensor(f!) rewrite_depths, Tensor(g!) content_identities, Tensor(h!) required_bytes, Tensor(i!) capacity_overflow) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_tinystories, CPU, library) {
  library.impl("select_and_gather", select_and_gather);
}
