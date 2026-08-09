#include <ATen/ATen.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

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

std::string json_string(const uint8_t* begin, const uint8_t* end, int variant) {
  const std::string key = "\"text\"";
  const uint8_t* cursor = begin;
  for (int index = 0; index <= variant; ++index) {
    cursor = std::search(cursor, end, key.begin(), key.end());
    TORCH_CHECK(cursor != end, "rewrite record omits selected text variant");
    cursor += key.size();
  }
  while (cursor != end && *cursor != '"') ++cursor;
  TORCH_CHECK(cursor != end, "rewrite text has no JSON string");
  ++cursor;
  std::string result;
  bool escaped = false;
  for (; cursor != end; ++cursor) {
    const char value = static_cast<char>(*cursor);
    if (escaped) {
      switch (value) {
        case 'n': case 'r': case 't': result.push_back(' '); break;
        case '"': case '\\': case '/': result.push_back(value); break;
        default: result.push_back(' '); break;
      }
      escaped = false;
    } else if (value == '\\') {
      escaped = true;
    } else if (value == '"') {
      break;
    } else {
      result.push_back(value);
    }
  }
  return result;
}

std::string canonical_ascii(const uint8_t* begin, const uint8_t* end) {
  std::string result;
  result.reserve(end - begin);
  bool spacing = true;
  for (auto cursor = begin; cursor != end; ++cursor) {
    const uint8_t value = *cursor;
    const bool printable = value >= 32 && value < 127;
    const char output = printable ? static_cast<char>(value) : ' ';
    const bool space = output == ' ' || output == '\n' || output == '\t';
    if (space) {
      if (!spacing) result.push_back(' ');
    } else {
      result.push_back(output);
    }
    spacing = space;
  }
  while (!result.empty() && result.back() == ' ') result.pop_back();
  return result;
}

struct Glyph {
  int64_t document;
  int64_t font;
  int64_t code;
  float x;
  float baseline;
  float scale;
  int64_t top;
  int64_t left;
  int64_t bottom;
  int64_t right;
};

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor, at::Tensor>
packed_layout(
    const at::Tensor& bytes,
    const at::Tensor& offsets,
    const at::Tensor& ordered_document_ids,
    const at::Tensor& family_ids,
    const at::Tensor& rewrite_variants,
    const at::Tensor& sample_ids,
    const at::Tensor& image_sizes,
    const at::Tensor& advances,
    const at::Tensor& bounds,
    const at::Tensor& units_per_em,
    const at::Tensor& ascents,
    const at::Tensor& font_sizes,
    int64_t sampling_seed,
    double line_spacing_ratio,
    double margin_fraction,
    int64_t minimum_margin) {
  TORCH_CHECK(bytes.device().is_cpu() && bytes.scalar_type() == at::kByte,
              "packed text bytes must be CPU uint8");
  TORCH_CHECK(sample_ids.device().is_cpu() && sample_ids.scalar_type() == at::kLong,
              "sample ids must be CPU int64");
  const int64_t documents = sample_ids.numel();
  const auto* raw = bytes.const_data_ptr<uint8_t>();
  const auto* span_offsets = offsets.const_data_ptr<int64_t>();
  const auto* reordered = ordered_document_ids.const_data_ptr<int64_t>();
  const auto* families = family_ids.const_data_ptr<int64_t>();
  const auto* variants = rewrite_variants.const_data_ptr<int32_t>();
  const auto* identities = sample_ids.const_data_ptr<int64_t>();
  const auto* sizes = image_sizes.const_data_ptr<int64_t>();
  const auto* advance_values = advances.const_data_ptr<float>();
  const auto* bound_values = bounds.const_data_ptr<float>();
  const auto* unit_values = units_per_em.const_data_ptr<float>();
  const auto* ascent_values = ascents.const_data_ptr<float>();
  const auto* size_values = font_sizes.const_data_ptr<int64_t>();
  const int64_t font_count = advances.size(0);
  const int64_t font_size_count = font_sizes.numel();
  std::vector<Glyph> glyphs;
  std::vector<int64_t> style_values(documents * 5);

  for (int64_t packed_document = 0; packed_document < documents; ++packed_document) {
    const int64_t document = reordered[packed_document];
    const uint64_t identity = static_cast<uint64_t>(identities[document]);
    const int64_t font = draw(identity, sampling_seed, 3) % font_count;
    const int64_t font_size = size_values[
        draw(identity, sampling_seed, 4) % font_size_count];
    const int64_t height = sizes[document * 2];
    const int64_t width = sizes[document * 2 + 1];
    const int64_t margin = std::max<int64_t>(
        minimum_margin, std::llround(std::min(height, width) * margin_fraction));
    const int64_t line_height = std::max<int64_t>(
        font_size + 2, std::llround(font_size * line_spacing_ratio));
    const float scale = static_cast<float>(font_size) / unit_values[font];
    const float baseline_offset = ascent_values[font] * scale;
    const uint8_t* begin = raw + span_offsets[packed_document];
    const uint8_t* end = raw + span_offsets[packed_document + 1];
    const std::string selected = families[packed_document] == 0
        ? std::string(reinterpret_cast<const char*>(begin), end - begin)
        : json_string(begin, end, variants[packed_document]);
    const std::string text = canonical_ascii(
        reinterpret_cast<const uint8_t*>(selected.data()),
        reinterpret_cast<const uint8_t*>(selected.data() + selected.size()));
    float x = static_cast<float>(margin);
    int64_t line = 0;
    size_t cursor = 0;
    while (cursor < text.size()) {
      while (cursor < text.size() && text[cursor] == ' ') ++cursor;
      const size_t word_start = cursor;
      float word_width = 0.0f;
      while (cursor < text.size() && text[cursor] != ' ') {
        const uint8_t code = static_cast<uint8_t>(text[cursor]);
        word_width += advance_values[(font * 128 + code)] * scale;
        ++cursor;
      }
      if (word_start == cursor) break;
      const float space_width = advance_values[font * 128 + 32] * scale;
      if (x > margin && x + space_width + word_width > width - margin) {
        ++line;
        x = static_cast<float>(margin);
      } else if (x > margin) {
        x += space_width;
      }
      if (margin + (line + 1) * line_height > height - margin) break;
      const float baseline = margin + line * line_height + baseline_offset;
      for (size_t character = word_start; character < cursor; ++character) {
        const int64_t code = static_cast<uint8_t>(text[character]);
        const float* box = bound_values + (font * 128 + code) * 4;
        glyphs.push_back(Glyph{
            document, font, code, x, baseline, scale,
            static_cast<int64_t>(std::floor(baseline - box[3] * scale)),
            static_cast<int64_t>(std::floor(x + box[0] * scale)),
            static_cast<int64_t>(std::ceil(baseline - box[1] * scale)),
            static_cast<int64_t>(std::ceil(x + box[2] * scale))});
        x += advance_values[(font * 128 + code)] * scale;
      }
    }
    style_values[document * 5] = font;
    style_values[document * 5 + 1] = font_size;
    style_values[document * 5 + 2] = margin;
    style_values[document * 5 + 3] = line_height;
    style_values[document * 5 + 4] = static_cast<int64_t>(text.size());
  }

  auto i64 = at::TensorOptions().dtype(at::kLong).device(at::kCPU).pinned_memory(true);
  auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU).pinned_memory(true);
  auto glyph_documents = at::empty({static_cast<int64_t>(glyphs.size())}, i64);
  auto glyph_fonts = at::empty_like(glyph_documents);
  auto glyph_codes = at::empty_like(glyph_documents);
  auto origins = at::empty({static_cast<int64_t>(glyphs.size()), 3}, f32);
  auto glyph_bounds = at::empty({static_cast<int64_t>(glyphs.size()), 4}, i64);
  auto document_counts = at::zeros({documents}, i64);
  auto styles = at::from_blob(style_values.data(), {documents, 5}, at::TensorOptions().dtype(at::kLong)).clone(at::MemoryFormat::Contiguous).pin_memory();
  auto* out_documents = glyph_documents.mutable_data_ptr<int64_t>();
  auto* out_fonts = glyph_fonts.mutable_data_ptr<int64_t>();
  auto* out_codes = glyph_codes.mutable_data_ptr<int64_t>();
  auto* out_origins = origins.mutable_data_ptr<float>();
  auto* out_bounds = glyph_bounds.mutable_data_ptr<int64_t>();
  auto* out_counts = document_counts.mutable_data_ptr<int64_t>();
  for (size_t index = 0; index < glyphs.size(); ++index) {
    const auto& glyph = glyphs[index];
    out_documents[index] = glyph.document;
    out_fonts[index] = glyph.font;
    out_codes[index] = glyph.code;
    out_origins[index * 3] = glyph.x;
    out_origins[index * 3 + 1] = glyph.baseline;
    out_origins[index * 3 + 2] = glyph.scale;
    out_bounds[index * 4] = glyph.top;
    out_bounds[index * 4 + 1] = glyph.left;
    out_bounds[index * 4 + 2] = glyph.bottom;
    out_bounds[index * 4 + 3] = glyph.right;
    ++out_counts[glyph.document];
  }
  return {glyph_documents, glyph_fonts, glyph_codes, origins, glyph_bounds,
          document_counts, styles};
}

}  // namespace

TORCH_LIBRARY(attn_demo_tinystories, library) {
  library.def("packed_layout(Tensor bytes, Tensor offsets, Tensor ordered_document_ids, Tensor family_ids, Tensor rewrite_variants, Tensor sample_ids, Tensor image_sizes, Tensor advances, Tensor bounds, Tensor units_per_em, Tensor ascents, Tensor font_sizes, int sampling_seed, float line_spacing_ratio, float margin_fraction, int minimum_margin) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(attn_demo_tinystories, CPU, library) {
  library.impl("packed_layout", packed_layout);
}
