#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kCodepointStart = 32;
constexpr int64_t kCodepointCount = 95;
constexpr int64_t kPhaseCount = 64;

uint64_t mix64(uint64_t value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL);
  value = ((value ^ (value >> 27)) * 0x94D049BB133111EBULL);
  return value ^ (value >> 31);
}

uint64_t draw(uint64_t identity, uint64_t seed, uint64_t stream) {
  return mix64(identity ^ seed ^ (stream * 0xD1B54A32D192ED03ULL));
}

void append_sanitized(std::string& output, uint32_t codepoint) {
  char value = ' ';
  if (codepoint >= 32 && codepoint < 127) {
    value = static_cast<char>(codepoint);
  } else if (codepoint == 0x201c || codepoint == 0x201d) {
    value = '"';
  } else if (codepoint == 0x2018 || codepoint == 0x2019) {
    value = '\'';
  } else if (codepoint == 0x2013 || codepoint == 0x2014) {
    value = '-';
  }
  if (value == ' ' || value == '\n' || value == '\r' || value == '\t') {
    if (!output.empty() && output.back() != ' ') output.push_back(' ');
  } else {
    output.push_back(value);
  }
}

uint32_t decode_utf8(const uint8_t*& cursor, const uint8_t* end) {
  const uint8_t first = *cursor++;
  if (first < 0x80) return first;
  int continuation = 0;
  uint32_t value = 0;
  if ((first & 0xe0) == 0xc0) {
    continuation = 1;
    value = first & 0x1f;
  } else if ((first & 0xf0) == 0xe0) {
    continuation = 2;
    value = first & 0x0f;
  } else if ((first & 0xf8) == 0xf0) {
    continuation = 3;
    value = first & 0x07;
  } else {
    return 0xfffd;
  }
  for (int index = 0; index < continuation; ++index) {
    if (cursor == end || (*cursor & 0xc0) != 0x80) return 0xfffd;
    value = (value << 6) | (*cursor++ & 0x3f);
  }
  return value;
}

uint32_t hex4(const uint8_t*& cursor, const uint8_t* end) {
  uint32_t value = 0;
  for (int index = 0; index < 4 && cursor != end; ++index) {
    const uint8_t digit = *cursor++;
    value <<= 4;
    value |= digit >= '0' && digit <= '9'
        ? digit - '0'
        : digit >= 'a' && digit <= 'f'
            ? digit - 'a' + 10
            : digit >= 'A' && digit <= 'F' ? digit - 'A' + 10 : 0;
  }
  return value;
}

std::string sanitize_record(
    const uint8_t* begin,
    const uint8_t* end,
    bool json_escaped) {
  std::string output;
  output.reserve(end - begin);
  const uint8_t* cursor = begin;
  while (cursor != end) {
    uint32_t codepoint;
    if (json_escaped && *cursor == '\\') {
      ++cursor;
      if (cursor == end) break;
      const uint8_t escape = *cursor++;
      if (escape == 'u') {
        codepoint = hex4(cursor, end);
        if (
            codepoint >= 0xd800 && codepoint <= 0xdbff
            && end - cursor >= 6 && cursor[0] == '\\' && cursor[1] == 'u') {
          cursor += 2;
          const uint32_t low = hex4(cursor, end);
          codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
        }
      } else if (escape == '"' || escape == '\\' || escape == '/') {
        codepoint = escape;
      } else if (escape == 'b' || escape == 'f' || escape == 'n'
                 || escape == 'r' || escape == 't') {
        codepoint = ' ';
      } else {
        codepoint = 0xfffd;
      }
    } else {
      codepoint = decode_utf8(cursor, end);
    }
    append_sanitized(output, codepoint);
  }
  if (!output.empty() && output.back() == ' ') output.pop_back();
  return output;
}

int64_t rounded_q6(int64_t value) {
  return (value + kPhaseCount / 2) / kPhaseCount;
}

int64_t line_width(
    const std::string& text,
    int64_t style,
    const int32_t* glyph_advances,
    const int32_t* pair_advances,
    const int16_t* layout_boxes) {
  int64_t x_q6 = 0;
  int64_t left = INT64_MAX;
  int64_t right = INT64_MIN;
  for (size_t position = 0; position < text.size(); ++position) {
    const int64_t code = static_cast<uint8_t>(text[position]) - kCodepointStart;
    const int64_t x = rounded_q6(x_q6);
    const int16_t* box = layout_boxes + (style * kCodepointCount + code) * 4;
    left = std::min(left, x + static_cast<int64_t>(box[0]));
    right = std::max(right, x + static_cast<int64_t>(box[2]));
    if (position + 1 < text.size()) {
      const int64_t next = static_cast<uint8_t>(text[position + 1]) - kCodepointStart;
      x_q6 += pair_advances[
          (style * kCodepointCount + code) * kCodepointCount + next];
    } else {
      x_q6 += glyph_advances[style * kCodepointCount + code];
    }
  }
  return text.empty() ? 0 : right - left;
}

std::vector<std::string> wrap_lines(
    const std::string& text,
    int64_t style,
    int64_t maximum_width,
    int64_t maximum_height,
    int64_t line_height,
    const int32_t* glyph_advances,
    const int32_t* pair_advances,
    const int16_t* layout_boxes) {
  std::vector<std::string> lines;
  std::string current;
  size_t cursor = 0;
  while (cursor < text.size()) {
    while (cursor < text.size() && text[cursor] == ' ') ++cursor;
    const size_t start = cursor;
    while (cursor < text.size() && text[cursor] != ' ') ++cursor;
    if (start == cursor) break;
    const std::string word = text.substr(start, cursor - start);
    const std::string candidate = current.empty() ? word : current + " " + word;
    if (line_width(candidate, style, glyph_advances, pair_advances, layout_boxes)
        <= maximum_width) {
      current = candidate;
      continue;
    }
    if (!current.empty()) lines.push_back(current);
    current = word;
    if ((static_cast<int64_t>(lines.size()) + 1) * line_height > maximum_height) {
      current.clear();
      break;
    }
  }
  if (!current.empty()
      && (static_cast<int64_t>(lines.size()) + 1) * line_height <= maximum_height) {
    lines.push_back(current);
  }
  return lines;
}

uint8_t blend(uint8_t prior, uint8_t foreground, uint8_t alpha) {
  const uint32_t numerator =
      static_cast<uint32_t>(prior) * (255 - alpha)
      + static_cast<uint32_t>(foreground) * alpha;
  const uint32_t biased = numerator + 128;
  return static_cast<uint8_t>((biased + (biased >> 8)) >> 8);
}

uint32_t pack_rgb(uint8_t red, uint8_t green, uint8_t blue) {
  return static_cast<uint32_t>(red)
      | (static_cast<uint32_t>(green) << 8)
      | (static_cast<uint32_t>(blue) << 16);
}

int64_t morton_key(int64_t row, int64_t column) {
  uint64_t key = 0;
  const uint64_t unsigned_row = static_cast<uint64_t>(row);
  const uint64_t unsigned_column = static_cast<uint64_t>(column);
  for (int bit = 0; bit < 31; ++bit) {
    key |= ((unsigned_column >> bit) & 1ULL) << (2 * bit);
    key |= ((unsigned_row >> bit) & 1ULL) << (2 * bit + 1);
  }
  return static_cast<int64_t>(key);
}

struct SparsePage {
  int64_t style;
  uint32_t background;
  std::vector<std::pair<int64_t, uint32_t>> pixels;
};

void layout_sparse_pages(
    const at::Tensor& record_bytes,
    const at::Tensor& record_offsets,
    const at::Tensor& family_ids,
    const at::Tensor& sample_ids,
    const at::Tensor& kind_ids,
    int64_t text_kind,
    const at::Tensor& image_sizes,
    const at::Tensor& font_sizes,
    const at::Tensor& glyph_advances_q6,
    const at::Tensor& pair_advances_q6,
    const at::Tensor& glyph_layout_boxes,
    const at::Tensor& glyph_phase_boxes,
    const at::Tensor& glyph_phase_coverage_offsets,
    const at::Tensor& coverage_y,
    const at::Tensor& coverage_x,
    const at::Tensor& coverage_alpha,
    const at::Tensor& background_rgb,
    const at::Tensor& foreground_rgb,
    int64_t sampling_seed,
    double line_spacing_ratio,
    double margin_fraction,
    int64_t minimum_margin,
    const at::Tensor& record_capacity_overflow,
    at::Tensor& output_integer_values,
    at::Tensor& output_integer_offsets,
    at::Tensor& output_artifact_ids,
    at::Tensor& required_integer_capacity,
    at::Tensor& capacity_overflow) {
  const int64_t documents = sample_ids.numel();
  if (record_capacity_overflow.const_data_ptr<bool>()[0]) {
    auto* integer_offsets = output_integer_offsets.mutable_data_ptr<int64_t>();
    for (int64_t document = 0; document <= documents; ++document) {
      integer_offsets[document] = 0;
    }
    output_artifact_ids.zero_();
    required_integer_capacity.mutable_data_ptr<int64_t>()[0] = 0;
    capacity_overflow.mutable_data_ptr<bool>()[0] = true;
    return;
  }
  const auto* bytes = record_bytes.const_data_ptr<uint8_t>();
  const auto* offsets = record_offsets.const_data_ptr<int64_t>();
  const auto* families = family_ids.const_data_ptr<int64_t>();
  const auto* identities = sample_ids.const_data_ptr<int64_t>();
  const auto* kinds = kind_ids.const_data_ptr<int64_t>();
  const auto* sizes = image_sizes.const_data_ptr<int64_t>();
  const auto* size_values = font_sizes.const_data_ptr<int32_t>();
  const auto* advances = glyph_advances_q6.const_data_ptr<int32_t>();
  const auto* pairs = pair_advances_q6.const_data_ptr<int32_t>();
  const auto* layout_boxes = glyph_layout_boxes.const_data_ptr<int16_t>();
  const auto* phase_boxes = glyph_phase_boxes.const_data_ptr<int16_t>();
  const auto* coverage_offsets = glyph_phase_coverage_offsets.const_data_ptr<int64_t>();
  const auto* ys = coverage_y.const_data_ptr<int16_t>();
  const auto* xs = coverage_x.const_data_ptr<int16_t>();
  const auto* alphas = coverage_alpha.const_data_ptr<uint8_t>();
  const auto* backgrounds = background_rgb.const_data_ptr<uint8_t>();
  const auto* foregrounds = foreground_rgb.const_data_ptr<uint8_t>();
  const int64_t size_count = font_sizes.numel();
  const int64_t style_count = glyph_advances_q6.size(0);
  const int64_t face_count = style_count / size_count;
  const int64_t background_count = background_rgb.size(0);
  const int64_t foreground_count = foreground_rgb.size(0);
  std::vector<SparsePage> pages(documents);

  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) continue;
      const uint64_t identity = static_cast<uint64_t>(identities[document]);
      const int64_t face = draw(identity, sampling_seed, 3) % face_count;
      const int64_t size_index = draw(identity, sampling_seed, 4) % size_count;
      const int64_t style = face * size_count + size_index;
      const int64_t background_index =
          draw(identity, sampling_seed, 5) % background_count;
      const int64_t foreground_index =
          draw(identity, sampling_seed, 6) % foreground_count;
      const uint8_t* background = backgrounds + background_index * 3;
      const uint8_t* foreground = foregrounds + foreground_index * 3;
      const uint32_t packed_background = pack_rgb(
          background[0], background[1], background[2]);
      const int64_t height = sizes[document * 2];
      const int64_t width = sizes[document * 2 + 1];
      const int64_t font_size = size_values[size_index];
      const int64_t margin = std::max<int64_t>(
          minimum_margin,
          std::nearbyint(std::min(height, width) * margin_fraction));
      const int64_t line_height = std::max<int64_t>(
          font_size + 2, std::nearbyint(font_size * line_spacing_ratio));
      const std::string text = sanitize_record(
          bytes + offsets[document],
          bytes + offsets[document + 1],
          families[document] != 0);
      const auto lines = wrap_lines(
          text,
          style,
          width - 2 * margin,
          height - 2 * margin,
          line_height,
          advances,
          pairs,
          layout_boxes);
      std::vector<std::pair<int64_t, uint8_t>> coverages;
      for (size_t line_index = 0; line_index < lines.size(); ++line_index) {
        int64_t x_q6 = static_cast<int64_t>(margin) * kPhaseCount;
        const int64_t y_origin = margin + line_index * line_height;
        const std::string& line = lines[line_index];
        for (size_t position = 0; position < line.size(); ++position) {
          const int64_t code = static_cast<uint8_t>(line[position]) - kCodepointStart;
          const int64_t phase = x_q6 & (kPhaseCount - 1);
          const int64_t glyph = style * kCodepointCount + code;
          const int64_t phase_glyph = glyph * kPhaseCount + phase;
          const int16_t* box = phase_boxes + phase_glyph * 6;
          const int64_t x_origin = x_q6 / kPhaseCount + box[0];
          const int64_t y = y_origin + box[1];
          const int64_t coverage_begin = coverage_offsets[phase_glyph];
          const int64_t coverage_end = coverage_offsets[phase_glyph + 1];
          for (int64_t coverage = coverage_begin; coverage < coverage_end; ++coverage) {
            const int64_t row = y + ys[coverage];
            const int64_t column = x_origin + xs[coverage];
            if (row < 0 || row >= height || column < 0 || column >= width) continue;
            coverages.emplace_back(
                morton_key(row, column), alphas[coverage]);
          }
          if (position + 1 < line.size()) {
            const int64_t next =
                static_cast<uint8_t>(line[position + 1]) - kCodepointStart;
            x_q6 += pairs[(glyph * kCodepointCount) + next];
          } else {
            x_q6 += advances[glyph];
          }
        }
      }
      auto& page = pages[document];
      page.style = style;
      page.background = packed_background;
      std::stable_sort(coverages.begin(), coverages.end(),
                       [](const auto& left, const auto& right) {
                         return left.first < right.first;
                       });
      page.pixels.reserve(coverages.size());
      size_t coverage = 0;
      while (coverage < coverages.size()) {
        const int64_t key = coverages[coverage].first;
        uint8_t red = background[0];
        uint8_t green = background[1];
        uint8_t blue = background[2];
        while (
            coverage < coverages.size()
            && coverages[coverage].first == key) {
          const uint8_t alpha = coverages[coverage].second;
          red = blend(red, foreground[0], alpha);
          green = blend(green, foreground[1], alpha);
          blue = blend(blue, foreground[2], alpha);
          ++coverage;
        }
        const uint32_t value = pack_rgb(red, green, blue);
        if (value != packed_background) {
          page.pixels.emplace_back(key, value);
        }
      }
    }
  });

  auto* integer_offsets = output_integer_offsets.mutable_data_ptr<int64_t>();
  integer_offsets[0] = 0;
  for (int64_t document = 0; document < documents; ++document) {
    integer_offsets[document + 1] =
        integer_offsets[document]
        + (kinds[document] == text_kind
            ? 2 + pages[document].pixels.size() * 8
            : 0);
  }
  const int64_t required = integer_offsets[documents];
  required_integer_capacity.mutable_data_ptr<int64_t>()[0] = required;
  const bool overflow = required > output_integer_values.numel();
  capacity_overflow.mutable_data_ptr<bool>()[0] = overflow;
  if (overflow) return;

  auto* output = output_integer_values.mutable_data_ptr<int64_t>();
  auto* artifact_ids = output_artifact_ids.mutable_data_ptr<int64_t>();
  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) {
        artifact_ids[document] = 0;
        continue;
      }
      const auto& page = pages[document];
      int64_t cursor = integer_offsets[document];
      output[cursor++] = page.background;
      output[cursor++] = page.pixels.size();
      int64_t sums[3] = {0, 0, 0};
      int64_t square_sums[3] = {0, 0, 0};
      for (const auto& pixel : page.pixels) {
        output[cursor++] = pixel.first;
        output[cursor++] = pixel.second;
        for (int64_t channel = 0; channel < 3; ++channel) {
          const int64_t value = (pixel.second >> (channel * 8)) & 255;
          sums[channel] += value;
          square_sums[channel] += value * value;
          output[cursor++] = sums[channel];
        }
        for (int64_t channel = 0; channel < 3; ++channel) {
          output[cursor++] = square_sums[channel];
        }
      }
      artifact_ids[document] = page.style;
    }
  });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(attn_demo_tinystories, library) {
  library.def("layout_sparse_pages(Tensor record_bytes, Tensor record_offsets, Tensor family_ids, Tensor sample_ids, Tensor kind_ids, int text_kind, Tensor image_sizes, Tensor font_sizes, Tensor glyph_advances_q6, Tensor pair_advances_q6, Tensor glyph_layout_boxes, Tensor glyph_phase_boxes, Tensor glyph_phase_coverage_offsets, Tensor coverage_y, Tensor coverage_x, Tensor coverage_alpha, Tensor background_rgb, Tensor foreground_rgb, int sampling_seed, float line_spacing_ratio, float margin_fraction, int minimum_margin, Tensor record_capacity_overflow, Tensor(a!) output_integer_values, Tensor(b!) output_integer_offsets, Tensor(c!) output_artifact_ids, Tensor(d!) required_integer_capacity, Tensor(e!) capacity_overflow) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_tinystories, CPU, library) {
  library.impl("layout_sparse_pages", layout_sparse_pages);
}
