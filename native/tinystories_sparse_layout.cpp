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
  int64_t background_kind;
  uint32_t foreground;
  std::vector<std::pair<int64_t, uint32_t>> pixels;
};

struct ChannelCoverage {
  int64_t key;
  int64_t channel;
  uint8_t alpha;
};

uint8_t combine_alpha(uint8_t prior, uint8_t next) {
  const uint32_t remaining =
      (static_cast<uint32_t>(255 - prior) * (255 - next) + 127) / 255;
  return static_cast<uint8_t>(255 - remaining);
}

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
    const at::Tensor& text_block_counts,
    const at::Tensor& background_styles,
    const at::Tensor& solid_background_rgb,
    const at::Tensor& checkerboard_rgb,
    const at::Tensor& checkerboard_cycles,
    const at::Tensor& foreground_rgb,
    const at::Tensor& chromatic_delay_pixels,
    double chromatic_contrast,
    int64_t sampling_seed,
    double line_spacing_ratio,
    double margin_fraction,
    int64_t minimum_margin,
    const at::Tensor& record_capacity_overflow,
    at::Tensor& output_float_parameters,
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
  const auto* block_counts = text_block_counts.const_data_ptr<int64_t>();
  const auto* background_style_values =
      background_styles.const_data_ptr<int64_t>();
  const auto* solid_backgrounds =
      solid_background_rgb.const_data_ptr<uint8_t>();
  const auto* checker_backgrounds =
      checkerboard_rgb.const_data_ptr<uint8_t>();
  const auto* checker_cycles = checkerboard_cycles.const_data_ptr<float>();
  const auto* foregrounds = foreground_rgb.const_data_ptr<uint8_t>();
  const auto* chromatic_delays =
      chromatic_delay_pixels.const_data_ptr<float>();
  const int64_t size_count = font_sizes.numel();
  const int64_t style_count = glyph_advances_q6.size(0);
  const int64_t face_count = style_count / size_count;
  const int64_t block_count_count = text_block_counts.numel();
  const int64_t background_style_count = background_styles.numel();
  const int64_t solid_background_count = solid_background_rgb.size(0);
  const int64_t checker_cycle_count = checkerboard_cycles.numel();
  const int64_t foreground_count = foreground_rgb.size(0);
  const int64_t chromatic_delay_count = chromatic_delay_pixels.numel();
  auto* float_parameters = output_float_parameters.mutable_data_ptr<float>();
  std::vector<SparsePage> pages(documents);

  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) continue;
      const uint64_t identity = static_cast<uint64_t>(identities[document]);
      const int64_t face = draw(identity, sampling_seed, 3) % face_count;
      const int64_t size_index = draw(identity, sampling_seed, 4) % size_count;
      const int64_t style = face * size_count + size_index;
      const int64_t background_kind = background_style_values[
          draw(identity, sampling_seed, 5) % background_style_count];
      const int64_t foreground_index =
          draw(identity, sampling_seed, 6) % foreground_count;
      const uint8_t* foreground = foregrounds + foreground_index * 3;
      float* parameter = float_parameters + document * 27;
      if (background_kind == 0) {
        const int64_t background_index =
            draw(identity, sampling_seed, 7) % solid_background_count;
        const uint8_t* background = solid_backgrounds + background_index * 3;
        for (int64_t channel = 0; channel < 3; ++channel) {
          parameter[18 + channel] = background[channel] * (1.0f / 255.0f);
          parameter[21 + channel] = parameter[18 + channel];
        }
        parameter[24] = 0.0f;
        parameter[25] = 0.0f;
        parameter[26] = 0.0f;
      } else if (background_kind == 1) {
        for (int64_t channel = 0; channel < 3; ++channel) {
          parameter[18 + channel] =
              checker_backgrounds[channel] * (1.0f / 255.0f);
          parameter[21 + channel] =
              checker_backgrounds[3 + channel] * (1.0f / 255.0f);
        }
        parameter[24] = static_cast<float>(
            (draw(identity, sampling_seed, 8) >> 11)
            * (3.141592653589793 / static_cast<double>(1ULL << 53)));
        parameter[25] = checker_cycles[
            draw(identity, sampling_seed, 9) % checker_cycle_count];
        parameter[26] = 0.0f;
      }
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
      const int64_t requested_blocks = block_counts[
          draw(identity, sampling_seed, 10) % block_count_count];
      const int64_t block_width = std::max<int64_t>(
          font_size * 8, (width - 2 * margin) / requested_blocks);
      const auto lines = wrap_lines(
          text,
          style,
          block_width,
          std::max<int64_t>(line_height, height / 3),
          line_height,
          advances,
          pairs,
          layout_boxes);
      const int64_t delay_index =
          draw(identity, sampling_seed, 11) % chromatic_delay_count;
      const double delay = chromatic_delays[delay_index];
      const double delay_angle =
          (draw(identity, sampling_seed, 12) >> 11)
          * (6.283185307179586 / static_cast<double>(1ULL << 53));
      const double shift_x = delay * std::cos(delay_angle);
      const double shift_y = delay * std::sin(delay_angle);
      const size_t lines_per_block = std::max<size_t>(
          1, lines.size() / static_cast<size_t>(requested_blocks));
      std::vector<ChannelCoverage> coverages;
      size_t line_cursor = 0;
      for (int64_t block = 0; block < requested_blocks; ++block) {
        const size_t line_stop = std::min(
            lines.size(), line_cursor + lines_per_block);
        if (line_cursor == line_stop) continue;
        int64_t text_width = 0;
        for (size_t line = line_cursor; line < line_stop; ++line) {
          text_width = std::max(
              text_width,
              line_width(lines[line], style, advances, pairs, layout_boxes));
        }
        const int64_t text_height =
            static_cast<int64_t>(line_stop - line_cursor) * line_height;
        const int64_t maximum_x = std::max(margin, width - margin - text_width);
        const int64_t maximum_y = std::max(margin, height - margin - text_height);
        const int64_t block_x = margin + static_cast<int64_t>(
            draw(identity, sampling_seed, 20 + block * 2)
            % static_cast<uint64_t>(maximum_x - margin + 1));
        const int64_t block_y = margin + static_cast<int64_t>(
            draw(identity, sampling_seed, 21 + block * 2)
            % static_cast<uint64_t>(maximum_y - margin + 1));
        for (size_t line_index = line_cursor; line_index < line_stop; ++line_index) {
          int64_t x_q6 = block_x * kPhaseCount;
          const int64_t y_origin = block_y
              + static_cast<int64_t>(line_index - line_cursor) * line_height;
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
              const double base_row = y + ys[coverage];
              const double base_column = x_origin + xs[coverage];
              for (int64_t channel = 0; channel < 3; ++channel) {
                const double channel_offset = static_cast<double>(channel - 1);
                const double shifted_row = base_row + channel_offset * shift_y;
                const double shifted_column = base_column + channel_offset * shift_x;
                const int64_t row0 = static_cast<int64_t>(std::floor(shifted_row));
                const int64_t column0 = static_cast<int64_t>(std::floor(shifted_column));
                const double row_fraction = shifted_row - row0;
                const double column_fraction = shifted_column - column0;
                for (int64_t dr = 0; dr < 2; ++dr) {
                  for (int64_t dc = 0; dc < 2; ++dc) {
                    const int64_t row = row0 + dr;
                    const int64_t column = column0 + dc;
                    if (row < 0 || row >= height || column < 0 || column >= width) continue;
                    const double row_weight = dr ? row_fraction : 1.0 - row_fraction;
                    const double column_weight = dc ? column_fraction : 1.0 - column_fraction;
                    const int64_t alpha = std::min<int64_t>(
                        255,
                        std::nearbyint(
                            alphas[coverage] * chromatic_contrast
                            * row_weight * column_weight));
                    if (alpha != 0) {
                      coverages.push_back({
                          morton_key(row, column), channel,
                          static_cast<uint8_t>(alpha)});
                    }
                  }
                }
              }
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
        line_cursor = line_stop;
      }
      auto& page = pages[document];
      page.style = style * 4 + background_kind;
      page.background_kind = background_kind;
      page.foreground = pack_rgb(
          foreground[0], foreground[1], foreground[2]);
      std::stable_sort(coverages.begin(), coverages.end(),
                       [](const auto& left, const auto& right) {
                         return left.key < right.key
                             || (left.key == right.key
                                 && left.channel < right.channel);
                       });
      page.pixels.reserve(coverages.size());
      size_t coverage = 0;
      while (coverage < coverages.size()) {
        const int64_t key = coverages[coverage].key;
        uint8_t channel_alpha[3] = {0, 0, 0};
        while (coverage < coverages.size() && coverages[coverage].key == key) {
          const int64_t channel = coverages[coverage].channel;
          channel_alpha[channel] = combine_alpha(
              channel_alpha[channel], coverages[coverage].alpha);
          ++coverage;
        }
        page.pixels.emplace_back(
            key,
            pack_rgb(channel_alpha[0], channel_alpha[1], channel_alpha[2]));
      }
    }
  });

  auto* integer_offsets = output_integer_offsets.mutable_data_ptr<int64_t>();
  integer_offsets[0] = 0;
  for (int64_t document = 0; document < documents; ++document) {
    integer_offsets[document + 1] =
        integer_offsets[document]
        + (kinds[document] == text_kind
            ? 3 + pages[document].pixels.size() * 2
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
      output[cursor++] = page.background_kind;
      output[cursor++] = page.foreground;
      output[cursor++] = page.pixels.size();
      for (const auto& pixel : page.pixels) {
        output[cursor++] = pixel.first;
        output[cursor++] = pixel.second;
      }
      artifact_ids[document] = page.style;
    }
  });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(attn_demo_tinystories, library) {
  library.def("layout_sparse_pages(Tensor record_bytes, Tensor record_offsets, Tensor family_ids, Tensor sample_ids, Tensor kind_ids, int text_kind, Tensor image_sizes, Tensor font_sizes, Tensor glyph_advances_q6, Tensor pair_advances_q6, Tensor glyph_layout_boxes, Tensor glyph_phase_boxes, Tensor glyph_phase_coverage_offsets, Tensor coverage_y, Tensor coverage_x, Tensor coverage_alpha, Tensor text_block_counts, Tensor background_styles, Tensor solid_background_rgb, Tensor checkerboard_rgb, Tensor checkerboard_cycles, Tensor foreground_rgb, Tensor chromatic_delay_pixels, float chromatic_contrast, int sampling_seed, float line_spacing_ratio, float margin_fraction, int minimum_margin, Tensor record_capacity_overflow, Tensor(a!) output_float_parameters, Tensor(b!) output_integer_values, Tensor(c!) output_integer_offsets, Tensor(d!) output_artifact_ids, Tensor(e!) required_integer_capacity, Tensor(f!) capacity_overflow) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_tinystories, CPU, library) {
  library.impl("layout_sparse_pages", layout_sparse_pages);
}
