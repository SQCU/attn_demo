#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <stdexcept>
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
  return (value + 32) / 64;
}

int64_t line_width(
    const std::string& text,
    int64_t style,
    const int64_t* advances,
    const int64_t* pairs,
    const int64_t* boxes) {
  int64_t x_q6 = 0;
  int64_t left = INT64_MAX;
  int64_t right = INT64_MIN;
  for (size_t position = 0; position < text.size(); ++position) {
    const int64_t code = static_cast<uint8_t>(text[position]) - 32;
    const int64_t glyph = style * 95 + code;
    const int64_t x = rounded_q6(x_q6);
    left = std::min(left, x + boxes[glyph * 4]);
    right = std::max(right, x + boxes[glyph * 4 + 2]);
    if (position + 1 < text.size()) {
      const int64_t next = static_cast<uint8_t>(text[position + 1]) - 32;
      x_q6 += pairs[glyph * 95 + next];
    } else {
      x_q6 += advances[glyph];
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
    const int64_t* advances,
    const int64_t* pairs,
    const int64_t* boxes,
    bool* rendered_fully = nullptr) {
  std::vector<std::string> lines;
  std::string current;
  size_t cursor = 0;
  bool truncated = false;
  while (cursor < text.size()) {
    while (cursor < text.size() && text[cursor] == ' ') ++cursor;
    const size_t start = cursor;
    while (cursor < text.size() && text[cursor] != ' ') ++cursor;
    if (start == cursor) break;
    const std::string word = text.substr(start, cursor - start);
    const std::string candidate = current.empty() ? word : current + " " + word;
    if (line_width(candidate, style, advances, pairs, boxes) <= maximum_width) {
      current = candidate;
      continue;
    }
    if (!current.empty()) lines.push_back(current);
    current = word;
    if ((static_cast<int64_t>(lines.size()) + 1) * line_height > maximum_height) {
      current.clear();
      truncated = true;
      break;
    }
  }
  if (!current.empty()) {
    if ((static_cast<int64_t>(lines.size()) + 1) * line_height
        <= maximum_height) {
      lines.push_back(current);
    } else {
      truncated = true;
    }
  }
  if (rendered_fully != nullptr) {
    *rendered_fully = !truncated && cursor >= text.size();
  }
  return lines;
}

void render_compact_text(
    const at::Tensor& sample_ids,
    const at::Tensor& kind_ids,
    const at::Tensor& image_sizes,
    const at::Tensor& source_bytes,
    const at::Tensor& source_offsets,
    const at::Tensor& source_family_ids,
    at::Tensor& output_integers,
    at::Tensor& output_offsets,
    const at::Tensor& renderer_floats,
    const at::Tensor& renderer_integers,
    int64_t sampling_seed,
    int64_t dragon_kind,
    int64_t text_kind,
    at::Tensor& output_parameters,
    at::Tensor& output_artifact_ids) {
  const int64_t documents = sample_ids.numel();
  const int64_t stride = output_integers.numel() / documents;
  const auto* identities = sample_ids.const_data_ptr<int64_t>();
  const auto* kinds = kind_ids.const_data_ptr<int64_t>();
  const auto* sizes = image_sizes.const_data_ptr<int64_t>();
  const auto* bytes = source_bytes.const_data_ptr<uint8_t>();
  const auto* offsets = source_offsets.const_data_ptr<int64_t>();
  const auto* values = renderer_integers.const_data_ptr<int64_t>();
  const auto* floats = renderer_floats.const_data_ptr<float>();
  const int64_t size_count = values[0];
  const int64_t face_count = values[1];
  const auto* font_sizes = values + values[4];
  const auto* advances = values + values[5];
  const auto* pairs = values + values[6];
  const auto* boxes = values + values[7];
  const auto* phase_boxes = values + values[8];
  const auto* coverage_offsets = values + values[9];
  const auto* coverage_y = values + values[10];
  const auto* coverage_x = values + values[11];
  const auto* coverage_alpha = values + values[12];
  const auto* block_counts = values + values[13];
  const auto* backgrounds = values + values[14];
  const auto* foregrounds = values + values[15];
  auto* output = output_integers.mutable_data_ptr<int64_t>();
  auto* document_offsets = output_offsets.mutable_data_ptr<int64_t>();
  auto* artifact_ids = output_artifact_ids.mutable_data_ptr<int64_t>();
  for (int64_t document = 0; document <= documents; ++document) {
    document_offsets[document] = document * stride;
  }
  const float* extra_floats = floats + 4 + values[19];
  const float canon_threshold = extra_floats[0];
  const float negative_threshold = extra_floats[1];
  const float ink_low = extra_floats[2];
  const float ink_high = extra_floats[3];
  const float chromatic_probability = extra_floats[4];
  const float* background_thresholds = extra_floats + 5;
  const auto* size_order = values + values[22];
  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) continue;
      const uint64_t identity = static_cast<uint64_t>(identities[document]);
      const int64_t face = draw(identity, sampling_seed, 3) % face_count;
      const int64_t size_index = draw(identity, sampling_seed, 4) % size_count;
      const uint64_t background_draw = draw(identity, sampling_seed, 5);
      int64_t background_index;
      if (values[21] != 0) {
        const float background_uniform =
            static_cast<float>(background_draw >> 40) * (1.0f / 16777216.0f);
        int64_t slot = 0;
        while (slot < values[17] - 1
               && background_uniform >= background_thresholds[slot]) {
          ++slot;
        }
        background_index = slot;
      } else {
        background_index = background_draw % values[17];
      }
      const int64_t background = backgrounds[background_index];
      const int64_t foreground_index =
          draw(identity, sampling_seed, 6) % values[18];
      const int64_t foreground = foregrounds[foreground_index * 3]
          | (foregrounds[foreground_index * 3 + 1] << 8)
          | (foregrounds[foreground_index * 3 + 2] << 16);
      const int64_t height = sizes[document * 2];
      const int64_t width = sizes[document * 2 + 1];
      const int64_t margin = std::max<int64_t>(
          static_cast<int64_t>(floats[3]),
          std::nearbyint(std::min(height, width) * floats[2]));
      const int64_t requested_blocks = block_counts[
          draw(identity, sampling_seed, 10) % values[16]];
      const bool single_block = requested_blocks == 1;
      const float arm_uniform =
          static_cast<float>(draw(identity, sampling_seed, 13) >> 40)
          * (1.0f / 16777216.0f);
      const bool canon_arm = arm_uniform < canon_threshold;
      const bool negative_arm = !canon_arm && arm_uniform < negative_threshold;
      const bool full_arm = !canon_arm && !negative_arm;
      const float ink_uniform =
          static_cast<float>(draw(identity, sampling_seed, 14) >> 40)
          * (1.0f / 16777216.0f);
      const float ink_fraction = ink_low + ink_uniform * (ink_high - ink_low);
      const float ink_side = std::sqrt(ink_fraction);
      const int64_t ink_width = static_cast<int64_t>(
          std::floor(static_cast<float>(width) * ink_side + 0.5f));
      const int64_t ink_height = static_cast<int64_t>(
          std::floor(static_cast<float>(height) * ink_side + 0.5f));
      const std::string text(
          reinterpret_cast<const char*>(bytes + offsets[document]),
          offsets[document + 1] - offsets[document]);
      const int64_t full_column = width - 2 * margin;
      const int64_t column_height = height - 2 * margin;
      int64_t chosen_size_index = size_index;
      int64_t chosen_style = 0;
      int64_t chosen_font_size = 0;
      int64_t chosen_line_height = 0;
      std::vector<std::string> lines;
      const int64_t size_attempts = full_arm ? size_count : 1;
      for (int64_t rank = 0; rank < size_attempts; ++rank) {
        chosen_size_index = full_arm ? size_order[rank] : size_index;
        chosen_style = face * size_count + chosen_size_index;
        chosen_font_size = font_sizes[chosen_size_index];
        chosen_line_height = std::max<int64_t>(
            chosen_font_size + 2,
            std::nearbyint(chosen_font_size * floats[1]));
        const int64_t canon_width = single_block
            ? full_column
            : std::max<int64_t>(
                chosen_font_size * 8, full_column / requested_blocks);
        const int64_t negative_width = std::max<int64_t>(
            chosen_font_size * 8, std::min(ink_width, full_column));
        const int64_t block_width = negative_arm
            ? negative_width
            : full_arm ? full_column : canon_width;
        const int64_t negative_height = std::min(
            std::max(ink_height, chosen_line_height), column_height);
        const int64_t wrap_height =
            negative_arm ? negative_height : column_height;
        bool rendered_fully = false;
        lines = wrap_lines(
            text, chosen_style, block_width,
            wrap_height, chosen_line_height,
            advances, pairs, boxes, &rendered_fully);
        if (rendered_fully) break;
      }
      double shift_x = 0.0;
      double shift_y = 0.0;
      if (values[19] > 0) {
        const float chromatic_uniform =
            static_cast<float>(draw(identity, sampling_seed, 15) >> 40)
            * (1.0f / 16777216.0f);
        if (chromatic_uniform < chromatic_probability) {
          const int64_t delay_index =
              draw(identity, sampling_seed, 11) % values[19];
          const double angle = (draw(identity, sampling_seed, 12) >> 11)
              * (6.283185307179586 / static_cast<double>(1ULL << 53));
          const double delay = floats[4 + delay_index];
          shift_x = delay * std::cos(angle);
          shift_y = delay * std::sin(angle);
        }
      }
      int64_t cursor = document * stride;
      output[cursor++] = background;
      output[cursor++] = foreground;
      const int64_t count_position = cursor++;
      output[cursor++] = std::nearbyint(shift_x * 65536.0);
      output[cursor++] = std::nearbyint(shift_y * 65536.0);
      const int64_t leaf_capacity_position = cursor++;
      const int64_t tree_offset_position = cursor++;
      const int64_t effective_blocks = canon_arm ? requested_blocks : 1;
      const bool pinned = (canon_arm && single_block) || full_arm;
      const size_t lines_per_block = std::max<size_t>(
          1, lines.size() / static_cast<size_t>(effective_blocks));
      size_t line_cursor = 0;
      int64_t glyph_count = 0;
      for (int64_t block = 0; block < effective_blocks; ++block) {
        const size_t line_stop = std::min(lines.size(), line_cursor + lines_per_block);
        if (line_cursor == line_stop) continue;
        int64_t text_width = 0;
        for (size_t line = line_cursor; line < line_stop; ++line) {
          text_width = std::max(text_width, line_width(lines[line], chosen_style, advances, pairs, boxes));
        }
        const int64_t text_height = (line_stop - line_cursor) * chosen_line_height;
        const int64_t maximum_x = std::max(margin, width - margin - text_width);
        const int64_t maximum_y = std::max(margin, height - margin - text_height);
        const int64_t block_x = pinned
            ? margin
            : margin + static_cast<int64_t>(
                draw(identity, sampling_seed, 20 + block * 2)
                % static_cast<uint64_t>(maximum_x - margin + 1));
        const int64_t block_y = pinned
            ? margin
            : margin + static_cast<int64_t>(
                draw(identity, sampling_seed, 21 + block * 2)
                % static_cast<uint64_t>(maximum_y - margin + 1));
        for (size_t line_index = line_cursor; line_index < line_stop; ++line_index) {
          int64_t x_q6 = block_x * 64;
          const int64_t y_origin = block_y + (line_index - line_cursor) * chosen_line_height;
          const auto& line = lines[line_index];
          for (size_t position = 0; position < line.size(); ++position) {
            const int64_t code = static_cast<uint8_t>(line[position]) - 32;
            const int64_t glyph = chosen_style * 95 + code;
            const int64_t phase_glyph = glyph * 64 + (x_q6 & 63);
            const int64_t* phase_box = phase_boxes + phase_glyph * 6;
            if (phase_box[4] > 0 && phase_box[5] > 0) {
              if (cursor + 3 > (document + 1) * stride) {
                throw std::runtime_error("compact text renderer arena is too small");
              }
              output[cursor++] = phase_glyph;
              output[cursor++] = x_q6 / 64 + phase_box[0];
              output[cursor++] = y_origin + phase_box[1];
              ++glyph_count;
            }
            if (position + 1 < line.size()) {
              const int64_t next = static_cast<uint8_t>(line[position + 1]) - 32;
              x_q6 += pairs[glyph * 95 + next];
            } else {
              x_q6 += advances[glyph];
            }
          }
        }
        line_cursor = line_stop;
      }
      output[count_position] = glyph_count;
      const int64_t base = document * stride;
      const int64_t hash_offset = stride / 8;
      int64_t hash_capacity = 1;
      while (hash_capacity * 2 <= (stride - hash_offset) / 2) hash_capacity *= 2;
      output[leaf_capacity_position] = hash_capacity;
      output[tree_offset_position] = hash_offset;
      for (int64_t slot = 0; slot < hash_capacity; ++slot) {
        output[base + hash_offset + slot * 2] = 0;
        output[base + hash_offset + slot * 2 + 1] = 0;
      }
      auto insert = [&](int64_t top, int64_t left, int64_t size, int64_t packed_alpha) {
        int64_t depth = 0;
        for (int64_t remaining = size; remaining > 1; remaining /= 2) ++depth;
        const uint64_t key = depth == 0
            ? ((static_cast<uint64_t>(top) << 30) | static_cast<uint64_t>(left)) + 1
            : (1ULL << 63) | (static_cast<uint64_t>(depth) << 58)
                | (static_cast<uint64_t>(top >> depth) << 29)
                | static_cast<uint64_t>(left >> depth);
        uint64_t hash = mix64(key);
        int64_t slot = hash & (hash_capacity - 1);
        for (int64_t probe = 0; probe < hash_capacity; ++probe) {
          int64_t* entry = output + base + hash_offset + slot * 2;
          if (entry[0] == 0) {
            entry[0] = static_cast<int64_t>(key);
          }
          if (static_cast<uint64_t>(entry[0]) == key) {
            for (int64_t channel = 0; channel < 3; ++channel) {
              const int64_t next = (packed_alpha >> (channel * 8)) & 255;
              const int64_t prior = (entry[1] >> (channel * 8)) & 255;
              const int64_t combined = 255 - ((255 - prior) * (255 - next) + 127) / 255;
              entry[1] = (entry[1] & ~(255LL << (channel * 8))) | (combined << (channel * 8));
            }
            return;
          }
          slot = (slot + 1) & (hash_capacity - 1);
        }
        throw std::runtime_error("compact text renderer hash arena is too small");
      };
      int64_t root_size = 1;
      while (root_size < std::max(height, width)) root_size *= 2;
      for (int64_t glyph_index = 0; glyph_index < glyph_count; ++glyph_index) {
        const int64_t record = base + 7 + glyph_index * 3;
        const int64_t phase_glyph = output[record];
        const int64_t glyph_left = output[record + 1];
        const int64_t glyph_top = output[record + 2];
        for (int64_t coverage = coverage_offsets[phase_glyph]; coverage < coverage_offsets[phase_glyph + 1]; ++coverage) {
          const int64_t source_row = glyph_top + coverage_y[coverage];
          const int64_t source_column = glyph_left + coverage_x[coverage];
          for (int64_t channel = 0; channel < 3; ++channel) {
            const double channel_offset = channel - 1;
            const double shifted_row = source_row + channel_offset * shift_y;
            const double shifted_column = source_column + channel_offset * shift_x;
            const int64_t row0 = std::floor(shifted_row);
            const int64_t column0 = std::floor(shifted_column);
            const double row_fraction = shifted_row - row0;
            const double column_fraction = shifted_column - column0;
            for (int64_t dr = 0; dr < 2; ++dr) {
              for (int64_t dc = 0; dc < 2; ++dc) {
                const int64_t row = row0 + dr;
                const int64_t column = column0 + dc;
                if (row < 0 || row >= height || column < 0 || column >= width) continue;
                const double rw = dr ? row_fraction : 1.0 - row_fraction;
                const double cw = dc ? column_fraction : 1.0 - column_fraction;
                const int64_t alpha = std::min<int64_t>(255, std::nearbyint(
                    coverage_alpha[coverage] * floats[0] * rw * cw));
                if (alpha == 0) continue;
                insert(row, column, 1, alpha << (channel * 8));
                for (int64_t node_size = 2; node_size <= root_size; node_size *= 2) {
                  insert((row / node_size) * node_size, (column / node_size) * node_size, node_size, 0);
                }
              }
            }
          }
        }
      }
      artifact_ids[document] = chosen_style * 4 + background;
    }
  });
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

  std::vector<std::string> records(documents);
  for (int64_t document = 0; document < documents; ++document) {
    if (kinds[document] != text_kind) {
      families[document] = 0;
      indices[document] = 0;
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
  }

  const auto* mirror = mirror_bytes.const_data_ptr<uint8_t>();
  const auto* rewrites = rewrite_bytes.const_data_ptr<uint8_t>();
  at::parallel_for(0, documents, 1, [&](int64_t begin, int64_t end) {
    for (int64_t document = begin; document < end; ++document) {
      if (kinds[document] != text_kind) continue;
      const int64_t family = families[document];
      const int64_t index = indices[document];
      const int64_t* ranges = family == 0 ? mirror_ranges : rewrite_ranges;
      const int64_t start = ranges[index * 2];
      const int64_t stop = ranges[index * 2 + 1];
      const uint8_t* source = family == 0 ? mirror : rewrites;
      records[document] = sanitize_record(
          source + start, source + stop, family != 0);
    }
  });
  offsets[0] = 0;
  for (int64_t document = 0; document < documents; ++document) {
    offsets[document + 1] = offsets[document] + records[document].size();
  }

  const int64_t required = offsets[documents];
  required_bytes.mutable_data_ptr<int64_t>()[0] = required;
  const bool overflow = required > output_bytes.numel();
  capacity_overflow.mutable_data_ptr<bool>()[0] = overflow;
  if (overflow) {
    return;
  }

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
      const std::string& record = records[document];
      std::memcpy(target + offsets[document], record.data(), record.size());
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

TORCH_LIBRARY_IMPL(attn_demo_sparse_renderer, CPU, library) {
  library.impl("text", render_compact_text);
}
