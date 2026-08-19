#include "avc_residual_syntax.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace attn_demo::video {
namespace {

constexpr std::size_t kCodedBlockFlagContext = 85;
constexpr std::size_t kSignificantMapContext = 105;
constexpr std::size_t kLastSignificantContext = 166;
constexpr std::size_t kGreaterThanOneContext = 227;
constexpr std::size_t kAbsoluteLevelContext = 232;
constexpr std::size_t kSignificantMap8x8Context = 402;
constexpr std::size_t kLastSignificant8x8Context = 417;
constexpr std::size_t kGreaterThanOne8x8Context = 426;
constexpr std::size_t kAbsoluteLevel8x8Context = 431;

constexpr std::array<std::int8_t, 11> kMaximumScanPosition{
    -1, 15, 14, 15, 3, 14, 63, 3, 3, 14, 14};
constexpr std::array<std::int8_t, 11> kMaximumAbsoluteContext{
    -1, 4, 4, 4, 3, 4, 4, 3, 3, 4, 4};
constexpr std::array<std::int8_t, 11> kCodedBlockFlagOffset{
    -1, 0, 4, 8, 12, 16, 0, 12, 12, 16, 16};
constexpr std::array<std::int8_t, 11> kSignificantMapOffset{
    -1, 0, 15, 29, 44, 47, 0, 44, 44, 47, 47};
constexpr std::array<std::int8_t, 11> kLevelContextOffset{
    -1, 0, 10, 20, 30, 39, 0, 30, 30, 39, 39};

constexpr std::array<std::uint8_t, 64> kSignificant8x8Context{
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5,
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7,
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11,
    12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12, 14};
constexpr std::array<std::uint8_t, 64> kLast8x8Context{
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8};

std::size_t category_index(AvcResidualCategory category) {
  const std::size_t index = static_cast<std::size_t>(category);
  if (index == 0 || index >= kMaximumScanPosition.size()) {
    throw std::runtime_error("invalid AVC residual category");
  }
  return index;
}

std::uint32_t decode_exp_bypass(AvcCabacDecoder* decoder) {
  std::uint32_t base = 0;
  unsigned suffix_bits = 0;
  while (decoder->decode_bypass() != 0) {
    if (suffix_bits == 15) {
      throw std::runtime_error("AVC coefficient level exceeds admitted syntax");
    }
    base += std::uint32_t{1} << suffix_bits;
    ++suffix_bits;
  }
  std::uint32_t suffix = 0;
  for (unsigned bit = 0; bit < suffix_bits; ++bit) {
    suffix = (suffix << 1) | decoder->decode_bypass();
  }
  return base + suffix;
}

std::uint32_t decode_absolute_level_minus_two(
    AvcCabacDecoder* decoder,
    AvcCabacContext* context) {
  if (decoder->decode_bin(context) == 0) {
    return 0;
  }
  std::uint32_t value = 0;
  unsigned decoded_bins = 1;
  std::uint8_t symbol = 0;
  do {
    ++value;
    ++decoded_bins;
    symbol = decoder->decode_bin(context);
  } while (symbol != 0 && decoded_bins != 13);
  if (symbol != 0) {
    value += decode_exp_bypass(decoder) + 1;
  }
  return value;
}

}  // namespace

bool decode_avc_coded_block_flag(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    AvcResidualCategory category,
    bool left_coded,
    bool top_coded) {
  const std::size_t index = category_index(category);
  const std::size_t context = kCodedBlockFlagContext +
      static_cast<std::size_t>(kCodedBlockFlagOffset[index]) +
      static_cast<std::size_t>(left_coded) +
      2 * static_cast<std::size_t>(top_coded);
  return decoder->decode_bin(&(*contexts)[context]) != 0;
}

AvcResidualBlock decode_avc_residual_block(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    AvcResidualCategory category,
    bool coded) {
  const std::size_t index = category_index(category);
  const std::size_t maximum = static_cast<std::size_t>(kMaximumScanPosition[index]);
  AvcResidualBlock output{};
  output.coefficient_capacity = static_cast<std::uint8_t>(maximum + 1);
  output.coded = coded;
  if (!coded) {
    return output;
  }

  const bool is_8x8 = category == AvcResidualCategory::luma_8x8;
  const std::size_t map_base = (is_8x8
      ? kSignificantMap8x8Context
      : kSignificantMapContext) +
      static_cast<std::size_t>(kSignificantMapOffset[index]);
  const std::size_t last_base = (is_8x8
      ? kLastSignificant8x8Context
      : kLastSignificantContext) +
      static_cast<std::size_t>(kSignificantMapOffset[index]);

  std::array<std::uint8_t, 64> significant{};
  bool last_found = false;
  for (std::size_t position = 0; position < maximum; ++position) {
    const std::size_t map_context = is_8x8
        ? kSignificant8x8Context[position]
        : position;
    if (decoder->decode_bin(&(*contexts)[map_base + map_context]) == 0) {
      continue;
    }
    significant[position] = 1;
    ++output.nonzero_count;
    const std::size_t last_context = is_8x8
        ? kLast8x8Context[position]
        : position;
    if (decoder->decode_bin(&(*contexts)[last_base + last_context]) != 0) {
      last_found = true;
      break;
    }
  }
  if (!last_found) {
    significant[maximum] = 1;
    ++output.nonzero_count;
  }

  const std::size_t one_base = (is_8x8
      ? kGreaterThanOne8x8Context
      : kGreaterThanOneContext) +
      static_cast<std::size_t>(kLevelContextOffset[index]);
  const std::size_t absolute_base = (is_8x8
      ? kAbsoluteLevel8x8Context
      : kAbsoluteLevelContext) +
      static_cast<std::size_t>(kLevelContextOffset[index]);
  std::size_t one_context = 1;
  std::size_t absolute_context = 0;
  const std::size_t maximum_absolute_context =
      static_cast<std::size_t>(kMaximumAbsoluteContext[index]);
  for (std::size_t reverse = maximum + 1; reverse != 0; --reverse) {
    const std::size_t position = reverse - 1;
    if (significant[position] == 0) {
      continue;
    }
    std::int32_t magnitude = 1 + decoder->decode_bin(
        &(*contexts)[one_base + one_context]);
    if (magnitude == 2) {
      magnitude += static_cast<std::int32_t>(decode_absolute_level_minus_two(
          decoder, &(*contexts)[absolute_base + absolute_context]));
      absolute_context = std::min(
          absolute_context + 1, maximum_absolute_context);
      one_context = 0;
    } else if (one_context != 0) {
      one_context = std::min<std::size_t>(one_context + 1, 4);
    }
    if (decoder->decode_bypass() != 0) {
      magnitude = -magnitude;
    }
    output.scan_coefficients[position] = magnitude;
  }
  return output;
}

}  // namespace attn_demo::video
