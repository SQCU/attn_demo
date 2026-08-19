#pragma once

#include "avc_parameter_sets.h"
#include "avc_slice_headers.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace attn_demo::video {

constexpr std::size_t kAvcMacroblockProgramWidth = 42;
constexpr std::size_t kAvcTransformProgramWidth = 9;

using AvcMacroblockProgramRow =
    std::array<std::int64_t, kAvcMacroblockProgramWidth>;
using AvcTransformProgramRow =
    std::array<std::int64_t, kAvcTransformProgramWidth>;

struct AvcBlockProgramRelation {
  std::vector<AvcMacroblockProgramRow> macroblocks;
  std::vector<AvcTransformProgramRow> transform_blocks;
  std::vector<std::int64_t> transform_coefficient_offsets;
  std::vector<std::uint8_t> coefficient_scan_positions;
  std::vector<std::int32_t> coefficient_values;
};

AvcBlockProgramRelation decode_avc_intra_block_program(
    const std::uint8_t* packet_bytes,
    const std::int64_t* nal_offsets,
    const std::int64_t* nal_sizes,
    std::size_t nal_count,
    const std::vector<AvcSliceValues>& slices,
    const std::vector<AvcSequenceValues>& sequences,
    const std::vector<AvcPictureValues>& pictures);

}  // namespace attn_demo::video
