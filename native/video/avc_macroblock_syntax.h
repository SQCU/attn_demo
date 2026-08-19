#pragma once

#include "avc_parameter_sets.h"
#include "avc_residual_syntax.h"
#include "avc_slice_headers.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace attn_demo::video {

enum class AvcIntraMacroblockKind : std::uint8_t {
  intra_4x4 = 0,
  intra_8x8 = 1,
  intra_16x16 = 2,
  pcm = 3,
};

struct AvcTransformBlockSyntax {
  std::int64_t macroblock_address{};
  std::uint8_t plane{};
  std::uint8_t block_index{};
  std::uint8_t transform_log2{};
  std::uint8_t quantization_parameter{};
  AvcResidualCategory category{};
  AvcResidualBlock residual{};
};

struct AvcIntraMacroblockSyntax {
  std::int64_t address{};
  AvcIntraMacroblockKind kind{};
  std::uint8_t coded_block_pattern{};
  std::uint8_t luma_prediction_mode{};
  std::uint8_t chroma_prediction_mode{};
  std::uint8_t luma_quantization_parameter{};
  std::array<std::int8_t, 16> luma_prediction_mode_syntax{};
  std::array<std::int8_t, 16> luma_prediction_modes{};
  std::int64_t transform_begin{};
  std::int64_t transform_end{};
};

struct AvcIntraSliceBlockProgram {
  std::vector<AvcIntraMacroblockSyntax> macroblocks;
  std::vector<AvcTransformBlockSyntax> transform_blocks;
  bool reached_end_of_slice{};
};

AvcIntraSliceBlockProgram decode_avc_intra_cabac_slice(
    const std::uint8_t* nal,
    std::size_t nal_size,
    const AvcSliceValues& slice,
    const AvcSequenceValues& sequence,
    const AvcPictureValues& picture);

}  // namespace attn_demo::video
