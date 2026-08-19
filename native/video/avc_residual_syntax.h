#pragma once

#include "avc_cabac_core.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace attn_demo::video {

enum class AvcResidualCategory : std::uint8_t {
  luma_intra16_dc = 1,
  luma_intra16_ac = 2,
  luma_4x4 = 3,
  chroma_dc = 4,
  chroma_ac = 5,
  luma_8x8 = 6,
  chroma_u_dc = 7,
  chroma_v_dc = 8,
  chroma_u_ac = 9,
  chroma_v_ac = 10,
};

struct AvcResidualBlock {
  std::array<std::int32_t, 64> scan_coefficients{};
  std::uint8_t coefficient_capacity{};
  std::uint8_t nonzero_count{};
  bool coded{};
};

bool decode_avc_coded_block_flag(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    AvcResidualCategory category,
    bool left_coded,
    bool top_coded);

AvcResidualBlock decode_avc_residual_block(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    AvcResidualCategory category,
    bool coded);

}  // namespace attn_demo::video
