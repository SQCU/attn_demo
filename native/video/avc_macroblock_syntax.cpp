#include "avc_macroblock_syntax.h"

#include "rbsp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace attn_demo::video {
namespace {

constexpr std::size_t kIntraMacroblockTypeContext = 3;
constexpr std::size_t kChromaPredictionContext = 64;
constexpr std::size_t kLumaPredictionContext = 68;
constexpr std::size_t kCodedBlockPatternContext = 73;
constexpr std::size_t kDeltaQuantizationContext = 60;
constexpr std::size_t kTransform8x8Context = 399;

constexpr std::array<std::uint8_t, 52> kChromaQuantization{
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37,
    37, 38, 38, 38, 39, 39, 39, 39};

struct MacroblockState {
  std::uint8_t decoded{};
  AvcIntraMacroblockKind kind{};
  std::uint8_t coded_block_pattern{};
  std::uint8_t transform_8x8{};
  std::uint8_t chroma_prediction_mode{};
  std::array<std::int8_t, 16> luma_prediction_modes{};
  std::array<std::uint8_t, 3> dc_nonzero{};
  std::array<std::uint8_t, 24> ac_nonzero{};
};

struct NeighborState {
  const MacroblockState* left{};
  const MacroblockState* top{};
};

bool is_nxn(AvcIntraMacroblockKind kind) {
  return kind == AvcIntraMacroblockKind::intra_4x4 ||
      kind == AvcIntraMacroblockKind::intra_8x8;
}

NeighborState neighbors(
    const std::vector<MacroblockState>& state,
    std::int64_t address,
    std::int64_t width) {
  const std::int64_t x = address % width;
  const std::int64_t y = address / width;
  const MacroblockState* left = nullptr;
  const MacroblockState* top = nullptr;
  if (x != 0 && state[static_cast<std::size_t>(address - 1)].decoded) {
    left = &state[static_cast<std::size_t>(address - 1)];
  }
  if (y != 0 && state[static_cast<std::size_t>(address - width)].decoded) {
    top = &state[static_cast<std::size_t>(address - width)];
  }
  return NeighborState{left, top};
}

std::uint8_t decode_intra_macroblock_type(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    const NeighborState& neighbor) {
  const std::size_t context_increment =
      static_cast<std::size_t>(
          neighbor.left != nullptr && !is_nxn(neighbor.left->kind)) +
      static_cast<std::size_t>(
          neighbor.top != nullptr && !is_nxn(neighbor.top->kind));
  if (decoder->decode_bin(
          &(*contexts)[kIntraMacroblockTypeContext + context_increment]) == 0) {
    return 0;
  }
  if (decoder->decode_terminate() != 0) {
    return 25;
  }
  std::uint8_t type = 1;
  type += 12 * decoder->decode_bin(
      &(*contexts)[kIntraMacroblockTypeContext + 3]);
  if (decoder->decode_bin(
          &(*contexts)[kIntraMacroblockTypeContext + 4]) != 0) {
    type += 4;
    if (decoder->decode_bin(
            &(*contexts)[kIntraMacroblockTypeContext + 5]) != 0) {
      type += 4;
    }
  }
  type += 2 * decoder->decode_bin(
      &(*contexts)[kIntraMacroblockTypeContext + 6]);
  type += decoder->decode_bin(
      &(*contexts)[kIntraMacroblockTypeContext + 7]);
  return type;
}

bool decode_transform_8x8_flag(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    const NeighborState& neighbor) {
  const std::size_t context_increment =
      static_cast<std::size_t>(
          neighbor.left != nullptr && neighbor.left->transform_8x8 != 0) +
      static_cast<std::size_t>(
          neighbor.top != nullptr && neighbor.top->transform_8x8 != 0);
  return decoder->decode_bin(
      &(*contexts)[kTransform8x8Context + context_increment]) != 0;
}

std::int8_t decode_luma_prediction_mode_syntax(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts) {
  if (decoder->decode_bin(&(*contexts)[kLumaPredictionContext]) != 0) {
    return -1;
  }
  std::int8_t mode = 0;
  for (unsigned bit = 0; bit < 3; ++bit) {
    mode |= static_cast<std::int8_t>(
        decoder->decode_bin(&(*contexts)[kLumaPredictionContext + 1]) << bit);
  }
  return mode;
}

std::uint8_t decode_chroma_prediction_mode(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    const NeighborState& neighbor) {
  const std::size_t context_increment =
      static_cast<std::size_t>(
          neighbor.left != nullptr &&
          neighbor.left->kind != AvcIntraMacroblockKind::pcm &&
          neighbor.left->chroma_prediction_mode != 0) +
      static_cast<std::size_t>(
          neighbor.top != nullptr &&
          neighbor.top->kind != AvcIntraMacroblockKind::pcm &&
          neighbor.top->chroma_prediction_mode != 0);
  if (decoder->decode_bin(
          &(*contexts)[kChromaPredictionContext + context_increment]) == 0) {
    return 0;
  }
  std::uint8_t mode = 1;
  while (mode < 3 && decoder->decode_bin(
      &(*contexts)[kChromaPredictionContext + 3]) != 0) {
    ++mode;
  }
  return mode;
}

std::uint8_t decode_coded_block_pattern(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    const NeighborState& neighbor,
    bool has_chroma) {
  const std::uint8_t top_coded = neighbor.top == nullptr
      ? 0
      : neighbor.top->coded_block_pattern;
  const std::uint8_t left_coded = neighbor.left == nullptr
      ? 0
      : neighbor.left->coded_block_pattern;
  const auto unavailable_or_uncoded = [](
      const MacroblockState* adjacent,
      std::uint8_t pattern,
      std::uint8_t mask) {
    return adjacent == nullptr ||
        (adjacent->kind != AvcIntraMacroblockKind::pcm &&
         (pattern & mask) == 0);
  };
  std::array<std::uint8_t, 4> luma{};
  std::size_t context =
      static_cast<std::size_t>(unavailable_or_uncoded(
          neighbor.left, left_coded, 2)) +
      2 * static_cast<std::size_t>(unavailable_or_uncoded(
          neighbor.top, top_coded, 4));
  luma[0] = decoder->decode_bin(&(*contexts)[kCodedBlockPatternContext + context]);
  context = static_cast<std::size_t>(luma[0] == 0) +
      2 * static_cast<std::size_t>(unavailable_or_uncoded(
          neighbor.top, top_coded, 8));
  luma[1] = decoder->decode_bin(&(*contexts)[kCodedBlockPatternContext + context]);
  context = static_cast<std::size_t>(unavailable_or_uncoded(
      neighbor.left, left_coded, 8)) +
      2 * static_cast<std::size_t>(luma[0] == 0);
  luma[2] = decoder->decode_bin(&(*contexts)[kCodedBlockPatternContext + context]);
  context = static_cast<std::size_t>(luma[2] == 0) +
      2 * static_cast<std::size_t>(luma[1] == 0);
  luma[3] = decoder->decode_bin(&(*contexts)[kCodedBlockPatternContext + context]);
  std::uint8_t pattern = luma[0] | (luma[1] << 1) |
      (luma[2] << 2) | (luma[3] << 3);
  if (!has_chroma) {
    return pattern;
  }
  context = static_cast<std::size_t>(
      neighbor.left != nullptr &&
      (neighbor.left->kind == AvcIntraMacroblockKind::pcm ||
       (left_coded >> 4) != 0)) +
      2 * static_cast<std::size_t>(
          neighbor.top != nullptr &&
          (neighbor.top->kind == AvcIntraMacroblockKind::pcm ||
           (top_coded >> 4) != 0));
  const std::uint8_t chroma_present = decoder->decode_bin(
      &(*contexts)[kCodedBlockPatternContext + 4 + context]);
  if (chroma_present == 0) {
    return pattern;
  }
  context = static_cast<std::size_t>(
      neighbor.left != nullptr &&
      (neighbor.left->kind == AvcIntraMacroblockKind::pcm ||
       (left_coded >> 4) == 2)) +
      2 * static_cast<std::size_t>(
          neighbor.top != nullptr &&
          (neighbor.top->kind == AvcIntraMacroblockKind::pcm ||
           (top_coded >> 4) == 2));
  const std::uint8_t chroma_ac = decoder->decode_bin(
      &(*contexts)[kCodedBlockPatternContext + 8 + context]);
  return pattern | static_cast<std::uint8_t>((1 + chroma_ac) << 4);
}

std::int32_t decode_delta_quantization(
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    std::int32_t previous_delta) {
  if (decoder->decode_bin(
          &(*contexts)[kDeltaQuantizationContext + (previous_delta != 0)]) == 0) {
    return 0;
  }
  std::uint32_t code = 1;
  if (decoder->decode_bin(
          &(*contexts)[kDeltaQuantizationContext + 2]) != 0) {
    ++code;
    while (decoder->decode_bin(
        &(*contexts)[kDeltaQuantizationContext + 3]) != 0) {
      ++code;
    }
  }
  const std::int32_t magnitude = static_cast<std::int32_t>((code + 1) >> 1);
  return (code & 1) != 0 ? magnitude : -magnitude;
}

std::uint8_t chroma_qp(std::int32_t luma_qp, std::int64_t offset) {
  const std::int64_t index = std::clamp<std::int64_t>(luma_qp + offset, 0, 51);
  return kChromaQuantization[static_cast<std::size_t>(index)];
}

std::array<std::size_t, 2> luma_block_xy(std::size_t block) {
  const std::size_t group = block >> 2;
  const std::size_t within = block & 3;
  return {
      2 * (group & 1) + (within & 1),
      2 * (group >> 1) + (within >> 1)};
}

std::size_t luma_xy_block(std::size_t x, std::size_t y) {
  const std::size_t group = 2 * (y >> 1) + (x >> 1);
  const std::size_t within = 2 * (y & 1) + (x & 1);
  return 4 * group + within;
}

std::int8_t luma_neighbor_mode(
    const MacroblockState& current,
    const NeighborState& neighbor,
    std::size_t block,
    bool top) {
  const auto xy = luma_block_xy(block);
  const std::size_t x = xy[0];
  const std::size_t y = xy[1];
  if (top && y != 0) {
    return current.luma_prediction_modes[luma_xy_block(x, y - 1)];
  }
  if (!top && x != 0) {
    return current.luma_prediction_modes[luma_xy_block(x - 1, y)];
  }
  const MacroblockState* external = top ? neighbor.top : neighbor.left;
  if (external == nullptr) {
    return -1;
  }
  if (!is_nxn(external->kind)) {
    return 2;
  }
  return top
      ? external->luma_prediction_modes[luma_xy_block(x, 3)]
      : external->luma_prediction_modes[luma_xy_block(3, y)];
}

std::int8_t resolve_luma_prediction_mode(
    MacroblockState* state,
    const NeighborState& neighbor,
    std::size_t block,
    std::int8_t syntax) {
  const std::int8_t left = luma_neighbor_mode(*state, neighbor, block, false);
  const std::int8_t top = luma_neighbor_mode(*state, neighbor, block, true);
  const std::int8_t predicted = left < 0 || top < 0
      ? 2
      : std::min(left, top);
  const std::int8_t mode = syntax < 0
      ? predicted
      : static_cast<std::int8_t>(syntax + (syntax >= predicted));
  state->luma_prediction_modes[block] = mode;
  return mode;
}

bool neighbor_ac_nonzero(
    const MacroblockState& current,
    const NeighborState& neighbor,
    std::size_t block,
    bool top) {
  std::size_t x = 0;
  std::size_t y = 0;
  std::size_t plane_base = 0;
  std::size_t width = 4;
  std::size_t height = 4;
  if (block < 16) {
    const auto xy = luma_block_xy(block);
    x = xy[0];
    y = xy[1];
  } else {
    plane_base = block < 20 ? 16 : 20;
    const std::size_t local = block - plane_base;
    x = local & 1;
    y = local >> 1;
    width = 2;
    height = 2;
  }
  if (top && y != 0) {
    const std::size_t local = plane_base == 0
        ? luma_xy_block(x, y - 1)
        : plane_base + (y - 1) * width + x;
    return current.ac_nonzero[local] != 0;
  }
  if (!top && x != 0) {
    const std::size_t local = plane_base == 0
        ? luma_xy_block(x - 1, y)
        : plane_base + y * width + (x - 1);
    return current.ac_nonzero[local] != 0;
  }
  const MacroblockState* external = top ? neighbor.top : neighbor.left;
  if (external == nullptr) {
    return true;
  }
  if (external->kind == AvcIntraMacroblockKind::pcm) {
    return true;
  }
  const std::size_t external_block = plane_base == 0
      ? (top ? luma_xy_block(x, height - 1) : luma_xy_block(width - 1, y))
      : (top
          ? plane_base + (height - 1) * width + x
          : plane_base + y * width + (width - 1));
  return external->ac_nonzero[external_block] != 0;
}

bool neighbor_dc_nonzero(
    const NeighborState& neighbor,
    std::size_t plane,
    bool top) {
  const MacroblockState* external = top ? neighbor.top : neighbor.left;
  if (external == nullptr || external->kind == AvcIntraMacroblockKind::pcm) {
    return true;
  }
  return external->dc_nonzero[plane] != 0;
}

void append_residual(
    AvcIntraSliceBlockProgram* program,
    MacroblockState* state,
    AvcCabacDecoder* decoder,
    std::array<AvcCabacContext, kAvcCabacContextCount>* contexts,
    const NeighborState& neighbor,
    std::int64_t macroblock,
    std::uint8_t plane,
    std::uint8_t block,
    std::uint8_t transform_log2,
    std::uint8_t qp,
    AvcResidualCategory category,
    bool implicit_coded) {
  decoder->set_syntax_phase(
      100 + static_cast<std::int64_t>(category));
  const bool dc = category == AvcResidualCategory::luma_intra16_dc ||
      category == AvcResidualCategory::chroma_u_dc ||
      category == AvcResidualCategory::chroma_v_dc;
  const std::size_t state_plane = plane;
  const bool left = dc
      ? neighbor_dc_nonzero(neighbor, state_plane, false)
      : neighbor_ac_nonzero(*state, neighbor, block, false);
  const bool top = dc
      ? neighbor_dc_nonzero(neighbor, state_plane, true)
      : neighbor_ac_nonzero(*state, neighbor, block, true);
  const bool coded = implicit_coded || decode_avc_coded_block_flag(
      decoder, contexts, category, left, top);
  AvcResidualBlock residual = decode_avc_residual_block(
      decoder, contexts, category, coded);
  if (dc) {
    state->dc_nonzero[state_plane] = residual.nonzero_count != 0;
  } else if (transform_log2 == 3) {
    const std::size_t first = static_cast<std::size_t>(block) * 4;
    for (std::size_t index = 0; index < 4; ++index) {
      state->ac_nonzero[first + index] = residual.nonzero_count != 0;
    }
  } else {
    state->ac_nonzero[block] = residual.nonzero_count != 0;
  }
  if (residual.nonzero_count == 0) {
    return;
  }
  program->transform_blocks.push_back(AvcTransformBlockSyntax{
      macroblock,
      plane,
      block,
      transform_log2,
      qp,
      category,
      residual});
}

}  // namespace

AvcIntraSliceBlockProgram decode_avc_intra_cabac_slice(
    const std::uint8_t* nal,
    std::size_t nal_size,
    const AvcSliceValues& slice,
    const AvcSequenceValues& sequence,
    const AvcPictureValues& picture) {
  if (slice[slice_type] != 2 || slice[slice_entropy_coding_mode] == 0) {
    throw std::runtime_error("native AVC block decoder admits CABAC I slices");
  }
  if (sequence[sps_frame_macroblocks_only] == 0 ||
      sequence[sps_chroma_format_idc] != 1 ||
      sequence[sps_separate_colour_plane] != 0 ||
      sequence[sps_bit_depth_luma] != 8 ||
      sequence[sps_bit_depth_chroma] != 8 ||
      picture[pps_num_slice_groups] != 1) {
    throw std::runtime_error("native AVC block decoder admits progressive 4:2:0 pictures");
  }
  const std::vector<std::uint8_t> rbsp = remove_emulation_prevention(
      nal + 1, nal_size - 1);
  AvcCabacDecoder decoder(
      rbsp.data(), rbsp.size(),
      static_cast<std::size_t>(slice[slice_data_bit_offset]));
  auto contexts = initialize_avc_cabac_contexts(
      slice[slice_type], slice[slice_cabac_init_idc], slice[slice_qp]);
  const std::int64_t width = sequence[sps_width_macroblocks];
  const std::int64_t height = sequence[sps_height_map_units];
  const std::int64_t macroblock_count = width * height;
  std::vector<MacroblockState> states(
      static_cast<std::size_t>(macroblock_count));
  AvcIntraSliceBlockProgram program{};
  std::int32_t previous_delta_qp = 0;
  std::int32_t current_qp = static_cast<std::int32_t>(slice[slice_qp]);
  std::int64_t first_nxn_address = -1;
  for (std::int64_t address = slice[slice_first_macroblock];
       address < macroblock_count;
       ++address) {
    decoder.set_syntax_address(address);
    const NeighborState neighbor = neighbors(states, address, width);
    MacroblockState& state = states[static_cast<std::size_t>(address)];
    decoder.set_syntax_phase(1);
    const std::uint8_t raw_type = decode_intra_macroblock_type(
        &decoder, &contexts, neighbor);
    if (raw_type == 25) {
      throw std::runtime_error("native AVC block decoder has not admitted I_PCM");
    }
    AvcIntraMacroblockSyntax syntax{};
    syntax.address = address;
    syntax.transform_begin = static_cast<std::int64_t>(
        program.transform_blocks.size());
    if (raw_type == 0) {
      if (first_nxn_address < 0) {
        first_nxn_address = address;
        decoder.set_syntax_auxiliary(first_nxn_address);
      }
      decoder.set_syntax_phase(2);
      state.transform_8x8 = picture[pps_transform_8x8_mode]
          ? decode_transform_8x8_flag(&decoder, &contexts, neighbor)
          : 0;
      state.kind = state.transform_8x8
          ? AvcIntraMacroblockKind::intra_8x8
          : AvcIntraMacroblockKind::intra_4x4;
      syntax.kind = state.kind;
      syntax.luma_prediction_mode_syntax.fill(-2);
      const std::size_t mode_count = state.transform_8x8 ? 4 : 16;
      for (std::size_t mode = 0; mode < mode_count; ++mode) {
        decoder.set_syntax_phase(3);
        const std::int8_t mode_syntax =
            decode_luma_prediction_mode_syntax(&decoder, &contexts);
        syntax.luma_prediction_mode_syntax[mode] = mode_syntax;
        const std::size_t first_block = state.transform_8x8 ? mode * 4 : mode;
        const std::int8_t resolved = resolve_luma_prediction_mode(
            &state, neighbor, first_block, mode_syntax);
        syntax.luma_prediction_modes[first_block] = resolved;
        if (state.transform_8x8) {
          for (std::size_t within = 1; within < 4; ++within) {
            state.luma_prediction_modes[first_block + within] = resolved;
            syntax.luma_prediction_modes[first_block + within] = resolved;
          }
        }
      }
      decoder.set_syntax_phase(4);
      state.chroma_prediction_mode = decode_chroma_prediction_mode(
          &decoder, &contexts, neighbor);
      decoder.set_syntax_phase(5);
      state.coded_block_pattern = decode_coded_block_pattern(
          &decoder,
          &contexts,
          neighbor,
          sequence[sps_chroma_format_idc] != 0);
    } else {
      state.kind = AvcIntraMacroblockKind::intra_16x16;
      syntax.kind = state.kind;
      syntax.luma_prediction_mode = static_cast<std::uint8_t>((raw_type - 1) & 3);
      syntax.luma_prediction_mode_syntax.fill(-2);
      syntax.luma_prediction_modes.fill(
          static_cast<std::int8_t>(syntax.luma_prediction_mode));
      state.luma_prediction_modes = syntax.luma_prediction_modes;
      const std::uint8_t pattern_index = static_cast<std::uint8_t>((raw_type - 1) >> 2);
      state.coded_block_pattern = static_cast<std::uint8_t>(
          (pattern_index >= 3 ? 15 : 0) | ((pattern_index % 3) << 4));
      decoder.set_syntax_phase(4);
      state.chroma_prediction_mode = decode_chroma_prediction_mode(
          &decoder, &contexts, neighbor);
    }
    syntax.coded_block_pattern = state.coded_block_pattern;
    syntax.chroma_prediction_mode = state.chroma_prediction_mode;
    const std::uint8_t luma_pattern = state.coded_block_pattern & 15;
    const std::uint8_t chroma_pattern = state.coded_block_pattern >> 4;
    if (state.coded_block_pattern != 0 ||
        state.kind == AvcIntraMacroblockKind::intra_16x16) {
      decoder.set_syntax_phase(6);
      previous_delta_qp = decode_delta_quantization(
          &decoder, &contexts, previous_delta_qp);
      current_qp = (current_qp + previous_delta_qp + 52) % 52;
    } else {
      previous_delta_qp = 0;
    }
    syntax.luma_quantization_parameter = static_cast<std::uint8_t>(current_qp);
    const std::uint8_t qp_u = chroma_qp(
        current_qp, picture[pps_chroma_qp_offset]);
    const std::uint8_t qp_v = chroma_qp(
        current_qp, picture[pps_second_chroma_qp_offset]);

    if (state.kind == AvcIntraMacroblockKind::intra_16x16) {
      append_residual(
          &program, &state, &decoder, &contexts, neighbor, address,
          0, 0, 2, static_cast<std::uint8_t>(current_qp),
          AvcResidualCategory::luma_intra16_dc, false);
      if (luma_pattern != 0) {
        for (std::uint8_t block = 0; block < 16; ++block) {
          append_residual(
              &program, &state, &decoder, &contexts, neighbor, address,
              0, block, 2, static_cast<std::uint8_t>(current_qp),
              AvcResidualCategory::luma_intra16_ac, false);
        }
      }
    } else if (state.transform_8x8) {
      for (std::uint8_t block = 0; block < 4; ++block) {
        if ((luma_pattern & (1 << block)) != 0) {
          append_residual(
              &program, &state, &decoder, &contexts, neighbor, address,
              0, block, 3, static_cast<std::uint8_t>(current_qp),
              AvcResidualCategory::luma_8x8, true);
        }
      }
    } else {
      for (std::uint8_t block = 0; block < 16; ++block) {
        if ((luma_pattern & (1 << (block >> 2))) != 0) {
          append_residual(
              &program, &state, &decoder, &contexts, neighbor, address,
              0, block, 2, static_cast<std::uint8_t>(current_qp),
              AvcResidualCategory::luma_4x4, false);
        }
      }
    }
    if (chroma_pattern != 0) {
      append_residual(
          &program, &state, &decoder, &contexts, neighbor, address,
          1, 16, 2, qp_u, AvcResidualCategory::chroma_u_dc, false);
      append_residual(
          &program, &state, &decoder, &contexts, neighbor, address,
          2, 20, 2, qp_v, AvcResidualCategory::chroma_v_dc, false);
    }
    if (chroma_pattern == 2) {
      for (std::uint8_t block = 16; block < 20; ++block) {
        append_residual(
            &program, &state, &decoder, &contexts, neighbor, address,
            1, block, 2, qp_u, AvcResidualCategory::chroma_u_ac, false);
      }
      for (std::uint8_t block = 20; block < 24; ++block) {
        append_residual(
            &program, &state, &decoder, &contexts, neighbor, address,
            2, block, 2, qp_v, AvcResidualCategory::chroma_v_ac, false);
      }
    }
    state.decoded = 1;
    syntax.transform_end = static_cast<std::int64_t>(
        program.transform_blocks.size());
    program.macroblocks.push_back(syntax);
    decoder.set_syntax_phase(7);
    if (decoder.decode_terminate() != 0) {
      program.reached_end_of_slice = true;
      break;
    }
  }
  return program;
}

}  // namespace attn_demo::video
