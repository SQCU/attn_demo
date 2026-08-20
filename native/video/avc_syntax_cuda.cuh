#pragma once

#include "avc_parameter_sets.h"
#include "avc_residual_cuda.cuh"
#include "avc_slice_headers.h"

#include <cstdint>

namespace attn_demo::video {

struct AvcInterPartitionDevice {
  std::int8_t x;
  std::int8_t y;
  std::int8_t width;
  std::int8_t height;
  std::int8_t group;
  std::int8_t list_mask;
  std::int8_t direct;
  std::int8_t mode;
  std::uint16_t motion_y_context_terminal_bit;
  std::uint16_t motion_y_terminal_bit;
  std::uint16_t motion_y_bypass_bits;
  std::uint8_t motion_y_bypass_count;
};

__device__ inline void initialize_avc_macroblock_state(
    AvcMacroblockDeviceState* state) {
  *state = AvcMacroblockDeviceState{};
  for (int block = 0; block < 16; ++block) {
    state->luma_prediction_modes[block] = -1;
    state->reference_index[0][block] = -1;
    state->reference_index[1][block] = -1;
  }
}

__device__ inline bool avc_is_nxn(const AvcMacroblockDeviceState* state) {
  return state != nullptr &&
      (state->kind == avc_mb_intra4 || state->kind == avc_mb_intra8);
}

__device__ inline int avc_decode_intra_type(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor,
    int base,
    bool use_neighbors) {
  const int increment = use_neighbors
      ? static_cast<int>(neighbor.left != nullptr && !avc_is_nxn(neighbor.left)) +
        static_cast<int>(neighbor.top != nullptr && !avc_is_nxn(neighbor.top))
      : 0;
  if (decoder->decode_bin(contexts + base + increment) == 0) {
    return 0;
  }
  if (decoder->decode_terminate() != 0) {
    return 25;
  }
  int type = 1;
  const int cbp_luma_context = use_neighbors ? base + 3 : base + 1;
  const int cbp_chroma_context = use_neighbors ? base + 4 : base + 2;
  const int mode_context = use_neighbors ? base + 6 : base + 3;
  type += 12 * decoder->decode_bin(contexts + cbp_luma_context);
  if (decoder->decode_bin(contexts + cbp_chroma_context) != 0) {
    type += 4;
    const int second = use_neighbors ? base + 5 : cbp_chroma_context;
    if (decoder->decode_bin(contexts + second) != 0) {
      type += 4;
    }
  }
  type += 2 * decoder->decode_bin(contexts + mode_context);
  type += decoder->decode_bin(
      contexts + (use_neighbors ? base + 7 : mode_context));
  return type;
}

__device__ inline int avc_decode_p_macroblock_type(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts) {
  if (decoder->decode_bin(contexts + 14) != 0) {
    return 5 + avc_decode_intra_type(
        decoder, contexts, AvcNeighborDeviceState{nullptr, nullptr}, 17, false);
  }
  if (decoder->decode_bin(contexts + 15) != 0) {
    return decoder->decode_bin(contexts + 17) != 0 ? 1 : 2;
  }
  return decoder->decode_bin(contexts + 16) != 0 ? 3 : 0;
}

__device__ inline int avc_decode_b_macroblock_type(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor) {
  const int increment =
      static_cast<int>(neighbor.left != nullptr && !neighbor.left->direct) +
      static_cast<int>(neighbor.top != nullptr && !neighbor.top->direct);
  if (decoder->decode_bin(contexts + 27 + increment) == 0) {
    return 0;
  }
  if (decoder->decode_bin(contexts + 30) == 0) {
    return 1 + decoder->decode_bin(contexts + 32);
  }
  int type = decoder->decode_bin(contexts + 31) << 3;
  type |= decoder->decode_bin(contexts + 32) << 2;
  type |= decoder->decode_bin(contexts + 32) << 1;
  type |= decoder->decode_bin(contexts + 32);
  if (type < 8) {
    return type + 3;
  }
  if (type == 13) {
    return 23 + avc_decode_intra_type(
        decoder, contexts, AvcNeighborDeviceState{nullptr, nullptr}, 32, false);
  }
  if (type == 14) {
    return 11;
  }
  if (type == 15) {
    return 22;
  }
  type = (type << 1) | decoder->decode_bin(contexts + 32);
  return type - 4;
}

__device__ inline int avc_decode_p_subtype(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts) {
  if (decoder->decode_bin(contexts + 21) != 0) {
    return 0;
  }
  if (decoder->decode_bin(contexts + 22) == 0) {
    return 1;
  }
  return 3 - decoder->decode_bin(contexts + 23);
}

__device__ inline int avc_decode_b_subtype(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts) {
  if (decoder->decode_bin(contexts + 36) == 0) {
    return 0;
  }
  if (decoder->decode_bin(contexts + 37) == 0) {
    return 1 + decoder->decode_bin(contexts + 39);
  }
  int type = 3;
  if (decoder->decode_bin(contexts + 38) != 0) {
    if (decoder->decode_bin(contexts + 39) != 0) {
      return 11 + decoder->decode_bin(contexts + 39);
    }
    type += 4;
  }
  type += 2 * decoder->decode_bin(contexts + 39);
  type += decoder->decode_bin(contexts + 39);
  return type;
}

__device__ inline int avc_decode_skip_flag(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor,
    bool b_slice) {
  const int increment =
      static_cast<int>(neighbor.left != nullptr && !neighbor.left->skipped) +
      static_cast<int>(neighbor.top != nullptr && !neighbor.top->skipped);
  return decoder->decode_bin(contexts + 11 + (b_slice ? 13 : 0) + increment);
}

__device__ inline int avc_decode_transform_8x8(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor) {
  const int increment =
      static_cast<int>(neighbor.left != nullptr && neighbor.left->transform_8x8) +
      static_cast<int>(neighbor.top != nullptr && neighbor.top->transform_8x8);
  return decoder->decode_bin(contexts + 399 + increment);
}

__device__ inline int avc_decode_luma_mode_syntax(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts) {
  if (decoder->decode_bin(contexts + 68) != 0) {
    return -1;
  }
  int mode = 0;
  for (int bit = 0; bit < 3; ++bit) {
    mode |= decoder->decode_bin(contexts + 69) << bit;
  }
  return mode;
}

__device__ inline int avc_neighbor_luma_mode(
    const AvcMacroblockDeviceState& current,
    const AvcNeighborDeviceState& neighbor,
    int block,
    bool top) {
  int x = 0;
  int y = 0;
  avc_luma_block_xy(block, &x, &y);
  if (top && y != 0) {
    return current.luma_prediction_modes[avc_luma_xy_block(x, y - 1)];
  }
  if (!top && x != 0) {
    return current.luma_prediction_modes[avc_luma_xy_block(x - 1, y)];
  }
  const AvcMacroblockDeviceState* external = top ? neighbor.top : neighbor.left;
  if (external == nullptr) {
    return -1;
  }
  if (!avc_is_nxn(external)) {
    return 2;
  }
  return top
      ? external->luma_prediction_modes[avc_luma_xy_block(x, 3)]
      : external->luma_prediction_modes[avc_luma_xy_block(3, y)];
}

__device__ inline int avc_resolve_luma_mode(
    AvcMacroblockDeviceState* current,
    const AvcNeighborDeviceState& neighbor,
    int block,
    int syntax) {
  const int left = avc_neighbor_luma_mode(*current, neighbor, block, false);
  const int top = avc_neighbor_luma_mode(*current, neighbor, block, true);
  const int predicted = left < 0 || top < 0 ? 2 : (left < top ? left : top);
  const int mode = syntax < 0 ? predicted : syntax + (syntax >= predicted);
  current->luma_prediction_modes[block] = mode;
  return mode;
}

__device__ inline int avc_decode_chroma_mode(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor) {
  const int increment =
      static_cast<int>(neighbor.left != nullptr &&
                       neighbor.left->chroma_prediction_mode != 0) +
      static_cast<int>(neighbor.top != nullptr &&
                       neighbor.top->chroma_prediction_mode != 0);
  if (decoder->decode_bin(contexts + 64 + increment) == 0) {
    return 0;
  }
  int mode = 1;
  while (mode < 3 && decoder->decode_bin(contexts + 67) != 0) {
    ++mode;
  }
  return mode;
}

__device__ inline int avc_decode_coded_block_pattern(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcNeighborDeviceState& neighbor,
    bool has_chroma) {
  const int top = neighbor.top == nullptr ? 0 : neighbor.top->coded_block_pattern;
  const int left = neighbor.left == nullptr ? 0 : neighbor.left->coded_block_pattern;
  int bits[4];
  int increment =
      static_cast<int>(neighbor.left != nullptr && (left & 2) == 0) +
      2 * static_cast<int>(neighbor.top != nullptr && (top & 4) == 0);
  bits[0] = decoder->decode_bin(contexts + 73 + increment);
  increment = static_cast<int>(bits[0] == 0) +
      2 * static_cast<int>(neighbor.top != nullptr && (top & 8) == 0);
  bits[1] = decoder->decode_bin(contexts + 73 + increment);
  increment = static_cast<int>(neighbor.left != nullptr && (left & 8) == 0) +
      2 * static_cast<int>(bits[0] == 0);
  bits[2] = decoder->decode_bin(contexts + 73 + increment);
  increment = static_cast<int>(bits[2] == 0) +
      2 * static_cast<int>(bits[1] == 0);
  bits[3] = decoder->decode_bin(contexts + 73 + increment);
  int pattern = bits[0] | (bits[1] << 1) | (bits[2] << 2) | (bits[3] << 3);
  if (!has_chroma) {
    return pattern;
  }
  increment = static_cast<int>(neighbor.left != nullptr && (left >> 4) != 0) +
      2 * static_cast<int>(neighbor.top != nullptr && (top >> 4) != 0);
  if (decoder->decode_bin(contexts + 77 + increment) == 0) {
    return pattern;
  }
  increment = static_cast<int>(neighbor.left != nullptr && (left >> 4) == 2) +
      2 * static_cast<int>(neighbor.top != nullptr && (top >> 4) == 2);
  return pattern | ((1 + decoder->decode_bin(contexts + 81 + increment)) << 4);
}

__device__ inline int avc_decode_delta_qp(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    int previous_delta) {
  if (decoder->decode_bin(contexts + 60 + (previous_delta != 0)) == 0) {
    return 0;
  }
  int code = 1;
  if (decoder->decode_bin(contexts + 62) != 0) {
    ++code;
    while (decoder->decode_bin(contexts + 63) != 0 && decoder->error == 0) {
      ++code;
    }
  }
  const int magnitude = (code + 1) >> 1;
  return (code & 1) != 0 ? magnitude : -magnitude;
}

__device__ inline int avc_decode_reference_index(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcMacroblockDeviceState& current,
    const AvcNeighborDeviceState& neighbor,
    int list,
    int x,
    int y,
    int active_reference_count,
    bool b_slice) {
  decoder->enter_phase(21);
  if (active_reference_count <= 1) {
    return 0;
  }
  int left_ref = -1;
  int top_ref = -1;
  bool left_direct = false;
  bool top_direct = false;
  if (x != 0) {
    const int cell = y * 4 + x - 1;
    left_ref = current.reference_index[list][cell];
    left_direct = current.direct_cell[cell] != 0;
  } else if (neighbor.left != nullptr) {
    const int cell = y * 4 + 3;
    left_ref = neighbor.left->reference_index[list][cell];
    left_direct = neighbor.left->direct_cell[cell] != 0;
  }
  if (y != 0) {
    const int cell = (y - 1) * 4 + x;
    top_ref = current.reference_index[list][cell];
    top_direct = current.direct_cell[cell] != 0;
  } else if (neighbor.top != nullptr) {
    const int cell = 12 + x;
    top_ref = neighbor.top->reference_index[list][cell];
    top_direct = neighbor.top->direct_cell[cell] != 0;
  }
  int increment = static_cast<int>(left_ref > 0 && (!b_slice || !left_direct)) +
      2 * static_cast<int>(top_ref > 0 && (!b_slice || !top_direct));
  if (decoder->decode_bin(contexts + 54 + increment) == 0) {
    return 0;
  }
  int reference = 1;
  while (decoder->decode_bin(contexts + 58 + (reference > 1)) != 0 &&
         decoder->error == 0) {
    ++reference;
  }
  return reference;
}

struct AvcMotionDifferenceDeviceResult {
  int value;
  std::uint16_t context_terminal_bit;
  std::uint16_t terminal_bit;
  std::uint16_t bypass_bits;
  std::uint8_t bypass_count;
};

__device__ inline AvcMotionDifferenceDeviceResult avc_decode_mvd(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    const AvcMacroblockDeviceState& current,
    const AvcNeighborDeviceState& neighbor,
    int list,
    int x,
    int y,
    int component) {
  decoder->enter_phase(22 + component);
  int sum = 0;
  if (x != 0) {
    const int cell = y * 4 + x - 1;
    if (current.reference_index[list][cell] >= 0) {
      const int value = current.motion_difference[list][cell][component];
      sum += value < 0 ? -value : value;
    }
  } else if (neighbor.left != nullptr) {
    const int cell = y * 4 + 3;
    if (neighbor.left->reference_index[list][cell] >= 0) {
      const int value = neighbor.left->motion_difference[list][cell][component];
      sum += value < 0 ? -value : value;
    }
  }
  if (y != 0) {
    const int cell = (y - 1) * 4 + x;
    if (current.reference_index[list][cell] >= 0) {
      const int value = current.motion_difference[list][cell][component];
      sum += value < 0 ? -value : value;
    }
  } else if (neighbor.top != nullptr) {
    const int cell = 12 + x;
    if (neighbor.top->reference_index[list][cell] >= 0) {
      const int value = neighbor.top->motion_difference[list][cell][component];
      sum += value < 0 ? -value : value;
    }
  }
  const int increment = sum < 3 ? 0 : (sum > 32 ? 2 : 1);
  AvcCabacDeviceContextView base = contexts + 40 + component * 7;
  if (decoder->decode_bin(base + increment) == 0) {
    const auto bit = static_cast<std::uint16_t>(decoder->bit);
    return AvcMotionDifferenceDeviceResult{0,bit,bit,0,0};
  }
  static constexpr int position_context[8] = {0,1,2,3,3,3,3,3};
  int code = 0;
  int bin = 0;
  for (; bin < 8; ++bin) {
    if (decoder->decode_bin(base + 3 + position_context[bin]) == 0) {
      break;
    }
    ++code;
  }
  if (bin == 8) {
    const std::uint16_t context_terminal_bit =
        static_cast<std::uint16_t>(decoder->bit);
    int exponent = 3;
    int suffix = 0;
    std::uint16_t bypass_bits = 0;
    std::uint8_t bypass_count = 0;
    std::uint8_t bypass = decoder->decode_bypass();
    bypass_bits = bypass;
    ++bypass_count;
    while (bypass != 0 && exponent < 16) {
      suffix += 1 << exponent;
      ++exponent;
      bypass = decoder->decode_bypass();
      bypass_bits = static_cast<std::uint16_t>(
          (bypass_bits << 1) | bypass);
      ++bypass_count;
    }
    for (int bit = exponent - 1; bit >= 0; --bit) {
      bypass = decoder->decode_bypass();
      bypass_bits = static_cast<std::uint16_t>(
          (bypass_bits << 1) | bypass);
      ++bypass_count;
      suffix += bypass << bit;
    }
    code += suffix;
    int value = code + 1;
    bypass = decoder->decode_bypass();
    bypass_bits = static_cast<std::uint16_t>(
        (bypass_bits << 1) | bypass);
    ++bypass_count;
    if (bypass != 0) {
      value = -value;
    }
    return AvcMotionDifferenceDeviceResult{
        value,context_terminal_bit,
        static_cast<std::uint16_t>(decoder->bit),
        bypass_bits,bypass_count};
  }
  int value = code + 1;
  const std::uint16_t context_terminal_bit =
      static_cast<std::uint16_t>(decoder->bit);
  const std::uint8_t bypass = decoder->decode_bypass();
  if (bypass != 0) {
    value = -value;
  }
  return AvcMotionDifferenceDeviceResult{
      value,context_terminal_bit,
      static_cast<std::uint16_t>(decoder->bit),bypass,1};
}

struct AvcMotionCandidate {
  int reference;
  int x;
  int y;
  bool available;
};

__device__ inline AvcMotionCandidate avc_motion_candidate(
    const AvcMacroblockDeviceState& current,
    const AvcMotionVectorDeviceState& current_motion,
    const AvcNeighborDeviceState& neighbor,
    int list,
    int x,
    int y) {
  const AvcMacroblockDeviceState* state = nullptr;
  const AvcMotionVectorDeviceState* motion = nullptr;
  AvcMotionVectorDeviceView motion_view{nullptr,0};
  bool current_partition = false;
  int cell_x = x;
  int cell_y = y;
  if (x >= 0 && x < 4 && y >= 0 && y < 4) {
    state = &current;
    motion = &current_motion;
    current_partition = true;
  } else if (x < 0 && y >= 0 && y < 4) {
    state = neighbor.left;
    motion = neighbor.left_motion;
    cell_x = 3;
  } else if (y < 0 && x >= 0 && x < 4) {
    state = neighbor.top;
    motion_view = neighbor.top_motion;
    cell_y = 3;
  } else if (y < 0 && x >= 4) {
    state = neighbor.top_right;
    motion_view = neighbor.top_right_motion;
    cell_x = x - 4;
    cell_y = 3;
  } else if (x < 0 && y < 0) {
    state = neighbor.top_left;
    motion = neighbor.top_left_motion;
    cell_x = 3;
    cell_y = 3;
  }
  if (state == nullptr ||
      (motion == nullptr && motion_view.values == nullptr) ||
      (!current_partition && state->decoded == 0) ||
      cell_x < 0 || cell_x >= 4 || cell_y < 0 || cell_y >= 4) {
    return AvcMotionCandidate{-1,0,0,false};
  }
  const int cell = cell_y * 4 + cell_x;
  const int reference = state->reference_index[list][cell];
  if (reference < 0) return AvcMotionCandidate{-1,0,0,false};
  const int component = (list * 16 + cell) * 2;
  return motion != nullptr
      ? AvcMotionCandidate{
          reference,motion->values[list][cell][0],
          motion->values[list][cell][1],true}
      : AvcMotionCandidate{
          reference,
          motion_view.values[component * motion_view.component_stride],
          motion_view.values[(component + 1) * motion_view.component_stride],
          true};
}

__device__ inline int avc_motion_median(int a, int b, int c) {
  const int minimum = a < b ? (a < c ? a : c) : (b < c ? b : c);
  const int maximum = a > b ? (a > c ? a : c) : (b > c ? b : c);
  return a + b + c - minimum - maximum;
}

__device__ inline void avc_motion_vector_prediction(
    const AvcMacroblockDeviceState& current,
    const AvcMotionVectorDeviceState& current_motion,
    const AvcNeighborDeviceState& neighbor,
    int list,
    const AvcInterPartitionDevice& part,
    int reference,
    int* prediction_x,
    int* prediction_y) {
  AvcMotionCandidate a = avc_motion_candidate(
      current,current_motion,neighbor,list,part.x - 1,part.y);
  AvcMotionCandidate b = avc_motion_candidate(
      current,current_motion,neighbor,list,part.x,part.y - 1);
  AvcMotionCandidate c = avc_motion_candidate(
      current,current_motion,neighbor,list,part.x + part.width,part.y - 1);
  if (!c.available) {
    c = avc_motion_candidate(
        current,current_motion,neighbor,list,part.x - 1,part.y - 1);
  }
  if (!b.available && !c.available && a.available) {
    b = a;
    c = a;
  }
  const bool horizontal_half = part.width == 4 && part.height == 2;
  const bool vertical_half = part.width == 2 && part.height == 4;
  if (horizontal_half) {
    const AvcMotionCandidate selected = part.y == 0 ? b : a;
    if (selected.available && selected.reference == reference) {
      *prediction_x = selected.x;
      *prediction_y = selected.y;
      return;
    }
  }
  if (vertical_half) {
    const AvcMotionCandidate selected = part.x == 0 ? a : c;
    if (selected.available && selected.reference == reference) {
      *prediction_x = selected.x;
      *prediction_y = selected.y;
      return;
    }
  }
  const int matches =
      static_cast<int>(a.available && a.reference == reference) +
      static_cast<int>(b.available && b.reference == reference) +
      static_cast<int>(c.available && c.reference == reference);
  if (matches == 1) {
    const AvcMotionCandidate selected =
        a.available && a.reference == reference ? a :
        (b.available && b.reference == reference ? b : c);
    *prediction_x = selected.x;
    *prediction_y = selected.y;
    return;
  }
  *prediction_x = avc_motion_median(a.x,b.x,c.x);
  *prediction_y = avc_motion_median(a.y,b.y,c.y);
}

__device__ inline void avc_fill_partition_state(
    AvcMacroblockDeviceState* state,
    AvcMotionVectorDeviceState* motion,
    int list,
    const AvcInterPartitionDevice& part,
    int reference,
    int mvd_x,
    int mvd_y,
    int motion_x,
    int motion_y) {
  for (int y = part.y; y < part.y + part.height; ++y) {
    for (int x = part.x; x < part.x + part.width; ++x) {
      const int cell = y * 4 + x;
      state->reference_index[list][cell] = reference;
      state->motion_difference[list][cell][0] = mvd_x;
      state->motion_difference[list][cell][1] = mvd_y;
      motion->values[list][cell][0] = motion_x;
      motion->values[list][cell][1] = motion_y;
      state->direct_cell[cell] = part.direct;
    }
  }
}

__device__ inline int avc_b_list_mask(int type, int part) {
  if (type == 0) return 0;
  if (type == 1) return 1;
  if (type == 2) return 2;
  if (type == 3) return 3;
  const int pair = (type - 4) >> 1;
  const int masks[9][2] = {
      {1,1},{2,2},{1,2},{2,1},{1,3},{2,3},{3,1},{3,2},{3,3}};
  return masks[pair][part];
}

__device__ inline int avc_min_positive_reference(
    int first,
    int second) {
  if (first < 0) return second;
  if (second < 0) return first;
  return first < second ? first : second;
}

__device__ inline void avc_resolve_spatial_direct_partition(
    AvcMacroblockDeviceState* current,
    AvcMotionVectorDeviceState* current_motion,
    const AvcNeighborDeviceState& neighbor,
    AvcInterPartitionDevice* part) {
  const AvcInterPartitionDevice predictor_part{0,0,4,4,0,0,1,0};
  int references[2] = {-1,-1};
  for (int list = 0; list < 2; ++list) {
    const AvcMotionCandidate left = avc_motion_candidate(
        *current,*current_motion,neighbor,list,-1,0);
    const AvcMotionCandidate top = avc_motion_candidate(
        *current,*current_motion,neighbor,list,0,-1);
    AvcMotionCandidate diagonal = avc_motion_candidate(
        *current,*current_motion,neighbor,list,4,-1);
    if (!diagonal.available) {
      diagonal = avc_motion_candidate(
          *current,*current_motion,neighbor,list,-1,-1);
    }
    references[list] = avc_min_positive_reference(
        left.reference,
        avc_min_positive_reference(top.reference,diagonal.reference));
  }
  const bool direct_zero = references[0] < 0 && references[1] < 0;
  if (direct_zero) {
    references[0] = 0;
    references[1] = 0;
  }
  int list_mask = 0;
  for (int list = 0; list < 2; ++list) {
    if (references[list] < 0) continue;
    int motion_x = 0;
    int motion_y = 0;
    if (!direct_zero) {
      avc_motion_vector_prediction(
          *current,*current_motion,neighbor,list,predictor_part,
          references[list],&motion_x,&motion_y);
    }
    avc_fill_partition_state(
        current,current_motion,list,*part,references[list],0,0,
        motion_x,motion_y);
    list_mask |= 1 << list;
  }
  part->list_mask = static_cast<std::int8_t>(list_mask);
}

__device__ inline int avc_build_inter_partitions(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    int slice_type,
    int macroblock_type,
    AvcInterPartitionDevice* parts,
    bool* no_small_subpart) {
  decoder->enter_phase(20);
  *no_small_subpart = true;
  if (slice_type == 0 && macroblock_type < 3) {
    if (macroblock_type == 0) {
      parts[0] = {0,0,4,4,0,1,0,static_cast<std::int8_t>(macroblock_type)};
      return 1;
    }
    if (macroblock_type == 1) {
      parts[0] = {0,0,4,2,0,1,0,static_cast<std::int8_t>(macroblock_type)};
      parts[1] = {0,2,4,2,1,1,0,static_cast<std::int8_t>(macroblock_type)};
      return 2;
    }
    parts[0] = {0,0,2,4,0,1,0,static_cast<std::int8_t>(macroblock_type)};
    parts[1] = {2,0,2,4,1,1,0,static_cast<std::int8_t>(macroblock_type)};
    return 2;
  }
  if (slice_type == 1 && macroblock_type < 22) {
    if (macroblock_type == 0) {
      parts[0] = {0,0,4,4,0,0,1,static_cast<std::int8_t>(macroblock_type)};
      return 1;
    }
    if (macroblock_type <= 3) {
      parts[0] = {0,0,4,4,0,
          static_cast<std::int8_t>(avc_b_list_mask(macroblock_type,0)),
          0,static_cast<std::int8_t>(macroblock_type)};
      return 1;
    }
    const bool horizontal = (macroblock_type & 1) == 0;
    for (int part = 0; part < 2; ++part) {
      parts[part] = horizontal
          ? AvcInterPartitionDevice{
              0,static_cast<std::int8_t>(part*2),4,2,
              static_cast<std::int8_t>(part),
              static_cast<std::int8_t>(avc_b_list_mask(macroblock_type,part)),
              0,static_cast<std::int8_t>(macroblock_type)}
          : AvcInterPartitionDevice{
              static_cast<std::int8_t>(part*2),0,2,4,
              static_cast<std::int8_t>(part),
              static_cast<std::int8_t>(avc_b_list_mask(macroblock_type,part)),
              0,static_cast<std::int8_t>(macroblock_type)};
    }
    return 2;
  }
  int count = 0;
  for (int group = 0; group < 4; ++group) {
    const int subtype = slice_type == 0
        ? avc_decode_p_subtype(decoder, contexts)
        : avc_decode_b_subtype(decoder, contexts);
    const int list_mask = slice_type == 0
        ? 1
        : (subtype == 0 ? 0
           : subtype == 1 || subtype == 4 || subtype == 5 || subtype == 10 ? 1
           : subtype == 2 || subtype == 6 || subtype == 7 || subtype == 11 ? 2
           : 3);
    const bool direct = slice_type == 1 && subtype == 0;
    int width = 2;
    int height = 2;
    int sub_count = 1;
    if (slice_type == 0) {
      if (subtype == 1) { height = 1; sub_count = 2; }
      if (subtype == 2) { width = 1; sub_count = 2; }
      if (subtype == 3) { width = 1; height = 1; sub_count = 4; }
    } else {
      if (subtype == 4 || subtype == 6 || subtype == 8) {
        height = 1; sub_count = 2;
      } else if (subtype == 5 || subtype == 7 || subtype == 9) {
        width = 1; sub_count = 2;
      } else if (subtype >= 10) {
        width = 1; height = 1; sub_count = 4;
      }
    }
    *no_small_subpart &= sub_count == 1;
    const int base_x = (group & 1) * 2;
    const int base_y = (group >> 1) * 2;
    for (int sub = 0; sub < sub_count; ++sub) {
      const int x = base_x + (width == 1 ? sub % 2 : 0);
      const int y = base_y + (height == 1 ? sub / (2 / width) : 0);
      parts[count++] = AvcInterPartitionDevice{
          static_cast<std::int8_t>(x),static_cast<std::int8_t>(y),
          static_cast<std::int8_t>(width),static_cast<std::int8_t>(height),
          static_cast<std::int8_t>(group),static_cast<std::int8_t>(list_mask),
          static_cast<std::int8_t>(direct),static_cast<std::int8_t>(subtype)};
    }
  }
  return count;
}

__device__ inline AvcCabacDevicePosition avc_decode_inter_motion(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContextView contexts,
    AvcProgramDeviceWriter* writer,
    AvcMacroblockDeviceState* current,
    AvcMotionVectorDeviceState* current_motion,
    const AvcNeighborDeviceState& neighbor,
    std::int64_t macroblock_identity,
    int slice_type,
    bool force_reference_zero,
    int reference_count_l0,
    int reference_count_l1,
    bool direct_spatial,
    AvcInterPartitionDevice* parts,
    int part_count) {
  int group_reference[2][4];
  for (int list = 0; list < 2; ++list) {
    for (int group = 0; group < 4; ++group) {
      group_reference[list][group] = -1;
    }
  }
  if (direct_spatial) {
    for (int part = 0; part < part_count; ++part) {
      if (parts[part].direct) {
        avc_resolve_spatial_direct_partition(
            current,current_motion,neighbor,parts + part);
      }
    }
  }
  for (int list = 0; list < (slice_type == 1 ? 2 : 1); ++list) {
    for (int part = 0; part < part_count; ++part) {
      const auto& item = parts[part];
      if (item.direct || (item.list_mask & (1 << list)) == 0 ||
          group_reference[list][item.group] >= 0) {
        continue;
      }
      const int reference = force_reference_zero && list == 0
          ? 0
          : avc_decode_reference_index(
              decoder, contexts, *current, neighbor, list,
              item.x, item.y,
              list == 0 ? reference_count_l0 : reference_count_l1,
              slice_type == 1);
      group_reference[list][item.group] = reference;
      AvcInterPartitionDevice group_item = item;
      for (int other = part + 1; other < part_count; ++other) {
        if (parts[other].group == item.group) {
          const int x0 = group_item.x < parts[other].x ? group_item.x : parts[other].x;
          const int y0 = group_item.y < parts[other].y ? group_item.y : parts[other].y;
          const int x1 = group_item.x + group_item.width >
              parts[other].x + parts[other].width
              ? group_item.x + group_item.width
              : parts[other].x + parts[other].width;
          const int y1 = group_item.y + group_item.height >
              parts[other].y + parts[other].height
              ? group_item.y + group_item.height
              : parts[other].y + parts[other].height;
          group_item.x = x0; group_item.y = y0;
          group_item.width = x1 - x0; group_item.height = y1 - y0;
        }
      }
      avc_fill_partition_state(
          current,current_motion,list,group_item,reference,0,0,0,0);
    }
  }
  AvcCabacDevicePosition first_motion_x_exit{256,0};
  for (int list = 0; list < (slice_type == 1 ? 2 : 1); ++list) {
    for (int part = 0; part < part_count; ++part) {
      auto& item = parts[part];
      if ((item.list_mask & (1 << list)) == 0 || item.direct) {
        continue;
      }
      const AvcMotionDifferenceDeviceResult mvd_x_result = avc_decode_mvd(
          decoder, contexts, *current, neighbor, list, item.x, item.y, 0);
      const int mvd_x = mvd_x_result.value;
      if (list == 0 && part == 0) {
        first_motion_x_exit = decoder->position();
      }
      const AvcMotionDifferenceDeviceResult mvd_y_result = avc_decode_mvd(
          decoder, contexts, *current, neighbor, list, item.x, item.y, 1);
      const int mvd_y = mvd_y_result.value;
      if (list == 0) {
        item.motion_y_context_terminal_bit =
            mvd_y_result.context_terminal_bit;
        item.motion_y_terminal_bit = mvd_y_result.terminal_bit;
        item.motion_y_bypass_bits = mvd_y_result.bypass_bits;
        item.motion_y_bypass_count = mvd_y_result.bypass_count;
      }
      int prediction_x = 0;
      int prediction_y = 0;
      avc_motion_vector_prediction(
          *current,*current_motion,neighbor,list,item,
          group_reference[list][item.group],&prediction_x,&prediction_y);
      avc_fill_partition_state(
          current,current_motion,list,item,
          group_reference[list][item.group],mvd_x,mvd_y,
          prediction_x + mvd_x,prediction_y + mvd_y);
    }
  }
  for (int part = 0; part < part_count; ++part) {
    const auto& item = parts[part];
    const int cell = item.y * 4 + item.x;
    const std::int64_t prediction_row = publish_avc_prediction(
        writer,macroblock_identity,
        item.direct ? avc_mb_direct : avc_mb_inter,
        item.x,item.y,item.width,item.height,item.list_mask,
        current->reference_index[0][cell],current->reference_index[1][cell],
        current_motion->values[0][cell][0],
        current_motion->values[0][cell][1],
        current_motion->values[1][cell][0],
        current_motion->values[1][cell][1],
        item.mode);
    if (prediction_row >= 0) {
      auto& prediction = writer->output->predictions[prediction_row];
      prediction.motion_y_context_terminal_bit[0] =
          static_cast<std::uint8_t>(item.motion_y_context_terminal_bit);
      prediction.motion_y_context_terminal_bit[1] =
          static_cast<std::uint8_t>(item.motion_y_context_terminal_bit >> 8);
      prediction.motion_y_terminal_bit[0] =
          static_cast<std::uint8_t>(item.motion_y_terminal_bit);
      prediction.motion_y_terminal_bit[1] =
          static_cast<std::uint8_t>(item.motion_y_terminal_bit >> 8);
      prediction.motion_y_bypass_bits[0] =
          static_cast<std::uint8_t>(item.motion_y_bypass_bits);
      prediction.motion_y_bypass_bits[1] =
          static_cast<std::uint8_t>(item.motion_y_bypass_bits >> 8);
      prediction.motion_y_bypass_count = item.motion_y_bypass_count;
    }
  }
  return first_motion_x_exit;
}

}  // namespace attn_demo::video
