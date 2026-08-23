#pragma once

#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_slice_headers.h"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

// An exact translation is the zero-correction member of the AVC prediction
// adjoint.  It is intentionally a value returned by the syntax functional:
// callers neither request rows nor select a second decoder path.
struct AvcExactTranslation {
  std::int64_t reference_packet;
  int delta_x;
  int delta_y;
  bool valid;
};

__device__ inline std::uint32_t avc_rgb_residual_cell_mask(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity) {
  const std::int64_t begin = macroblock.transform_begin;
  const std::int64_t terminal = begin + macroblock.transform_count;
  if (begin < 0 || terminal > transform_capacity) return 0xffffu;
  std::uint32_t mask = 0;
  for (std::int64_t row = begin; row < terminal; ++row) {
    const AvcTransformProgramRow transform = transforms[row];
    if (transform.plane == 0) {
      if (transform.category == 1) return 0xffffu;
      if (transform.transform_log2 == 3) {
        const int first_x = (transform.block & 1) << 1;
        const int first_y = (transform.block >> 1) << 1;
        for (int y = 0; y < 2; ++y) {
          for (int x = 0; x < 2; ++x) {
            mask |= 1u << ((first_y + y) * 4 + first_x + x);
          }
        }
      } else {
        int x = 0;
        int y = 0;
        avc_luma_block_coordinates(transform.block,&x,&y);
        mask |= 1u << (y * 4 + x);
      }
      continue;
    }
    if (transform.category == 7 || transform.category == 8) {
      mask = 0xffffu;
      continue;
    }
    const int first = transform.block - (transform.plane == 1 ? 16 : 20);
    if (first < 0 || first >= 4) return 0xffffu;
    const int first_x = (first & 1) << 1;
    const int first_y = (first >> 1) << 1;
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 2; ++x) {
        mask |= 1u << ((first_y + y) * 4 + first_x + x);
      }
    }
  }
  return mask;
}

__device__ inline std::uint32_t avc_rectangle_cell_mask(
    int y0,
    int x0,
    int y1,
    int x1) {
  std::uint32_t mask = 0;
  const int cell_y0 = max(y0,0) >> 2;
  const int cell_x0 = max(x0,0) >> 2;
  const int cell_y1 = (min(y1,16) + 3) >> 2;
  const int cell_x1 = (min(x1,16) + 3) >> 2;
  for (int y = cell_y0; y < cell_y1; ++y) {
    for (int x = cell_x0; x < cell_x1; ++x) {
      mask |= 1u << (y * 4 + x);
    }
  }
  return mask;
}

__device__ inline AvcExactTranslation avc_unfiltered_exact_translation(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    std::int64_t packet,
    int address,
    const std::int32_t* bounds) {
  AvcExactTranslation output{-1,0,0,false};
  if (packet < 0 || packet >= storage.packet_capacity || address < 0 ||
      address >= storage.macroblocks_per_packet) {
    return output;
  }
  const std::int64_t topology_row =
      packet * storage.macroblocks_per_packet + address;
  if (topology_row < 0 || topology_row >= storage.topology_capacity) {
    return output;
  }
  const AvcMacroblockTopologyRow macroblock = storage.topology[topology_row];
  if (macroblock.valid == 0 || macroblock.prediction_count < 1 ||
      macroblock.nal >= metadata.slice_capacity) {
    return output;
  }
  const std::int64_t prediction_begin = macroblock.prediction_begin;
  const std::int64_t prediction_terminal =
      prediction_begin + macroblock.prediction_count;
  if (prediction_begin < 0 || prediction_terminal > prediction_capacity) {
    return output;
  }
  const std::int64_t* slice =
      metadata.slices + macroblock.nal * kAvcSliceHeaderWidth;
  const std::int64_t* picture = avc_sample_picture_row(
      metadata,slice[slice_picture_parameter_id]);
  if (picture == nullptr) return output;
  const int slice_kind = static_cast<int>(slice[slice_type]);
  const int weighted_bipred =
      static_cast<int>(picture[pps_weighted_bipred_idc]);
  const bool explicit_weight =
      (slice_kind == 0 && picture[pps_weighted_prediction] != 0) ||
      (slice_kind == 1 && weighted_bipred == 1);
  if (explicit_weight) return output;

  const int image_width = static_cast<int>(storage.image_sizes[packet * 2 + 1]);
  const int macroblock_width = (image_width + 15) >> 4;
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const int local_y0 = bounds[0] - macroblock_y * 16;
  const int local_x0 = bounds[1] - macroblock_x * 16;
  const int local_y1 = bounds[2] - macroblock_y * 16;
  const int local_x1 = bounds[3] - macroblock_x * 16;
  if ((avc_rgb_residual_cell_mask(
           macroblock,transforms,transform_capacity) &
       avc_rectangle_cell_mask(local_y0,local_x0,local_y1,local_x1)) != 0) {
    return output;
  }
  int covered_area = 0;
  for (std::int64_t row = prediction_begin; row < prediction_terminal; ++row) {
    const AvcPredictionProgramRow prediction = predictions[row];
    const int prediction_y0 = prediction.y4 * 4;
    const int prediction_x0 = prediction.x4 * 4;
    const int prediction_y1 = prediction_y0 + prediction.height4 * 4;
    const int prediction_x1 = prediction_x0 + prediction.width4 * 4;
    const int overlap_y0 = max(local_y0,prediction_y0);
    const int overlap_x0 = max(local_x0,prediction_x0);
    const int overlap_y1 = min(local_y1,prediction_y1);
    const int overlap_x1 = min(local_x1,prediction_x1);
    if (overlap_y1 <= overlap_y0 || overlap_x1 <= overlap_x0) continue;
    if (prediction.list_mask != 1 && prediction.list_mask != 2) return output;
    const int list = prediction.list_mask == 1 ? 0 : 1;
    const int reference = list == 0
        ? prediction.reference0 : prediction.reference1;
    const int motion_x = list == 0
        ? prediction.motion_x0 : prediction.motion_x1;
    const int motion_y = list == 0
        ? prediction.motion_y0 : prediction.motion_y1;
    // A multiple of eight quarter-luma units is simultaneously integral in
    // luma and 4:2:0 chroma coordinates.  The RGB moment therefore translates
    // as one rectangle rather than three channel-specific programs.
    if (reference < 0 || reference >= 32 || (motion_x & 7) != 0 ||
        (motion_y & 7) != 0) {
      return AvcExactTranslation{-1,0,0,false};
    }
    const std::int64_t reference_packet = metadata.slice_reference_ids[
        (static_cast<std::int64_t>(macroblock.nal) * 2 + list) * 32 +
        reference];
    if (reference_packet < 0 || reference_packet >= storage.packet_capacity) {
      return AvcExactTranslation{-1,0,0,false};
    }
    const AvcExactTranslation item{
        reference_packet,motion_x / 4,motion_y / 4,true};
    if (output.valid &&
        (output.reference_packet != item.reference_packet ||
         output.delta_x != item.delta_x || output.delta_y != item.delta_y)) {
      return AvcExactTranslation{-1,0,0,false};
    }
    output = item;
    covered_area +=
        (overlap_y1 - overlap_y0) * (overlap_x1 - overlap_x0);
  }
  if (covered_area != (local_y1 - local_y0) * (local_x1 - local_x0)) {
    return AvcExactTranslation{-1,0,0,false};
  }
  return output;
}

__device__ inline int avc_deblocking_mode(
    const AvcSamplePredictionMetadata& metadata,
    const AvcMacroblockTopologyRow& macroblock) {
  if (macroblock.nal >= metadata.slice_capacity) return 0;
  return static_cast<int>(metadata.slices[
      macroblock.nal * kAvcSliceHeaderWidth +
      slice_disable_deblocking_filter_idc]);
}

__device__ inline bool avc_external_boundary_is_identity(
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const AvcMacroblockTopologyRow& current,
    const AvcMacroblockTopologyRow& adjacent,
    int direction) {
  const bool vertical = direction == 0 || direction == 2;
  const bool adjacent_is_p = direction < 2;
  const AvcMacroblockTopologyRow& p = adjacent_is_p ? adjacent : current;
  const AvcMacroblockTopologyRow& q = adjacent_is_p ? current : adjacent;
  if (static_cast<std::int64_t>(p.transform_begin) + p.transform_count >
          transform_capacity ||
      static_cast<std::int64_t>(q.transform_begin) + q.transform_count >
          transform_capacity) {
    return false;
  }
  const std::uint32_t p_mask = avc_luma_coefficient_mask(
      p,transforms,transform_capacity);
  const std::uint32_t q_mask = avc_luma_coefficient_mask(
      q,transforms,transform_capacity);
  for (int segment = 0; segment < 4; ++segment) {
    const int p_x = vertical ? 3 : segment;
    const int p_y = vertical ? segment : 3;
    const int q_x = vertical ? 0 : segment;
    const int q_y = vertical ? segment : 0;
    if (avc_boundary_strength(
            p,q,predictions,prediction_capacity,metadata,p_mask,q_mask,
            p_x,p_y,q_x,q_y,true) != 0) {
      return false;
    }
  }
  return true;
}

__device__ inline bool avc_internal_boundaries_are_identity(
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const AvcMacroblockTopologyRow& macroblock,
    int local_y0,
    int local_x0,
    int local_y1,
    int local_x1) {
  if (static_cast<std::int64_t>(macroblock.transform_begin) +
          macroblock.transform_count > transform_capacity) {
    return false;
  }
  const std::uint32_t coefficient_mask = avc_luma_coefficient_mask(
      macroblock,transforms,transform_capacity);
  for (int vertical = 0; vertical < 2; ++vertical) {
    for (int edge = 1; edge < 4; ++edge) {
      if (macroblock.transform_8x8 != 0 && (edge & 1) != 0) continue;
      const int position = edge * 4;
      if (vertical != 0) {
        if (local_x1 <= position - 3 || local_x0 >= position + 3) continue;
      } else if (local_y1 <= position - 3 || local_y0 >= position + 3) {
        continue;
      }
      for (int segment = 0; segment < 4; ++segment) {
        const int p_x = vertical != 0 ? edge - 1 : segment;
        const int p_y = vertical != 0 ? segment : edge - 1;
        const int q_x = vertical != 0 ? edge : segment;
        const int q_y = vertical != 0 ? segment : edge;
        if (avc_boundary_strength(
                macroblock,macroblock,predictions,prediction_capacity,
                metadata,coefficient_mask,coefficient_mask,
                p_x,p_y,q_x,q_y,false) != 0) {
          return false;
        }
      }
    }
  }
  return true;
}

__device__ inline AvcExactTranslation avc_exact_translation_adjoint(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    std::int64_t packet,
    int address,
    const std::int32_t* bounds) {
  const AvcExactTranslation current = avc_unfiltered_exact_translation(
      storage,metadata,predictions,prediction_capacity,
      transforms,transform_capacity,packet,address,bounds);
  if (!current.valid) return current;
  const int width =
      (static_cast<int>(storage.image_sizes[packet * 2 + 1]) + 15) >> 4;
  const int height =
      (static_cast<int>(storage.image_sizes[packet * 2]) + 15) >> 4;
  const int y = address / width;
  const int x = address - y * width;
  const AvcMacroblockTopologyRow macroblock =
      storage.topology[packet * storage.macroblocks_per_packet + address];
  const int local_y0 = bounds[0] - y * 16;
  const int local_x0 = bounds[1] - x * 16;
  const int local_y1 = bounds[2] - y * 16;
  const int local_x1 = bounds[3] - x * 16;
  if (!avc_internal_boundaries_are_identity(
          metadata,predictions,prediction_capacity,
          transforms,transform_capacity,macroblock,
          local_y0,local_x0,local_y1,local_x1)) {
    return AvcExactTranslation{-1,0,0,false};
  }
  constexpr int kNeighbors[4][2] = {{0,-1},{-1,0},{0,1},{1,0}};
  for (int direction = 0; direction < 4; ++direction) {
    const int adjacent_y = y + kNeighbors[direction][0];
    const int adjacent_x = x + kNeighbors[direction][1];
    if (adjacent_y < 0 || adjacent_y >= height ||
        adjacent_x < 0 || adjacent_x >= width) {
      continue;
    }
    const int adjacent_address = adjacent_y * width + adjacent_x;
    const std::int64_t adjacent_topology_row =
        packet * storage.macroblocks_per_packet + adjacent_address;
    if (adjacent_topology_row < 0 ||
        adjacent_topology_row >= storage.topology_capacity) {
      return AvcExactTranslation{-1,0,0,false};
    }
    const AvcMacroblockTopologyRow adjacent =
        storage.topology[adjacent_topology_row];
    if (adjacent.valid == 0) return AvcExactTranslation{-1,0,0,false};
    // Left/top edges are owned by the current q block.  Right/bottom edges
    // are owned later by the adjacent q block.
    const AvcMacroblockTopologyRow owner =
        direction < 2 ? macroblock : adjacent;
    const int disable = avc_deblocking_mode(metadata,owner);
    if (disable == 1 ||
        (disable == 2 && adjacent.nal != macroblock.nal)) {
      continue;
    }
    const bool touches_filter_band = direction == 0 ? local_x0 < 3 :
        (direction == 1 ? local_y0 < 3 :
         (direction == 2 ? local_x1 > 13 : local_y1 > 13));
    if (!touches_filter_band) continue;
    if (!avc_external_boundary_is_identity(
            metadata,predictions,prediction_capacity,
            transforms,transform_capacity,
            macroblock,adjacent,direction)) {
      return AvcExactTranslation{-1,0,0,false};
    }
  }
  return current;
}

}  // namespace attn_demo::video
