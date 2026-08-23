#pragma once

#include "avc_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_slice_headers.h"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcMotionDescriptor {
  std::int64_t reference[2];
  int x[2];
  int y[2];
  int count;
};

__device__ inline const AvcPredictionProgramRow* avc_prediction_at_cell(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    int x,
    int y) {
  const std::int64_t terminal =
      static_cast<std::int64_t>(macroblock.prediction_begin) +
      macroblock.prediction_count;
  if (terminal > prediction_capacity) return nullptr;
  for (std::int64_t row = macroblock.prediction_begin; row < terminal; ++row) {
    const auto* prediction = predictions + row;
    if (x >= prediction->x4 && x < prediction->x4 + prediction->width4 &&
        y >= prediction->y4 && y < prediction->y4 + prediction->height4) {
      return prediction;
    }
  }
  return nullptr;
}

__device__ inline std::uint32_t avc_luma_coefficient_mask(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity) {
  const std::int64_t terminal =
      static_cast<std::int64_t>(macroblock.transform_begin) +
      macroblock.transform_count;
  if (terminal > transform_capacity) return 0;
  std::uint32_t mask = 0;
  for (std::int64_t row = macroblock.transform_begin; row < terminal; ++row) {
    const AvcTransformProgramRow transform = transforms[row];
    if (transform.plane != 0) continue;
    if (transform.category == 1) return 0xffffu;
    if (transform.transform_log2 == 3) {
      const int first_x = (transform.block & 1) << 1;
      const int first_y = (transform.block >> 1) << 1;
      for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
          mask |= 1u << ((first_y + y) * 4 + first_x + x);
        }
      }
      continue;
    }
    int block_x = 0;
    int block_y = 0;
    avc_luma_block_coordinates(transform.block,&block_x,&block_y);
    mask |= 1u << (block_y * 4 + block_x);
  }
  return mask;
}

__device__ inline AvcMotionDescriptor avc_motion_descriptor(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcSamplePredictionMetadata& metadata,
    int cell_x,
    int cell_y) {
  AvcMotionDescriptor output{{-1,-1},{0,0},{0,0},0};
  const auto* prediction = avc_prediction_at_cell(
      macroblock,predictions,prediction_capacity,cell_x,cell_y);
  if (prediction == nullptr || macroblock.nal >= metadata.slice_capacity) {
    return output;
  }
  const int references[2] = {prediction->reference0,prediction->reference1};
  const int motion_x[2] = {prediction->motion_x0,prediction->motion_x1};
  const int motion_y[2] = {prediction->motion_y0,prediction->motion_y1};
  for (int list = 0; list < 2; ++list) {
    if ((prediction->list_mask & (1 << list)) == 0 || references[list] < 0 ||
        references[list] >= 32) {
      continue;
    }
    const int destination = output.count++;
    output.reference[destination] = metadata.slice_reference_ids[
        (static_cast<std::int64_t>(macroblock.nal) * 2 + list) * 32 +
        references[list]];
    output.x[destination] = motion_x[list];
    output.y[destination] = motion_y[list];
  }
  return output;
}

__device__ inline bool avc_motion_different(
    const AvcMotionDescriptor& first,
    const AvcMotionDescriptor& second) {
  if (first.count != second.count) return true;
  if (first.count == 0) return false;
  if (first.count == 1) {
    return first.reference[0] != second.reference[0] ||
        avc_deblock_absolute(first.x[0] - second.x[0]) >= 4 ||
        avc_deblock_absolute(first.y[0] - second.y[0]) >= 4;
  }
  const bool straight =
      first.reference[0] == second.reference[0] &&
      first.reference[1] == second.reference[1];
  const bool crossed =
      first.reference[0] == second.reference[1] &&
      first.reference[1] == second.reference[0];
  if (!straight && !crossed) return true;
  const bool straight_close = straight &&
      avc_deblock_absolute(first.x[0] - second.x[0]) < 4 &&
      avc_deblock_absolute(first.y[0] - second.y[0]) < 4 &&
      avc_deblock_absolute(first.x[1] - second.x[1]) < 4 &&
      avc_deblock_absolute(first.y[1] - second.y[1]) < 4;
  const bool crossed_close = crossed &&
      avc_deblock_absolute(first.x[0] - second.x[1]) < 4 &&
      avc_deblock_absolute(first.y[0] - second.y[1]) < 4 &&
      avc_deblock_absolute(first.x[1] - second.x[0]) < 4 &&
      avc_deblock_absolute(first.y[1] - second.y[0]) < 4;
  return !straight_close && !crossed_close;
}

__device__ inline int avc_boundary_strength(
    const AvcMacroblockTopologyRow& p,
    const AvcMacroblockTopologyRow& q,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcSamplePredictionMetadata& metadata,
    std::uint32_t p_coefficient_mask,
    std::uint32_t q_coefficient_mask,
    int p_x,
    int p_y,
    int q_x,
    int q_y,
    bool macroblock_edge) {
  const bool intra = p.kind <= avc_mb_intra16 || p.kind == avc_mb_pcm ||
      q.kind <= avc_mb_intra16 || q.kind == avc_mb_pcm;
  if (intra) return macroblock_edge ? 4 : 3;
  if ((p_coefficient_mask & (1u << (p_y * 4 + p_x))) != 0 ||
      (q_coefficient_mask & (1u << (q_y * 4 + q_x))) != 0) {
    return 2;
  }
  return avc_motion_different(
      avc_motion_descriptor(
          p,predictions,prediction_capacity,metadata,p_x,p_y),
      avc_motion_descriptor(
          q,predictions,prediction_capacity,metadata,q_x,q_y)) ? 1 : 0;
}

__device__ inline int avc_macroblock_qp(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcSamplePredictionMetadata& metadata,
    int plane) {
  if (macroblock.kind == avc_mb_pcm && plane == 0) return 0;
  if (plane == 0 || macroblock.nal >= metadata.slice_capacity) {
    return macroblock.qp;
  }
  const std::int64_t* slice =
      metadata.slices + macroblock.nal * kAvcSliceHeaderWidth;
  const std::int64_t* picture = avc_sample_picture_row(
      metadata,slice[slice_picture_parameter_id]);
  if (picture == nullptr) return macroblock.qp;
  return avc_chroma_quantization_parameter(
      macroblock.kind == avc_mb_pcm ? 0 : macroblock.qp,
      static_cast<int>(picture[
          plane == 1 ? pps_chroma_qp_offset : pps_second_chroma_qp_offset]));
}

__device__ inline void avc_filter_sparse_edge(
    std::uint8_t* p_values,
    std::uint8_t* q_values,
    int p_base,
    int q_base,
    int step,
    int boundary_strength,
    int qp_p,
    int qp_q,
    int offset_a,
    int offset_b,
    bool chroma_style) {
  int p[4];
  int q[4];
  for (int item = 0; item < 4; ++item) {
    p[item] = p_values[p_base - item * step];
    q[item] = q_values[q_base + item * step];
  }
  avc_deblock_sample_set(
      p,q,boundary_strength,qp_p,qp_q,offset_a,offset_b,chroma_style);
  for (int item = 0; item < 3; ++item) {
    p_values[p_base - item * step] = static_cast<std::uint8_t>(p[item]);
    q_values[q_base + item * step] = static_cast<std::uint8_t>(q[item]);
  }
}

__device__ inline bool avc_sample_requires_deblocked(
    const AvcSparseSampleStorage& storage,
    std::int64_t row) {
  return row >= 0 && row < storage.unique_capacity &&
      (storage.requirements[row] & kAvcDeblockedSamples) != 0;
}

__device__ inline void avc_deblock_macroblock_samples_at(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    std::int64_t packet,
    int address,
    std::int64_t unique) {
  const int lane = threadIdx.x & 31;
  const int image_width =
      static_cast<int>(storage.image_sizes[packet * 2 + 1]);
  const int macroblock_width = (image_width + 15) >> 4;
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const std::int64_t topology_row =
      packet * storage.macroblocks_per_packet + address;
  if (topology_row < 0 || topology_row >= storage.topology_capacity) return;
  const AvcMacroblockTopologyRow current = storage.topology[topology_row];
  if (current.valid == 0 || current.nal >= metadata.slice_capacity) return;
  const std::int64_t* slice =
      metadata.slices + current.nal * kAvcSliceHeaderWidth;
  const int disable =
      static_cast<int>(slice[slice_disable_deblocking_filter_idc]);
  if (disable == 1) {
    if (lane == 0 && avc_sample_requires_deblocked(storage,unique)) {
      __threadfence();
      storage.states[unique] = 2;
    }
    return;
  }
  std::uint8_t* q_values =
      storage.values + unique * kAvcMacroblockSampleCount;
  const bool current_required = avc_sample_requires_deblocked(storage,unique);
  std::uint32_t current_coefficient_mask = lane == 0
      ? avc_luma_coefficient_mask(current,transforms,transform_capacity) : 0;
  current_coefficient_mask = __shfl_sync(
      0xffffffff,current_coefficient_mask,0);
  for (int vertical = 1; vertical >= 0; --vertical) {
    const int edges = vertical != 0 ? 4 : 4;
    for (int edge = 0; edge < edges; ++edge) {
      const bool external = edge == 0;
      if (!external && current.transform_8x8 != 0 && (edge & 1) != 0) {
        continue;
      }
      std::int64_t p_unique = unique;
      AvcMacroblockTopologyRow adjacent = current;
      std::uint8_t* p_values = q_values;
      bool adjacent_required = current_required;
      std::uint32_t adjacent_coefficient_mask = current_coefficient_mask;
      if (external) {
        const int neighbor_x = macroblock_x - (vertical != 0 ? 1 : 0);
        const int neighbor_y = macroblock_y - (vertical != 0 ? 0 : 1);
        if (neighbor_x < 0 || neighbor_y < 0) continue;
        const int neighbor_address =
            neighbor_y * macroblock_width + neighbor_x;
        p_unique = avc_sample_storage_row(storage,packet,neighbor_address);
        if (p_unique < 0 || p_unique >= storage.unique_capacity ||
            storage.states[p_unique] < 1) {
          continue;
        }
        const std::int64_t neighbor_topology =
            packet * storage.macroblocks_per_packet + neighbor_address;
        if (neighbor_topology < 0 ||
            neighbor_topology >= storage.topology_capacity) {
          continue;
        }
        adjacent = storage.topology[neighbor_topology];
        if (disable == 2 && adjacent.nal != current.nal) continue;
        p_values = storage.values + p_unique * kAvcMacroblockSampleCount;
        adjacent_required = avc_sample_requires_deblocked(storage,p_unique);
        if (!current_required && !adjacent_required) continue;
        adjacent_coefficient_mask = lane == 0
            ? avc_luma_coefficient_mask(
                  adjacent,transforms,transform_capacity) : 0;
        adjacent_coefficient_mask = __shfl_sync(
            0xffffffff,adjacent_coefficient_mask,0);
      } else if (!current_required) {
        continue;
      }
      int luma_segment_strength = 0;
      if (lane < 4) {
        const int q_cell_x = vertical != 0 ? edge : lane;
        const int q_cell_y = vertical != 0 ? lane : edge;
        const int p_cell_x = external && vertical != 0 ? 3 :
            (vertical != 0 ? edge - 1 : q_cell_x);
        const int p_cell_y = external && vertical == 0 ? 3 :
            (vertical != 0 ? q_cell_y : edge - 1);
        luma_segment_strength = avc_boundary_strength(
            adjacent,current,predictions,prediction_capacity,
            metadata,
            adjacent_coefficient_mask,current_coefficient_mask,
            p_cell_x,p_cell_y,q_cell_x,q_cell_y,external);
      }
      int adjacent_qp = lane == 0
          ? avc_macroblock_qp(adjacent,metadata,0) : 0;
      int current_qp = lane == 0
          ? avc_macroblock_qp(current,metadata,0) : 0;
      adjacent_qp = __shfl_sync(0xffffffff,adjacent_qp,0);
      current_qp = __shfl_sync(0xffffffff,current_qp,0);
      const int luma_strength = __shfl_sync(
          0xffffffff,luma_segment_strength,(lane & 15) >> 2);
      if (lane < 16) {
        const int line = lane;
        const int p_base = external
            ? (vertical != 0 ? line * 16 + 15 : 15 * 16 + line)
            : (vertical != 0 ? line * 16 + edge * 4 - 1
                             : (edge * 4 - 1) * 16 + line);
        const int q_base = vertical != 0
            ? line * 16 + edge * 4
            : edge * 4 * 16 + line;
        avc_filter_sparse_edge(
            p_values,q_values,p_base,q_base,vertical != 0 ? 1 : 16,
            luma_strength,adjacent_qp,current_qp,
            static_cast<int>(slice[slice_alpha_c0_offset]),
            static_cast<int>(slice[slice_beta_offset]),false);
      }
      __syncwarp();
      if (edge > 1) continue;
      int chroma_segment_strength = 0;
      if (lane < 4) {
        const int q_cell_x = vertical != 0 ? edge * 2 : lane;
        const int q_cell_y = vertical != 0 ? lane : edge * 2;
        const int p_cell_x = external && vertical != 0 ? 3 :
            (vertical != 0 ? edge * 2 - 1 : q_cell_x);
        const int p_cell_y = external && vertical == 0 ? 3 :
            (vertical != 0 ? q_cell_y : edge * 2 - 1);
        chroma_segment_strength = avc_boundary_strength(
            adjacent,current,predictions,prediction_capacity,
            metadata,
            adjacent_coefficient_mask,current_coefficient_mask,
            p_cell_x,p_cell_y,q_cell_x,q_cell_y,external);
      }
      const int chroma_plane = (lane >> 3) + 1;
      const int chroma_line = lane & 7;
      const int chroma_strength = __shfl_sync(
          0xffffffff,chroma_segment_strength,chroma_line >> 1);
      adjacent_qp = lane < 2
          ? avc_macroblock_qp(adjacent,metadata,lane + 1) : 0;
      current_qp = lane < 2
          ? avc_macroblock_qp(current,metadata,lane + 1) : 0;
      adjacent_qp = __shfl_sync(
          0xffffffff,adjacent_qp,chroma_plane - 1);
      current_qp = __shfl_sync(
          0xffffffff,current_qp,chroma_plane - 1);
      if (lane < 16) {
        const int plane_offset = avc_sample_plane_offset(chroma_plane);
        const int p_base = plane_offset + (external
            ? (vertical != 0 ? chroma_line * 8 + 7
                             : 7 * 8 + chroma_line)
            : (vertical != 0 ? chroma_line * 8 + edge * 4 - 1
                             : (edge * 4 - 1) * 8 + chroma_line));
        const int q_base = plane_offset + (vertical != 0
            ? chroma_line * 8 + edge * 4
            : edge * 4 * 8 + chroma_line);
        avc_filter_sparse_edge(
            p_values,q_values,p_base,q_base,vertical != 0 ? 1 : 8,
            chroma_strength,adjacent_qp,current_qp,
            static_cast<int>(slice[slice_alpha_c0_offset]),
            static_cast<int>(slice[slice_beta_offset]),true);
      }
      __syncwarp();
    }
  }
  if (lane == 0 && current_required) {
    __threadfence();
    storage.states[unique] = 2;
  }
}

}  // namespace attn_demo::video
