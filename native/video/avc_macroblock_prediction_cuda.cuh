#pragma once

#include "avc_parameter_sets.h"
#include "avc_prediction_metadata_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_sample_prediction_cuda.cuh"
#include "avc_slice_headers.h"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcSamplePredictionMetadata {
  const std::int64_t* slices;
  std::int64_t slice_capacity;
  const std::int64_t* pictures;
  std::int64_t picture_capacity;
  const AvcPredictionWeightRow* weights;
  const std::int32_t* weight_page_lengths;
  const std::int64_t* weight_page_next;
  const std::int64_t* nal_page_heads;
  const std::int64_t* slice_reference_ids;
  const std::int32_t* frame_poc;
  const std::uint8_t* frame_long_term;
};

struct AvcInterSampleFetch {
  AvcSparseSampleStorage storage;
  std::int64_t packet;
  int plane;

  __device__ int operator()(int x, int y) const {
    return avc_sample_storage_fetch(storage,packet,plane,x,y,true);
  }
};

__device__ inline const std::int64_t* avc_sample_picture_row(
    const AvcSamplePredictionMetadata& metadata,
    std::int64_t picture_id) {
  for (std::int64_t row = 0; row < metadata.picture_capacity; ++row) {
    const std::int64_t* picture =
        metadata.pictures + row * kAvcPictureParameterWidth;
    if (picture[pps_id] == picture_id) return picture;
  }
  return nullptr;
}

__device__ inline const AvcPredictionWeightRow* avc_sample_weight_row(
    const AvcSamplePredictionMetadata& metadata,
    std::int64_t nal,
    int list,
    int reference) {
  std::int64_t page = metadata.nal_page_heads[nal * 3 + 1];
  while (page >= 0) {
    const int length = metadata.weight_page_lengths[page];
    for (int item = 0; item < length; ++item) {
      const auto* row = metadata.weights +
          page * kAvcPredictionMetadataPageRows + item;
      if (row->nal == nal && row->list == list &&
          row->reference == reference) {
        return row;
      }
    }
    page = metadata.weight_page_next[page];
  }
  return nullptr;
}

__device__ inline int avc_intra_current_fetch(
    const AvcSparseSampleStorage& storage,
    const std::uint8_t* current,
    std::int64_t packet,
    int address,
    int plane,
    int x,
    int y) {
  const int luma_width = static_cast<int>(storage.image_sizes[packet * 2 + 1]);
  const int macroblock_width = (luma_width + 15) >> 4;
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const int plane_width = avc_sample_plane_width(plane);
  const int base_x = macroblock_x * plane_width;
  const int base_y = macroblock_y * plane_width;
  if (x >= base_x && x < base_x + plane_width &&
      y >= base_y && y < base_y + plane_width) {
    return current[avc_sample_plane_offset(plane) +
        (y - base_y) * plane_width + x - base_x];
  }
  return avc_sample_storage_fetch(storage,packet,plane,x,y,false);
}

__device__ inline void avc_collect_intra_references(
    const AvcSparseSampleStorage& storage,
    const std::uint8_t* current,
    std::int64_t packet,
    int address,
    std::int64_t nal,
    int plane,
    int local_x,
    int local_y,
    int size,
    bool constrained_intra,
    AvcIntraReferenceSamples* reference) {
  if ((threadIdx.x & 31) == 0) {
    const int luma_width =
        static_cast<int>(storage.image_sizes[packet * 2 + 1]);
    const int macroblock_width = (luma_width + 15) >> 4;
    const int macroblock_y = address / macroblock_width;
    const int macroblock_x = address - macroblock_y * macroblock_width;
    const int plane_width = avc_sample_plane_width(plane);
    const int x = macroblock_x * plane_width + local_x;
    const int y = macroblock_y * plane_width + local_y;
    reference->top_available = avc_intra_sample_available(
        storage,packet,plane,x,y - 1,address,nal,constrained_intra);
    reference->left_available = avc_intra_sample_available(
        storage,packet,plane,x - 1,y,address,nal,constrained_intra);
    reference->corner_available = avc_intra_sample_available(
        storage,packet,plane,x - 1,y - 1,address,nal,constrained_intra);
    reference->corner = reference->corner_available
        ? avc_intra_current_fetch(
              storage,current,packet,address,plane,x - 1,y - 1)
        : 128;
    const int top_count = size == 16 ? 16 : 2 * size;
    for (int item = 0; item < top_count; ++item) {
      const bool available = avc_intra_sample_available(
          storage,packet,plane,x + item,y - 1,address,nal,constrained_intra);
      reference->top[item] = available
          ? avc_intra_current_fetch(
                storage,current,packet,address,plane,x + item,y - 1)
          : (item == 0 ? 128 : reference->top[item - 1]);
    }
    for (int item = 0; item < size; ++item) {
      const bool available = avc_intra_sample_available(
          storage,packet,plane,x - 1,y + item,address,nal,constrained_intra);
      reference->left[item] = available
          ? avc_intra_current_fetch(
                storage,current,packet,address,plane,x - 1,y + item)
          : 128;
    }
  }
  __syncwarp();
}

__device__ inline int avc_inter_prediction_sample(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow& prediction,
    const std::int64_t* slice,
    const std::int64_t* picture,
    std::int64_t packet,
    int plane,
    int x,
    int y) {
  const std::int64_t nal = slice[slice_nal_id];
  const int references[2] = {prediction.reference0,prediction.reference1};
  const int motion_x[2] = {prediction.motion_x0,prediction.motion_x1};
  const int motion_y[2] = {prediction.motion_y0,prediction.motion_y1};
  int samples[2] = {0,0};
  int weights[2] = {1,1};
  int offsets[2] = {0,0};
  bool used[2] = {false,false};
  int denominator = 0;
  for (int list = 0; list < 2; ++list) {
    used[list] = (prediction.list_mask & (1 << list)) != 0;
    if (!used[list]) continue;
    const int reference = references[list];
    if (reference < 0 || reference >= 32) {
      atomicCAS(storage.status,0,4);
      continue;
    }
    const std::int64_t reference_packet =
        metadata.slice_reference_ids[(nal * 2 + list) * 32 + reference];
    AvcInterSampleFetch fetch{storage,reference_packet,plane};
    if (plane == 0) {
      const int coordinate_x = x * 4 + motion_x[list];
      const int coordinate_y = y * 4 + motion_y[list];
      const int integer_x = avc_floor_divide(coordinate_x,4);
      const int integer_y = avc_floor_divide(coordinate_y,4);
      samples[list] = avc_luma_interpolate(
          fetch,integer_x,integer_y,
          coordinate_x - integer_x * 4,coordinate_y - integer_y * 4);
    } else {
      const int coordinate_x = x * 8 + motion_x[list];
      const int coordinate_y = y * 8 + motion_y[list];
      const int integer_x = avc_floor_divide(coordinate_x,8);
      const int integer_y = avc_floor_divide(coordinate_y,8);
      samples[list] = avc_chroma_interpolate(
          fetch,integer_x,integer_y,
          coordinate_x - integer_x * 8,coordinate_y - integer_y * 8);
    }
  }
  const int slice_type_value = static_cast<int>(slice[slice_type]);
  const int biprediction = static_cast<int>(picture[pps_weighted_bipred_idc]);
  const bool explicit_weight =
      (slice_type_value == 0 && picture[pps_weighted_prediction] != 0) ||
      (slice_type_value == 1 && biprediction == 1);
  if (explicit_weight) {
    denominator = static_cast<int>(slice[
        plane == 0 ? slice_luma_log2_weight_denom
                   : slice_chroma_log2_weight_denom]);
    for (int list = 0; list < 2; ++list) {
      if (!used[list]) continue;
      const auto* weight = avc_sample_weight_row(
          metadata,nal,list,references[list]);
      if (weight == nullptr) {
        weights[list] = 1 << denominator;
        continue;
      }
      if (plane == 0) {
        weights[list] = weight->luma_weight;
        offsets[list] = weight->luma_offset;
      } else if (plane == 1) {
        weights[list] = weight->chroma_weight_u;
        offsets[list] = weight->chroma_offset_u;
      } else {
        weights[list] = weight->chroma_weight_v;
        offsets[list] = weight->chroma_offset_v;
      }
    }
  } else if (slice_type_value == 1 && biprediction == 2 &&
      used[0] && used[1]) {
    const std::int64_t first_packet = metadata.slice_reference_ids[
        (nal * 2) * 32 + references[0]];
    const std::int64_t second_packet = metadata.slice_reference_ids[
        (nal * 2 + 1) * 32 + references[1]];
    denominator = 5;
    avc_implicit_biprediction_weights(
        metadata.frame_poc[packet],metadata.frame_poc[first_packet],
        metadata.frame_poc[second_packet],
        metadata.frame_long_term[first_packet] != 0,
        metadata.frame_long_term[second_packet] != 0,
        &weights[0],&weights[1]);
  }
  return avc_weight_prediction(
      samples[0],samples[1],used[0],used[1],denominator,
      weights[0],weights[1],offsets[0],offsets[1]);
}

__device__ inline void avc_reconstruct_macroblock_samples(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int32_t* residuals,
    std::int64_t unique,
    AvcIntraReferenceSamples* shared_reference) {
  const std::int64_t key = storage.unique_keys[unique];
  const std::int64_t packet = key >> 32;
  const int address = static_cast<int>(key & 0xffffffffll);
  const std::int64_t topology_row =
      packet * storage.macroblocks_per_packet + address;
  if (topology_row < 0 || topology_row >= storage.topology_capacity) {
    if ((threadIdx.x & 31) == 0) atomicCAS(storage.status,0,5);
    return;
  }
  const AvcMacroblockTopologyRow macroblock = storage.topology[topology_row];
  if (macroblock.valid == 0 || macroblock.nal >= metadata.slice_capacity ||
      static_cast<std::int64_t>(macroblock.prediction_begin) +
          macroblock.prediction_count > prediction_capacity) {
    if ((threadIdx.x & 31) == 0) atomicCAS(storage.status,0,6);
    return;
  }
  std::uint8_t* output =
      storage.values + unique * kAvcMacroblockSampleCount;
  const std::int32_t* residual =
      residuals + unique * kAvcMacroblockSampleCount;
  const std::int64_t* slice =
      metadata.slices + macroblock.nal * kAvcSliceHeaderWidth;
  const std::int64_t* picture = avc_sample_picture_row(
      metadata,slice[slice_picture_parameter_id]);
  if (picture == nullptr) {
    if ((threadIdx.x & 31) == 0) atomicCAS(storage.status,0,7);
    return;
  }
  const int lane = threadIdx.x & 31;
  bool unresolved_direct = false;
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction =
        predictions[macroblock.prediction_begin + item];
    unresolved_direct |= prediction.kind == avc_mb_direct &&
        prediction.list_mask == 0;
  }
  if (unresolved_direct) {
    if (lane == 0) atomicCAS(storage.status,0,8);
    return;
  }
  if (macroblock.kind == avc_mb_pcm) {
    for (int sample = lane; sample < kAvcMacroblockSampleCount; sample += 32) {
      output[sample] = avc_clip_sample(residual[sample]);
    }
    __syncwarp();
    if (lane == 0) storage.states[unique] = 1;
    return;
  }
  for (int sample = lane; sample < kAvcMacroblockSampleCount; sample += 32) {
    output[sample] = 0;
  }
  __syncwarp();
  const bool intra = macroblock.kind <= avc_mb_intra16;
  if (intra) {
    const bool constrained = picture[pps_constrained_intra_prediction] != 0;
    for (int item = 0; item < macroblock.prediction_count; ++item) {
      const AvcPredictionProgramRow prediction =
          predictions[macroblock.prediction_begin + item];
      const int size = static_cast<int>(prediction.width4) * 4;
      const int local_x = static_cast<int>(prediction.x4) * 4;
      const int local_y = static_cast<int>(prediction.y4) * 4;
      avc_collect_intra_references(
          storage,output,packet,address,macroblock.nal,0,
          local_x,local_y,size,constrained,shared_reference);
      if (prediction.kind == avc_mb_intra8 && lane == 0) {
        *shared_reference = avc_filter_intra8_references(*shared_reference);
      }
      __syncwarp();
      const int area = size * size;
      for (int sample = lane; sample < area; sample += 32) {
        const int x = sample % size;
        const int y = sample / size;
        const int destination = (local_y + y) * 16 + local_x + x;
        const int predicted = prediction.kind == avc_mb_intra16
            ? avc_intra16_sample(*shared_reference,prediction.mode,x,y)
            : avc_directional_intra_sample(
                  *shared_reference,prediction.mode,size,x,y);
        output[destination] =
            avc_clip_sample(predicted + residual[destination]);
      }
      __syncwarp();
    }
    for (int plane = 1; plane < 3; ++plane) {
      avc_collect_intra_references(
          storage,output,packet,address,macroblock.nal,plane,
          0,0,8,constrained,shared_reference);
      for (int sample = lane; sample < 64; sample += 32) {
        const int x = sample & 7;
        const int y = sample >> 3;
        const int destination = avc_sample_plane_offset(plane) + sample;
        output[destination] = avc_clip_sample(
            avc_intra_chroma_sample(
                *shared_reference,macroblock.chroma_prediction_mode,x,y) +
            residual[destination]);
      }
      __syncwarp();
    }
  } else {
    for (int item = 0; item < macroblock.prediction_count; ++item) {
      const AvcPredictionProgramRow prediction =
          predictions[macroblock.prediction_begin + item];
      const int luma_x = static_cast<int>(prediction.x4) * 4;
      const int luma_y = static_cast<int>(prediction.y4) * 4;
      const int luma_width = static_cast<int>(prediction.width4) * 4;
      const int luma_height = static_cast<int>(prediction.height4) * 4;
      const int image_width =
          static_cast<int>(storage.image_sizes[packet * 2 + 1]);
      const int macroblock_width = (image_width + 15) >> 4;
      const int macroblock_y = address / macroblock_width;
      const int macroblock_x = address - macroblock_y * macroblock_width;
      for (int sample = lane;
           sample < luma_width * luma_height;
           sample += 32) {
        const int x = sample % luma_width;
        const int y = sample / luma_width;
        output[(luma_y + y) * 16 + luma_x + x] =
            avc_inter_prediction_sample(
                storage,metadata,prediction,slice,picture,packet,0,
                macroblock_x * 16 + luma_x + x,
                macroblock_y * 16 + luma_y + y);
      }
      const int chroma_x = luma_x >> 1;
      const int chroma_y = luma_y >> 1;
      const int chroma_width = luma_width >> 1;
      const int chroma_height = luma_height >> 1;
      for (int plane = 1; plane < 3; ++plane) {
        for (int sample = lane;
             sample < chroma_width * chroma_height;
             sample += 32) {
          const int x = sample % chroma_width;
          const int y = sample / chroma_width;
          output[avc_sample_plane_offset(plane) +
              (chroma_y + y) * 8 + chroma_x + x] =
              avc_inter_prediction_sample(
                  storage,metadata,prediction,slice,picture,packet,plane,
                  macroblock_x * 8 + chroma_x + x,
                  macroblock_y * 8 + chroma_y + y);
        }
      }
      __syncwarp();
    }
    for (int sample = lane; sample < kAvcMacroblockSampleCount; sample += 32) {
      output[sample] = avc_clip_sample(output[sample] + residual[sample]);
    }
    __syncwarp();
  }
  if (lane == 0) storage.states[unique] = 1;
}

}  // namespace attn_demo::video
