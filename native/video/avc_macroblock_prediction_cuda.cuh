#pragma once

#include "avc_parameter_sets.h"
#include "avc_interpolation_tile_cuda.cuh"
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

constexpr int kAvcInterReferenceCacheRows = 9;
constexpr int kAvcInterLumaWindowWidth = 21;
constexpr int kAvcInterChromaWindowWidth = 9;
constexpr int kAvcInterLumaWindowSamples =
    kAvcInterLumaWindowWidth * kAvcInterLumaWindowWidth;
constexpr int kAvcInterChromaWindowSamples =
    kAvcInterChromaWindowWidth * kAvcInterChromaWindowWidth;
constexpr int kAvcInterReferenceWindowSamples =
    kAvcInterLumaWindowSamples + 2 * kAvcInterChromaWindowSamples;

struct AvcInterReferenceCache {
  std::int64_t packet;
  int luma_height;
  int luma_width;
  int macroblock_width;
  int row_begin;
  int column_begin;
  int row_count;
  int column_count;
  int luma_x_begin;
  int luma_y_begin;
  int luma_x_count;
  int luma_y_count;
  int chroma_x_begin;
  int chroma_y_begin;
  int chroma_x_count;
  int chroma_y_count;
  std::int64_t rows[kAvcInterReferenceCacheRows];
};

struct AvcPreparedInterPrediction {
  bool used[2];
  int motion_x[2];
  int motion_y[2];
  int denominator[3];
  int weights[3][2];
  int offsets[3][2];
  AvcInterReferenceCache references[2];
};

struct AvcInterSampleFetch {
  const AvcSparseSampleStorage* storage;
  const AvcInterReferenceCache* reference;
  const std::uint8_t* values;
  int plane;

  __device__ int operator()(int x, int y) const {
    const int height = plane == 0
        ? reference->luma_height : ((reference->luma_height + 1) >> 1);
    const int width = plane == 0
        ? reference->luma_width : ((reference->luma_width + 1) >> 1);
    x = x < 0 ? 0 : (x >= width ? width - 1 : x);
    y = y < 0 ? 0 : (y >= height ? height - 1 : y);
    const int x_begin = plane == 0
        ? reference->luma_x_begin : reference->chroma_x_begin;
    const int y_begin = plane == 0
        ? reference->luma_y_begin : reference->chroma_y_begin;
    const int x_count = plane == 0
        ? reference->luma_x_count : reference->chroma_x_count;
    const int y_count = plane == 0
        ? reference->luma_y_count : reference->chroma_y_count;
    const int local_x = x - x_begin;
    const int local_y = y - y_begin;
    if (local_x < 0 || local_x >= x_count ||
        local_y < 0 || local_y >= y_count) {
      atomicCAS(storage->status,0,12 + plane);
      return 0;
    }
    const int plane_begin = plane == 0
        ? 0
        : kAvcInterLumaWindowSamples +
            (plane - 1) * kAvcInterChromaWindowSamples;
    const int row_width = plane == 0
        ? kAvcInterLumaWindowWidth : kAvcInterChromaWindowWidth;
    return values[plane_begin + local_y * row_width + local_x];
  }
};

__device__ inline int avc_inter_reference_value(
    const AvcSparseSampleStorage& storage,
    const AvcInterReferenceCache& reference,
    int plane,
    int x,
    int y) {
  const int plane_block = avc_sample_plane_width(plane);
  const int block_x = x / plane_block;
  const int block_y = y / plane_block;
  const int local_row = block_y - reference.row_begin;
  const int local_column = block_x - reference.column_begin;
  if (local_row < 0 || local_row >= reference.row_count ||
      local_column < 0 || local_column >= reference.column_count) {
    atomicCAS(storage.status,0,12 + plane);
    return 0;
  }
  const std::int64_t row = reference.rows[
      local_row * reference.column_count + local_column];
  if (row < 0 || row >= storage.unique_capacity || storage.states[row] < 2) {
    atomicCAS(storage.status,0,20 + plane);
    return 0;
  }
  const int local_x = x - block_x * plane_block;
  const int local_y = y - block_y * plane_block;
  return storage.values[
      row * kAvcMacroblockSampleCount + avc_sample_plane_offset(plane) +
      local_y * plane_block + local_x];
}

__device__ inline void avc_stage_inter_reference_window(
    const AvcSparseSampleStorage& storage,
    const AvcInterReferenceCache& reference,
    std::uint8_t* output) {
  const int luma_count = reference.luma_x_count * reference.luma_y_count;
  const int chroma_count =
      reference.chroma_x_count * reference.chroma_y_count;
  const int sample_count = luma_count + 2 * chroma_count;
  for (int sample = threadIdx.x; sample < sample_count;
       sample += blockDim.x) {
    if (sample < luma_count) {
      const int x = sample % reference.luma_x_count;
      const int y = sample / reference.luma_x_count;
      output[y * kAvcInterLumaWindowWidth + x] = avc_inter_reference_value(
          storage,reference,0,
          reference.luma_x_begin + x,reference.luma_y_begin + y);
    } else {
      const int chroma_sample = sample - luma_count;
      const int plane = 1 + chroma_sample / chroma_count;
      const int local_sample = chroma_sample - (plane - 1) * chroma_count;
      const int x = local_sample % reference.chroma_x_count;
      const int y = local_sample / reference.chroma_x_count;
      const int plane_begin = kAvcInterLumaWindowSamples +
          (plane - 1) * kAvcInterChromaWindowSamples;
      output[plane_begin + y * kAvcInterChromaWindowWidth + x] =
          avc_inter_reference_value(
              storage,reference,plane,
              reference.chroma_x_begin + x,
              reference.chroma_y_begin + y);
    }
  }
}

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

__device__ inline void avc_prepare_inter_reference_cache(
    const AvcSparseSampleStorage& storage,
    const AvcPredictionProgramRow& prediction,
    std::int64_t reference_packet,
    int list,
    int macroblock_x,
    int macroblock_y,
    AvcInterReferenceCache* output) {
  output->packet = reference_packet;
  output->luma_height =
      static_cast<int>(storage.image_sizes[reference_packet * 2]);
  output->luma_width =
      static_cast<int>(storage.image_sizes[reference_packet * 2 + 1]);
  output->macroblock_width = (output->luma_width + 15) >> 4;
  const int target_x = macroblock_x * 16 + prediction.x4 * 4;
  const int target_y = macroblock_y * 16 + prediction.y4 * 4;
  const int target_width = prediction.width4 * 4;
  const int target_height = prediction.height4 * 4;
  const int motion_x = list == 0 ? prediction.motion_x0 : prediction.motion_x1;
  const int motion_y = list == 0 ? prediction.motion_y0 : prediction.motion_y1;
  int first_x = avc_floor_divide(target_x * 4 + motion_x,4) - 2;
  int first_y = avc_floor_divide(target_y * 4 + motion_y,4) - 2;
  int terminal_x = avc_floor_divide(
      (target_x + target_width - 1) * 4 + motion_x,4) + 4;
  int terminal_y = avc_floor_divide(
      (target_y + target_height - 1) * 4 + motion_y,4) + 4;
  first_x = first_x < 0 ? 0 : (
      first_x >= output->luma_width ? output->luma_width - 1 : first_x);
  first_y = first_y < 0 ? 0 : (
      first_y >= output->luma_height ? output->luma_height - 1 : first_y);
  terminal_x = terminal_x <= 0 ? 1 : (
      terminal_x > output->luma_width ? output->luma_width : terminal_x);
  terminal_y = terminal_y <= 0 ? 1 : (
      terminal_y > output->luma_height ? output->luma_height : terminal_y);
  output->luma_x_begin = first_x;
  output->luma_y_begin = first_y;
  output->luma_x_count = terminal_x - first_x;
  output->luma_y_count = terminal_y - first_y;
  const int chroma_width = (output->luma_width + 1) >> 1;
  const int chroma_height = (output->luma_height + 1) >> 1;
  const int chroma_target_x = target_x >> 1;
  const int chroma_target_y = target_y >> 1;
  const int chroma_target_width = target_width >> 1;
  const int chroma_target_height = target_height >> 1;
  int chroma_first_x = avc_floor_divide(
      chroma_target_x * 8 + motion_x,8);
  int chroma_first_y = avc_floor_divide(
      chroma_target_y * 8 + motion_y,8);
  int chroma_terminal_x = avc_floor_divide(
      (chroma_target_x + chroma_target_width - 1) * 8 + motion_x,8) + 2;
  int chroma_terminal_y = avc_floor_divide(
      (chroma_target_y + chroma_target_height - 1) * 8 + motion_y,8) + 2;
  chroma_first_x = chroma_first_x < 0 ? 0 : (
      chroma_first_x >= chroma_width ? chroma_width - 1 : chroma_first_x);
  chroma_first_y = chroma_first_y < 0 ? 0 : (
      chroma_first_y >= chroma_height ? chroma_height - 1 : chroma_first_y);
  chroma_terminal_x = chroma_terminal_x <= 0 ? 1 : (
      chroma_terminal_x > chroma_width ? chroma_width : chroma_terminal_x);
  chroma_terminal_y = chroma_terminal_y <= 0 ? 1 : (
      chroma_terminal_y > chroma_height ? chroma_height : chroma_terminal_y);
  output->chroma_x_begin = chroma_first_x;
  output->chroma_y_begin = chroma_first_y;
  output->chroma_x_count = chroma_terminal_x - chroma_first_x;
  output->chroma_y_count = chroma_terminal_y - chroma_first_y;
  output->column_begin = first_x >> 4;
  output->row_begin = first_y >> 4;
  const int column_terminal = (terminal_x + 15) >> 4;
  const int row_terminal = (terminal_y + 15) >> 4;
  output->column_count = column_terminal - output->column_begin;
  output->row_count = row_terminal - output->row_begin;
  const int cache_count = output->row_count * output->column_count;
  if (cache_count > kAvcInterReferenceCacheRows) {
    atomicCAS(storage.status,0,11);
    output->row_count = 0;
    output->column_count = 0;
    return;
  }
  for (int item = 0; item < cache_count; ++item) {
    const int row = output->row_begin + item / output->column_count;
    const int column = output->column_begin + item % output->column_count;
    output->rows[item] = avc_sample_storage_row(
        storage,reference_packet,row * output->macroblock_width + column);
  }
}

__device__ inline void avc_prepare_inter_prediction(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow& prediction,
    const std::int64_t* slice,
    const std::int64_t* picture,
    std::int64_t packet,
    int macroblock_x,
    int macroblock_y,
    AvcPreparedInterPrediction* output) {
  const std::int64_t nal = slice[slice_nal_id];
  const int references[2] = {prediction.reference0,prediction.reference1};
  output->motion_x[0] = prediction.motion_x0;
  output->motion_x[1] = prediction.motion_x1;
  output->motion_y[0] = prediction.motion_y0;
  output->motion_y[1] = prediction.motion_y1;
  for (int plane = 0; plane < 3; ++plane) {
    output->denominator[plane] = 0;
    for (int list = 0; list < 2; ++list) {
      output->weights[plane][list] = 1;
      output->offsets[plane][list] = 0;
    }
  }
  for (int list = 0; list < 2; ++list) {
    output->used[list] = (prediction.list_mask & (1 << list)) != 0;
    if (!output->used[list]) continue;
    const int reference = references[list];
    if (reference < 0 || reference >= 32) {
      atomicCAS(storage.status,0,4);
      output->used[list] = false;
      continue;
    }
    const std::int64_t reference_packet =
        metadata.slice_reference_ids[(nal * 2 + list) * 32 + reference];
    if (reference_packet < 0 || reference_packet >= storage.packet_capacity) {
      atomicCAS(storage.status,0,4);
      output->used[list] = false;
      continue;
    }
    avc_prepare_inter_reference_cache(
        storage,prediction,reference_packet,list,macroblock_x,macroblock_y,
        output->references + list);
  }
  const int slice_type_value = static_cast<int>(slice[slice_type]);
  const int biprediction = static_cast<int>(picture[pps_weighted_bipred_idc]);
  const bool explicit_weight =
      (slice_type_value == 0 && picture[pps_weighted_prediction] != 0) ||
      (slice_type_value == 1 && biprediction == 1);
  if (explicit_weight) {
    for (int list = 0; list < 2; ++list) {
      if (!output->used[list]) continue;
      const auto* weight = avc_sample_weight_row(
          metadata,nal,list,references[list]);
      for (int plane = 0; plane < 3; ++plane) {
        output->denominator[plane] = static_cast<int>(slice[
            plane == 0 ? slice_luma_log2_weight_denom
                       : slice_chroma_log2_weight_denom]);
        if (weight == nullptr) {
          output->weights[plane][list] = 1 << output->denominator[plane];
        } else if (plane == 0) {
          output->weights[plane][list] = weight->luma_weight;
          output->offsets[plane][list] = weight->luma_offset;
        } else if (plane == 1) {
          output->weights[plane][list] = weight->chroma_weight_u;
          output->offsets[plane][list] = weight->chroma_offset_u;
        } else {
          output->weights[plane][list] = weight->chroma_weight_v;
          output->offsets[plane][list] = weight->chroma_offset_v;
        }
      }
    }
  } else if (slice_type_value == 1 && biprediction == 2 &&
      output->used[0] && output->used[1]) {
    const std::int64_t first_packet = metadata.slice_reference_ids[
        (nal * 2) * 32 + references[0]];
    const std::int64_t second_packet = metadata.slice_reference_ids[
        (nal * 2 + 1) * 32 + references[1]];
    for (int plane = 0; plane < 3; ++plane) {
      output->denominator[plane] = 5;
    }
    int first_weight = 32;
    int second_weight = 32;
    avc_implicit_biprediction_weights(
        metadata.frame_poc[packet],metadata.frame_poc[first_packet],
        metadata.frame_poc[second_packet],
        metadata.frame_long_term[first_packet] != 0,
        metadata.frame_long_term[second_packet] != 0,
        &first_weight,&second_weight);
    for (int plane = 0; plane < 3; ++plane) {
      output->weights[plane][0] = first_weight;
      output->weights[plane][1] = second_weight;
    }
  }
}

__device__ inline void avc_prepare_inter_prediction_tile(
    const AvcSparseSampleStorage& storage,
    const AvcPreparedInterPrediction& prediction,
    const std::uint8_t* reference_window,
    int list,
    int macroblock_x,
    int macroblock_y,
    int luma_x,
    int luma_y,
    int luma_width,
    int luma_height,
    int* diagonal_scratch,
    std::uint8_t* output) {
  const int motion_x = prediction.motion_x[list];
  const int motion_y = prediction.motion_y[list];
  const int luma_coordinate_x =
      (macroblock_x * 16 + luma_x) * 4 + motion_x;
  const int luma_coordinate_y =
      (macroblock_y * 16 + luma_y) * 4 + motion_y;
  const int luma_base_x = avc_floor_divide(luma_coordinate_x,4);
  const int luma_base_y = avc_floor_divide(luma_coordinate_y,4);
  const int luma_fraction_x = luma_coordinate_x - luma_base_x * 4;
  const int luma_fraction_y = luma_coordinate_y - luma_base_y * 4;
  AvcInterSampleFetch luma_fetch{
      &storage,
      prediction.references + list,
      reference_window,
      0,
  };
  avc_prepare_luma_prediction_tile(
      luma_fetch,luma_base_x,luma_base_y,luma_width,luma_height,
      luma_fraction_x,luma_fraction_y,diagonal_scratch,output);
  const int chroma_x = luma_x >> 1;
  const int chroma_y = luma_y >> 1;
  const int chroma_width = luma_width >> 1;
  const int chroma_height = luma_height >> 1;
  const int chroma_coordinate_x =
      (macroblock_x * 8 + chroma_x) * 8 + motion_x;
  const int chroma_coordinate_y =
      (macroblock_y * 8 + chroma_y) * 8 + motion_y;
  const int chroma_base_x = avc_floor_divide(chroma_coordinate_x,8);
  const int chroma_base_y = avc_floor_divide(chroma_coordinate_y,8);
  const int chroma_fraction_x = chroma_coordinate_x - chroma_base_x * 8;
  const int chroma_fraction_y = chroma_coordinate_y - chroma_base_y * 8;
  for (int plane = 1; plane < 3; ++plane) {
    AvcInterSampleFetch chroma_fetch{
        &storage,
        prediction.references + list,
        reference_window,
        plane,
    };
    avc_prepare_chroma_prediction_tile(
        chroma_fetch,chroma_base_x,chroma_base_y,chroma_width,chroma_height,
        chroma_fraction_x,chroma_fraction_y,
        output + kAvcPredictionTileLumaSamples +
            (plane - 1) * kAvcPredictionTileChromaSamples);
  }
  __syncthreads();
}

__device__ inline int avc_inter_prediction_tile_sample(
    const AvcPreparedInterPrediction& prediction,
    const std::uint8_t* prediction_tiles,
    int plane,
    int local_sample) {
  int samples[2] = {0,0};
  for (int list = 0; list < 2; ++list) {
    if (!prediction.used[list]) continue;
    const int plane_begin = plane == 0 ? 0 :
        kAvcPredictionTileLumaSamples +
            (plane - 1) * kAvcPredictionTileChromaSamples;
    samples[list] = prediction_tiles[
        list * kAvcPredictionTileSamples + plane_begin + local_sample];
  }
  return avc_weight_prediction(
      samples[0],samples[1],prediction.used[0],prediction.used[1],
      prediction.denominator[plane],prediction.weights[plane][0],
      prediction.weights[plane][1],prediction.offsets[plane][0],
      prediction.offsets[plane][1]);
}

__device__ inline void avc_reconstruct_macroblock_samples(
    const AvcSparseSampleStorage& storage,
    const AvcSamplePredictionMetadata& metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int32_t* residuals,
    std::int64_t unique,
    AvcIntraReferenceSamples* shared_reference,
    AvcPreparedInterPrediction* shared_inter,
    std::uint8_t* shared_inter_windows,
    std::uint8_t* shared_prediction_tiles,
    int* shared_diagonal_scratch,
    int sample_partition = 0,
    int sample_partition_count = 1) {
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
    for (int sample = lane + sample_partition * 32;
         sample < kAvcMacroblockSampleCount;
         sample += sample_partition_count * 32) {
      output[sample] = avc_clip_sample(residual[sample]);
    }
    __syncwarp();
    if (lane == 0 && sample_partition == 0) storage.states[unique] = 1;
    return;
  }
  for (int sample = lane + sample_partition * 32;
       sample < kAvcMacroblockSampleCount;
       sample += sample_partition_count * 32) {
    output[sample] = 0;
  }
  __syncwarp();
  const bool intra = macroblock.kind <= avc_mb_intra16;
  if (intra) {
    if (sample_partition_count > 1) __syncthreads();
    if (sample_partition != 0) return;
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
      if (lane == 0 && sample_partition == 0) {
        avc_prepare_inter_prediction(
            storage,metadata,prediction,slice,picture,packet,
            macroblock_x,macroblock_y,shared_inter);
      }
      if (sample_partition_count > 1) {
        __syncthreads();
      } else {
        __syncwarp();
      }
      for (int list = 0; list < 2; ++list) {
        if (shared_inter->used[list]) {
          avc_stage_inter_reference_window(
              storage,shared_inter->references[list],
              shared_inter_windows +
                  list * kAvcInterReferenceWindowSamples);
          __syncthreads();
          avc_prepare_inter_prediction_tile(
              storage,*shared_inter,
              shared_inter_windows +
                  list * kAvcInterReferenceWindowSamples,
              list,macroblock_x,macroblock_y,luma_x,luma_y,
              luma_width,luma_height,shared_diagonal_scratch,
              shared_prediction_tiles + list * kAvcPredictionTileSamples);
        }
      }
      const int chroma_x = luma_x >> 1;
      const int chroma_y = luma_y >> 1;
      const int chroma_width = luma_width >> 1;
      const int chroma_height = luma_height >> 1;
      const int luma_sample_count = luma_width * luma_height;
      const int chroma_sample_count = chroma_width * chroma_height;
      const int prediction_sample_count =
          luma_sample_count + 2 * chroma_sample_count;
      for (int sample = threadIdx.x; sample < prediction_sample_count;
           sample += blockDim.x) {
        int plane = 0;
        int x = 0;
        int y = 0;
        int destination = 0;
        if (sample < luma_sample_count) {
          x = sample % luma_width;
          y = sample / luma_width;
          destination = (luma_y + y) * 16 + luma_x + x;
        } else {
          const int chroma_sample = sample - luma_sample_count;
          plane = 1 + chroma_sample / chroma_sample_count;
          const int local_sample =
              chroma_sample - (plane - 1) * chroma_sample_count;
          x = local_sample % chroma_width;
          y = local_sample / chroma_width;
          destination = avc_sample_plane_offset(plane) +
              (chroma_y + y) * 8 + chroma_x + x;
        }
        output[destination] = avc_clip_sample(
            avc_inter_prediction_tile_sample(
                *shared_inter,shared_prediction_tiles,plane,
                plane == 0 ? sample :
                    sample - luma_sample_count -
                        (plane - 1) * chroma_sample_count) +
            residual[destination]);
      }
      if (sample_partition_count > 1) {
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
  }
  if (lane == 0 && sample_partition == 0) storage.states[unique] = 1;
}

}  // namespace attn_demo::video
