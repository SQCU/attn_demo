#pragma once

#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_prediction_dependency_geometry_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcSampleTaskDependencyView {
  AvcSparseSampleStorage samples;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
};

template <typename Emitter>
__device__ inline void enumerate_avc_sample_task_dependencies(
    std::int64_t unique,
    int phase,
    const AvcSampleTaskDependencyView& view,
    Emitter* emitter) {
  const std::int64_t key = view.samples.unique_keys[unique];
  const std::int64_t packet = key >> 32;
  const int address = static_cast<int>(key & 0xffffffffll);
  if (packet < 0 || packet >= view.samples.packet_capacity) {
    atomicMax(view.samples.status,34);
    return;
  }
  const int image_height = view.samples.image_sizes[packet * 2];
  const int image_width = view.samples.image_sizes[packet * 2 + 1];
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const std::int64_t topology_row =
      packet * view.samples.macroblocks_per_packet + address;
  if (topology_row < 0 || topology_row >= view.samples.topology_capacity) {
    atomicMax(view.samples.status,35);
    return;
  }
  const AvcMacroblockTopologyRow macroblock =
      view.samples.topology[topology_row];
  if (macroblock.valid == 0) {
    atomicMax(view.samples.status,36);
    return;
  }
  if (phase == kAvcFilterPhase || phase == kAvcFinalizePhase) {
    if (macroblock.nal >= view.metadata.slice_capacity) {
      atomicMax(view.samples.status,37);
      return;
    }
    const int disable = static_cast<int>(view.metadata.slices[
        macroblock.nal * kAvcSliceHeaderWidth +
        slice_disable_deblocking_filter_idc]);
    if (phase == kAvcFilterPhase) {
      emit_avc_filter_dependencies(
          macroblock,macroblock_y,macroblock_x,
          macroblock_height,macroblock_width,disable,packet,
          view.samples.topology,view.samples.topology_capacity,
          view.samples.macroblocks_per_packet,emitter);
    } else {
      emit_avc_finalization_dependencies(
          macroblock,macroblock_y,macroblock_x,
          macroblock_height,macroblock_width,disable,packet,
          view.samples.topology,view.samples.topology_capacity,
          view.samples.macroblocks_per_packet,emitter);
    }
    return;
  }
  const std::int64_t prediction_begin = macroblock.prediction_begin;
  const std::int64_t prediction_terminal =
      prediction_begin + macroblock.prediction_count;
  if (prediction_terminal > view.prediction_capacity) {
    atomicMax(view.samples.status,38);
    return;
  }
  const auto* predictions = view.predictions + prediction_begin;
  if (macroblock.kind <= avc_mb_intra16 || macroblock.kind == avc_mb_pcm) {
    emit_avc_intra_dependencies(
        macroblock,predictions,address,image_height,image_width,packet,emitter);
    return;
  }
  if (macroblock.nal >= view.metadata.slice_capacity) {
    atomicMax(view.samples.status,39);
    return;
  }
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = predictions[item];
    for (int list = 0; list < 2; ++list) {
      if ((prediction.list_mask & (1 << list)) == 0) continue;
      const int reference = list == 0
          ? prediction.reference0 : prediction.reference1;
      if (reference < 0 || reference >= 32) {
        atomicMax(view.samples.status,40);
        continue;
      }
      const std::int64_t reference_packet =
          view.metadata.slice_reference_ids[
              (static_cast<std::int64_t>(macroblock.nal) * 2 + list) * 32 +
              reference];
      emit_avc_inter_dependencies(
          prediction,list,reference_packet,macroblock_x,macroblock_y,
          image_height,image_width,emitter);
    }
  }
}

}  // namespace attn_demo::video
