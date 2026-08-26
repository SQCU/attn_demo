#pragma once

#include "avc_moment_prediction_adjoint_cuda.cuh"
#include "avc_sparse_brick_geometry_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcSparseMomentTransitionView {
  AvcSparseSampleStorage samples;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
};

struct AvcSparseMomentRectangle {
  std::int64_t packet;
  int bounds[4];
  bool valid;
};

struct AvcSparseMomentSample {
  std::int64_t packet;
  int address;
  int bounds[4];
  bool valid;
};

__device__ inline AvcSparseMomentRectangle avc_sparse_moment_rectangle(
    const AvcSparseBrickChild& child,
    const std::int64_t* document_packet_ids,
    std::int64_t packet_capacity) {
  AvcSparseMomentRectangle output{};
  output.packet = -1;
  output.valid = false;
  if (!child.valid) return output;
  const std::int64_t packet = document_packet_ids[child.document];
  if (packet < 0 || packet >= packet_capacity) return output;
  output.packet = packet;
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    output.bounds[index] = child.bounds[index];
  }
  output.valid = true;
  return output;
}

__device__ inline std::int64_t avc_sparse_moment_rectangle_sample_count(
    const AvcSparseMomentRectangle& rectangle) {
  if (!rectangle.valid) return 0;
  return static_cast<std::int64_t>(
      ((rectangle.bounds[2] + 15) >> 4) - (rectangle.bounds[0] >> 4)) *
      (((rectangle.bounds[3] + 15) >> 4) - (rectangle.bounds[1] >> 4));
}

__device__ inline AvcSparseMomentSample avc_sparse_moment_rectangle_sample(
    const AvcSparseMomentRectangle& rectangle,
    std::int64_t local,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet) {
  AvcSparseMomentSample output{};
  output.packet = -1;
  output.address = -1;
  output.valid = false;
  const std::int64_t count =
      avc_sparse_moment_rectangle_sample_count(rectangle);
  if (!rectangle.valid || local < 0 || local >= count ||
      rectangle.packet < 0 || rectangle.packet >= packet_capacity) {
    return output;
  }
  const int image_width = static_cast<int>(
      packet_image_sizes[rectangle.packet * 2 + 1]);
  const int macroblock_width = (image_width + 15) >> 4;
  const int row_begin = rectangle.bounds[0] >> 4;
  const int column_begin = rectangle.bounds[1] >> 4;
  const int column_count =
      ((rectangle.bounds[3] + 15) >> 4) - column_begin;
  const int row = row_begin + static_cast<int>(local / column_count);
  const int column = column_begin + static_cast<int>(local % column_count);
  const int address = row * macroblock_width + column;
  if (address < 0 || address >= macroblocks_per_packet) return output;
  output.packet = rectangle.packet;
  output.address = address;
  output.bounds[0] = max(rectangle.bounds[0],row * 16);
  output.bounds[1] = max(rectangle.bounds[1],column * 16);
  output.bounds[2] = min(rectangle.bounds[2],row * 16 + 16);
  output.bounds[3] = min(rectangle.bounds[3],column * 16 + 16);
  output.valid = true;
  return output;
}

// Every lane in one warp calls this functional for the same rectangle.  A
// whole rectangle crosses a reference edge only when every intersected AVC
// syntax row describes the same exact integral translation.  Otherwise the
// current rectangle is the correction boundary consumed by reconstruction.
__device__ inline AvcSparseMomentRectangle
avc_follow_exact_sparse_moment_rectangle(
    const AvcSparseMomentTransitionView& view,
    AvcSparseMomentRectangle rectangle) {
  constexpr unsigned kWarp = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  for (std::int64_t depth = 0;
       rectangle.valid && depth < view.samples.packet_capacity;
       ++depth) {
    const std::int64_t count =
        avc_sparse_moment_rectangle_sample_count(rectangle);
    bool exact = count > 0;
    std::int64_t reference_packet = -1;
    int delta_x = 0;
    int delta_y = 0;
    for (std::int64_t tile = 0; tile < count; tile += 32) {
      const std::int64_t local = tile + lane;
      const bool live = local < count;
      AvcExactTranslation item{-1,0,0,false};
      if (live) {
        const AvcSparseMomentSample sample =
            avc_sparse_moment_rectangle_sample(
                rectangle,local,view.samples.image_sizes,
                view.samples.packet_capacity,
                view.samples.macroblocks_per_packet);
        if (sample.valid) {
          item = avc_exact_translation_adjoint(
              view.samples,view.metadata,view.predictions,
              view.prediction_capacity,view.transforms,
              view.transform_capacity,sample.packet,sample.address,
              sample.bounds);
        }
      }
      const std::int64_t tile_reference = __shfl_sync(kWarp,item.reference_packet,0);
      const int tile_delta_x = __shfl_sync(kWarp,item.delta_x,0);
      const int tile_delta_y = __shfl_sync(kWarp,item.delta_y,0);
      if (tile == 0) {
        reference_packet = tile_reference;
        delta_x = tile_delta_x;
        delta_y = tile_delta_y;
      }
      const bool agrees = !live ||
          (item.valid && item.reference_packet == reference_packet &&
           item.delta_x == delta_x && item.delta_y == delta_y);
      exact = exact && __all_sync(kWarp,agrees);
    }
    exact = __shfl_sync(kWarp,exact,0);
    reference_packet = __shfl_sync(kWarp,reference_packet,0);
    delta_x = __shfl_sync(kWarp,delta_x,0);
    delta_y = __shfl_sync(kWarp,delta_y,0);
    if (!exact || reference_packet < 0 ||
        reference_packet >= rectangle.packet) {
      return rectangle;
    }
    const int reference_height =
        static_cast<int>(view.samples.image_sizes[reference_packet * 2]);
    const int reference_width =
        static_cast<int>(view.samples.image_sizes[reference_packet * 2 + 1]);
    AvcSparseMomentRectangle translated = rectangle;
    translated.packet = reference_packet;
    translated.bounds[0] += delta_y;
    translated.bounds[1] += delta_x;
    translated.bounds[2] += delta_y;
    translated.bounds[3] += delta_x;
    translated.valid = translated.bounds[0] >= 0 &&
        translated.bounds[1] >= 0 &&
        translated.bounds[2] <= reference_height &&
        translated.bounds[3] <= reference_width &&
        translated.bounds[0] < translated.bounds[2] &&
        translated.bounds[1] < translated.bounds[3];
    if (!translated.valid) return rectangle;
    rectangle = translated;
  }
  return rectangle;
}

}  // namespace attn_demo::video
