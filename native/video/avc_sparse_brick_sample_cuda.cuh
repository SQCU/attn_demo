#pragma once

#include "avc_sparse_brick_geometry_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

struct AvcSparseBrickSample {
  std::int64_t packet;
  int address;
  int bounds[4];
  bool valid;
};

__device__ inline AvcSparseBrickSample avc_sparse_brick_sample(
    const AvcSparseBrickChild& child,
    std::int64_t local,
    const std::int64_t* document_packet_ids,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int64_t macroblocks_per_packet) {
  AvcSparseBrickSample output{};
  output.packet = -1;
  output.address = -1;
  output.valid = false;
  if (!child.valid || local < 0 ||
      local >= avc_sparse_brick_child_macroblock_count(child)) {
    return output;
  }
  const std::int64_t packet = document_packet_ids[child.document];
  if (packet < 0 || packet >= packet_capacity) return output;
  const int image_width =
      static_cast<int>(packet_image_sizes[packet * 2 + 1]);
  const int macroblock_width = (image_width + 15) >> 4;
  const int row_begin = child.bounds[0] >> 4;
  const int column_begin = child.bounds[1] >> 4;
  const int column_count = ((child.bounds[3] + 15) >> 4) - column_begin;
  const int row = row_begin + static_cast<int>(local / column_count);
  const int column = column_begin + static_cast<int>(local % column_count);
  const int address = row * macroblock_width + column;
  if (address < 0 || address >= macroblocks_per_packet) return output;
  output.packet = packet;
  output.address = address;
  output.bounds[0] = max(child.bounds[0],row * 16);
  output.bounds[1] = max(child.bounds[1],column * 16);
  output.bounds[2] = min(child.bounds[2],row * 16 + 16);
  output.bounds[3] = min(child.bounds[3],column * 16 + 16);
  output.valid = true;
  return output;
}

}  // namespace attn_demo::video
