#pragma once

#include "avc_sample_prediction_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcPredictionTileLumaSamples = 16 * 16;
constexpr int kAvcPredictionTileChromaSamples = 8 * 8;
constexpr int kAvcPredictionTileSamples =
    kAvcPredictionTileLumaSamples + 2 * kAvcPredictionTileChromaSamples;
constexpr int kAvcDiagonalScratchWidth = 16 + 5;
constexpr int kAvcDiagonalScratchSamples =
    kAvcDiagonalScratchWidth * 16;

template <typename Fetch>
__device__ inline int avc_luma_vertical_raw(
    const Fetch& fetch,
    int x,
    int y) {
  return fetch(x,y - 2) - 5 * fetch(x,y - 1) +
      20 * fetch(x,y) + 20 * fetch(x,y + 1) -
      5 * fetch(x,y + 2) + fetch(x,y + 3);
}

template <typename Fetch>
__device__ inline int avc_luma_interpolate_from_tile(
    const Fetch& fetch,
    const int* diagonal_vertical,
    int diagonal_stride,
    int local_x,
    int local_y,
    int x,
    int y,
    int fraction_x,
    int fraction_y) {
  const int integer = fetch(x,y);
  if (fraction_x == 0 && fraction_y == 0) return integer;
  if (fraction_y == 0) {
    const int horizontal = avc_luma_half_horizontal(fetch,x,y);
    if (fraction_x == 2) return horizontal;
    return avc_half_average(
        fraction_x == 1 ? integer : fetch(x + 1,y),horizontal);
  }
  if (fraction_x == 0) {
    const int vertical = avc_luma_half_vertical(fetch,x,y);
    if (fraction_y == 2) return vertical;
    return avc_half_average(
        fraction_y == 1 ? integer : fetch(x,y + 1),vertical);
  }
  if (fraction_x == 2 || fraction_y == 2) {
    const int* vertical =
        diagonal_vertical + local_y * diagonal_stride + local_x;
    const int diagonal = avc_clip_sample((
        vertical[0] - 5 * vertical[1] + 20 * vertical[2] +
        20 * vertical[3] - 5 * vertical[4] + vertical[5] + 512) >> 10);
    if (fraction_x == 2) {
      const int horizontal = avc_luma_half_horizontal(fetch,x,y);
      const int horizontal_below = avc_luma_half_horizontal(fetch,x,y + 1);
      return avc_half_average(
          diagonal,fraction_y == 1 ? horizontal : horizontal_below);
    }
    const int vertical_here = avc_luma_half_vertical(fetch,x,y);
    const int vertical_right = avc_luma_half_vertical(fetch,x + 1,y);
    return avc_half_average(
        diagonal,fraction_x == 1 ? vertical_here : vertical_right);
  }
  if (fraction_x == 1 && fraction_y == 1) {
    return avc_half_average(
        avc_luma_half_horizontal(fetch,x,y),
        avc_luma_half_vertical(fetch,x,y));
  }
  if (fraction_x == 3 && fraction_y == 1) {
    return avc_half_average(
        avc_luma_half_horizontal(fetch,x,y),
        avc_luma_half_vertical(fetch,x + 1,y));
  }
  if (fraction_x == 1 && fraction_y == 3) {
    return avc_half_average(
        avc_luma_half_vertical(fetch,x,y),
        avc_luma_half_horizontal(fetch,x,y + 1));
  }
  return avc_half_average(
      avc_luma_half_vertical(fetch,x + 1,y),
      avc_luma_half_horizontal(fetch,x,y + 1));
}

template <typename Fetch>
__device__ inline void avc_prepare_luma_prediction_tile(
    const Fetch& fetch,
    int base_x,
    int base_y,
    int width,
    int height,
    int fraction_x,
    int fraction_y,
    int* diagonal_vertical,
    std::uint8_t* output) {
  const bool diagonal = fraction_x != 0 && fraction_y != 0 &&
      (fraction_x == 2 || fraction_y == 2);
  const int diagonal_stride = width + 5;
  if (diagonal) {
    const int count = diagonal_stride * height;
    for (int item = threadIdx.x; item < count; item += blockDim.x) {
      const int local_x = item % diagonal_stride;
      const int local_y = item / diagonal_stride;
      diagonal_vertical[item] = avc_luma_vertical_raw(
          fetch,base_x + local_x - 2,base_y + local_y);
    }
    __syncthreads();
  }
  const int count = width * height;
  for (int item = threadIdx.x; item < count; item += blockDim.x) {
    const int local_x = item % width;
    const int local_y = item / width;
    output[item] = static_cast<std::uint8_t>(avc_luma_interpolate_from_tile(
        fetch,diagonal_vertical,diagonal_stride,local_x,local_y,
        base_x + local_x,base_y + local_y,fraction_x,fraction_y));
  }
}

template <typename Fetch>
__device__ inline void avc_prepare_chroma_prediction_tile(
    const Fetch& fetch,
    int base_x,
    int base_y,
    int width,
    int height,
    int fraction_x,
    int fraction_y,
    std::uint8_t* output) {
  const int count = width * height;
  for (int item = threadIdx.x; item < count; item += blockDim.x) {
    const int local_x = item % width;
    const int local_y = item / width;
    output[item] = static_cast<std::uint8_t>(avc_chroma_interpolate(
        fetch,base_x + local_x,base_y + local_y,fraction_x,fraction_y));
  }
}

}  // namespace attn_demo::video
