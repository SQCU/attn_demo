#pragma once

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcSparseSampleMomentWidth = 10;
constexpr int kAvcMomentLuma = 0;
constexpr int kAvcMomentCb = 1;
constexpr int kAvcMomentCr = 2;
constexpr int kAvcMomentCount = 3;
constexpr int kAvcMomentLumaSquare = 4;
constexpr int kAvcMomentCbSquare = 5;
constexpr int kAvcMomentCrSquare = 6;
constexpr int kAvcMomentLumaCb = 7;
constexpr int kAvcMomentLumaCr = 8;
constexpr int kAvcMomentCbCr = 9;

__device__ inline void avc_transform_sparse_sample_moments(
    const std::int32_t* moments,
    const float* transform,
    float* channel_sums,
    float* square_sum) {
  const float y = static_cast<float>(moments[kAvcMomentLuma]);
  const float cb = static_cast<float>(moments[kAvcMomentCb]);
  const float cr = static_cast<float>(moments[kAvcMomentCr]);
  const float count = static_cast<float>(moments[kAvcMomentCount]);
  const float yy = static_cast<float>(moments[kAvcMomentLumaSquare]);
  const float cbcb = static_cast<float>(moments[kAvcMomentCbSquare]);
  const float crcr = static_cast<float>(moments[kAvcMomentCrSquare]);
  const float ycb = static_cast<float>(moments[kAvcMomentLumaCb]);
  const float ycr = static_cast<float>(moments[kAvcMomentLumaCr]);
  const float cbcr = static_cast<float>(moments[kAvcMomentCbCr]);
  *square_sum = 0.0f;
#pragma unroll
  for (int channel = 0; channel < 3; ++channel) {
    const float* row = transform + channel * 4;
    const float a = row[0];
    const float b = row[1];
    const float c = row[2];
    const float d = row[3];
    channel_sums[channel] = a * y + b * cb + c * cr + d * count;
    *square_sum += a * a * yy + b * b * cbcb + c * c * crcr +
        d * d * count + 2.0f * a * b * ycb + 2.0f * a * c * ycr +
        2.0f * b * c * cbcr + 2.0f * a * d * y +
        2.0f * b * d * cb + 2.0f * c * d * cr;
  }
}

}  // namespace attn_demo::video
