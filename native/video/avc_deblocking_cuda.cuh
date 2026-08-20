#pragma once

#include <cstdint>

namespace attn_demo::video {

__device__ inline int avc_deblock_clip(int minimum, int maximum, int value) {
  return value < minimum ? minimum : (value > maximum ? maximum : value);
}

__device__ inline int avc_deblock_absolute(int value) {
  return value < 0 ? -value : value;
}

__device__ inline int avc_chroma_quantization_parameter(
    int luma_qp,
    int offset) {
  constexpr std::uint8_t table[52] = {
      0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
      16,17,18,19,20,21,22,23,24,25,26,27,28,29,
      29,30,31,32,32,33,34,34,35,35,36,36,37,37,
      37,38,38,38,39,39,39,39};
  const int index = avc_deblock_clip(0,51,luma_qp + offset);
  return table[index];
}

__device__ inline void avc_deblock_sample_set(
    int p[4],
    int q[4],
    int boundary_strength,
    int qp_p,
    int qp_q,
    int filter_offset_a,
    int filter_offset_b,
    bool chroma_style) {
  constexpr std::uint8_t alpha_table[52] = {
      0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
      4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,
      32,36,40,45,50,56,63,71,80,90,101,113,127,144,
      162,182,203,226,255,255};
  constexpr std::uint8_t beta_table[52] = {
      0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
      2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,
      9,9,10,10,11,11,12,12,13,13,14,14,15,15,
      16,16,17,17,18,18};
  constexpr std::uint8_t tc0_table[52][3] = {
      {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
      {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
      {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,1},
      {0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},
      {1,1,1},{1,1,1},{1,1,1},{1,1,2},{1,1,2},{1,1,2},
      {1,1,2},{1,2,3},{1,2,3},{2,2,3},{2,2,4},{2,3,4},
      {2,3,4},{3,3,5},{3,4,6},{3,4,6},{4,5,7},{4,5,8},
      {4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},
      {8,11,16},{9,12,18},{10,13,20},{11,15,23},{13,17,25}};
  if (boundary_strength == 0) return;
  const int average_qp = (qp_p + qp_q + 1) >> 1;
  const int index_a = avc_deblock_clip(0,51,average_qp + filter_offset_a);
  const int index_b = avc_deblock_clip(0,51,average_qp + filter_offset_b);
  const int alpha = alpha_table[index_a];
  const int beta = beta_table[index_b];
  if (avc_deblock_absolute(p[0] - q[0]) >= alpha ||
      avc_deblock_absolute(p[1] - p[0]) >= beta ||
      avc_deblock_absolute(q[1] - q[0]) >= beta) {
    return;
  }
  const int ap = avc_deblock_absolute(p[2] - p[0]);
  const int aq = avc_deblock_absolute(q[2] - q[0]);
  if (boundary_strength < 4) {
    const int tc0 = tc0_table[index_a][boundary_strength - 1];
    const int tc = tc0 + (chroma_style ? 1 :
        static_cast<int>(ap < beta) + static_cast<int>(aq < beta));
    const int delta = avc_deblock_clip(
        -tc,tc,((((q[0] - p[0]) << 2) + (p[1] - q[1]) + 4) >> 3));
    const int p0 = avc_deblock_clip(0,255,p[0] + delta);
    const int q0 = avc_deblock_clip(0,255,q[0] - delta);
    if (!chroma_style && ap < beta) {
      p[1] += avc_deblock_clip(
          -tc0,tc0,
          (p[2] + ((p[0] + q[0] + 1) >> 1) - (p[1] << 1)) >> 1);
    }
    if (!chroma_style && aq < beta) {
      q[1] += avc_deblock_clip(
          -tc0,tc0,
          (q[2] + ((p[0] + q[0] + 1) >> 1) - (q[1] << 1)) >> 1);
    }
    p[0] = p0;
    q[0] = q0;
    return;
  }
  const int original_p[4] = {p[0],p[1],p[2],p[3]};
  const int original_q[4] = {q[0],q[1],q[2],q[3]};
  if (!chroma_style && ap < beta &&
      avc_deblock_absolute(original_p[0] - original_q[0]) <
          ((alpha >> 2) + 2)) {
    p[0] = (original_p[2] + 2 * original_p[1] + 2 * original_p[0] +
        2 * original_q[0] + original_q[1] + 4) >> 3;
    p[1] = (original_p[2] + original_p[1] + original_p[0] +
        original_q[0] + 2) >> 2;
    p[2] = (2 * original_p[3] + 3 * original_p[2] + original_p[1] +
        original_p[0] + original_q[0] + 4) >> 3;
  } else {
    p[0] = (2 * original_p[1] + original_p[0] + original_q[1] + 2) >> 2;
  }
  if (!chroma_style && aq < beta &&
      avc_deblock_absolute(original_p[0] - original_q[0]) <
          ((alpha >> 2) + 2)) {
    q[0] = (original_p[1] + 2 * original_p[0] + 2 * original_q[0] +
        2 * original_q[1] + original_q[2] + 4) >> 3;
    q[1] = (original_p[0] + original_q[0] + original_q[1] +
        original_q[2] + 2) >> 2;
    q[2] = (2 * original_q[3] + 3 * original_q[2] + original_q[1] +
        original_q[0] + original_p[0] + 4) >> 3;
  } else {
    q[0] = (2 * original_q[1] + original_q[0] + original_p[1] + 2) >> 2;
  }
}

}  // namespace attn_demo::video
