#pragma once

#include "avc_program_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

__device__ inline int avc_scan4_position(int scan, bool ac_only) {
  constexpr std::uint8_t positions[16] = {
      0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
  return positions[scan + static_cast<int>(ac_only)];
}

__device__ inline int avc_scan8_position(int scan) {
  constexpr std::uint8_t positions[64] = {
      0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,
      12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
      35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,
      58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63};
  return positions[scan];
}

__device__ inline int avc_dequant4_scale(int remainder, int position) {
  constexpr int values[6][3] = {
      {10,13,16},{11,14,18},{13,16,20},
      {14,18,23},{16,20,25},{18,23,29}};
  const int row = position >> 2;
  const int column = position & 3;
  const int kind = ((row & 1) << 1) | (column & 1);
  return values[remainder][kind == 0 ? 0 : (kind == 3 ? 2 : 1)];
}

__device__ inline int avc_dequant8_scale(int remainder, int position) {
  constexpr int values[6][6] = {
      {20,18,32,19,25,24},{22,19,35,21,28,26},
      {26,23,42,24,33,31},{28,25,45,26,35,33},
      {32,28,51,30,40,38},{36,32,58,34,46,43}};
  const int row = position >> 3;
  const int column = position & 7;
  const bool even_row = (row & 1) == 0;
  const bool even_column = (column & 1) == 0;
  int kind;
  if (even_row && even_column) {
    if ((row & 2) == 0 && (column & 2) == 0) {
      kind = 0;
    } else if ((row & 2) != 0 && (column & 2) != 0) {
      kind = 5;
    } else {
      kind = 2;
    }
  } else if (!even_row && !even_column) {
    kind = 3;
  } else {
    const int even_coordinate = even_row ? row : column;
    kind = (even_coordinate & 2) == 0 ? 1 : 4;
  }
  return values[remainder][kind];
}

__device__ inline int avc_shift_dequantized(
    int level,
    int scale,
    int shift) {
  const int product = level * scale;
  if (shift >= 0) return product << shift;
  const int right = -shift;
  return (product + (1 << (right - 1))) >> right;
}

__device__ inline void avc_inverse_transform4(
    const int* coefficients,
    int* output) {
  int horizontal[16];
  for (int row = 0; row < 4; ++row) {
    const int* source = coefficients + row * 4;
    int* target = horizontal + row * 4;
    const int e0 = source[0] + source[2];
    const int e1 = source[0] - source[2];
    const int e2 = (source[1] >> 1) - source[3];
    const int e3 = source[1] + (source[3] >> 1);
    target[0] = e0 + e3;
    target[1] = e1 + e2;
    target[2] = e1 - e2;
    target[3] = e0 - e3;
  }
  for (int column = 0; column < 4; ++column) {
    const int e0 = horizontal[column] + horizontal[8 + column];
    const int e1 = horizontal[column] - horizontal[8 + column];
    const int e2 = (horizontal[4 + column] >> 1) - horizontal[12 + column];
    const int e3 = horizontal[4 + column] + (horizontal[12 + column] >> 1);
    output[column] = (e0 + e3 + 32) >> 6;
    output[4 + column] = (e1 + e2 + 32) >> 6;
    output[8 + column] = (e1 - e2 + 32) >> 6;
    output[12 + column] = (e0 - e3 + 32) >> 6;
  }
}

__device__ inline void avc_inverse_transform8_axis(
    const int* source,
    int stride,
    int* target) {
  const int a0 = source[0] + source[4 * stride];
  const int a4 = source[0] - source[4 * stride];
  const int a2 = (source[2 * stride] >> 1) - source[6 * stride];
  const int a6 = source[2 * stride] + (source[6 * stride] >> 1);
  const int b0 = a0 + a6;
  const int b2 = a4 + a2;
  const int b4 = a4 - a2;
  const int b6 = a0 - a6;
  const int a1 = -source[3 * stride] + source[5 * stride] -
      source[7 * stride] - (source[7 * stride] >> 1);
  const int a3 = source[stride] + source[7 * stride] -
      source[3 * stride] - (source[3 * stride] >> 1);
  const int a5 = -source[stride] + source[7 * stride] +
      source[5 * stride] + (source[5 * stride] >> 1);
  const int a7 = source[3 * stride] + source[5 * stride] +
      source[stride] + (source[stride] >> 1);
  const int b1 = a1 + (a7 >> 2);
  const int b7 = a7 - (a1 >> 2);
  const int b3 = a3 + (a5 >> 2);
  const int b5 = a5 - (a3 >> 2);
  target[0] = b0 + b7;
  target[1] = b2 + b5;
  target[2] = b4 + b3;
  target[3] = b6 + b1;
  target[4] = b6 - b1;
  target[5] = b4 - b3;
  target[6] = b2 - b5;
  target[7] = b0 - b7;
}

__device__ inline void avc_inverse_transform8(
    const int* coefficients,
    int* output) {
  int horizontal[64];
  int column_input[8];
  int column_output[8];
  for (int row = 0; row < 8; ++row) {
    avc_inverse_transform8_axis(
        coefficients + row * 8,1,horizontal + row * 8);
  }
  for (int column = 0; column < 8; ++column) {
    for (int row = 0; row < 8; ++row) {
      column_input[row] = horizontal[row * 8 + column];
    }
    avc_inverse_transform8_axis(column_input,1,column_output);
    for (int row = 0; row < 8; ++row) {
      output[row * 8 + column] = (column_output[row] + 32) >> 6;
    }
  }
}

__device__ inline void avc_inverse_luma_dc(
    const int* coefficients,
    int qp,
    int* output) {
  int horizontal[16];
  int transformed[16];
  for (int row = 0; row < 4; ++row) {
    const int* source = coefficients + row * 4;
    int* target = horizontal + row * 4;
    const int a0 = source[0] + source[2];
    const int a1 = source[0] - source[2];
    const int a2 = source[1] - source[3];
    const int a3 = source[1] + source[3];
    target[0] = a0 + a3;
    target[1] = a1 + a2;
    target[2] = a1 - a2;
    target[3] = a0 - a3;
  }
  for (int column = 0; column < 4; ++column) {
    const int a0 = horizontal[column] + horizontal[8 + column];
    const int a1 = horizontal[column] - horizontal[8 + column];
    const int a2 = horizontal[4 + column] - horizontal[12 + column];
    const int a3 = horizontal[4 + column] + horizontal[12 + column];
    transformed[column] = a0 + a3;
    transformed[4 + column] = a1 + a2;
    transformed[8 + column] = a1 - a2;
    transformed[12 + column] = a0 - a3;
  }
  const int shift = qp / 6 - 6;
  const int scale = avc_dequant4_scale(qp % 6,0);
  for (int index = 0; index < 16; ++index) {
    output[index] = avc_shift_dequantized(
        transformed[index],scale,shift);
  }
}

__device__ inline void avc_inverse_chroma_dc(
    const int* coefficients,
    int qp,
    int* output) {
  const int a = coefficients[0] + coefficients[1];
  const int b = coefficients[0] - coefficients[1];
  const int c = coefficients[2] + coefficients[3];
  const int d = coefficients[2] - coefficients[3];
  const int transformed[4] = {a + c,b + d,a - c,b - d};
  const int scale = avc_dequant4_scale(qp % 6,0);
  const int shift = qp / 6 - 5;
  for (int index = 0; index < 4; ++index) {
    output[index] = avc_shift_dequantized(
        transformed[index],scale,shift);
  }
}

__device__ inline void avc_inverse_transform_program_row(
    const AvcTransformProgramRow& transform,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    int* output) {
  int coefficients[64]{};
  const bool ac_only =
      transform.category == 2 || transform.category == 9 ||
      transform.category == 10;
  for (int item = 0; item < transform.coefficient_count; ++item) {
    const int scan = coefficient_positions[transform.coefficient_begin + item];
    int position;
    if (transform.category == 7 || transform.category == 8 ||
        transform.category == 11) {
      position = scan;
    } else if (transform.transform_log2 == 3) {
      position = avc_scan8_position(scan);
    } else {
      position = avc_scan4_position(scan,ac_only);
    }
    coefficients[position] =
        coefficient_values[transform.coefficient_begin + item];
  }
  if (transform.category == 11) {
    for (int index = 0; index < 16; ++index) output[index] = coefficients[index];
  } else if (transform.category == 1) {
    avc_inverse_luma_dc(coefficients,transform.qp,output);
  } else if (transform.category == 7 || transform.category == 8) {
    avc_inverse_chroma_dc(coefficients,transform.qp,output);
  } else if (transform.transform_log2 == 3) {
    const int shift = transform.qp / 6 - 6;
    for (int position = 0; position < 64; ++position) {
      coefficients[position] = avc_shift_dequantized(
          coefficients[position],
          avc_dequant8_scale(transform.qp % 6,position),shift);
    }
    avc_inverse_transform8(coefficients,output);
  } else {
    const int shift = transform.qp / 6 - 4;
    for (int position = 0; position < 16; ++position) {
      coefficients[position] = avc_shift_dequantized(
          coefficients[position],
          avc_dequant4_scale(transform.qp % 6,position),shift);
    }
    avc_inverse_transform4(coefficients,output);
  }
}

}  // namespace attn_demo::video
