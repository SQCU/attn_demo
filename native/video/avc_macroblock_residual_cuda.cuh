#pragma once

#include "avc_inverse_transform_cuda.cuh"
#include "avc_program_cuda.cuh"

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcResidualSamples = 384;

__device__ inline void avc_write_constant_residual_block(
    std::int32_t* target,
    int stride,
    int x,
    int y,
    int value) {
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      target[(y + row) * stride + x + column] = value;
    }
  }
}

__device__ inline void avc_accumulate_residual_block(
    std::int32_t* target,
    int stride,
    int x,
    int y,
    int size,
    const int* values,
    bool overwrite) {
  for (int row = 0; row < size; ++row) {
    for (int column = 0; column < size; ++column) {
      std::int32_t* destination = target + (y + row) * stride + x + column;
      const std::int32_t value = values[row * size + column];
      *destination = overwrite ? value : *destination + value;
    }
  }
}

__device__ inline void avc_accumulate_spatial_transform(
    const AvcTransformProgramRow& transform,
    const int* values,
    std::int32_t* output,
    bool dc_pass) {
  const bool dc = transform.category == 1 || transform.category == 7 ||
      transform.category == 8;
  if (dc != dc_pass) return;
  if (transform.category == 1) {
    for (int block_y = 0; block_y < 4; ++block_y) {
      for (int block_x = 0; block_x < 4; ++block_x) {
        avc_write_constant_residual_block(
            output,16,block_x * 4,block_y * 4,
            values[block_y * 4 + block_x]);
      }
    }
    return;
  }
  if (transform.category == 7 || transform.category == 8) {
    std::int32_t* plane = output + (transform.plane == 1 ? 256 : 320);
    for (int block_y = 0; block_y < 2; ++block_y) {
      for (int block_x = 0; block_x < 2; ++block_x) {
        avc_write_constant_residual_block(
            plane,8,block_x * 4,block_y * 4,
            values[block_y * 2 + block_x]);
      }
    }
    return;
  }
  int x;
  int y;
  int size;
  int stride;
  std::int32_t* plane;
  if (transform.plane == 0) {
    plane = output;
    stride = 16;
    size = transform.transform_log2 == 3 ? 8 : 4;
    if (size == 8) {
      x = (transform.block & 1) * 8;
      y = (transform.block >> 1) * 8;
    } else {
      avc_luma_block_coordinates(transform.block,&x,&y);
      x *= 4;
      y *= 4;
    }
  } else {
    plane = output + (transform.plane == 1 ? 256 : 320);
    stride = 8;
    size = 4;
    const int local = transform.block - (transform.plane == 1 ? 16 : 20);
    x = (local & 1) * 4;
    y = (local >> 1) * 4;
  }
  avc_accumulate_residual_block(
      plane,stride,x,y,size,values,transform.category == 11);
}

__device__ inline void avc_assemble_macroblock_residual(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    std::int32_t* residual) {
  for (int sample = threadIdx.x;
       sample < kAvcResidualSamples;
       sample += blockDim.x) {
    residual[sample] = 0;
  }
  __syncthreads();
  const std::int64_t terminal_transform =
      static_cast<std::int64_t>(macroblock.transform_begin) +
      macroblock.transform_count;
  const bool valid = macroblock.valid != 0 &&
      terminal_transform <= transform_capacity;
  for (int pass = 0; pass < 2; ++pass) {
    if (valid) {
      for (int item = threadIdx.x;
           item < macroblock.transform_count;
           item += blockDim.x) {
        const std::int64_t transform_row =
            static_cast<std::int64_t>(macroblock.transform_begin) + item;
        const AvcTransformProgramRow transform = transforms[transform_row];
        const bool dc = transform.category == 1 ||
            transform.category == 7 || transform.category == 8;
        if (dc != (pass == 0) || transform.coefficient_begin < 0 ||
            transform.coefficient_begin + transform.coefficient_count >
                coefficient_capacity) {
          continue;
        }
        int values[64]{};
        avc_inverse_transform_program_row(
            transform,coefficient_positions,coefficient_values,values);
        avc_accumulate_spatial_transform(
            transform,values,residual,pass == 0);
      }
    }
    __syncthreads();
  }
}

}  // namespace attn_demo::video
