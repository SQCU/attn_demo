#include "avc_program_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

__device__ inline void avc_luma_block_origin(
    int block,
    int* x,
    int* y) {
  const int group = block >> 2;
  const int within = block & 3;
  *x = ((group & 1) << 1) + (within & 1);
  *y = (group & 2) + (within >> 1);
}

__device__ inline void avc_write_constant_block(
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

__device__ inline void avc_accumulate_transform_block(
    std::int32_t* target,
    int stride,
    int x,
    int y,
    int size,
    const std::int32_t* values,
    bool overwrite) {
  for (int row = 0; row < size; ++row) {
    for (int column = 0; column < size; ++column) {
      std::int32_t* destination = target + (y + row) * stride + x + column;
      const std::int32_t value = values[row * size + column];
      *destination = overwrite ? value : *destination + value;
    }
  }
}

__global__ void assemble_avc_macroblock_residuals_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_program_rows,
    std::int64_t unique_capacity,
    const AvcMacroblockProgramRow* macroblocks,
    std::int64_t macroblock_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int32_t* spatial_transforms,
    std::int32_t* residual_values) {
  const std::int64_t unique =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (unique >= unique_capacity || unique >= *unique_count) return;
  std::int32_t* output = residual_values + unique * 384;
  for (int sample = 0; sample < 384; ++sample) output[sample] = 0;
  const std::int64_t macroblock_row = unique_program_rows[unique];
  if (macroblock_row < 0 || macroblock_row >= macroblock_capacity) return;
  const AvcMacroblockProgramRow macroblock = macroblocks[macroblock_row];
  const std::int64_t transform_terminal =
      macroblock.transform_begin + macroblock.transform_count;
  if (macroblock.transform_begin < 0 ||
      transform_terminal > transform_capacity) return;
  for (std::int64_t row = macroblock.transform_begin;
       row < transform_terminal;
       ++row) {
    const AvcTransformProgramRow transform = transforms[row];
    const std::int32_t* values = spatial_transforms + row * 64;
    if (transform.category == 1) {
      for (int block_y = 0; block_y < 4; ++block_y) {
        for (int block_x = 0; block_x < 4; ++block_x) {
          avc_write_constant_block(
              output,16,block_x * 4,block_y * 4,
              values[block_y * 4 + block_x]);
        }
      }
    } else if (transform.category == 7 || transform.category == 8) {
      const int plane_base = transform.plane == 1 ? 256 : 320;
      std::int32_t* plane = output + plane_base;
      for (int block_y = 0; block_y < 2; ++block_y) {
        for (int block_x = 0; block_x < 2; ++block_x) {
          avc_write_constant_block(
              plane,8,block_x * 4,block_y * 4,
              values[block_y * 2 + block_x]);
        }
      }
    }
  }
  for (std::int64_t row = macroblock.transform_begin;
       row < transform_terminal;
       ++row) {
    const AvcTransformProgramRow transform = transforms[row];
    if (transform.category == 1 || transform.category == 7 ||
        transform.category == 8) {
      continue;
    }
    const std::int32_t* values = spatial_transforms + row * 64;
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
        avc_luma_block_origin(transform.block,&x,&y);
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
    avc_accumulate_transform_block(
        plane,stride,x,y,size,values,transform.category == 11);
  }
}

void assemble_avc_macroblock_residuals_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_program_rows,
    const at::Tensor& macroblocks,
    const at::Tensor& transforms,
    const at::Tensor& spatial_transforms,
    const at::Tensor& residual_values) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong,
      "AVC unique macroblock relation must be CUDA int64");
  TORCH_CHECK(
      macroblocks.is_cuda() && macroblocks.scalar_type() == at::kByte &&
          macroblocks.size(1) == sizeof(AvcMacroblockProgramRow) &&
          transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "AVC block program must use its native CUDA byte relations");
  TORCH_CHECK(
      spatial_transforms.is_cuda() &&
          spatial_transforms.scalar_type() == at::kInt &&
          spatial_transforms.dim() == 2 &&
          spatial_transforms.size(0) == transforms.size(0) &&
          spatial_transforms.size(1) == 64,
      "AVC spatial transforms must be capacity-matched CUDA int32[64]");
  TORCH_CHECK(
      residual_values.is_cuda() && residual_values.scalar_type() == at::kInt &&
          residual_values.dim() == 2 &&
          residual_values.size(0) == unique_program_rows.numel() &&
          residual_values.size(1) == 384,
      "AVC residual output must be unique-capacity CUDA int32[384]");
  const auto guard = c10::cuda::CUDAGuard(macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t capacity = unique_program_rows.numel();
  assemble_avc_macroblock_residuals_kernel<<<
      static_cast<unsigned>((capacity + 255) / 256),256,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),capacity,
      reinterpret_cast<const AvcMacroblockProgramRow*>(
          macroblocks.data_ptr<std::uint8_t>()),macroblocks.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      spatial_transforms.data_ptr<std::int32_t>(),
      residual_values.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "assemble_avc_macroblock_residuals_out(Tensor unique_count, "
      "Tensor unique_program_rows, Tensor macroblocks, Tensor transforms, "
      "Tensor spatial_transforms, Tensor(a!) residual_values) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "assemble_avc_macroblock_residuals_out",
      &attn_demo::video::assemble_avc_macroblock_residuals_cuda_out);
}
