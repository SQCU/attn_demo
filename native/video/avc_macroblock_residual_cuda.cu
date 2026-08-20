#include "avc_inverse_transform_cuda.cuh"
#include "avc_program_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcResidualSamples = 384;
constexpr int kAvcResidualThreads = 32;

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
        avc_write_constant_block(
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
        avc_write_constant_block(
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

__global__ void assemble_avc_macroblock_residuals_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const AvcMacroblockTopologyRow* topology_macroblocks,
    std::int64_t topology_macroblock_capacity,
    std::int64_t topology_macroblocks_per_packet,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    std::int32_t* residual_values) {
  __shared__ std::int32_t residual[kAvcResidualSamples];
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique = blockIdx.x;
       unique < terminal;
       unique += gridDim.x) {
    for (int sample = threadIdx.x;
         sample < kAvcResidualSamples;
         sample += blockDim.x) {
      residual[sample] = 0;
    }
    __syncthreads();
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    const std::int64_t topology_row =
        packet * topology_macroblocks_per_packet + address;
    AvcMacroblockTopologyRow macroblock{};
    bool valid = topology_row >= 0 &&
        topology_row < topology_macroblock_capacity;
    if (valid) {
      macroblock = topology_macroblocks[topology_row];
      const std::int64_t terminal_transform =
          static_cast<std::int64_t>(macroblock.transform_begin) +
          macroblock.transform_count;
      valid = macroblock.valid != 0 &&
          terminal_transform <= transform_capacity;
    }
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
          if (dc != (pass == 0)) continue;
          if (transform.coefficient_begin < 0 ||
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
    std::int32_t* output = residual_values + unique * kAvcResidualSamples;
    for (int sample = threadIdx.x;
         sample < kAvcResidualSamples;
         sample += blockDim.x) {
      output[sample] = residual[sample];
    }
    __syncthreads();
  }
}

std::int64_t avc_macroblock_residual_worker_blocks() {
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  int multiprocessors = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &multiprocessors,cudaDevAttrMultiProcessorCount,device));
  int resident_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident_blocks,assemble_avc_macroblock_residuals_kernel,
      kAvcResidualThreads,0));
  return static_cast<std::int64_t>(multiprocessors) * resident_blocks;
}

void assemble_avc_macroblock_residuals_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& topology_macroblocks,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& transforms,
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& residual_values,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong,
      "AVC unique macroblock relation must be CUDA int64");
  TORCH_CHECK(
      topology_macroblocks.is_cuda() &&
          topology_macroblocks.scalar_type() == at::kByte &&
          topology_macroblocks.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          topology_macroblocks_per_packet > 0 && transforms.is_cuda() &&
          transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "AVC topology/transform programs must use native CUDA relations");
  TORCH_CHECK(
      coefficient_positions.is_cuda() &&
          coefficient_positions.scalar_type() == at::kByte &&
          coefficient_values.is_cuda() &&
          coefficient_values.scalar_type() == at::kInt &&
          coefficient_values.numel() == coefficient_positions.numel(),
      "AVC coefficient program must be CUDA uint8/int32");
  TORCH_CHECK(
      residual_values.is_cuda() && residual_values.scalar_type() == at::kInt &&
          residual_values.dim() == 2 &&
          residual_values.size(0) == unique_keys.numel() &&
          residual_values.size(1) == kAvcResidualSamples && worker_blocks > 0,
      "AVC residual output must be unique-capacity CUDA int32[384]");
  const auto guard = c10::cuda::CUDAGuard(topology_macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  assemble_avc_macroblock_residuals_kernel<<<
      static_cast<unsigned>(worker_blocks),kAvcResidualThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>()),
      topology_macroblocks.size(0),topology_macroblocks_per_packet,
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      coefficient_positions.numel(),residual_values.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_macroblock_residual_worker_blocks() -> int");
  library.def(
      "assemble_avc_macroblock_residuals_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor topology_macroblocks, "
      "int topology_macroblocks_per_packet, Tensor transforms, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor(a!) residual_values, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "assemble_avc_macroblock_residuals_out",
      &attn_demo::video::assemble_avc_macroblock_residuals_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_macroblock_residual_worker_blocks",
      &attn_demo::video::avc_macroblock_residual_worker_blocks);
}
