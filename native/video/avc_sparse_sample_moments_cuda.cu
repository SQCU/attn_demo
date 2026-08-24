#include "avc_sparse_sample_moments_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseSampleMomentThreads = 256;
constexpr int kAvcSparseSampleMomentWarps =
    kAvcSparseSampleMomentThreads / 32;

__global__ void compile_avc_sparse_sample_moments_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const std::uint8_t* sample_values,
    const std::uint8_t* sample_states,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int32_t* moments,
    std::int32_t* status) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::int64_t first =
      (static_cast<std::int64_t>(blockIdx.x) * kAvcSparseSampleMomentWarps) +
      warp;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * kAvcSparseSampleMomentWarps;
    const std::int64_t terminal = min(*unique_count,unique_capacity);
  for (std::int64_t unique = first; unique < terminal; unique += stride) {
    if (sample_states[unique] < kAvcSampleFinal) continue;
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    if (packet < 0 || packet >= packet_capacity || address < 0) {
      if (lane == 0) atomicCAS(status,0,3721);
      continue;
    }
    const int image_height =
        static_cast<int>(packet_image_sizes[packet * 2]);
    const int image_width =
        static_cast<int>(packet_image_sizes[packet * 2 + 1]);
    const int macroblock_width = (image_width + 15) >> 4;
    const int macroblock_y = address / macroblock_width;
    const int macroblock_x = address - macroblock_y * macroblock_width;
    const int valid_height = min(16,image_height - macroblock_y * 16);
    const int valid_width = min(16,image_width - macroblock_x * 16);
    std::int32_t values[kAvcSparseSampleMomentWidth]{};
    const std::uint8_t* sample =
        sample_values + unique * kAvcMacroblockSampleCount;
    const int area = max(valid_height,0) * max(valid_width,0);
    for (int pixel = lane; pixel < area; pixel += 32) {
      const int y = pixel / valid_width;
      const int x = pixel - y * valid_width;
      const std::int32_t luma = sample[y * 16 + x];
      const std::int32_t cb = sample[
          avc_sample_plane_offset(1) + (y >> 1) * 8 + (x >> 1)];
      const std::int32_t cr = sample[
          avc_sample_plane_offset(2) + (y >> 1) * 8 + (x >> 1)];
      values[kAvcMomentLuma] += luma;
      values[kAvcMomentCb] += cb;
      values[kAvcMomentCr] += cr;
      values[kAvcMomentCount] += 1;
      values[kAvcMomentLumaSquare] += luma * luma;
      values[kAvcMomentCbSquare] += cb * cb;
      values[kAvcMomentCrSquare] += cr * cr;
      values[kAvcMomentLumaCb] += luma * cb;
      values[kAvcMomentLumaCr] += luma * cr;
      values[kAvcMomentCbCr] += cb * cr;
    }
#pragma unroll
    for (int value = 0; value < kAvcSparseSampleMomentWidth; ++value) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        values[value] += __shfl_down_sync(
            0xffffffffu,values[value],offset);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int value = 0; value < kAvcSparseSampleMomentWidth; ++value) {
        moments[unique * kAvcSparseSampleMomentWidth + value] = values[value];
      }
    }
  }
}

void compile_avc_sparse_sample_moments_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& moments,
    const at::Tensor& status) {
  const std::int64_t capacity = unique_keys.numel();
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong && sample_values.is_cuda() &&
          sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 && sample_values.size(0) == capacity &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == capacity && packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2,
      "AVC sparse sample moment operands are invalid");
  TORCH_CHECK(
      moments.is_cuda() && moments.scalar_type() == at::kInt &&
          moments.dim() == 2 && moments.size(0) == capacity &&
          moments.size(1) == kAvcSparseSampleMomentWidth && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC sparse sample moment output is invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  int multiprocessors = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &multiprocessors,cudaDevAttrMultiProcessorCount,
      unique_keys.get_device()));
  const int blocks = max(multiprocessors * 4,1);
  compile_avc_sparse_sample_moments_kernel<<<
      blocks,kAvcSparseSampleMomentThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),capacity,
      sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),
      packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),moments.data_ptr<std::int32_t>(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "compile_avc_sparse_sample_moments_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor sample_values, Tensor sample_states, "
      "Tensor packet_image_sizes, Tensor(a!) moments, Tensor(b!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_sparse_sample_moments_out",
      &attn_demo::video::compile_avc_sparse_sample_moments_cuda_out);
}
