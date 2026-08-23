#include "avc_macroblock_residual_cuda.cuh"
#include "avc_program_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcResidualThreads = 32;

__global__ void assemble_avc_macroblock_residuals_kernel(
    const std::int64_t* unique_count,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    const AvcMacroblockTopologyRow* topology,
    std::int64_t topology_capacity,
    std::int64_t macroblocks_per_packet,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    std::int16_t* residual_values) {
  __shared__ std::int32_t residual[kAvcResidualSamples];
  const std::int64_t terminal = *unique_count < unique_capacity
      ? *unique_count : unique_capacity;
  for (std::int64_t unique = blockIdx.x;
       unique < terminal;
       unique += gridDim.x) {
    const std::int64_t key = unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    const std::int64_t topology_row =
        packet * macroblocks_per_packet + address;
    AvcMacroblockTopologyRow macroblock{};
    if (topology_row >= 0 && topology_row < topology_capacity) {
      macroblock = topology[topology_row];
    }
    avc_assemble_macroblock_residual(
        macroblock,transforms,transform_capacity,coefficient_positions,
        coefficient_values,coefficient_capacity,residual);
    std::int16_t* output =
        residual_values + unique * kAvcResidualSamples;
    for (int sample = threadIdx.x;
         sample < kAvcResidualSamples;
         sample += blockDim.x) {
      const int value = residual[sample];
      output[sample] = static_cast<std::int16_t>(
          value < -255 ? -255 : value > 255 ? 255 : value);
    }
    __syncthreads();
  }
}

std::int64_t avc_macroblock_residual_worker_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC residual compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int resident_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident_blocks,assemble_avc_macroblock_residuals_kernel,
      kAvcResidualThreads,0));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(
      &properties,reference.get_device()));
  return static_cast<std::int64_t>(resident_blocks) *
      properties.multiProcessorCount;
}

void assemble_avc_macroblock_residuals_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& topology,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& transforms,
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& residual_values,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong,
      "AVC residual keys must be a counted CUDA int64 relation");
  TORCH_CHECK(
      topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          macroblocks_per_packet > 0 && transforms.is_cuda() &&
          transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "AVC residual topology and transforms are invalid");
  TORCH_CHECK(
      coefficient_positions.is_cuda() &&
          coefficient_positions.scalar_type() == at::kByte &&
          coefficient_values.is_cuda() &&
          coefficient_values.scalar_type() == at::kInt &&
          coefficient_values.numel() == coefficient_positions.numel(),
      "AVC residual coefficients must be CUDA uint8/int32");
  TORCH_CHECK(
      residual_values.is_cuda() &&
          residual_values.scalar_type() == at::kShort &&
          residual_values.dim() == 2 &&
          residual_values.size(0) == unique_keys.numel() &&
          residual_values.size(1) == kAvcResidualSamples &&
          worker_blocks > 0,
      "AVC residual output must share the sparse-key capacity");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  assemble_avc_macroblock_residuals_kernel<<<
      static_cast<unsigned>(worker_blocks),kAvcResidualThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      unique_keys.data_ptr<std::int64_t>(),unique_keys.numel(),
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      coefficient_positions.numel(),residual_values.data_ptr<std::int16_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_macroblock_residual_worker_blocks(Tensor reference) -> int");
  library.def(
      "assemble_avc_macroblock_residuals_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor topology, int macroblocks_per_packet, "
      "Tensor transforms, Tensor coefficient_positions, "
      "Tensor coefficient_values, Tensor(a!) residual_values, "
      "int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_macroblock_residual_worker_blocks",
      &attn_demo::video::avc_macroblock_residual_worker_blocks_cuda);
  library.impl(
      "assemble_avc_macroblock_residuals_out",
      &attn_demo::video::assemble_avc_macroblock_residuals_cuda_out);
}
