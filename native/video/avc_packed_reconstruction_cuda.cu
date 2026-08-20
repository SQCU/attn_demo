#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kPackedReconstructionThreads = 256;
constexpr int kPackedReconstructionWarps =
    kPackedReconstructionThreads / 32;

struct AvcPackedReconstructionShared {
  AvcIntraReferenceSamples references[kPackedReconstructionWarps];
  AvcPreparedInterPrediction inter[kPackedReconstructionWarps];
};

__global__ void reconstruct_avc_packed_samples_kernel(
    const std::int64_t* active_level_count,
    const std::int64_t* active_levels,
    const std::int64_t* level_offsets,
    const std::int64_t* task_rows,
    std::int64_t wave_count,
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int32_t* residuals) {
  namespace cg = cooperative_groups;
  const cg::grid_group grid = cg::this_grid();
  __shared__ AvcPackedReconstructionShared shared;
  const int warp = threadIdx.x >> 5;
  const std::int64_t global_warp =
      static_cast<std::int64_t>(blockIdx.x) * kPackedReconstructionWarps + warp;
  const std::int64_t warp_stride =
      static_cast<std::int64_t>(gridDim.x) * kPackedReconstructionWarps;
  const std::int64_t level_terminal = *active_level_count;
  for (std::int64_t active = 0; active < level_terminal; ++active) {
    const std::int64_t level = active_levels[active];
    const std::int64_t begin = level_offsets[level];
    const std::int64_t terminal = level_offsets[level + 1];
    const bool deblock = ((level / wave_count) & 1) != 0;
    for (std::int64_t item = begin + global_warp;
         item < terminal;
         item += warp_stride) {
      const std::int64_t unique = task_rows[item];
      if (deblock) {
        avc_deblock_macroblock_samples(
            storage,metadata,predictions,prediction_capacity,
            transforms,transform_capacity,unique);
      } else {
        avc_reconstruct_macroblock_samples(
            storage,metadata,predictions,prediction_capacity,residuals,unique,
            shared.references + warp,shared.inter + warp);
      }
    }
    grid.sync();
  }
}

std::int64_t avc_packed_reconstruction_worker_blocks_cuda(
    const at::Tensor& reference,
    std::int64_t maximum_wave_width) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC packed reconstruction properties require CUDA storage");
  TORCH_CHECK(maximum_wave_width > 0,
              "AVC packed reconstruction wave width must be positive");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  int multiprocessors = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &multiprocessors,cudaDevAttrMultiProcessorCount,device));
  int resident_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident_blocks,reconstruct_avc_packed_samples_kernel,
      kPackedReconstructionThreads,0));
  const std::int64_t resident =
      static_cast<std::int64_t>(multiprocessors) * resident_blocks;
  const std::int64_t demanded =
      (maximum_wave_width + kPackedReconstructionWarps - 1) /
      kPackedReconstructionWarps;
  return std::min(resident,demanded);
}

void reconstruct_avc_packed_samples_cuda_out(
    const at::Tensor& active_level_count,
    const at::Tensor& active_levels,
    const at::Tensor& level_offsets,
    const at::Tensor& task_rows,
    std::int64_t wave_count,
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_requirements,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& image_sizes,
    const at::Tensor& topology,
    const at::Tensor& predictions,
    const at::Tensor& transforms,
    const at::Tensor& slices,
    const at::Tensor& pictures,
    const at::Tensor& prediction_weights,
    const at::Tensor& prediction_weight_page_lengths,
    const at::Tensor& prediction_weight_page_next,
    const at::Tensor& metadata_nal_page_heads,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& frame_poc,
    const at::Tensor& frame_long_term,
    const at::Tensor& residuals,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& status,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      active_level_count.is_cuda() &&
          active_level_count.scalar_type() == at::kLong &&
          active_level_count.numel() == 1 && active_levels.is_cuda() &&
          active_levels.scalar_type() == at::kLong && level_offsets.is_cuda() &&
          level_offsets.scalar_type() == at::kLong && task_rows.is_cuda() &&
          task_rows.scalar_type() == at::kLong && wave_count > 0,
      "AVC packed reconstruction task relation is invalid");
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_keys.numel() &&
          hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel(),
      "AVC packed reconstruction sparse storage is invalid");
  TORCH_CHECK(
      topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow) &&
          macroblocks_per_packet > 0,
      "AVC packed reconstruction program carriers are invalid");
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          pictures.is_cuda() && pictures.scalar_type() == at::kLong,
      "AVC packed reconstruction metadata geometry is invalid");
  TORCH_CHECK(
      sample_values.is_cuda() && sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 &&
          sample_values.size(0) == unique_keys.numel() &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == unique_keys.numel() && residuals.is_cuda() &&
          residuals.scalar_type() == at::kInt &&
          residuals.sizes() == sample_values.sizes() && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1 &&
          worker_blocks > 0,
      "AVC packed reconstruction output carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      sample_states.data_ptr(),0,sample_states.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
  AvcSparseSampleStorage storage{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,image_sizes.data_ptr<std::int64_t>(),
      image_sizes.size(0),status.data_ptr<std::int32_t>()};
  AvcSamplePredictionMetadata metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      reinterpret_cast<const AvcPredictionWeightRow*>(
          prediction_weights.data_ptr<std::uint8_t>()),
      prediction_weight_page_lengths.data_ptr<std::int32_t>(),
      prediction_weight_page_next.data_ptr<std::int64_t>(),
      metadata_nal_page_heads.data_ptr<std::int64_t>(),
      slice_reference_ids.data_ptr<std::int64_t>(),
      frame_poc.data_ptr<std::int32_t>(),
      frame_long_term.data_ptr<std::uint8_t>()};
  auto* active_count_pointer = active_level_count.data_ptr<std::int64_t>();
  auto* active_levels_pointer = active_levels.data_ptr<std::int64_t>();
  auto* level_offsets_pointer = level_offsets.data_ptr<std::int64_t>();
  auto* task_rows_pointer = task_rows.data_ptr<std::int64_t>();
  auto* prediction_rows = reinterpret_cast<const AvcPredictionProgramRow*>(
      predictions.data_ptr<std::uint8_t>());
  std::int64_t prediction_capacity = predictions.size(0);
  auto* transform_rows = reinterpret_cast<const AvcTransformProgramRow*>(
      transforms.data_ptr<std::uint8_t>());
  std::int64_t transform_capacity = transforms.size(0);
  auto* residual_rows = residuals.data_ptr<std::int32_t>();
  void* arguments[] = {
      &active_count_pointer,&active_levels_pointer,&level_offsets_pointer,
      &task_rows_pointer,&wave_count,&storage,&metadata,&prediction_rows,
      &prediction_capacity,&transform_rows,&transform_capacity,&residual_rows};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(reconstruct_avc_packed_samples_kernel),
      dim3(static_cast<unsigned>(worker_blocks)),
      dim3(kPackedReconstructionThreads),arguments,0,stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_packed_reconstruction_worker_blocks(Tensor reference, "
      "int maximum_wave_width) -> int");
  library.def(
      "reconstruct_avc_packed_samples_out(Tensor active_level_count, "
      "Tensor active_levels, Tensor level_offsets, Tensor task_rows, "
      "int wave_count, Tensor unique_count, Tensor unique_keys, "
      "Tensor unique_requirements, Tensor hash_keys, Tensor hash_rows, "
      "int macroblocks_per_packet, Tensor image_sizes, Tensor topology, "
      "Tensor predictions, Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) status, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_packed_reconstruction_worker_blocks",
      &attn_demo::video::avc_packed_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_packed_samples_out",
      &attn_demo::video::reconstruct_avc_packed_samples_cuda_out);
}
