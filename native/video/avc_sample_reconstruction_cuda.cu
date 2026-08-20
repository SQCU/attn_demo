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

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcReconstructionThreads = 256;
constexpr int kAvcReconstructionWarps = kAvcReconstructionThreads / 32;

struct AvcReconstructionShared {
  AvcIntraReferenceSamples references[kAvcReconstructionWarps];
};

__device__ inline void avc_reconstruct_sample_wave(
    std::int64_t demand,
    std::int64_t replica,
    std::int64_t replica_count,
    std::int64_t packet_depth,
    std::int64_t wave,
    const std::int64_t* demand_offsets,
    const std::int64_t* wave_offsets,
    const std::int64_t* wave_rows,
    std::int64_t wave_count,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int32_t* residuals,
    AvcReconstructionShared* shared) {
  const std::int64_t packet = demand_offsets[demand] + packet_depth;
  if (packet >= demand_offsets[demand + 1]) return;
  const std::int64_t bucket = packet * wave_count + wave;
  const std::int64_t begin = wave_offsets[bucket];
  const std::int64_t terminal = wave_offsets[bucket + 1];
  const int warp = threadIdx.x >> 5;
  for (std::int64_t item =
           begin + replica * kAvcReconstructionWarps + warp;
       item < terminal;
       item += replica_count * kAvcReconstructionWarps) {
    avc_reconstruct_macroblock_samples(
        storage,metadata,predictions,prediction_capacity,residuals,
        wave_rows[item],shared->references + warp);
  }
}

__device__ inline void avc_deblock_sample_wave(
    std::int64_t demand,
    std::int64_t replica,
    std::int64_t replica_count,
    std::int64_t packet_depth,
    std::int64_t wave,
    const std::int64_t* demand_offsets,
    const std::int64_t* wave_offsets,
    const std::int64_t* wave_rows,
    std::int64_t wave_count,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity) {
  const std::int64_t packet = demand_offsets[demand] + packet_depth;
  if (packet >= demand_offsets[demand + 1]) return;
  const std::int64_t bucket = packet * wave_count + wave;
  const std::int64_t begin = wave_offsets[bucket];
  const std::int64_t terminal = wave_offsets[bucket + 1];
  const int warp = threadIdx.x >> 5;
  for (std::int64_t item =
           begin + replica * kAvcReconstructionWarps + warp;
       item < terminal;
       item += replica_count * kAvcReconstructionWarps) {
    avc_deblock_macroblock_samples(
        storage,metadata,predictions,prediction_capacity,
        transforms,transform_capacity,wave_rows[item]);
  }
}

__global__ void reconstruct_avc_sparse_samples_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    const std::int64_t* wave_offsets,
    const std::int64_t* wave_rows,
    std::int64_t wave_count,
    const std::int64_t* maximum_packet_depth,
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int32_t* residuals,
    std::int32_t* demand_status) {
  namespace cg = cooperative_groups;
  const cg::grid_group grid = cg::this_grid();
  const std::int64_t global_thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t global_stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  __shared__ AvcReconstructionShared shared;
  for (std::int64_t row = global_thread;
       row < storage.unique_capacity;
       row += global_stride) {
    storage.states[row] = 0;
  }
  for (std::int64_t demand = global_thread;
       demand < demand_count;
       demand += global_stride) {
    demand_status[demand] = 0;
  }
  grid.sync();
  const bool replicated_demands =
      static_cast<std::int64_t>(gridDim.x) > demand_count;
  const std::int64_t block_demand = replicated_demands
      ? static_cast<std::int64_t>(blockIdx.x) % demand_count
      : static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t replica = replicated_demands
      ? static_cast<std::int64_t>(blockIdx.x) / demand_count : 0;
  const std::int64_t replica_count = replicated_demands
      ? (static_cast<std::int64_t>(gridDim.x) - block_demand +
         demand_count - 1) / demand_count
      : 1;
  for (std::int64_t packet_depth = 0;
       packet_depth < *maximum_packet_depth;
       ++packet_depth) {
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      for (std::int64_t demand = block_demand;
           demand < demand_count;
           demand += static_cast<std::int64_t>(gridDim.x)) {
        AvcSparseSampleStorage demand_storage = storage;
        demand_storage.status = demand_status + demand;
        avc_reconstruct_sample_wave(
            demand,replica,replica_count,packet_depth,wave,
            demand_offsets,wave_offsets,wave_rows,wave_count,
            demand_storage,metadata,predictions,prediction_capacity,
            residuals,&shared);
      }
      grid.sync();
    }
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      for (std::int64_t demand = block_demand;
           demand < demand_count;
           demand += static_cast<std::int64_t>(gridDim.x)) {
        AvcSparseSampleStorage demand_storage = storage;
        demand_storage.status = demand_status + demand;
        avc_deblock_sample_wave(
            demand,replica,replica_count,packet_depth,wave,
            demand_offsets,wave_offsets,wave_rows,wave_count,
            demand_storage,metadata,predictions,prediction_capacity,
            transforms,transform_capacity);
        }
      grid.sync();
    }
  }
}

void reconstruct_avc_sparse_samples_cuda_out(
    const at::Tensor& demand_offsets,
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_requirements,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& wave_offsets,
    const at::Tensor& wave_rows,
    std::int64_t wave_count,
    const at::Tensor& maximum_packet_depth,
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
    const at::Tensor& demand_status,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      demand_offsets.is_cuda() && demand_offsets.scalar_type() == at::kLong &&
          demand_offsets.numel() > 1 && unique_count.is_cuda() &&
          unique_count.scalar_type() == at::kLong && unique_count.numel() == 1,
      "AVC sparse reconstruction requires counted demand/key relations");
  TORCH_CHECK(
      unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_keys.numel() &&
          hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel(),
      "AVC sparse reconstruction key storage is invalid");
  TORCH_CHECK(
      wave_offsets.is_cuda() && wave_offsets.scalar_type() == at::kLong &&
          wave_rows.is_cuda() && wave_rows.scalar_type() == at::kLong &&
          wave_rows.numel() == unique_keys.numel() && wave_count > 0 &&
          maximum_packet_depth.is_cuda() &&
          maximum_packet_depth.scalar_type() == at::kLong &&
          maximum_packet_depth.numel() == 1 && macroblocks_per_packet > 0 &&
          worker_blocks > 0,
      "AVC sparse reconstruction schedule is invalid");
  TORCH_CHECK(
      topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "AVC sparse reconstruction program carriers are invalid");
  TORCH_CHECK(
      sample_values.is_cuda() && sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 &&
          sample_values.size(0) == unique_keys.numel() &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == unique_keys.numel() &&
          residuals.is_cuda() && residuals.scalar_type() == at::kInt &&
          residuals.sizes() == sample_values.sizes(),
      "AVC sparse reconstruction values must share one counted capacity");
  TORCH_CHECK(
      slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.size(1) == kAvcSliceHeaderWidth && pictures.is_cuda() &&
          pictures.scalar_type() == at::kLong &&
          pictures.size(1) == kAvcPictureParameterWidth &&
          image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.size(1) == 2,
      "AVC sparse reconstruction metadata geometry is invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  AvcSparseSampleStorage storage{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_keys.numel(),
      sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,image_sizes.data_ptr<std::int64_t>(),
      image_sizes.size(0),nullptr};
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
  auto* demand_offsets_pointer = demand_offsets.data_ptr<std::int64_t>();
  std::int64_t demand_count = demand_offsets.numel() - 1;
  auto* wave_offsets_pointer = wave_offsets.data_ptr<std::int64_t>();
  auto* wave_rows_pointer = wave_rows.data_ptr<std::int64_t>();
  auto* maximum_packet_depth_pointer =
      maximum_packet_depth.data_ptr<std::int64_t>();
  auto* prediction_rows = reinterpret_cast<const AvcPredictionProgramRow*>(
      predictions.data_ptr<std::uint8_t>());
  std::int64_t prediction_capacity = predictions.size(0);
  auto* transform_rows = reinterpret_cast<const AvcTransformProgramRow*>(
      transforms.data_ptr<std::uint8_t>());
  std::int64_t transform_capacity = transforms.size(0);
  auto* residual_rows = residuals.data_ptr<std::int32_t>();
  auto* demand_status_rows = demand_status.data_ptr<std::int32_t>();
  void* arguments[] = {
      &demand_offsets_pointer,&demand_count,&wave_offsets_pointer,
      &wave_rows_pointer,&wave_count,&maximum_packet_depth_pointer,
      &storage,&metadata,&prediction_rows,&prediction_capacity,
      &transform_rows,&transform_capacity,&residual_rows,&demand_status_rows};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(reconstruct_avc_sparse_samples_kernel),
      dim3(static_cast<unsigned>(worker_blocks)),
      dim3(kAvcReconstructionThreads),arguments,0,stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_sparse_sample_reconstruction_worker_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC reconstruction compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int blocks_per_multiprocessor = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,reconstruct_avc_sparse_samples_kernel,
      kAvcReconstructionThreads,0));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties,reference.get_device()));
  return static_cast<std::int64_t>(blocks_per_multiprocessor) *
      properties.multiProcessorCount;
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sparse_sample_reconstruction_worker_blocks(Tensor reference) "
      "-> int");
  library.def(
      "reconstruct_avc_sparse_samples_out(Tensor demand_offsets, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, Tensor wave_offsets, "
      "Tensor wave_rows, int wave_count, Tensor maximum_packet_depth, "
      "int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
