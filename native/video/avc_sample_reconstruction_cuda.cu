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
  AvcPreparedInterPrediction inter[kAvcReconstructionWarps];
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
        wave_rows[item],shared->references + warp,shared->inter + warp);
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
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int32_t* residuals,
    std::int32_t* demand_status,
    int cluster_width) {
  namespace cg = cooperative_groups;
  const cg::cluster_group cluster = cg::this_cluster();
  __shared__ AvcReconstructionShared shared;
  const std::int64_t demand =
      static_cast<std::int64_t>(blockIdx.x) / cluster_width;
  const std::int64_t replica = cluster.block_rank();
  if (demand >= demand_count) return;
  AvcSparseSampleStorage demand_storage = storage;
  demand_storage.status = demand_status + demand;
  const std::int64_t packet_depth_count =
      demand_offsets[demand + 1] - demand_offsets[demand];
  for (std::int64_t packet_depth = 0;
       packet_depth < packet_depth_count;
       ++packet_depth) {
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      avc_reconstruct_sample_wave(
          demand,replica,cluster_width,packet_depth,wave,
          demand_offsets,wave_offsets,wave_rows,wave_count,
          demand_storage,metadata,predictions,prediction_capacity,
          residuals,&shared);
      cluster.sync();
    }
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      avc_deblock_sample_wave(
          demand,replica,cluster_width,packet_depth,wave,
          demand_offsets,wave_offsets,wave_rows,wave_count,
          demand_storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity);
      cluster.sync();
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
    std::int64_t maximum_cluster_width,
    std::int64_t maximum_wave_population) {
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
          macroblocks_per_packet > 0 &&
          maximum_cluster_width > 0 && maximum_wave_population > 0,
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
      demand_status.is_cuda() && demand_status.scalar_type() == at::kInt &&
          demand_status.numel() == demand_offsets.numel() - 1,
      "AVC sparse reconstruction status must match demand capacity");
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
  C10_CUDA_CHECK(cudaMemsetAsync(
      sample_states.data_ptr(),0,sample_states.numel(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      demand_status.data_ptr(),0,
      demand_status.numel() * sizeof(std::int32_t),stream));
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
  auto* prediction_rows = reinterpret_cast<const AvcPredictionProgramRow*>(
      predictions.data_ptr<std::uint8_t>());
  std::int64_t prediction_capacity = predictions.size(0);
  auto* transform_rows = reinterpret_cast<const AvcTransformProgramRow*>(
      transforms.data_ptr<std::uint8_t>());
  std::int64_t transform_capacity = transforms.size(0);
  auto* residual_rows = residuals.data_ptr<std::int32_t>();
  auto* demand_status_rows = demand_status.data_ptr<std::int32_t>();
  const std::int64_t useful_cluster_width =
      (maximum_wave_population + kAvcReconstructionWarps - 1) /
      kAvcReconstructionWarps;
  int cluster_width = static_cast<int>(useful_cluster_width);
  if (cluster_width > maximum_cluster_width) {
    cluster_width = static_cast<int>(maximum_cluster_width);
  }
  if (cluster_width < 1) cluster_width = 1;
  const std::int64_t launch_blocks = demand_count * cluster_width;
  void* arguments[] = {
      &demand_offsets_pointer,&demand_count,&wave_offsets_pointer,
      &wave_rows_pointer,&wave_count,&storage,&metadata,
      &prediction_rows,&prediction_capacity,
      &transform_rows,&transform_capacity,&residual_rows,&demand_status_rows,
      &cluster_width};
  cudaLaunchAttribute cluster_attribute{};
  cluster_attribute.id = cudaLaunchAttributeClusterDimension;
  cluster_attribute.val.clusterDim.x = cluster_width;
  cluster_attribute.val.clusterDim.y = 1;
  cluster_attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t launch{};
  launch.gridDim = dim3(static_cast<unsigned>(launch_blocks));
  launch.blockDim = dim3(kAvcReconstructionThreads);
  launch.dynamicSmemBytes = 0;
  launch.stream = stream;
  launch.attrs = &cluster_attribute;
  launch.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelExC(
      &launch,
      reinterpret_cast<const void*>(reconstruct_avc_sparse_samples_kernel),
      arguments));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_sparse_sample_reconstruction_cluster_width_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC reconstruction compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  cudaLaunchConfig_t launch{};
  launch.gridDim = dim3(1);
  launch.blockDim = dim3(kAvcReconstructionThreads);
  launch.dynamicSmemBytes = 0;
  launch.stream = c10::cuda::getCurrentCUDAStream();
  int cluster_width = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(
      &cluster_width,reconstruct_avc_sparse_samples_kernel,&launch));
  return cluster_width;
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sparse_sample_reconstruction_cluster_width(Tensor reference) "
      "-> int");
  library.def(
      "reconstruct_avc_sparse_samples_out(Tensor demand_offsets, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, Tensor wave_offsets, "
      "Tensor wave_rows, int wave_count, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status, int maximum_cluster_width, "
      "int maximum_wave_population) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_cluster_width",
      &attn_demo::video::avc_sparse_sample_reconstruction_cluster_width_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
