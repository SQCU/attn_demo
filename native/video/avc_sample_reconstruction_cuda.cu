#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_macroblock_residual_cuda.cuh"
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
  AvcIntraReferenceSamples reference;
  AvcPreparedInterPrediction inter;
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
  std::int32_t residual[kAvcResidualSamples];
  std::int16_t residual_i16[kAvcResidualSamples];
};

__device__ inline void avc_reconstruction_demand_barrier(
    int blocks_per_demand) {
  __syncthreads();
  if (blocks_per_demand > 1) {
    cooperative_groups::this_cluster().sync();
  }
}

__device__ inline void avc_reconstruct_sample_wave(
    std::int64_t replica,
    std::int64_t replica_count,
    std::int64_t begin,
    std::int64_t terminal,
    const std::int64_t* wave_rows,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    AvcReconstructionShared* shared) {
  const int warp = threadIdx.x >> 5;
  for (std::int64_t item = begin + replica;
       item < terminal;
       item += replica_count) {
    const std::int64_t unique = wave_rows[item];
    if (unique < 0 || unique >= storage.unique_capacity) {
      if (threadIdx.x == 0) atomicCAS(storage.status,0,4);
      continue;
    }
    const std::int64_t key = storage.unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    const std::int64_t topology_row =
        packet * storage.macroblocks_per_packet + address;
    AvcMacroblockTopologyRow macroblock{};
    if (topology_row >= 0 && topology_row < storage.topology_capacity) {
      macroblock = storage.topology[topology_row];
    }
    avc_assemble_macroblock_residual(
        macroblock,transforms,transform_capacity,coefficient_positions,
        coefficient_values,coefficient_capacity,shared->residual);
    for (int sample = threadIdx.x;
         sample < kAvcResidualSamples;
         sample += blockDim.x) {
      const int value = shared->residual[sample];
      shared->residual_i16[sample] = static_cast<std::int16_t>(
          value < -255 ? -255 : value > 255 ? 255 : value);
    }
    __syncthreads();
    avc_reconstruct_macroblock_samples_at(
        storage,metadata,predictions,prediction_capacity,
        shared->residual_i16,packet,address,unique,
        &shared->reference,&shared->inter,shared->inter_windows,
        warp,kAvcReconstructionWarps);
    __syncthreads();
  }
}

__device__ inline void avc_deblock_sample_wave(
    std::int64_t replica,
    std::int64_t replica_count,
    std::int64_t begin,
    std::int64_t terminal,
    const std::int64_t* wave_rows,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity) {
  const int warp = threadIdx.x >> 5;
  for (std::int64_t item =
           begin + replica * kAvcReconstructionWarps + warp;
       item < terminal;
       item += replica_count * kAvcReconstructionWarps) {
    const std::int64_t unique = wave_rows[item];
    if (unique < 0 || unique >= storage.unique_capacity) continue;
    const std::int64_t key = storage.unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    avc_deblock_macroblock_samples_at(
        storage,metadata,predictions,prediction_capacity,
        transforms,transform_capacity,packet,address,unique);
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
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    std::int32_t* demand_status,
    int blocks_per_demand) {
  __shared__ AvcReconstructionShared shared;
  const std::int64_t demand =
      static_cast<std::int64_t>(blockIdx.x) / blocks_per_demand;
  const std::int64_t replica =
      static_cast<std::int64_t>(blockIdx.x) - demand * blocks_per_demand;
  if (demand >= demand_count) return;
  AvcSparseSampleStorage demand_storage = storage;
  demand_storage.status = demand_status + demand;
  const std::int64_t packet_depth_count =
      demand_offsets[demand + 1] - demand_offsets[demand];
  for (std::int64_t packet_depth = 0;
       packet_depth < packet_depth_count;
       ++packet_depth) {
    const std::int64_t packet = demand_offsets[demand] + packet_depth;
    const std::int64_t packet_wave_begin = packet * wave_count;
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      const std::int64_t bucket = packet_wave_begin + wave;
      const std::int64_t begin = wave_offsets[bucket];
      const std::int64_t terminal = wave_offsets[bucket + 1];
      if (begin == terminal) continue;
      avc_reconstruct_sample_wave(
          replica,blocks_per_demand,begin,terminal,wave_rows,
          demand_storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,coefficient_positions,
          coefficient_values,coefficient_capacity,&shared);
      avc_reconstruction_demand_barrier(
          blocks_per_demand);
    }
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      const std::int64_t bucket = packet_wave_begin + wave;
      const std::int64_t begin = wave_offsets[bucket];
      const std::int64_t terminal = wave_offsets[bucket + 1];
      if (begin == terminal) continue;
      avc_deblock_sample_wave(
          replica,blocks_per_demand,begin,terminal,wave_rows,
          demand_storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity);
      avc_reconstruction_demand_barrier(
          blocks_per_demand);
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
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& slices,
    const at::Tensor& pictures,
    const at::Tensor& prediction_weights,
    const at::Tensor& prediction_weight_page_lengths,
    const at::Tensor& prediction_weight_page_next,
    const at::Tensor& metadata_nal_page_heads,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& frame_poc,
    const at::Tensor& frame_long_term,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& demand_status,
    std::int64_t resident_worker_blocks,
    std::int64_t maximum_cluster_blocks,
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
          hash_rows.numel() == hash_keys.numel() &&
          (hash_keys.numel() & (hash_keys.numel() - 1)) == 0,
      "AVC sparse reconstruction key storage is invalid");
  TORCH_CHECK(
      wave_offsets.is_cuda() && wave_offsets.scalar_type() == at::kLong &&
          wave_rows.is_cuda() && wave_rows.scalar_type() == at::kLong &&
          wave_rows.numel() == unique_keys.numel() && wave_count > 0 &&
          macroblocks_per_packet > 0 &&
          resident_worker_blocks > 0 && maximum_cluster_blocks > 0 &&
          maximum_wave_population > 0,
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
          coefficient_positions.is_cuda() &&
          coefficient_positions.scalar_type() == at::kByte &&
          coefficient_values.is_cuda() &&
          coefficient_values.scalar_type() == at::kInt &&
          coefficient_values.numel() == coefficient_positions.numel(),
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
      hash_keys.numel(),
      unique_keys.data_ptr<std::int64_t>(),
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
  auto* coefficient_position_rows =
      coefficient_positions.data_ptr<std::uint8_t>();
  auto* coefficient_value_rows = coefficient_values.data_ptr<std::int32_t>();
  std::int64_t coefficient_capacity = coefficient_values.numel();
  auto* demand_status_rows = demand_status.data_ptr<std::int32_t>();
  const std::int64_t useful_blocks_per_demand = maximum_wave_population;
  int blocks_per_demand = static_cast<int>(useful_blocks_per_demand);
  const std::int64_t resident_blocks_per_demand =
      resident_worker_blocks / demand_count;
  if (blocks_per_demand > resident_blocks_per_demand) {
    blocks_per_demand = static_cast<int>(resident_blocks_per_demand);
  }
  if (blocks_per_demand > maximum_cluster_blocks) {
    blocks_per_demand = static_cast<int>(maximum_cluster_blocks);
  }
  if (blocks_per_demand < 1) blocks_per_demand = 1;
  const std::int64_t launch_blocks = demand_count * blocks_per_demand;
  void* arguments[] = {
      &demand_offsets_pointer,&demand_count,&wave_offsets_pointer,
      &wave_rows_pointer,&wave_count,&storage,&metadata,
      &prediction_rows,&prediction_capacity,
      &transform_rows,&transform_capacity,&coefficient_position_rows,
      &coefficient_value_rows,&coefficient_capacity,&demand_status_rows,
      &blocks_per_demand};
  if (blocks_per_demand == 1) {
    C10_CUDA_CHECK(cudaLaunchKernel(
        reinterpret_cast<const void*>(reconstruct_avc_sparse_samples_kernel),
        dim3(static_cast<unsigned>(launch_blocks)),
        dim3(kAvcReconstructionThreads),arguments,0,stream));
  } else {
    cudaLaunchAttribute cluster_attribute{};
    cluster_attribute.id = cudaLaunchAttributeClusterDimension;
    cluster_attribute.val.clusterDim.x =
        static_cast<unsigned>(blocks_per_demand);
    cluster_attribute.val.clusterDim.y = 1;
    cluster_attribute.val.clusterDim.z = 1;
    cudaLaunchConfig_t configuration{};
    configuration.gridDim = dim3(static_cast<unsigned>(launch_blocks));
    configuration.blockDim = dim3(kAvcReconstructionThreads);
    configuration.dynamicSmemBytes = 0;
    configuration.stream = stream;
    configuration.attrs = &cluster_attribute;
    configuration.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelExC(
        &configuration,
        reinterpret_cast<const void*>(reconstruct_avc_sparse_samples_kernel),
        arguments));
  }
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

std::int64_t avc_sparse_sample_reconstruction_cluster_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC reconstruction compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  const auto* kernel = reinterpret_cast<const void*>(
      reconstruct_avc_sparse_samples_kernel);
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(
      &properties,reference.get_device()));
  cudaLaunchConfig_t configuration{};
  configuration.gridDim = dim3(
      static_cast<unsigned>(properties.multiProcessorCount));
  configuration.blockDim = dim3(kAvcReconstructionThreads);
  configuration.dynamicSmemBytes = 0;
  configuration.stream = c10::cuda::getCurrentCUDAStream();
  int cluster_blocks = 1;
  C10_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(
      &cluster_blocks,kernel,&configuration));
  return cluster_blocks;
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sparse_sample_reconstruction_worker_blocks(Tensor reference) "
      "-> int");
  library.def(
      "avc_sparse_sample_reconstruction_cluster_blocks(Tensor reference) "
      "-> int");
  library.def(
      "reconstruct_avc_sparse_samples_out(Tensor demand_offsets, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, Tensor wave_offsets, "
      "Tensor wave_rows, int wave_count, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor coefficient_positions, "
      "Tensor coefficient_values, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status, int resident_worker_blocks, "
      "int maximum_cluster_blocks, int maximum_wave_population) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "avc_sparse_sample_reconstruction_cluster_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_cluster_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
