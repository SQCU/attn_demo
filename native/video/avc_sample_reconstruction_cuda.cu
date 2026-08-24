#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_macroblock_residual_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_sample_schedule_cuda.cuh"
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

constexpr int kAvcReconstructionThreads = 256;
constexpr int kAvcReconstructionWarps = kAvcReconstructionThreads / 32;

struct AvcReconstructionShared {
  AvcPreparedMacroblockPrediction macroblock;
  AvcIntraReferenceSamples reference;
  AvcPreparedInterPrediction inter;
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
  std::int32_t residual[kAvcMacroblockSampleCount];
  std::int64_t packet;
  int address;
  std::uint8_t valid;
};

__device__ inline bool avc_sparse_sample_task_address(
    std::int64_t unique,
    const AvcSparseSampleStorage& storage,
    std::int64_t* packet,
    int* address) {
  if (unique < 0 || unique >= storage.unique_capacity) {
    atomicCAS(storage.status,0,3401);
    return false;
  }
  const std::int64_t key = storage.unique_keys[unique];
  *packet = key >> 32;
  *address = static_cast<int>(key & 0xffffffffll);
  const std::int64_t topology_row =
      *packet * storage.macroblocks_per_packet + *address;
  if (*packet < 0 || *packet >= storage.packet_capacity ||
      *address < 0 || *address >= storage.macroblocks_per_packet ||
      topology_row < 0 || topology_row >= storage.topology_capacity ||
      storage.topology[topology_row].valid == 0) {
    atomicCAS(storage.status,0,3402);
    return false;
  }
  return true;
}

__device__ inline void reconstruct_avc_sparse_sample_task(
    std::int64_t unique,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    std::int64_t coefficient_capacity,
    AvcReconstructionShared* shared,
    int lane) {
  if (lane == 0) {
    shared->valid = avc_sparse_sample_task_address(
        unique,storage,&shared->packet,&shared->address) ? 1 : 0;
  }
  __syncwarp();
  if (shared->valid == 0) return;
  const std::int64_t topology_row =
      shared->packet * storage.macroblocks_per_packet + shared->address;
  avc_assemble_macroblock_residual(
      storage.topology[topology_row],transforms,transform_capacity,
      coefficient_positions,coefficient_values,coefficient_capacity,
      shared->residual,lane);
  avc_reconstruct_macroblock_samples_at(
      storage,metadata,predictions,prediction_capacity,shared->residual,
      shared->packet,shared->address,unique,
      &shared->macroblock,&shared->reference,
      &shared->inter,shared->inter_windows,lane);
}

__device__ inline void filter_avc_sparse_sample_task(
    std::int64_t unique,
    const AvcSparseSampleStorage& storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    AvcReconstructionShared* shared,
    int lane) {
  if (lane == 0) {
    shared->valid = avc_sparse_sample_task_address(
        unique,storage,&shared->packet,&shared->address) ? 1 : 0;
  }
  __syncwarp();
  if (shared->valid != 0) {
    avc_deblock_macroblock_samples_at(
        storage,metadata,predictions,prediction_capacity,
        transforms,transform_capacity,
        shared->packet,shared->address,unique);
    __syncwarp();
    if (lane == 0) {
      __threadfence();
      storage.states[unique] = kAvcSampleFilterApplied;
    }
  }
}

__device__ inline void finalize_avc_sparse_sample_task(
    std::int64_t unique,
    const AvcSparseSampleStorage& storage,
    int lane) {
  if (lane == 0) {
    std::int64_t packet = 0;
    int address = 0;
    if (avc_sparse_sample_task_address(
            unique,storage,&packet,&address)) {
      __threadfence();
      storage.states[unique] = kAvcSampleFinal;
    }
  }
}

struct AvcReconstructionProgram {
    const std::int64_t* task_keys,
    *task_rows,
    *demand_task_offsets;
  std::int64_t demand_count;
  AvcSparseSampleStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  const std::uint8_t* coefficient_positions;
  const std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
};

__device__ inline std::int64_t avc_rank_terminal(
    const std::int64_t* task_keys,
    std::int64_t begin,
    std::int64_t terminal) {
  if (begin >= terminal) return begin;
  const std::int64_t key = task_keys[begin];
  std::int64_t left = begin + 1;
  std::int64_t right = terminal;
  while (left < right) {
    const std::int64_t middle = left + ((right - left) >> 1);
    if (task_keys[middle] == key) {
      left = middle + 1;
    } else {
      right = middle;
    }
  }
  return left;
}

__device__ inline void execute_avc_sample_task(
    const AvcReconstructionProgram& program,
    std::int64_t item,
    AvcReconstructionShared* cohort,
    int lane) {
  const std::int64_t task = program.task_rows[item];
  const std::int64_t unique = task / kAvcSampleTaskPhases;
  const int phase = static_cast<int>(
      task - unique * kAvcSampleTaskPhases);
  if (phase == kAvcReconstructPhase) {
    reconstruct_avc_sparse_sample_task(
        unique,program.storage,program.metadata,program.predictions,
        program.prediction_capacity,program.transforms,
        program.transform_capacity,program.coefficient_positions,
        program.coefficient_values,program.coefficient_capacity,
        cohort,lane);
  } else if (phase == kAvcFilterPhase) {
    filter_avc_sparse_sample_task(
        unique,program.storage,program.metadata,program.predictions,
        program.prediction_capacity,program.transforms,
        program.transform_capacity,cohort,lane);
  } else if (phase == kAvcFinalizePhase) {
    finalize_avc_sparse_sample_task(unique,program.storage,lane);
  } else if (lane == 0) {
    atomicCAS(program.storage.status,0,3403);
  }
}

__device__ inline void avc_demand_rank_barrier(int blocks_per_demand) {
  __syncthreads();
  if (blocks_per_demand > 1) {
    cooperative_groups::this_cluster().sync();
  }
}

__global__ void reconstruct_avc_sparse_sample_ranks_kernel(
    AvcReconstructionProgram program,
    int blocks_per_demand,
    std::int64_t* completed_task_count) {
  __shared__ AvcReconstructionShared shared[kAvcReconstructionWarps];
  const std::int64_t demand =
      static_cast<std::int64_t>(blockIdx.x) / blocks_per_demand;
  const std::int64_t replica =
      static_cast<std::int64_t>(blockIdx.x) - demand * blocks_per_demand;
  if (demand >= program.demand_count) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  AvcReconstructionShared* cohort = shared + warp;
  const std::int64_t demand_begin = program.demand_task_offsets[demand];
  const std::int64_t demand_terminal =
      program.demand_task_offsets[demand + 1];
  std::int64_t begin = demand_begin;
  while (begin < demand_terminal) {
    const std::int64_t terminal = avc_rank_terminal(
        program.task_keys,begin,demand_terminal);
    const std::int64_t first = begin +
        (replica * kAvcReconstructionWarps + warp);
    const std::int64_t stride =
        static_cast<std::int64_t>(blocks_per_demand) *
        kAvcReconstructionWarps;
    for (std::int64_t item = first; item < terminal; item += stride) {
      execute_avc_sample_task(program,item,cohort,lane);
      __syncwarp();
    }
    avc_demand_rank_barrier(blocks_per_demand);
    begin = terminal;
  }
  if (replica == 0 && threadIdx.x == 0) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(completed_task_count),
        static_cast<unsigned long long>(demand_terminal - demand_begin));
  }
}

__global__ void validate_avc_sample_execution_kernel(
    const std::int64_t* live_task_count,
    const std::int64_t* completed_task_count,
    std::int32_t* status) {
  if (*status == 0 && *live_task_count != *completed_task_count) {
    atomicCAS(status,0,3404);
  }
}

void reconstruct_avc_sparse_samples_cuda_out(
    const at::Tensor& task_count,
    const at::Tensor& task_keys,
    const at::Tensor& task_rows,
    const at::Tensor& demand_task_offsets,
    std::int64_t demand_count,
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
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& status,
    const at::Tensor& live_task_count,
    const at::Tensor& completed_task_count,
    std::int64_t resident_worker_blocks,
    std::int64_t maximum_cluster_blocks,
    std::int64_t maximum_rank_population) {
  TORCH_CHECK(
      task_count.is_cuda() && task_count.scalar_type() == at::kLong &&
          task_count.numel() == 1 && task_keys.is_cuda() &&
          task_keys.scalar_type() == at::kLong &&
          task_rows.is_cuda() && task_rows.scalar_type() == at::kLong &&
          task_rows.numel() == task_keys.numel() &&
          demand_task_offsets.is_cuda() &&
          demand_task_offsets.scalar_type() == at::kLong &&
          demand_count > 0 &&
          demand_count < demand_task_offsets.numel(),
      "AVC sparse reconstruction requires one demand-segmented schedule");
  TORCH_CHECK(
      resident_worker_blocks > 0 && maximum_cluster_blocks > 0 &&
          maximum_rank_population > 0,
      "AVC sparse reconstruction compiled bounds are invalid");
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_keys.numel() &&
          hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel() &&
          (hash_keys.numel() & (hash_keys.numel() - 1)) == 0,
      "AVC sparse reconstruction key storage is invalid");
  TORCH_CHECK(
      macroblocks_per_packet > 0 &&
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
      status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1 && live_task_count.is_cuda() &&
          live_task_count.scalar_type() == at::kLong &&
          live_task_count.numel() == 1 && completed_task_count.is_cuda() &&
          completed_task_count.scalar_type() == at::kLong &&
          completed_task_count.numel() == 1,
      "AVC sparse reconstruction control operands are invalid");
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
      live_task_count.data_ptr(),0,sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      completed_task_count.data_ptr(),0,sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemcpyAsync(
      live_task_count.data_ptr(),task_count.data_ptr(),sizeof(std::int64_t),
      cudaMemcpyDeviceToDevice,stream));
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
  auto* prediction_rows = reinterpret_cast<const AvcPredictionProgramRow*>(
      predictions.data_ptr<std::uint8_t>());
  std::int64_t prediction_capacity = predictions.size(0);
  auto* transform_rows = reinterpret_cast<const AvcTransformProgramRow*>(
      transforms.data_ptr<std::uint8_t>());
  std::int64_t transform_capacity = transforms.size(0);
  std::int64_t coefficient_capacity = coefficient_positions.numel();
  AvcReconstructionProgram program{
      task_keys.data_ptr<std::int64_t>(),task_rows.data_ptr<std::int64_t>(),
      demand_task_offsets.data_ptr<std::int64_t>(),demand_count,
      storage,metadata,
      prediction_rows,prediction_capacity,transform_rows,transform_capacity,
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),coefficient_capacity};
  auto* completed_count = completed_task_count.data_ptr<std::int64_t>();
  const std::int64_t blocks_for_rank =
      (maximum_rank_population + kAvcReconstructionWarps - 1) /
      kAvcReconstructionWarps;
  const std::int64_t resident_blocks_per_demand =
      resident_worker_blocks / demand_count;
  int blocks_per_demand = static_cast<int>(std::min(
      blocks_for_rank,
      std::min(maximum_cluster_blocks,
               std::max<std::int64_t>(resident_blocks_per_demand,1))));
  const std::int64_t launch_blocks = demand_count * blocks_per_demand;
  void* arguments[] = {&program,&blocks_per_demand,&completed_count};
  if (blocks_per_demand == 1) {
    C10_CUDA_CHECK(cudaLaunchKernel(
        reinterpret_cast<const void*>(
            reconstruct_avc_sparse_sample_ranks_kernel),
        dim3(static_cast<unsigned>(launch_blocks)),
        dim3(kAvcReconstructionThreads),arguments,0,stream));
  } else {
    const auto* kernel = reinterpret_cast<const void*>(
        reconstruct_avc_sparse_sample_ranks_kernel);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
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
        &configuration,kernel,arguments));
  }
  validate_avc_sample_execution_kernel<<<1,1,0,stream>>>(
      live_task_count.data_ptr<std::int64_t>(),
      completed_task_count.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_sparse_sample_reconstruction_worker_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC reconstruction compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int blocks_per_multiprocessor = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,
      reconstruct_avc_sparse_sample_ranks_kernel,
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
      reconstruct_avc_sparse_sample_ranks_kernel);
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
      "reconstruct_avc_sparse_samples_out(Tensor task_count, "
      "Tensor task_keys, Tensor task_rows, Tensor demand_task_offsets, "
      "int demand_count, "
      "Tensor unique_count, "
      "Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) status, Tensor(d!) live_task_count, "
      "Tensor(e!) completed_task_count, int resident_worker_blocks, "
      "int maximum_cluster_blocks, int maximum_rank_population) -> ()");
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
