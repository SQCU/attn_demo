#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_macroblock_residual_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_sample_task_dependencies_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"
#include "device_transition_program.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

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
};

struct AvcSampleTaskReadyEmitter {
  AvcSparseSampleStorage samples;
  const std::uint8_t* task_complete;
  bool ready;

  __device__ inline void emit(
      std::int64_t packet,
      int row,
      int column,
      int requirement) {
    if (!ready || packet < 0 || packet >= samples.packet_capacity) return;
    const int image_height = samples.image_sizes[packet * 2];
    const int image_width = samples.image_sizes[packet * 2 + 1];
    const int macroblock_height = (image_height + 15) >> 4;
    const int macroblock_width = (image_width + 15) >> 4;
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      return;
    }
    const std::int64_t predecessor = avc_sample_storage_row(
        samples,packet,row * macroblock_width + column);
    if (predecessor < 0 || predecessor >= samples.unique_capacity) {
      atomicMax(samples.status,31);
      ready = false;
      return;
    }
    const int phase = (requirement & kAvcDeblockedSamples) != 0
        ? kAvcFinalizePhase
        : ((requirement & kAvcFilterSamples) != 0
               ? kAvcFilterPhase
               : kAvcReconstructPhase);
    const int required_bit = phase == kAvcFinalizePhase
        ? kAvcDeblockedSamples
        : (phase == kAvcFilterPhase
               ? kAvcFilterSamples
               : kAvcPredeblockSamples);
    if ((samples.requirements[predecessor] & required_bit) == 0) {
      atomicMax(samples.status,32);
      ready = false;
      return;
    }
    ready = reinterpret_cast<const volatile std::uint8_t*>(task_complete)[
        predecessor * kAvcSampleTaskPhases + phase] != 0;
  }
};

struct AvcSparseReconstructionProgram {
  static constexpr int kThreads = kAvcReconstructionThreads;
  static constexpr int kWorkerBlocks = 1;
  static constexpr int kCohortThreads = kAvcReconstructionThreads;

  AvcSparseSampleStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  const std::uint8_t* coefficient_positions;
  const std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
  const std::int64_t* unique_count;
  std::uint8_t* task_complete;
  std::int64_t* live_task_count;
  std::int64_t* completed_task_count;

  __device__ inline std::int64_t initial_row(std::int64_t slot) const {
    const std::int64_t terminal = *unique_count < storage.unique_capacity
        ? *unique_count
        : storage.unique_capacity;
    const std::int64_t reverse_unique = terminal - 1 -
        slot / kAvcSampleTaskPhases;
    return reverse_unique * kAvcSampleTaskPhases +
        slot % kAvcSampleTaskPhases;
  }

  __device__ inline void initialize(std::int64_t slot) const {
    task_complete[initial_row(slot)] = 0;
  }
  __device__ inline void initialize_control() const {
    const std::int64_t terminal = *unique_count < storage.unique_capacity
        ? *unique_count
        : storage.unique_capacity;
    *live_task_count = terminal * kAvcSampleTaskPhases;
    *completed_task_count = 0;
  }

  __device__ inline void operator()(
      std::int64_t task,
      DeviceTransitionQueue queue) const {
    __shared__ AvcReconstructionShared shared;
    __shared__ std::int64_t unique;
    __shared__ std::int64_t packet;
    __shared__ int address;
    __shared__ std::uint8_t ready;
    if (threadIdx.x == 0) {
      unique = task / kAvcSampleTaskPhases;
      if (unique < 0 || unique >= storage.unique_capacity) {
        atomicMax(storage.status,4);
      } else {
        const int phase = static_cast<int>(
            task - unique * kAvcSampleTaskPhases);
        const int requirement = phase == kAvcReconstructPhase
            ? kAvcPredeblockSamples
            : (phase == kAvcFilterPhase
                   ? kAvcFilterSamples
                   : kAvcDeblockedSamples);
        if ((storage.requirements[unique] & requirement) != 0) {
          const std::int64_t key = storage.unique_keys[unique];
          packet = key >> 32;
          address = static_cast<int>(key & 0xffffffffll);
          const std::int64_t topology_row =
              packet * storage.macroblocks_per_packet + address;
          if (packet < 0 || packet >= storage.packet_capacity ||
              topology_row < 0 || topology_row >= storage.topology_capacity ||
              storage.topology[topology_row].valid == 0) {
            atomicMax(storage.status,5);
          }
        }
      }
      ready = 0;
      if (*storage.status == 0 && unique >= 0 &&
          unique < storage.unique_capacity) {
        const int phase = static_cast<int>(
            task - unique * kAvcSampleTaskPhases);
        const int requirement = phase == kAvcReconstructPhase
            ? kAvcPredeblockSamples
            : (phase == kAvcFilterPhase
                   ? kAvcFilterSamples
                   : kAvcDeblockedSamples);
        if ((storage.requirements[unique] & requirement) == 0) {
          reinterpret_cast<volatile std::uint8_t*>(task_complete)[task] = 1;
          ready = 2;
        } else {
          AvcSampleTaskReadyEmitter emitter{storage,task_complete,true};
          const AvcSampleTaskDependencyView dependencies{
              storage,metadata,predictions,prediction_capacity};
          enumerate_avc_sample_task_dependencies(
              unique,phase,dependencies,&emitter);
          ready = emitter.ready && *storage.status == 0 ? 1 : 0;
        }
      }
    }
    __syncthreads();
    if (ready == 0) {
      if (threadIdx.x == 0 && *storage.status == 0) {
        device_transition_enqueue(queue,task);
      }
      return;
    }
    if (ready == 2) {
      if (threadIdx.x == 0) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(completed_task_count),1ull);
      }
      return;
    }
    const int phase = static_cast<int>(
        task - unique * kAvcSampleTaskPhases);
    if (phase == kAvcReconstructPhase) {
      const std::int64_t topology_row =
          packet * storage.macroblocks_per_packet + address;
      const AvcMacroblockTopologyRow macroblock =
          storage.topology[topology_row];
      avc_assemble_macroblock_residual(
          macroblock,transforms,transform_capacity,coefficient_positions,
          coefficient_values,coefficient_capacity,shared.residual);
      avc_reconstruct_macroblock_samples_at(
          storage,metadata,predictions,prediction_capacity,
          shared.residual,
          packet,address,unique,&shared.macroblock,&shared.reference,
          &shared.inter,shared.inter_windows,
          threadIdx.x >> 5,kAvcReconstructionWarps);
    } else if (phase == kAvcFilterPhase && threadIdx.x < 32) {
      avc_deblock_macroblock_samples_at(
          storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,packet,address,unique);
    } else if (phase == kAvcFinalizePhase && threadIdx.x == 0) {
      __threadfence();
      storage.states[unique] = 2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      reinterpret_cast<volatile std::uint8_t*>(task_complete)[task] = 1;
      atomicAdd(
          reinterpret_cast<unsigned long long*>(completed_task_count),1ull);
    }
  }
};

__global__ void validate_avc_sample_execution_kernel(
    const std::int64_t* live_task_count,
    const std::int64_t* completed_task_count,
    std::int32_t* status) {
  if (*live_task_count != *completed_task_count) atomicCAS(status,0,45);
}

void reconstruct_avc_sparse_samples_cuda_out(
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
    const at::Tensor& task_complete,
    const at::Tensor& status,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    const at::Tensor& live_task_count,
    const at::Tensor& completed_task_count,
    std::int64_t resident_worker_blocks) {
  TORCH_CHECK(
      unique_count.is_cuda() &&
          unique_count.scalar_type() == at::kLong && unique_count.numel() == 1,
      "AVC sparse reconstruction requires one counted task relation");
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
      macroblocks_per_packet > 0 && resident_worker_blocks > 0,
      "AVC sparse reconstruction geometry is invalid");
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
          task_complete.is_cuda() &&
          task_complete.scalar_type() == at::kByte &&
          task_complete.numel() ==
              kAvcSampleTaskPhases * unique_keys.numel() &&
          coefficient_positions.is_cuda() &&
          coefficient_positions.scalar_type() == at::kByte &&
          coefficient_values.is_cuda() &&
          coefficient_values.scalar_type() == at::kInt &&
          coefficient_values.numel() == coefficient_positions.numel(),
      "AVC sparse reconstruction values must share one counted capacity");
  TORCH_CHECK(
      status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1 && transition_rows.is_cuda() &&
          transition_rows.scalar_type() == at::kLong &&
          transition_rows.numel() ==
              kAvcSampleTaskPhases * unique_keys.numel() &&
          transition_sequence.is_cuda() &&
          transition_sequence.scalar_type() == at::kLong &&
          transition_sequence.numel() == transition_rows.numel() &&
          transition_head.is_cuda() && transition_head.numel() == 1 &&
          transition_tail.is_cuda() && transition_tail.numel() == 1 &&
          transition_outstanding.is_cuda() &&
          transition_outstanding.numel() == 1 &&
          transition_complete.is_cuda() &&
          transition_complete.scalar_type() == at::kByte &&
          transition_complete.numel() == 1 && live_task_count.is_cuda() &&
          live_task_count.scalar_type() == at::kLong &&
          live_task_count.numel() == 1 && completed_task_count.is_cuda() &&
          completed_task_count.scalar_type() == at::kLong &&
          completed_task_count.numel() == 1,
      "AVC sparse reconstruction transition storage is invalid");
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
      live_task_count.data_ptr(),0,sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      completed_task_count.data_ptr(),0,sizeof(std::int64_t),stream));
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
  AvcSparseReconstructionProgram reconstruction{
      storage,metadata,
      prediction_rows,prediction_capacity,transform_rows,transform_capacity,
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      coefficient_positions.numel(),
      unique_count.data_ptr<std::int64_t>(),
      task_complete.data_ptr<std::uint8_t>(),
      live_task_count.data_ptr<std::int64_t>(),
      completed_task_count.data_ptr<std::int64_t>()};
  DeviceTransitionQueue transitions{
      transition_rows.data_ptr<std::int64_t>(),
      reinterpret_cast<unsigned long long*>(
          transition_sequence.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_head.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_tail.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_outstanding.data_ptr<std::int64_t>()),
      transition_rows.numel(),transition_complete.data_ptr<std::uint8_t>(),
      status.data_ptr<std::int32_t>()};
  launch_device_transition_program(
      reconstruction,transitions,
      DeviceTransitionInitialCount{
          unique_count.data_ptr<std::int64_t>(),0,kAvcSampleTaskPhases},
      static_cast<int>(resident_worker_blocks),stream);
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
      execute_device_transition_program_kernel<AvcSparseReconstructionProgram>,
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
      "reconstruct_avc_sparse_samples_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) task_complete, Tensor(d!) status, "
      "Tensor(e!) transition_rows, Tensor(f!) transition_sequence, "
      "Tensor(g!) transition_head, Tensor(h!) transition_tail, "
      "Tensor(i!) transition_outstanding, Tensor(j!) transition_complete, "
      "Tensor(k!) live_task_count, Tensor(l!) completed_task_count, "
      "int resident_worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
