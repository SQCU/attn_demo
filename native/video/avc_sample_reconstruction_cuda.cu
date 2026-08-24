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
  std::int64_t task_item;
  std::int64_t successor_begin;
  std::int64_t successor_terminal;
  std::uint8_t live;
  std::uint8_t publishes_successors;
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
  std::int64_t* demand_rank_terminal;
  std::int64_t* demand_rank_remaining;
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

__global__ void reconstruct_avc_sparse_sample_frontiers_kernel(
    AvcReconstructionProgram program,
    std::int64_t* first_rows,
    std::int64_t* second_rows,
    std::int64_t frontier_capacity,
    std::int64_t* current_count,
    std::int64_t* next_count,
    std::int64_t* outstanding,
    std::uint8_t* complete,
    const std::int64_t* live_task_count,
    std::int64_t* completed_task_count) {
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  __shared__ AvcReconstructionShared shared[kAvcReconstructionWarps];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  AvcReconstructionShared* cohort = shared + warp;
  bool first_is_current = true;
  while (*current_count > 0) {
    std::int64_t* current_rows =
        first_is_current ? first_rows : second_rows;
    std::int64_t* next_rows =
        first_is_current ? second_rows : first_rows;
    const std::int64_t count = *current_count;
    const std::int64_t global_warp =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const std::int64_t warp_stride =
        (static_cast<std::int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (std::int64_t frontier_item = global_warp;
         frontier_item < count; frontier_item += warp_stride) {
      if (lane == 0) cohort->task_item = current_rows[frontier_item];
      __syncwarp();
      const std::int64_t item = cohort->task_item;
      if (item < 0 || item >= frontier_capacity) {
        if (lane == 0) atomicCAS(program.storage.status,0,3406);
        __syncwarp();
        continue;
      }
      const std::int64_t key = program.task_keys[item];
      const std::int64_t demand = avc_sample_schedule_demand(key);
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
      __syncwarp();
      if (lane == 0) {
        cohort->publishes_successors = 0;
        if (demand < 0 || demand >= program.demand_count) {
          atomicCAS(program.storage.status,0,3405);
        } else {
          const unsigned long long remaining = atomicAdd(
              reinterpret_cast<unsigned long long*>(
                  program.demand_rank_remaining + demand),~0ull);
          if (remaining == 1ull) {
            const std::int64_t begin =
                program.demand_rank_terminal[demand];
            const std::int64_t terminal =
                program.demand_task_offsets[demand + 1];
            if (begin < terminal) {
              const std::int64_t next_key = program.task_keys[begin];
              std::int64_t next_terminal = begin + 1;
              std::int64_t search_terminal = terminal;
              while (next_terminal < search_terminal) {
                const std::int64_t middle = next_terminal +
                    ((search_terminal - next_terminal) >> 1);
                if (program.task_keys[middle] == next_key) {
                  next_terminal = middle + 1;
                } else {
                  search_terminal = middle;
                }
              }
              const std::int64_t successor_count = next_terminal - begin;
              const std::int64_t output_begin = atomicAdd(
                  reinterpret_cast<unsigned long long*>(next_count),
                  static_cast<unsigned long long>(successor_count));
              cohort->task_item = output_begin;
              cohort->successor_begin = begin;
              cohort->successor_terminal = next_terminal;
              program.demand_rank_terminal[demand] = next_terminal;
              program.demand_rank_remaining[demand] = successor_count;
              cohort->publishes_successors =
                  output_begin + successor_count <= frontier_capacity;
              if (cohort->publishes_successors == 0) {
                atomicCAS(program.storage.status,0,3408);
              }
            }
          } else if (remaining == 0ull) {
            atomicCAS(program.storage.status,0,3407);
          }
        }
      }
      __syncwarp();
      if (cohort->publishes_successors != 0) {
        for (std::int64_t successor = cohort->successor_begin + lane;
             successor < cohort->successor_terminal; successor += 32) {
          next_rows[
              cohort->task_item + successor - cohort->successor_begin] =
              successor;
        }
      }
      __syncwarp();
    }
    grid.sync();
    if (grid.thread_rank() == 0) {
      *current_count = min(*next_count,frontier_capacity);
      *next_count = 0;
    }
    first_is_current = !first_is_current;
    grid.sync();
  }
  if (grid.thread_rank() == 0) {
    *outstanding = 0;
    *completed_task_count = *live_task_count;
    *complete = 1;
  }
}

__global__ void initialize_avc_sample_frontier_control_kernel(
    std::int64_t* current_count,
    std::int64_t* next_count,
    std::int64_t* outstanding,
    std::uint8_t* complete) {
  *current_count = 0;
  *next_count = 0;
  *outstanding = 0;
  *complete = 0;
}

__global__ void seed_avc_sample_frontiers_kernel(
    const std::int64_t* task_keys,
    const std::int64_t* demand_task_offsets,
    std::int64_t demand_count,
    std::int64_t* demand_rank_terminal,
    std::int64_t* demand_rank_remaining,
    std::int64_t* frontier_rows,
    std::int64_t* frontier_count,
    std::int64_t frontier_capacity,
    std::int32_t* status) {
  const std::int64_t demand = blockIdx.x;
  if (demand >= demand_count) return;
  const std::int64_t begin = demand_task_offsets[demand];
  const std::int64_t terminal = demand_task_offsets[demand + 1];
  __shared__ std::int64_t rank_terminal;
  __shared__ std::int64_t output_begin;
  if (threadIdx.x == 0) {
    rank_terminal = begin;
    if (begin < terminal) {
      const std::int64_t key = task_keys[begin];
      std::int64_t search_begin = begin + 1;
      std::int64_t search_terminal = terminal;
      while (search_begin < search_terminal) {
        const std::int64_t middle =
            search_begin + ((search_terminal - search_begin) >> 1);
        if (task_keys[middle] == key) {
          search_begin = middle + 1;
        } else {
          search_terminal = middle;
        }
      }
      rank_terminal = search_begin;
    }
    demand_rank_terminal[demand] = rank_terminal;
    demand_rank_remaining[demand] = rank_terminal - begin;
    output_begin = atomicAdd(
        reinterpret_cast<unsigned long long*>(frontier_count),
        static_cast<unsigned long long>(rank_terminal - begin));
    if (output_begin + rank_terminal - begin > frontier_capacity) {
      atomicCAS(status,0,3408);
    }
  }
  __syncthreads();
  for (std::int64_t item = begin + threadIdx.x;
       item < rank_terminal;
       item += blockDim.x) {
    if (output_begin + item - begin < frontier_capacity) {
      frontier_rows[output_begin + item - begin] = item;
    }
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
    const at::Tensor& task_queue_rows,
    const at::Tensor& task_sequence,
    const at::Tensor& task_head,
    const at::Tensor& task_tail,
    const at::Tensor& task_outstanding,
    const at::Tensor& task_complete,
    const at::Tensor& demand_rank_terminal,
    const at::Tensor& demand_rank_remaining,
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
    std::int64_t resident_worker_blocks) {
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
      task_queue_rows.is_cuda() &&
          task_queue_rows.scalar_type() == at::kLong &&
          task_queue_rows.numel() == task_rows.numel() &&
          task_sequence.is_cuda() && task_sequence.scalar_type() == at::kLong &&
          task_sequence.numel() == task_rows.numel() &&
          task_head.is_cuda() && task_head.scalar_type() == at::kLong &&
          task_head.numel() == 1 && task_tail.is_cuda() &&
          task_tail.scalar_type() == at::kLong && task_tail.numel() == 1 &&
          task_outstanding.is_cuda() &&
          task_outstanding.scalar_type() == at::kLong &&
          task_outstanding.numel() == 1 && task_complete.is_cuda() &&
          task_complete.scalar_type() == at::kByte &&
          task_complete.numel() == 1 && demand_rank_terminal.is_cuda() &&
          demand_rank_terminal.scalar_type() == at::kLong &&
          demand_rank_terminal.numel() == demand_task_offsets.numel() &&
          demand_rank_remaining.is_cuda() &&
          demand_rank_remaining.scalar_type() == at::kLong &&
          demand_rank_remaining.numel() == demand_task_offsets.numel() &&
          resident_worker_blocks > 0,
      "AVC sparse reconstruction frontier storage is invalid");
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
  initialize_avc_sample_frontier_control_kernel<<<1,1,0,stream>>>(
      task_head.data_ptr<std::int64_t>(),
      task_tail.data_ptr<std::int64_t>(),
      task_outstanding.data_ptr<std::int64_t>(),
      task_complete.data_ptr<std::uint8_t>());
  seed_avc_sample_frontiers_kernel<<<
      static_cast<unsigned>(demand_count),kAvcReconstructionThreads,0,stream>>>(
          task_keys.data_ptr<std::int64_t>(),
          demand_task_offsets.data_ptr<std::int64_t>(),demand_count,
          demand_rank_terminal.data_ptr<std::int64_t>(),
          demand_rank_remaining.data_ptr<std::int64_t>(),
          task_queue_rows.data_ptr<std::int64_t>(),
          task_head.data_ptr<std::int64_t>(),task_queue_rows.numel(),
          status.data_ptr<std::int32_t>());
  AvcReconstructionProgram program{
      task_keys.data_ptr<std::int64_t>(),task_rows.data_ptr<std::int64_t>(),
      demand_task_offsets.data_ptr<std::int64_t>(),demand_count,
      demand_rank_terminal.data_ptr<std::int64_t>(),
      demand_rank_remaining.data_ptr<std::int64_t>(),storage,metadata,
      prediction_rows,prediction_capacity,transform_rows,transform_capacity,
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),coefficient_capacity};
  auto* first_rows = task_queue_rows.data_ptr<std::int64_t>();
  auto* second_rows = task_sequence.data_ptr<std::int64_t>();
  std::int64_t frontier_capacity = task_queue_rows.numel();
  auto* current_count = task_head.data_ptr<std::int64_t>();
  auto* next_count = task_tail.data_ptr<std::int64_t>();
  auto* outstanding = task_outstanding.data_ptr<std::int64_t>();
  auto* complete = task_complete.data_ptr<std::uint8_t>();
  auto* live_count = live_task_count.data_ptr<std::int64_t>();
  auto* completed_count = completed_task_count.data_ptr<std::int64_t>();
  void* arguments[] = {
      &program,&first_rows,&second_rows,&frontier_capacity,
      &current_count,&next_count,&outstanding,&complete,
      &live_count,&completed_count};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          reconstruct_avc_sparse_sample_frontiers_kernel),
      dim3(static_cast<unsigned>(resident_worker_blocks)),
      dim3(kAvcReconstructionThreads),arguments,0,stream));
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
      reconstruct_avc_sparse_sample_frontiers_kernel,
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
      "reconstruct_avc_sparse_samples_out(Tensor task_count, "
      "Tensor task_keys, Tensor task_rows, Tensor demand_task_offsets, "
      "int demand_count, "
      "Tensor(a!) task_queue_rows, Tensor(b!) task_sequence, "
      "Tensor(c!) task_head, Tensor(d!) task_tail, "
      "Tensor(e!) task_outstanding, Tensor(f!) task_complete, "
      "Tensor(g!) demand_rank_terminal, Tensor(h!) demand_rank_remaining, "
      "Tensor unique_count, "
      "Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor(i!) sample_values, Tensor(j!) sample_states, "
      "Tensor(k!) status, Tensor(l!) live_task_count, "
      "Tensor(m!) completed_task_count, int resident_worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
