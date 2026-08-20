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
  AvcIntraReferenceSamples references;
  AvcPreparedInterPrediction inter;
  std::int64_t task_index;
  std::int64_t task_row;
  std::int64_t task_bucket;
  std::int64_t task_demand;
  std::int64_t publication_base;
  std::int64_t publication_begin;
  std::int64_t publication_terminal;
  std::uint8_t task_phase;
  std::uint8_t publication_phase;
  bool publication_valid;
};

constexpr std::uint8_t kAvcReconstructionTask = 0;
constexpr std::uint8_t kAvcDeblockTask = 1;

__device__ inline bool avc_find_first_reconstruction_frontier(
    std::int64_t demand,
    const std::int64_t* demand_offsets,
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    AvcReconstructionShared* shared) {
  for (std::int64_t packet = demand_offsets[demand];
       packet < demand_offsets[demand + 1]; ++packet) {
    const std::int64_t packet_wave_begin = packet * wave_count;
    for (std::int64_t wave = 0; wave < wave_count; ++wave) {
      const std::int64_t bucket = packet_wave_begin + wave;
      const std::int64_t begin = wave_offsets[bucket];
      const std::int64_t terminal = wave_offsets[bucket + 1];
      if (begin == terminal) continue;
      shared->publication_begin = begin;
      shared->publication_terminal = terminal;
      shared->task_bucket = bucket;
      shared->publication_phase = kAvcReconstructionTask;
      return true;
    }
  }
  return false;
}

__device__ inline bool avc_find_next_frontier(
    std::int64_t demand,
    std::int64_t bucket,
    std::uint8_t phase,
    const std::int64_t* demand_offsets,
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    AvcReconstructionShared* shared) {
  std::int64_t packet = bucket / wave_count;
  std::int64_t wave = bucket - packet * wave_count;
  for (std::int64_t next_wave = wave + 1;
       next_wave < wave_count; ++next_wave) {
    const std::int64_t next_bucket = packet * wave_count + next_wave;
    const std::int64_t begin = wave_offsets[next_bucket];
    const std::int64_t terminal = wave_offsets[next_bucket + 1];
    if (begin == terminal) continue;
    shared->publication_begin = begin;
    shared->publication_terminal = terminal;
    shared->task_bucket = next_bucket;
    shared->publication_phase = phase;
    return true;
  }
  if (phase == kAvcReconstructionTask) {
    const std::int64_t packet_wave_begin = packet * wave_count;
    for (std::int64_t next_wave = 0;
         next_wave < wave_count; ++next_wave) {
      const std::int64_t next_bucket = packet_wave_begin + next_wave;
      const std::int64_t begin = wave_offsets[next_bucket];
      const std::int64_t terminal = wave_offsets[next_bucket + 1];
      if (begin == terminal) continue;
      shared->publication_begin = begin;
      shared->publication_terminal = terminal;
      shared->task_bucket = next_bucket;
      shared->publication_phase = kAvcDeblockTask;
      return true;
    }
  }
  for (++packet; packet < demand_offsets[demand + 1]; ++packet) {
    const std::int64_t packet_wave_begin = packet * wave_count;
    for (std::int64_t next_wave = 0;
         next_wave < wave_count; ++next_wave) {
      const std::int64_t next_bucket = packet_wave_begin + next_wave;
      const std::int64_t begin = wave_offsets[next_bucket];
      const std::int64_t terminal = wave_offsets[next_bucket + 1];
      if (begin == terminal) continue;
      shared->publication_begin = begin;
      shared->publication_terminal = terminal;
      shared->task_bucket = next_bucket;
      shared->publication_phase = kAvcReconstructionTask;
      return true;
    }
  }
  return false;
}

__device__ inline void avc_publish_frontier(
    const std::int64_t* wave_rows,
    std::int64_t demand,
    std::int64_t bucket,
    std::uint8_t phase,
    std::int64_t begin,
    std::int64_t terminal,
    std::int64_t* task_rows,
    std::int64_t* task_buckets,
    std::int64_t* task_demands,
    std::uint8_t* task_phases,
    unsigned long long* task_ready,
    unsigned long long* task_consumed,
    std::int64_t task_capacity,
    unsigned long long* task_tail,
    std::int64_t* task_remaining,
    AvcReconstructionShared* shared) {
  const std::int64_t count = terminal - begin;
  if (threadIdx.x == 0) {
    shared->publication_base = static_cast<std::int64_t>(
        atomicAdd(task_tail,static_cast<unsigned long long>(count)));
    task_remaining[bucket] = count;
  }
  __syncthreads();
  for (std::int64_t item = threadIdx.x; item < count; item += blockDim.x) {
    const std::int64_t task = shared->publication_base + item;
    const std::int64_t slot = task % task_capacity;
    if (task >= task_capacity) {
      const unsigned long long prior = static_cast<unsigned long long>(
          task - task_capacity + 1);
      while (atomicAdd(task_consumed + slot,0ull) != prior) {
        __nanosleep(64);
      }
    }
    task_rows[slot] = wave_rows[begin + item];
    task_buckets[slot] = bucket;
    task_demands[slot] = demand;
    task_phases[slot] = phase;
    __threadfence();
    atomicExch(task_ready + slot,static_cast<unsigned long long>(task + 1));
  }
  __syncthreads();
}

__device__ inline std::int64_t avc_claim_task(
    unsigned long long* task_head,
    unsigned long long* task_tail,
    std::int64_t* completed_demands,
    std::int64_t demand_count) {
  while (atomicAdd(
             reinterpret_cast<unsigned long long*>(completed_demands),
             0ull) < static_cast<unsigned long long>(demand_count)) {
    const unsigned long long head = atomicAdd(task_head,0ull);
    const unsigned long long tail = atomicAdd(task_tail,0ull);
    if (head < tail && atomicCAS(task_head,head,head + 1) == head) {
      return static_cast<std::int64_t>(head);
    }
    __nanosleep(64);
  }
  return -1;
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
    std::int64_t* task_rows,
    std::int64_t* task_buckets,
    std::int64_t* task_demands,
    std::uint8_t* task_phases,
    unsigned long long* task_ready,
    unsigned long long* task_consumed,
    std::int64_t task_capacity,
    unsigned long long* task_head,
    unsigned long long* task_tail,
    std::int64_t* task_remaining,
    std::int64_t* completed_demands) {
  namespace cg = cooperative_groups;
  const cg::grid_group grid = cg::this_grid();
  __shared__ AvcReconstructionShared shared;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *task_head = 0;
    *task_tail = 0;
    *completed_demands = 0;
  }
  for (std::int64_t slot =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       slot < task_capacity;
       slot += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    task_ready[slot] = 0;
    task_consumed[slot] = 0;
  }
  grid.sync();
  if (blockIdx.x < demand_count) {
    const std::int64_t demand = blockIdx.x;
    if (threadIdx.x == 0) {
      shared.publication_valid = avc_find_first_reconstruction_frontier(
          demand,demand_offsets,wave_offsets,wave_count,&shared);
      shared.publication_phase = kAvcReconstructionTask;
    }
    __syncthreads();
    if (shared.publication_valid) {
      avc_publish_frontier(
          wave_rows,demand,shared.task_bucket,shared.publication_phase,
          shared.publication_begin,shared.publication_terminal,
          task_rows,task_buckets,task_demands,task_phases,task_ready,
          task_consumed,task_capacity,task_tail,task_remaining,&shared);
    } else if (threadIdx.x == 0) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(completed_demands),1ull);
    }
  }
  grid.sync();
  while (true) {
    if (threadIdx.x == 0) {
      shared.task_index = avc_claim_task(
          task_head,task_tail,completed_demands,demand_count);
      if (shared.task_index >= 0) {
        const std::int64_t slot = shared.task_index % task_capacity;
        while (atomicAdd(task_ready + slot,0ull) !=
               static_cast<unsigned long long>(shared.task_index + 1)) {
          __nanosleep(64);
        }
        shared.task_row = task_rows[slot];
        shared.task_bucket = task_buckets[slot];
        shared.task_demand = task_demands[slot];
        shared.task_phase = task_phases[slot];
        __threadfence();
        atomicExch(
            task_consumed + slot,
            static_cast<unsigned long long>(shared.task_index + 1));
      }
    }
    __syncthreads();
    if (shared.task_index < 0) return;
    AvcSparseSampleStorage demand_storage = storage;
    demand_storage.status = demand_status + shared.task_demand;
    if (shared.task_phase == kAvcReconstructionTask) {
      avc_reconstruct_macroblock_samples(
          demand_storage,metadata,predictions,prediction_capacity,residuals,
          shared.task_row,&shared.references,&shared.inter,
          threadIdx.x >> 5,kAvcReconstructionWarps);
    } else if (threadIdx.x < 32) {
      avc_deblock_macroblock_samples(
          demand_storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,shared.task_row);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      const std::int64_t before = atomicAdd(
          reinterpret_cast<unsigned long long*>(
              task_remaining + shared.task_bucket),
          static_cast<unsigned long long>(-1));
      shared.publication_valid = before == 1 && avc_find_next_frontier(
          shared.task_demand,shared.task_bucket,shared.task_phase,
          demand_offsets,wave_offsets,wave_count,&shared);
      if (before == 1 && !shared.publication_valid) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(completed_demands),1ull);
      }
    }
    __syncthreads();
    if (shared.publication_valid) {
      avc_publish_frontier(
          wave_rows,shared.task_demand,shared.task_bucket,
          shared.publication_phase,shared.publication_begin,
          shared.publication_terminal,task_rows,task_buckets,task_demands,
          task_phases,task_ready,task_consumed,task_capacity,task_tail,
          task_remaining,&shared);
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
    const at::Tensor& task_rows,
    const at::Tensor& task_buckets,
    const at::Tensor& task_demands,
    const at::Tensor& task_phases,
    const at::Tensor& task_ready,
    const at::Tensor& task_consumed,
    const at::Tensor& task_head,
    const at::Tensor& task_tail,
    const at::Tensor& task_remaining,
    const at::Tensor& completed_demands,
    std::int64_t resident_worker_blocks) {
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
          resident_worker_blocks > 0,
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
      task_rows.is_cuda() && task_rows.scalar_type() == at::kLong &&
          task_buckets.is_cuda() && task_buckets.scalar_type() == at::kLong &&
          task_buckets.numel() == task_rows.numel() &&
          task_demands.is_cuda() && task_demands.scalar_type() == at::kLong &&
          task_demands.numel() == task_rows.numel() &&
          task_phases.is_cuda() && task_phases.scalar_type() == at::kByte &&
          task_phases.numel() == task_rows.numel() &&
          task_ready.is_cuda() && task_ready.scalar_type() == at::kLong &&
          task_ready.numel() == task_rows.numel() &&
          task_consumed.is_cuda() &&
          task_consumed.scalar_type() == at::kLong &&
          task_consumed.numel() == task_rows.numel() &&
          task_rows.numel() > 0,
      "AVC sparse reconstruction task storage must share one capacity");
  TORCH_CHECK(
      task_head.is_cuda() && task_head.scalar_type() == at::kLong &&
          task_head.numel() == 1 && task_tail.is_cuda() &&
          task_tail.scalar_type() == at::kLong && task_tail.numel() == 1 &&
          task_remaining.is_cuda() &&
          task_remaining.scalar_type() == at::kLong &&
          task_remaining.numel() == wave_offsets.numel() - 1 &&
          completed_demands.is_cuda() &&
          completed_demands.scalar_type() == at::kLong &&
          completed_demands.numel() == 1,
      "AVC sparse reconstruction task control storage is invalid");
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
  auto* task_row_pointer = task_rows.data_ptr<std::int64_t>();
  auto* task_bucket_pointer = task_buckets.data_ptr<std::int64_t>();
  auto* task_demand_pointer = task_demands.data_ptr<std::int64_t>();
  auto* task_phase_pointer = task_phases.data_ptr<std::uint8_t>();
  auto* task_ready_pointer = reinterpret_cast<unsigned long long*>(
      task_ready.data_ptr<std::int64_t>());
  auto* task_consumed_pointer = reinterpret_cast<unsigned long long*>(
      task_consumed.data_ptr<std::int64_t>());
  std::int64_t task_capacity = task_rows.numel();
  auto* task_head_pointer = reinterpret_cast<unsigned long long*>(
      task_head.data_ptr<std::int64_t>());
  auto* task_tail_pointer = reinterpret_cast<unsigned long long*>(
      task_tail.data_ptr<std::int64_t>());
  auto* task_remaining_pointer = task_remaining.data_ptr<std::int64_t>();
  auto* completed_demand_pointer = completed_demands.data_ptr<std::int64_t>();
  void* arguments[] = {
      &demand_offsets_pointer,&demand_count,&wave_offsets_pointer,
      &wave_rows_pointer,&wave_count,&storage,&metadata,
      &prediction_rows,&prediction_capacity,
      &transform_rows,&transform_capacity,&residual_rows,&demand_status_rows,
      &task_row_pointer,&task_bucket_pointer,&task_demand_pointer,
      &task_phase_pointer,&task_ready_pointer,&task_consumed_pointer,
      &task_capacity,
      &task_head_pointer,&task_tail_pointer,&task_remaining_pointer,
      &completed_demand_pointer};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(reconstruct_avc_sparse_samples_kernel),
      dim3(static_cast<unsigned>(resident_worker_blocks)),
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
      "Tensor wave_rows, int wave_count, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status, Tensor(d!) task_rows, "
      "Tensor(e!) task_buckets, Tensor(f!) task_demands, "
      "Tensor(g!) task_phases, Tensor(h!) task_ready, "
      "Tensor(i!) task_consumed, Tensor(j!) task_head, "
      "Tensor(k!) task_tail, Tensor(l!) task_remaining, "
      "Tensor(m!) completed_demands, int resident_worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
