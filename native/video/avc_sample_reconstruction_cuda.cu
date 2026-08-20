#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_program_cuda.cuh"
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

constexpr int kAvcReconstructionThreads = 256;
constexpr int kAvcReconstructionWarps = kAvcReconstructionThreads / 32;

struct AvcReconstructionShared {
  AvcIntraReferenceSamples references[kAvcReconstructionWarps];
  AvcPreparedInterPrediction inter[kAvcReconstructionWarps];
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
  std::int64_t demand;
  std::int64_t step;
  std::int64_t tile;
  std::int64_t begin;
  std::int64_t terminal;
  std::int32_t tile_count;
  std::int32_t phase;
  std::int32_t valid;
};

constexpr unsigned long long kAvcFinishedTaskState = ~0ull;

__device__ inline unsigned long long avc_reconstruction_task_state(
    std::uint32_t step,
    std::uint32_t cursor) {
  return (static_cast<unsigned long long>(step) << 32) | cursor;
}

__device__ inline void avc_advance_reconstruction_task(
    unsigned long long* task_states,
    std::int32_t* task_completions,
    std::int32_t* finished_demand_count,
    std::int64_t demand,
    std::uint32_t step,
    std::uint32_t cursor,
    std::uint32_t step_count) {
  atomicExch(task_completions + demand,0);
  __threadfence();
  const unsigned long long expected =
      avc_reconstruction_task_state(step,cursor);
  const unsigned long long next = step + 1 >= step_count
      ? kAvcFinishedTaskState
      : avc_reconstruction_task_state(step + 1,0);
  if (atomicCAS(task_states + demand,expected,next) == expected &&
      next == kAvcFinishedTaskState) {
    atomicAdd(finished_demand_count,1);
  }
}

__device__ inline bool avc_claim_reconstruction_task(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    const std::int64_t* wave_offsets,
    std::int64_t wave_count,
    unsigned long long* task_states,
    std::int32_t* task_completions,
    std::int32_t* finished_demand_count,
    AvcReconstructionShared* shared,
    std::int64_t rotation) {
  for (std::int64_t scan = 0; scan < demand_count; ++scan) {
    const std::int64_t demand =
        (static_cast<std::int64_t>(blockIdx.x) + rotation + scan) %
        demand_count;
    unsigned long long state = atomicAdd(task_states + demand,0ull);
    if (state == kAvcFinishedTaskState) continue;
    const std::uint32_t step = static_cast<std::uint32_t>(state >> 32);
    const std::uint32_t cursor = static_cast<std::uint32_t>(state);
    const std::int64_t packet_count =
        demand_offsets[demand + 1] - demand_offsets[demand];
    const std::uint32_t step_count = static_cast<std::uint32_t>(
        packet_count * 2 * wave_count);
    if (step >= step_count) {
      if (atomicCAS(
              task_states + demand,state,kAvcFinishedTaskState) == state) {
        atomicAdd(finished_demand_count,1);
      }
      continue;
    }
    const std::int64_t phase_wave = step % (2 * wave_count);
    const int phase = phase_wave >= wave_count ? 1 : 0;
    const std::int64_t wave = phase_wave % wave_count;
    const std::int64_t packet_depth = step / (2 * wave_count);
    const std::int64_t packet = demand_offsets[demand] + packet_depth;
    const std::int64_t bucket = packet * wave_count + wave;
    const std::int64_t begin = wave_offsets[bucket];
    const std::int64_t terminal = wave_offsets[bucket + 1];
    const std::int64_t rows_per_tile =
        phase == 0 ? 1 : kAvcReconstructionWarps;
    const std::uint32_t tile_count = static_cast<std::uint32_t>(
        (terminal - begin + rows_per_tile - 1) / rows_per_tile);
    if (tile_count == 0) {
      avc_advance_reconstruction_task(
          task_states,task_completions,finished_demand_count,demand,step,0,
          step_count);
      continue;
    }
    if (cursor >= tile_count) continue;
    const unsigned long long claimed =
        avc_reconstruction_task_state(step,cursor + 1);
    if (atomicCAS(task_states + demand,state,claimed) != state) continue;
    shared->demand = demand;
    shared->step = step;
    shared->tile = cursor;
    shared->begin = begin;
    shared->terminal = terminal;
    shared->tile_count = static_cast<std::int32_t>(tile_count);
    shared->phase = phase;
    return true;
  }
  return false;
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
    unsigned long long* task_states,
    std::int32_t* task_completions,
    std::int32_t* finished_demand_count) {
  __shared__ AvcReconstructionShared shared;
  std::int64_t rotation = 0;
  while (atomicAdd(finished_demand_count,0) < demand_count) {
    if (threadIdx.x == 0) {
      shared.valid = avc_claim_reconstruction_task(
          demand_offsets,demand_count,wave_offsets,wave_count,task_states,
          task_completions,finished_demand_count,&shared,rotation) ? 1 : 0;
    }
    __syncthreads();
    if (shared.valid == 0) {
      if (threadIdx.x == 0) __nanosleep(64);
      __syncthreads();
      ++rotation;
      continue;
    }
    AvcSparseSampleStorage demand_storage = storage;
    demand_storage.status = demand_status + shared.demand;
    if (shared.phase == 0) {
      const std::int64_t row = wave_rows[shared.begin + shared.tile];
      avc_reconstruct_macroblock_samples(
          demand_storage,metadata,predictions,prediction_capacity,residuals,
          row,shared.references,shared.inter,shared.inter_windows,
          threadIdx.x >> 5,kAvcReconstructionWarps);
    } else {
      const std::int64_t item =
          shared.begin + shared.tile * kAvcReconstructionWarps +
          (threadIdx.x >> 5);
      if (item < shared.terminal) {
        avc_deblock_macroblock_samples(
            demand_storage,metadata,predictions,prediction_capacity,
            transforms,transform_capacity,wave_rows[item]);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      const int completed = atomicAdd(
          task_completions + shared.demand,1) + 1;
      if (completed == shared.tile_count) {
        __threadfence();
        const std::int64_t packet_count =
            demand_offsets[shared.demand + 1] -
            demand_offsets[shared.demand];
        avc_advance_reconstruction_task(
            task_states,task_completions,finished_demand_count,shared.demand,
            static_cast<std::uint32_t>(shared.step),
            static_cast<std::uint32_t>(shared.tile_count),
            static_cast<std::uint32_t>(packet_count * 2 * wave_count));
      }
    }
    __syncthreads();
    ++rotation;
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
    const at::Tensor& task_states,
    const at::Tensor& task_completions,
    const at::Tensor& finished_demand_count,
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
          demand_status.numel() == demand_offsets.numel() - 1 &&
      task_states.is_cuda() && task_states.scalar_type() == at::kLong &&
          task_states.numel() == demand_status.numel() &&
          task_completions.is_cuda() &&
          task_completions.scalar_type() == at::kInt &&
          task_completions.numel() == demand_status.numel() &&
          finished_demand_count.is_cuda() &&
          finished_demand_count.scalar_type() == at::kInt &&
          finished_demand_count.numel() == 1,
      "AVC sparse reconstruction scheduler must match demand capacity");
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
  C10_CUDA_CHECK(cudaMemsetAsync(
      task_states.data_ptr(),0,
      task_states.numel() * sizeof(std::int64_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      task_completions.data_ptr(),0,
      task_completions.numel() * sizeof(std::int32_t),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      finished_demand_count.data_ptr(),0,sizeof(std::int32_t),stream));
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
  auto* task_state_rows = reinterpret_cast<unsigned long long*>(
      task_states.data_ptr<std::int64_t>());
  auto* task_completion_rows = task_completions.data_ptr<std::int32_t>();
  auto* finished_demand_count_row =
      finished_demand_count.data_ptr<std::int32_t>();
  void* arguments[] = {
      &demand_offsets_pointer,&demand_count,&wave_offsets_pointer,
      &wave_rows_pointer,&wave_count,&storage,&metadata,
      &prediction_rows,&prediction_capacity,
      &transform_rows,&transform_capacity,&residual_rows,&demand_status_rows,
      &task_state_rows,&task_completion_rows,&finished_demand_count_row};
  C10_CUDA_CHECK(cudaLaunchKernel(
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
      "Tensor(c!) demand_status, Tensor(d!) task_states, "
      "Tensor(e!) task_completions, Tensor(f!) finished_demand_count, "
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
