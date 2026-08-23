#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_macroblock_residual_cuda.cuh"
#include "avc_program_cuda.cuh"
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
constexpr std::uint64_t kAvcReconstructionControl = 1ull << 63;
constexpr std::uint64_t kAvcReconstructionDeblock = 1ull << 62;
constexpr std::uint64_t kAvcReconstructionRowMask = 0xffffffffull;

struct AvcReconstructionShared {
  AvcIntraReferenceSamples reference;
  AvcPreparedInterPrediction inter;
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
  std::int32_t residual[kAvcResidualSamples];
  std::int16_t residual_i16[kAvcResidualSamples];
};

__device__ inline std::int64_t avc_reconstruction_control_token(
    std::int64_t demand) {
  return static_cast<std::int64_t>(
      kAvcReconstructionControl | static_cast<std::uint64_t>(demand));
}

__device__ inline std::int64_t avc_reconstruction_work_token(
    std::int64_t demand,
    std::int64_t unique,
    bool deblock) {
  const std::uint64_t token =
      (deblock ? kAvcReconstructionDeblock : 0ull) |
      (static_cast<std::uint64_t>(demand) << 32) |
      (static_cast<std::uint64_t>(unique) & kAvcReconstructionRowMask);
  return static_cast<std::int64_t>(token);
}

__device__ inline std::int64_t avc_reconstruction_token_demand(
    std::int64_t token) {
  return static_cast<std::int64_t>(
      (static_cast<std::uint64_t>(token) >> 32) & 0x3fffffffull);
}

struct AvcReconstructionTransitionProgram {
  // One cohort reconstructs one macroblock. Keep enough independent cohorts
  // resident to occupy the SM120 preparation device while leaving headroom
  // for the packet producer and coefficient publisher streams.
  static constexpr int kWorkerBlocks = 160;
  static constexpr int kThreads = kAvcReconstructionThreads;
  static constexpr int kCohortThreads = kAvcReconstructionThreads;

  const std::int64_t* demand_begins;
  const std::int64_t* demand_terminals;
  const std::int64_t* wave_offsets;
  const std::int64_t* wave_rows;
  std::int64_t wave_count;
  AvcSparseSampleStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  const std::uint8_t* coefficient_positions;
  const std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
  std::int32_t* demand_status;
  std::int64_t* packet_depths;
  std::int64_t* waves;
  std::uint8_t* phases;
  std::int64_t* pending_rows;

  __device__ inline void initialize_control() const {}
  __device__ inline std::int64_t initial_row(std::int64_t demand) const {
    return avc_reconstruction_control_token(demand);
  }
  __device__ inline void initialize(std::int64_t demand) const {
    packet_depths[demand] = 0;
    waves[demand] = 0;
    phases[demand] = 0;
    pending_rows[demand] = 0;
    demand_status[demand] = 0;
  }

  __device__ inline bool operator()(
      std::int64_t token,
      DeviceTransitionQueue queue) const {
    __shared__ AvcReconstructionShared shared;
    __shared__ std::int64_t begin;
    __shared__ std::int64_t terminal;
    __shared__ std::int64_t demand;
    __shared__ std::uint8_t live;
    const std::uint64_t bits = static_cast<std::uint64_t>(token);
    if ((bits & kAvcReconstructionControl) != 0) {
      if (threadIdx.x == 0) {
        demand = bits & 0x7fffffffffffffffull;
        live = 0;
        while (demand_begins[demand] + packet_depths[demand] <
               demand_terminals[demand]) {
          const std::int64_t packet =
              demand_begins[demand] + packet_depths[demand];
          while (waves[demand] < wave_count) {
            const std::int64_t bucket =
                packet * wave_count + waves[demand];
            begin = wave_offsets[bucket];
            terminal = wave_offsets[bucket + 1];
            if (begin != terminal) {
              pending_rows[demand] = terminal - begin;
              live = 1;
              break;
            }
            ++waves[demand];
          }
          if (live != 0) break;
          if (phases[demand] == 0) {
            phases[demand] = 1;
            waves[demand] = 0;
          } else {
            phases[demand] = 0;
            waves[demand] = 0;
            ++packet_depths[demand];
          }
        }
      }
      __syncthreads();
      if (live != 0) {
        for (std::int64_t item = begin + threadIdx.x;
             item < terminal;
             item += blockDim.x) {
          device_transition_enqueue(
              queue,avc_reconstruction_work_token(
                  demand,wave_rows[item],phases[demand] != 0));
        }
      }
      return false;
    }

    const std::int64_t work_demand =
        avc_reconstruction_token_demand(token);
    const std::int64_t unique = bits & kAvcReconstructionRowMask;
    AvcSparseSampleStorage demand_storage = storage;
    demand_storage.status = demand_status + work_demand;
    const std::int64_t key = storage.unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    if ((bits & kAvcReconstructionDeblock) == 0) {
      const std::int64_t topology_row =
          packet * storage.macroblocks_per_packet + address;
      AvcMacroblockTopologyRow macroblock{};
      if (topology_row >= 0 && topology_row < storage.topology_capacity) {
        macroblock = storage.topology[topology_row];
      }
      avc_assemble_macroblock_residual(
          macroblock,transforms,transform_capacity,coefficient_positions,
          coefficient_values,coefficient_capacity,shared.residual);
      for (int sample = threadIdx.x;
           sample < kAvcResidualSamples;
           sample += blockDim.x) {
        const int value = shared.residual[sample];
        shared.residual_i16[sample] = static_cast<std::int16_t>(
            value < -255 ? -255 : value > 255 ? 255 : value);
      }
      __syncthreads();
      avc_reconstruct_macroblock_samples_at(
          demand_storage,metadata,predictions,prediction_capacity,
          shared.residual_i16,packet,address,unique,
          &shared.reference,&shared.inter,shared.inter_windows,
          threadIdx.x >> 5,kAvcReconstructionWarps);
    } else if (threadIdx.x < 32) {
      avc_deblock_macroblock_samples_at(
          demand_storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,packet,address,unique);
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(
            reinterpret_cast<unsigned long long*>(
                pending_rows + work_demand),
            ~0ull) == 1ull) {
      ++waves[work_demand];
      device_transition_enqueue(
          queue,avc_reconstruction_control_token(work_demand));
    }
    return false;
  }
};

void reconstruct_avc_sparse_samples_cuda_out(
    const at::Tensor& demand_begins,
    const at::Tensor& demand_terminals,
    const at::Tensor& active_demand_count,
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
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    const at::Tensor& packet_depths,
    const at::Tensor& waves,
    const at::Tensor& phases,
    const at::Tensor& pending_rows) {
  TORCH_CHECK(
      demand_begins.is_cuda() && demand_begins.scalar_type() == at::kLong &&
          demand_terminals.is_cuda() &&
          demand_terminals.scalar_type() == at::kLong &&
          demand_terminals.numel() == demand_begins.numel() &&
          demand_begins.numel() > 0 && active_demand_count.is_cuda() &&
          active_demand_count.scalar_type() == at::kLong &&
          active_demand_count.numel() == 1 && unique_count.is_cuda() &&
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
          macroblocks_per_packet > 0,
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
          demand_status.numel() == demand_begins.numel(),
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
  auto* prediction_rows = reinterpret_cast<const AvcPredictionProgramRow*>(
      predictions.data_ptr<std::uint8_t>());
  std::int64_t prediction_capacity = predictions.size(0);
  auto* transform_rows = reinterpret_cast<const AvcTransformProgramRow*>(
      transforms.data_ptr<std::uint8_t>());
  std::int64_t transform_capacity = transforms.size(0);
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
      demand_status.data_ptr<std::int32_t>()};
  const AvcReconstructionTransitionProgram reconstruction_program{
      demand_begins.data_ptr<std::int64_t>(),
      demand_terminals.data_ptr<std::int64_t>(),
      wave_offsets.data_ptr<std::int64_t>(),
      wave_rows.data_ptr<std::int64_t>(),wave_count,storage,metadata,
      prediction_rows,prediction_capacity,transform_rows,transform_capacity,
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),coefficient_values.numel(),
      demand_status.data_ptr<std::int32_t>(),
      packet_depths.data_ptr<std::int64_t>(),waves.data_ptr<std::int64_t>(),
      phases.data_ptr<std::uint8_t>(),pending_rows.data_ptr<std::int64_t>()};
  launch_device_transition_program(
      reconstruction_program,transitions,
      active_demand_count.data_ptr<std::int64_t>(),stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "reconstruct_avc_sparse_samples_out(Tensor demand_begins, "
      "Tensor demand_terminals, Tensor active_demand_count, "
      "Tensor unique_count, Tensor unique_keys, "
      "Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, Tensor wave_offsets, "
      "Tensor wave_rows, int wave_count, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor coefficient_positions, "
      "Tensor coefficient_values, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status, Tensor(d!) transition_rows, "
      "Tensor(e!) transition_sequence, Tensor(f!) transition_head, "
      "Tensor(g!) transition_tail, Tensor(h!) transition_outstanding, "
      "Tensor(i!) transition_complete, Tensor(j!) packet_depths, "
      "Tensor(k!) waves, Tensor(l!) phases, Tensor(m!) pending_rows) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
