#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_macroblock_residual_cuda.cuh"
#include "avc_query_child_moments_cuda.cuh"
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

constexpr int kAvcStreamingThreads = 256;
constexpr int kAvcStreamingWarps = kAvcStreamingThreads / 32;
constexpr int kAvcStreamingWorkerBlocks = 160;
constexpr int kAvcStreamingDemandLanes = 4;
constexpr int kAvcStreamingSampleSlots = 33;
constexpr int kAvcMomentChunksPerWave = 320;
constexpr std::uint64_t kStreamingControl = 1ull << 63;
constexpr std::uint64_t kStreamingDeblock = 1ull << 62;
constexpr std::uint64_t kStreamingMoment = 1ull << 61;
constexpr std::uint64_t kStreamingPayloadMask = 0xffffffffull;

struct AvcStreamingShared {
  AvcIntraReferenceSamples reference;
  AvcPreparedInterPrediction inter;
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
  std::int32_t residual[kAvcResidualSamples];
  std::int16_t residual_i16[kAvcResidualSamples];
  std::int64_t packet;
  std::int64_t begin;
  std::int64_t terminal;
  std::int64_t lane;
  std::int64_t demand;
  std::int64_t token_count;
  int width;
  int height;
  std::uint8_t token_kind;
};

__device__ inline std::int64_t streaming_control_token(std::int64_t lane) {
  return static_cast<std::int64_t>(
      kStreamingControl | static_cast<std::uint64_t>(lane));
}

__device__ inline std::int64_t streaming_work_token(
    std::int64_t lane,
    std::int64_t payload,
    std::uint64_t kind) {
  return static_cast<std::int64_t>(
      kind | (static_cast<std::uint64_t>(lane) << 32) |
      (static_cast<std::uint64_t>(payload) & kStreamingPayloadMask));
}

struct AvcStreamingReconstructionProgram {
  static constexpr int kWorkerBlocks = kAvcStreamingWorkerBlocks;
  static constexpr int kThreads = kAvcStreamingThreads;
  static constexpr int kCohortThreads = kAvcStreamingThreads;

  const std::int64_t* demand_begins;
  const std::int64_t* demand_terminals;
  const std::int64_t* active_demand_count;
  const std::int64_t* packet_moment_offsets;
  const std::int64_t* packet_moment_rows;
  const std::int32_t* frame_sample_slots;
  AvcSampleRingStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  const std::uint8_t* coefficient_positions;
  const std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
  AvcQueryChildMomentProgram moments;
  std::int64_t* next_demand;
  std::int64_t* lane_demands;
  std::int64_t* packet_depths;
  std::int64_t* waves;
  std::uint8_t* phases;
  std::int64_t* pending_tokens;
  std::int64_t* moment_cursors;
  std::int32_t* lane_status;

  __device__ inline void initialize_control() const {
    *next_demand = kAvcStreamingDemandLanes;
  }

  __device__ inline std::int64_t initial_row(std::int64_t lane) const {
    return streaming_control_token(lane);
  }

  __device__ inline void initialize(std::int64_t lane) const {
    lane_demands[lane] = lane < *active_demand_count ? lane : -1;
    packet_depths[lane] = 0;
    waves[lane] = 0;
    phases[lane] = 0;
    pending_tokens[lane] = 0;
    moment_cursors[lane] = 0;
    lane_status[lane] = 0;
  }

  __device__ inline void begin_next_demand(std::int64_t lane) const {
    const std::int64_t demand = atomicAdd(
        reinterpret_cast<unsigned long long*>(next_demand),1ull);
    lane_demands[lane] = demand < *active_demand_count ? demand : -1;
    packet_depths[lane] = 0;
    waves[lane] = 0;
    phases[lane] = 0;
    pending_tokens[lane] = 0;
    moment_cursors[lane] = 0;
    lane_status[lane] = 0;
  }

  __device__ inline bool operator()(
      std::int64_t token,
      DeviceTransitionQueue queue) const {
    __shared__ AvcStreamingShared shared;
    const std::uint64_t bits = static_cast<std::uint64_t>(token);
    if ((bits & kStreamingControl) != 0) {
      if (threadIdx.x == 0) {
        shared.lane = bits & kStreamingPayloadMask;
        shared.token_count = 0;
        shared.token_kind = 0;
        while (true) {
          shared.demand = lane_demands[shared.lane];
          if (shared.demand < 0) break;
          const std::int64_t begin = demand_begins[shared.demand];
          const std::int64_t terminal = demand_terminals[shared.demand];
          shared.packet = begin + packet_depths[shared.lane];
          if (shared.packet >= terminal) {
            begin_next_demand(shared.lane);
            continue;
          }
          shared.height = static_cast<int>(
              storage.image_sizes[shared.packet * 2] + 15) >> 4;
          shared.width = static_cast<int>(
              storage.image_sizes[shared.packet * 2 + 1] + 15) >> 4;
          const int wave_count =
              2 * (shared.height - 1) + shared.width;
          if (phases[shared.lane] < 2 && waves[shared.lane] >= wave_count) {
            ++phases[shared.lane];
            waves[shared.lane] = 0;
            if (phases[shared.lane] == 2) {
              moment_cursors[shared.lane] =
                  packet_moment_offsets[shared.packet];
            }
            continue;
          }
          if (phases[shared.lane] == 2) {
            shared.begin = moment_cursors[shared.lane];
            const std::int64_t packet_terminal =
                packet_moment_offsets[shared.packet + 1];
            if (shared.begin >= packet_terminal) {
              phases[shared.lane] = 0;
              waves[shared.lane] = 0;
              ++packet_depths[shared.lane];
              continue;
            }
            shared.terminal = shared.begin +
                kAvcMomentChunksPerWave * kAvcStreamingWarps;
            if (shared.terminal > packet_terminal) {
              shared.terminal = packet_terminal;
            }
            shared.token_count =
                (shared.terminal - shared.begin + kAvcStreamingWarps - 1) /
                kAvcStreamingWarps;
            pending_tokens[shared.lane] = shared.token_count;
            moment_cursors[shared.lane] = shared.terminal;
            shared.token_kind = 3;
            break;
          }
          const std::int64_t wave = waves[shared.lane];
          const std::int64_t first_row = max(
              std::int64_t{0},
              (wave - (shared.width - 1) + 1) / 2);
          const std::int64_t last_row = min(
              static_cast<std::int64_t>(shared.height - 1),wave / 2);
          shared.begin = first_row;
          shared.terminal = last_row + 1;
          shared.token_count = max(
              std::int64_t{0},shared.terminal - shared.begin);
          pending_tokens[shared.lane] = shared.token_count;
          shared.token_kind = phases[shared.lane] == 0 ? 1 : 2;
          if (waves[shared.lane] == 0 && phases[shared.lane] == 0) {
            const int slot = frame_sample_slots[shared.packet];
            if (slot < 0 || slot >= kAvcStreamingSampleSlots) {
              lane_status[shared.lane] = 31;
              shared.token_count = 0;
              break;
            }
          }
          if (shared.token_count != 0) break;
          ++waves[shared.lane];
        }
      }
      __syncthreads();
      if (shared.demand < 0 || shared.token_count == 0) return false;
      AvcSampleRingStorage lane_storage = storage;
      lane_storage.lane = static_cast<int>(shared.lane);
      lane_storage.status = lane_status + shared.lane;
      if (shared.token_kind == 1 && waves[shared.lane] == 0) {
        const int slot = frame_sample_slots[shared.packet];
        const std::int64_t slot_begin =
            (shared.lane * kAvcStreamingSampleSlots + slot) *
            storage.macroblocks_per_packet;
        for (std::int64_t address = threadIdx.x;
             address < storage.macroblocks_per_packet;
             address += blockDim.x) {
          lane_storage.states[slot_begin + address] = 0;
        }
        __syncthreads();
      }
      if (shared.token_kind == 3) {
        for (std::int64_t chunk = threadIdx.x;
             chunk < shared.token_count;
             chunk += blockDim.x) {
          device_transition_enqueue(
              queue,streaming_work_token(
                  shared.lane,shared.begin + chunk * kAvcStreamingWarps,
                  kStreamingMoment));
        }
      } else {
        for (std::int64_t row = shared.begin + threadIdx.x;
             row < shared.terminal;
             row += blockDim.x) {
          const std::int64_t address =
              row * shared.width + waves[shared.lane] - 2 * row;
          device_transition_enqueue(
              queue,streaming_work_token(
                  shared.lane,address,
                  shared.token_kind == 2 ? kStreamingDeblock : 0));
        }
      }
      return false;
    }

    const std::int64_t lane =
        static_cast<std::int64_t>((bits >> 32) & 0x1fffffffull);
    const std::int64_t payload = bits & kStreamingPayloadMask;
    const std::int64_t demand = lane_demands[lane];
    const std::int64_t packet =
        demand_begins[demand] + packet_depths[lane];
    AvcSampleRingStorage lane_storage = storage;
    lane_storage.lane = static_cast<int>(lane);
    lane_storage.status = lane_status + lane;
    if ((bits & kStreamingMoment) != 0) {
      const int warp = threadIdx.x >> 5;
      const int warp_lane = threadIdx.x & 31;
      const std::int64_t terminal = packet_moment_offsets[packet + 1];
      const std::int64_t ordered = payload + warp;
      if (ordered < terminal) {
        const std::int64_t contribution = packet_moment_rows[ordered];
        avc_accumulate_query_child_moment_warp(
            moments,lane_storage,contribution,warp_lane);
      }
    } else {
      const int address = static_cast<int>(payload);
      const std::int64_t row = avc_sample_storage_row(
          lane_storage,packet,address);
      if (row >= 0 && row < lane_storage.row_capacity) {
        if ((bits & kStreamingDeblock) == 0) {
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
              lane_storage,metadata,predictions,prediction_capacity,
              shared.residual_i16,packet,address,row,&shared.reference,
              &shared.inter,shared.inter_windows,threadIdx.x >> 5,
              kAvcStreamingWarps);
        } else if (threadIdx.x < 32) {
          avc_deblock_macroblock_samples_at(
              lane_storage,metadata,predictions,prediction_capacity,
              transforms,transform_capacity,packet,address,row);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(
            reinterpret_cast<unsigned long long*>(pending_tokens + lane),
            ~0ull) == 1ull) {
      if ((bits & kStreamingMoment) == 0) ++waves[lane];
      device_transition_enqueue(queue,streaming_control_token(lane));
    }
    return false;
  }
};

void reconstruct_avc_streaming_moments_cuda_out(
    const at::Tensor& demand_begins,
    const at::Tensor& demand_terminals,
    const at::Tensor& active_demand_count,
    const at::Tensor& packet_moment_offsets,
    const at::Tensor& packet_moment_rows,
    const at::Tensor& frame_sample_slots,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& topology,
    std::int64_t macroblocks_per_packet,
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
    const at::Tensor& query_document_ids,
    const at::Tensor& query_work_ids,
    const at::Tensor& query_cells,
    const at::Tensor& query_quadrants,
    const at::Tensor& query_bounds,
    const at::Tensor& contribution_query_ids,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& query_unique_keys,
    const at::Tensor& color_transform,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& child_sums,
    const at::Tensor& pixel_square_sums,
    const at::Tensor& pixel_counts,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    const at::Tensor& next_demand,
    const at::Tensor& lane_demands,
    const at::Tensor& packet_depths,
    const at::Tensor& waves,
    const at::Tensor& phases,
    const at::Tensor& pending_tokens,
    const at::Tensor& moment_cursors,
    const at::Tensor& lane_status) {
  TORCH_CHECK(
      demand_begins.is_cuda() && demand_begins.scalar_type() == at::kLong &&
          demand_terminals.is_cuda() &&
          demand_terminals.scalar_type() == at::kLong &&
          demand_terminals.numel() == demand_begins.numel() &&
          active_demand_count.is_cuda() &&
          active_demand_count.scalar_type() == at::kLong &&
          active_demand_count.numel() == 1,
      "streamed AVC reconstruction requires counted demand intervals");
  TORCH_CHECK(
      frame_sample_slots.is_cuda() &&
          frame_sample_slots.scalar_type() == at::kInt &&
          packet_moment_offsets.is_cuda() &&
          packet_moment_offsets.scalar_type() == at::kLong &&
          packet_moment_offsets.numel() == frame_sample_slots.numel() + 1 &&
          packet_moment_rows.is_cuda() &&
          packet_moment_rows.scalar_type() == at::kLong,
      "streamed AVC packet schedules have incompatible capacities");
  TORCH_CHECK(
      topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          macroblocks_per_packet > 0 && predictions.is_cuda() &&
          predictions.scalar_type() == at::kByte &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "streamed AVC syntax programs are invalid");
  TORCH_CHECK(
      sample_values.is_cuda() && sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == sample_values.size(0) &&
          sample_values.size(0) ==
              kAvcStreamingDemandLanes * kAvcStreamingSampleSlots *
                  macroblocks_per_packet,
      "streamed AVC sample ring has the wrong physical extent");
  TORCH_CHECK(
      lane_demands.numel() == kAvcStreamingDemandLanes &&
          packet_depths.numel() == kAvcStreamingDemandLanes &&
          waves.numel() == kAvcStreamingDemandLanes &&
          phases.numel() == kAvcStreamingDemandLanes &&
          pending_tokens.numel() == kAvcStreamingDemandLanes &&
          moment_cursors.numel() == kAvcStreamingDemandLanes &&
          lane_status.numel() == kAvcStreamingDemandLanes,
      "streamed AVC lane state disagrees with compiled lane geometry");
  const auto guard = c10::cuda::CUDAGuard(sample_values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const AvcSampleRingStorage storage{
      sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),
      sample_values.size(0),
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),lane_status.data_ptr<std::int32_t>(),
      frame_sample_slots.data_ptr<std::int32_t>(),kAvcStreamingSampleSlots,-1};
  const AvcSamplePredictionMetadata metadata{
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
  const AvcQueryChildMomentProgram moments{
      query_document_ids.data_ptr<std::int64_t>(),
      query_work_ids.data_ptr<std::int64_t>(),query_cells.data_ptr<std::int32_t>(),
      query_quadrants.data_ptr<std::int32_t>(),
      query_bounds.data_ptr<std::int32_t>(),query_work_ids.numel(),
      contribution_query_ids.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      query_unique_keys.data_ptr<std::int64_t>(),query_unique_keys.numel(),
      color_transform.data_ptr<float>(),child_sums.size(0),document_capacity,
      static_cast<int>(cells_per_brick),child_sums.data_ptr<float>(),
      pixel_square_sums.data_ptr<float>(),pixel_counts.data_ptr<std::int64_t>()};
  DeviceTransitionQueue transitions{
      transition_rows.data_ptr<std::int64_t>(),
      reinterpret_cast<unsigned long long*>(
          transition_sequence.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(transition_head.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(transition_tail.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_outstanding.data_ptr<std::int64_t>()),
      transition_rows.numel(),transition_complete.data_ptr<std::uint8_t>(),
      lane_status.data_ptr<std::int32_t>()};
  const AvcStreamingReconstructionProgram program{
      demand_begins.data_ptr<std::int64_t>(),
      demand_terminals.data_ptr<std::int64_t>(),
      active_demand_count.data_ptr<std::int64_t>(),
      packet_moment_offsets.data_ptr<std::int64_t>(),
      packet_moment_rows.data_ptr<std::int64_t>(),
      frame_sample_slots.data_ptr<std::int32_t>(),storage,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),coefficient_values.numel(),
      moments,next_demand.data_ptr<std::int64_t>(),
      lane_demands.data_ptr<std::int64_t>(),packet_depths.data_ptr<std::int64_t>(),
      waves.data_ptr<std::int64_t>(),phases.data_ptr<std::uint8_t>(),
      pending_tokens.data_ptr<std::int64_t>(),
      moment_cursors.data_ptr<std::int64_t>(),
      lane_status.data_ptr<std::int32_t>()};
  launch_device_transition_program(
      program,transitions,kAvcStreamingDemandLanes,stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_streaming_demand_lanes() {
  return kAvcStreamingDemandLanes;
}

std::int64_t avc_streaming_sample_slots() {
  return kAvcStreamingSampleSlots;
}

std::int64_t avc_streaming_transition_capacity(
    std::int64_t maximum_macroblock_height) {
  return kAvcStreamingDemandLanes *
      (maximum_macroblock_height > kAvcMomentChunksPerWave
           ? maximum_macroblock_height
           : kAvcMomentChunksPerWave) +
      kAvcStreamingDemandLanes;
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_streaming_demand_lanes() -> int");
  library.def("avc_streaming_sample_slots() -> int");
  library.def("avc_streaming_transition_capacity(int maximum_height) -> int");
  library.def(
      "reconstruct_avc_streaming_moments_out(Tensor demand_begins, "
      "Tensor demand_terminals, Tensor active_demand_count, "
      "Tensor packet_moment_offsets, Tensor packet_moment_rows, "
      "Tensor frame_sample_slots, Tensor packet_image_sizes, Tensor topology, "
      "int macroblocks_per_packet, Tensor predictions, Tensor transforms, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor slices, Tensor pictures, Tensor prediction_weights, "
      "Tensor prediction_weight_page_lengths, Tensor prediction_weight_page_next, "
      "Tensor metadata_nal_page_heads, Tensor slice_reference_ids, "
      "Tensor frame_poc, Tensor frame_long_term, Tensor query_document_ids, "
      "Tensor query_work_ids, Tensor query_cells, Tensor query_quadrants, "
      "Tensor query_bounds, Tensor contribution_query_ids, "
      "Tensor contribution_unique_rows, Tensor query_unique_keys, "
      "Tensor color_transform, int document_capacity, int cells_per_brick, "
      "Tensor(a!) child_sums, Tensor(b!) pixel_square_sums, "
      "Tensor(c!) pixel_counts, Tensor(d!) sample_values, "
      "Tensor(e!) sample_states, Tensor(f!) transition_rows, "
      "Tensor(g!) transition_sequence, Tensor(h!) transition_head, "
      "Tensor(i!) transition_tail, Tensor(j!) transition_outstanding, "
      "Tensor(k!) transition_complete, Tensor(l!) next_demand, "
      "Tensor(m!) lane_demands, Tensor(n!) packet_depths, Tensor(o!) waves, "
      "Tensor(p!) phases, Tensor(q!) pending_tokens, Tensor(r!) moment_cursors, "
      "Tensor(s!) lane_status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "reconstruct_avc_streaming_moments_out",
      &attn_demo::video::reconstruct_avc_streaming_moments_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_streaming_demand_lanes",
      &attn_demo::video::avc_streaming_demand_lanes);
  library.impl(
      "avc_streaming_sample_slots",
      &attn_demo::video::avc_streaming_sample_slots);
  library.impl(
      "avc_streaming_transition_capacity",
      &attn_demo::video::avc_streaming_transition_capacity);
}
