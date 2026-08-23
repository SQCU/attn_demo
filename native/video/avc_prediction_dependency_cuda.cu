#include "avc_program_cuda.cuh"
#include "avc_sample_task_dependencies_cuda.cuh"
#include "avc_slice_headers.h"
#include "avc_sparse_demand_cuda.cuh"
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

constexpr int kAvcQueuedRequirement = 1 << 8;

struct AvcDependencyClosure {
  std::int64_t* hash_keys;
  std::int64_t* hash_rows;
  std::int64_t hash_capacity;
  std::int64_t* unique_keys;
  std::int64_t* unique_program_rows;
  std::int32_t* unique_sample_requirements;
  std::int32_t* processed_sample_requirements;
  std::int64_t* unique_count;
  std::int64_t unique_capacity;
  std::int32_t* status;
  const AvcMacroblockTopologyRow* topology_macroblocks;
  std::int64_t topology_macroblock_capacity;
  std::int64_t topology_macroblocks_per_packet;
  const std::int64_t* packet_image_sizes;
  std::int64_t packet_capacity;
};

struct AvcDependencyClosureEmitter {
  AvcDependencyClosure closure;
  DeviceTransitionQueue queue;

  __device__ inline void emit(
      std::int64_t packet,
      int row,
      int column,
      int sample_requirement) {
    if (packet < 0 || packet >= closure.packet_capacity) return;
    const int macroblock_height =
        (closure.packet_image_sizes[packet * 2] + 15) >> 4;
    const int macroblock_width =
        (closure.packet_image_sizes[packet * 2 + 1] + 15) >> 4;
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      return;
    }
    const std::int64_t address =
        static_cast<std::int64_t>(row) * macroblock_width + column;
    const std::int64_t topology_row =
        packet * closure.topology_macroblocks_per_packet + address;
    if (topology_row < 0 ||
        topology_row >= closure.topology_macroblock_capacity) {
      atomicExch(closure.status,5);
      return;
    }
    if (closure.topology_macroblocks[topology_row].valid == 0) return;
    bool inserted = false;
    const std::int64_t unique = avc_sparse_demand_insert(
        (packet << 32) | (address & 0xffffffffll),
        closure.hash_keys,closure.hash_rows,closure.hash_capacity,
        closure.unique_keys,closure.unique_program_rows,closure.unique_count,
        closure.unique_capacity,nullptr,closure.status,
        &inserted);
    if (unique < 0) return;
    const int prior = atomicOr(
        closure.unique_sample_requirements + unique,sample_requirement);
    const bool changed = inserted ||
        (prior & sample_requirement) != sample_requirement;
    if (changed) {
      const int queued = atomicOr(
          closure.processed_sample_requirements + unique,
          kAvcQueuedRequirement);
      if ((queued & kAvcQueuedRequirement) == 0) {
        device_transition_enqueue(queue,unique);
      }
    }
    if (inserted) closure.unique_program_rows[unique] = topology_row;
  }
};

struct AvcDependencyClosureProgram {
  static constexpr int kThreads = 256;
  static constexpr int kWorkerBlocks = 1;
  static constexpr int kCohortThreads = 1;

  AvcDependencyClosure closure;
  AvcSampleTaskDependencyView dependency_view;

  __device__ inline std::int64_t initial_row(std::int64_t slot) const {
    return slot;
  }

  __device__ inline void initialize(std::int64_t slot) const {
    atomicOr(
        closure.processed_sample_requirements + slot,
        kAvcQueuedRequirement);
  }

  __device__ inline void initialize_control() const {}

  __device__ inline bool operator()(
      std::int64_t unique,
      DeviceTransitionQueue queue) const {
    if (unique < 0 || unique >= closure.unique_capacity) {
      atomicMax(closure.status,4);
      return false;
    }
    atomicAnd(
        closure.processed_sample_requirements + unique,
        ~kAvcQueuedRequirement);
    const int requirement = closure.unique_sample_requirements[unique];
    const int processed = atomicOr(
        closure.processed_sample_requirements + unique,requirement);
    const int pending = requirement & ~processed;
    AvcDependencyClosureEmitter emitter{closure,queue};
    if ((pending & kAvcPredeblockSamples) != 0) {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcReconstructPhase,dependency_view,&emitter);
    }
    if ((pending & kAvcFilterSamples) != 0) {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcFilterPhase,dependency_view,&emitter);
    }
    if ((pending & kAvcDeblockedSamples) != 0) {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcFinalizePhase,dependency_view,&emitter);
    }
    return false;
  }
};

void close_avc_prediction_dependencies_cuda_out(
    const at::Tensor& topology_macroblocks,
    const at::Tensor& program_predictions,
    const at::Tensor& slices,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_sample_requirements,
    const at::Tensor& processed_sample_requirements,
    const at::Tensor& unique_count,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    const at::Tensor& status,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      topology_macroblocks.is_cuda() &&
          topology_macroblocks.scalar_type() == at::kByte &&
          topology_macroblocks.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          program_predictions.is_cuda() &&
          program_predictions.scalar_type() == at::kByte &&
          program_predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 && slices.size(1) == kAvcSliceHeaderWidth,
      "AVC dependency closure requires compact direct-address topology");
  TORCH_CHECK(
      slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          slice_reference_ids.size(1) == 2 &&
          slice_reference_ids.size(2) == 32 &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2,
      "AVC dependency geometry/reference operands are invalid");
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel() &&
          (hash_keys.numel() & (hash_keys.numel() - 1)) == 0 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong &&
          unique_program_rows.numel() == unique_keys.numel() &&
          unique_sample_requirements.is_cuda() &&
          unique_sample_requirements.scalar_type() == at::kInt &&
          processed_sample_requirements.is_cuda() &&
          processed_sample_requirements.scalar_type() == at::kInt &&
          unique_sample_requirements.numel() == unique_keys.numel() &&
          processed_sample_requirements.numel() == unique_keys.numel() &&
          transition_rows.is_cuda() &&
          transition_rows.scalar_type() == at::kLong &&
          transition_rows.numel() == unique_keys.numel() &&
          transition_sequence.is_cuda() &&
          transition_sequence.scalar_type() == at::kLong &&
          transition_sequence.numel() == unique_keys.numel() &&
          transition_head.is_cuda() && transition_head.numel() == 1 &&
          transition_tail.is_cuda() && transition_tail.numel() == 1 &&
          transition_outstanding.is_cuda() &&
          transition_outstanding.numel() == 1 &&
          transition_complete.is_cuda() &&
          transition_complete.scalar_type() == at::kByte &&
          transition_complete.numel() == 1,
      "AVC dependency closure requires one counted sparse-key relation");
  const auto guard = c10::cuda::CUDAGuard(topology_macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t capacity = unique_keys.numel();
  const auto* topology_macroblock_rows =
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>());
  AvcDependencyClosure closure{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),
      processed_sample_requirements.data_ptr<std::int32_t>(),
      unique_count.data_ptr<std::int64_t>(),capacity,
      status.data_ptr<std::int32_t>(),topology_macroblock_rows,
      topology_macroblocks.size(0),
      topology_macroblocks_per_packet,
      packet_image_sizes.data_ptr<std::int64_t>(),packet_image_sizes.size(0)};
  std::int64_t topology_macroblock_count = topology_macroblocks.size(0);
  const auto* program_prediction_rows =
      reinterpret_cast<const AvcPredictionProgramRow*>(
          program_predictions.data_ptr<std::uint8_t>());
  std::int64_t program_prediction_count = program_predictions.size(0);
  const auto* slice_rows = slices.data_ptr<std::int64_t>();
  std::int64_t slice_capacity = slices.size(0);
  const auto* reference_ids = slice_reference_ids.data_ptr<std::int64_t>();
  const auto* image_sizes = packet_image_sizes.data_ptr<std::int64_t>();
  std::int64_t packet_capacity = packet_image_sizes.size(0);
  const AvcSparseSampleStorage dependency_storage{
      closure.hash_keys,closure.hash_rows,closure.hash_capacity,
      closure.unique_keys,closure.unique_sample_requirements,
      closure.unique_capacity,nullptr,nullptr,
      topology_macroblock_rows,topology_macroblock_count,
      topology_macroblocks_per_packet,image_sizes,packet_capacity,
      closure.status};
  const AvcSamplePredictionMetadata dependency_metadata{
      slice_rows,slice_capacity,nullptr,0,nullptr,nullptr,nullptr,nullptr,
      reference_ids,nullptr,nullptr};
  const AvcDependencyClosureProgram program{
      closure,
      AvcSampleTaskDependencyView{
          dependency_storage,dependency_metadata,
          program_prediction_rows,program_prediction_count}};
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
      program,transitions,
      DeviceTransitionInitialCount{
          unique_count.data_ptr<std::int64_t>(),0,1},
      static_cast<int>(worker_blocks),stream);
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "close_avc_prediction_dependencies_out(Tensor topology_macroblocks, "
      "Tensor program_predictions, Tensor slices, "
      "int topology_macroblocks_per_packet, "
      "Tensor slice_reference_ids, Tensor packet_image_sizes, "
      "Tensor(a!) hash_keys, Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, "
      "Tensor(e!) unique_sample_requirements, "
      "Tensor(f!) processed_sample_requirements, Tensor(g!) unique_count, "
      "Tensor(h!) transition_rows, Tensor(i!) transition_sequence, "
      "Tensor(j!) transition_head, Tensor(k!) transition_tail, "
      "Tensor(l!) transition_outstanding, Tensor(m!) transition_complete, "
      "Tensor(n!) status, "
      "int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "close_avc_prediction_dependencies_out",
      &attn_demo::video::close_avc_prediction_dependencies_cuda_out);
}
