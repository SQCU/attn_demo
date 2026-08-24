#include "avc_program_cuda.cuh"
#include "avc_sample_task_dependencies_cuda.cuh"
#include "avc_slice_headers.h"
#include "avc_sparse_demand_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <tuple>

namespace attn_demo::video {
namespace {

constexpr int kAvcDependencyPhaseCount = 3;
constexpr int kAvcInitialDependencyPhaseCount = 2;
constexpr int kAvcQueuedRequirementShift = 8;
constexpr int kAvcDependencyThreads = 256;

__device__ inline int avc_requirement_for_phase(int phase) {
  return phase == 0 ? kAvcPredeblockSamples
      : (phase == 1 ? kAvcFilterSamples : kAvcDeblockedSamples);
}

__device__ inline int avc_phase_for_requirement(int requirement) {
  return requirement == kAvcPredeblockSamples ? 0
      : (requirement == kAvcFilterSamples ? 1 : 2);
}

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
};

struct AvcDependencyFrontier {
  std::int64_t* rows;
  std::int64_t* count;
  std::int64_t capacity;
};

struct AvcDependencyClosureEmitter {
  AvcDependencyClosure closure;
  AvcSparseSampleStorage samples;
  AvcDependencyFrontier next;

  __device__ inline void emit(
      std::int64_t packet,
      int row,
      int column,
      int sample_requirement) {
    int address = 0;
    std::int64_t topology_row = 0;
    if (!avc_sample_dependency_address(
            samples,packet,row,column,&address,&topology_row)) return;
    bool inserted = false;
    const std::int64_t unique = avc_sparse_demand_insert(
        (packet << 32) | (address & 0xffffffffll),
        closure.hash_keys,closure.hash_rows,closure.hash_capacity,
        closure.unique_keys,closure.unique_program_rows,closure.unique_count,
        closure.unique_capacity,nullptr,closure.status,&inserted);
    if (unique < 0) return;
    if (inserted) closure.unique_program_rows[unique] = topology_row;
    const int prior = atomicOr(
        closure.unique_sample_requirements + unique,sample_requirement);
    if ((prior & sample_requirement) != 0) return;
    const int phase = avc_phase_for_requirement(sample_requirement);
    const int queued_requirement =
        sample_requirement << kAvcQueuedRequirementShift;
    const int queued = atomicOr(
        closure.processed_sample_requirements + unique,queued_requirement);
    if ((queued & queued_requirement) != 0) return;
    const std::int64_t position = atomicAdd(
        reinterpret_cast<unsigned long long*>(next.count),1ull);
    if (position >= next.capacity) {
      atomicMax(closure.status,4);
      return;
    }
    next.rows[position] = unique * kAvcDependencyPhaseCount + phase;
  }
};

struct AvcDependencyClosureProgram {
  AvcDependencyClosure closure;
  AvcSampleTaskDependencyView dependency_view;

  __device__ inline std::int64_t initial_task(std::int64_t slot) const {
    const std::int64_t unique = slot / kAvcInitialDependencyPhaseCount;
    const int initial_phase = static_cast<int>(
        slot - unique * kAvcInitialDependencyPhaseCount);
    return unique * kAvcDependencyPhaseCount +
        (initial_phase == 0 ? 0 : 2);
  }

  __device__ inline void initialize(std::int64_t slot) const {
    const std::int64_t task = initial_task(slot);
    const std::int64_t unique = task / kAvcDependencyPhaseCount;
    const int phase = static_cast<int>(task % kAvcDependencyPhaseCount);
    const int requirement = avc_requirement_for_phase(phase);
    atomicOr(
        closure.processed_sample_requirements + unique,
        requirement << kAvcQueuedRequirementShift);
  }

  __device__ inline void execute(
      std::int64_t task,
      AvcDependencyFrontier next) const {
    const std::int64_t unique = task / kAvcDependencyPhaseCount;
    const int phase = static_cast<int>(task % kAvcDependencyPhaseCount);
    if (unique < 0 || unique >= closure.unique_capacity) {
      atomicMax(closure.status,4);
      return;
    }
    const int requirement = avc_requirement_for_phase(phase);
    const int queued_requirement = requirement << kAvcQueuedRequirementShift;
    atomicAnd(
        closure.processed_sample_requirements + unique,~queued_requirement);
    if ((closure.unique_sample_requirements[unique] & requirement) == 0) {
      return;
    }
    const int processed = atomicOr(
        closure.processed_sample_requirements + unique,requirement);
    if ((processed & requirement) != 0) return;
    AvcDependencyClosureEmitter emitter{closure,dependency_view.samples,next};
    if (phase == 0) {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcReconstructPhase,dependency_view,&emitter);
    } else if (phase == 1) {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcFilterPhase,dependency_view,&emitter);
    } else {
      enumerate_avc_sample_task_dependencies(
          unique,kAvcFinalizePhase,dependency_view,&emitter);
    }
  }
};

__global__ void initialize_avc_dependency_frontier_kernel(
    AvcDependencyClosureProgram program,
    std::int64_t* rows,
    std::int64_t capacity,
    std::int64_t* current_count,
    std::int64_t* next_count,
    std::int64_t* outstanding,
    std::uint8_t* complete) {
  const std::int64_t initial_unique = min(
      *program.closure.unique_count,program.closure.unique_capacity);
  const std::int64_t initial_count = min(
      initial_unique * kAvcInitialDependencyPhaseCount,capacity);
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t slot = thread; slot < initial_count; slot += stride) {
    rows[slot] = program.initial_task(slot);
    program.initialize(slot);
  }
  if (thread == 0) {
    *current_count = initial_count;
    *next_count = 0;
    *outstanding = 0;
    *complete = initial_count == 0 ? 1 : 0;
  }
}

__global__ void close_avc_dependency_frontiers_kernel(
    AvcDependencyClosureProgram program,
    std::int64_t* first_rows,
    std::int64_t* second_rows,
    std::int64_t capacity,
    std::int64_t* current_count,
    std::int64_t* next_count,
    std::int64_t* outstanding,
    std::uint8_t* complete) {
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  bool first_is_current = true;
  while (true) {
    const std::int64_t count = *current_count;
    if (count <= 0) break;
    std::int64_t* current_rows =
        first_is_current ? first_rows : second_rows;
    std::int64_t* next_rows =
        first_is_current ? second_rows : first_rows;
    const std::int64_t thread =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const AvcDependencyFrontier next{next_rows,next_count,capacity};
    for (std::int64_t item = thread; item < count; item += stride) {
      program.execute(current_rows[item],next);
    }
    grid.sync();
    if (grid.thread_rank() == 0) {
      *current_count = min(*next_count,capacity);
      *next_count = 0;
    }
    first_is_current = !first_is_current;
    grid.sync();
  }
  if (grid.thread_rank() == 0) {
    *outstanding = 0;
    *complete = 1;
  }
}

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
          transition_rows.numel() ==
              unique_keys.numel() * kAvcDependencyPhaseCount &&
          transition_sequence.is_cuda() &&
          transition_sequence.scalar_type() == at::kLong &&
          transition_sequence.numel() == transition_rows.numel() &&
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
  AvcDependencyClosure closure{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_sample_requirements.data_ptr<std::int32_t>(),
      processed_sample_requirements.data_ptr<std::int32_t>(),
      unique_count.data_ptr<std::int64_t>(),capacity,
      status.data_ptr<std::int32_t>()};
  const auto* topology_rows =
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>());
  const auto* prediction_rows =
      reinterpret_cast<const AvcPredictionProgramRow*>(
          program_predictions.data_ptr<std::uint8_t>());
  const AvcSparseSampleStorage dependency_storage{
      closure.hash_keys,closure.hash_rows,closure.hash_capacity,
      closure.unique_keys,closure.unique_sample_requirements,
      closure.unique_capacity,nullptr,nullptr,
      topology_rows,topology_macroblocks.size(0),
      topology_macroblocks_per_packet,
      packet_image_sizes.data_ptr<std::int64_t>(),packet_image_sizes.size(0),
      closure.status};
  const AvcSamplePredictionMetadata dependency_metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),
      nullptr,0,nullptr,nullptr,nullptr,nullptr,
      slice_reference_ids.data_ptr<std::int64_t>(),nullptr,nullptr};
  const AvcDependencyClosureProgram program{
      closure,
      AvcSampleTaskDependencyView{
          dependency_storage,dependency_metadata,
          prediction_rows,program_predictions.size(0)}};
  std::int64_t frontier_capacity = transition_rows.numel();
  const int initialization_blocks = static_cast<int>(
      (frontier_capacity + kAvcDependencyThreads - 1) /
      kAvcDependencyThreads);
  initialize_avc_dependency_frontier_kernel<<<
      initialization_blocks,kAvcDependencyThreads,0,stream>>>(
      program,transition_rows.data_ptr<std::int64_t>(),frontier_capacity,
      transition_head.data_ptr<std::int64_t>(),
      transition_tail.data_ptr<std::int64_t>(),
      transition_outstanding.data_ptr<std::int64_t>(),
      transition_complete.data_ptr<std::uint8_t>());
  AvcDependencyClosureProgram launch_program = program;
  auto* first_rows = transition_rows.data_ptr<std::int64_t>();
  auto* second_rows = transition_sequence.data_ptr<std::int64_t>();
  auto* current_count = transition_head.data_ptr<std::int64_t>();
  auto* next_count = transition_tail.data_ptr<std::int64_t>();
  auto* outstanding = transition_outstanding.data_ptr<std::int64_t>();
  auto* complete = transition_complete.data_ptr<std::uint8_t>();
  void* arguments[] = {
      &launch_program,&first_rows,&second_rows,&frontier_capacity,
      &current_count,&next_count,&outstanding,&complete};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(close_avc_dependency_frontiers_kernel),
      dim3(static_cast<unsigned>(worker_blocks)),
      dim3(kAvcDependencyThreads),arguments,0,stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<std::int64_t,std::int64_t>
avc_prediction_dependency_compiled_properties_cuda(
    const at::Tensor& reference) {
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int blocks_per_multiprocessor = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,close_avc_dependency_frontiers_kernel,
      kAvcDependencyThreads,0));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(
      &properties,reference.get_device()));
  const int worker_blocks =
      blocks_per_multiprocessor * properties.multiProcessorCount;
  return {
      worker_blocks,
      static_cast<std::int64_t>(worker_blocks) * kAvcDependencyThreads};
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_prediction_dependency_compiled_properties(Tensor reference) "
      "-> (int, int)");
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
      "Tensor(n!) status, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_prediction_dependency_compiled_properties",
      &attn_demo::video::
          avc_prediction_dependency_compiled_properties_cuda);
  library.impl(
      "close_avc_prediction_dependencies_out",
      &attn_demo::video::close_avc_prediction_dependencies_cuda_out);
}
