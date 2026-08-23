#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_prediction_dependency_geometry_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace attn_demo::video {
namespace {

constexpr int kAvcDependencyGraphThreads = 256;

struct AvcSampleDependencyGraphStorage {
  AvcSparseSampleStorage samples;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  std::int64_t* predecessor_counts;
  std::int64_t* successor_offsets;
  std::int64_t* successor_cursors;
  std::int32_t* task_indegrees;
  std::int32_t* successors;
  std::int64_t successor_capacity;
  std::int64_t* edge_count;
  bool write;
};

struct AvcSampleDependencyGraphEmitter {
  AvcSampleDependencyGraphStorage graph;
  std::int64_t successor_task;

  __device__ inline void emit(
      std::int64_t packet,
      int row,
      int column,
      int requirement) {
    if (packet < 0 || packet >= graph.samples.packet_capacity) {
      atomicMax(graph.samples.status,30);
      return;
    }
    const int image_height = graph.samples.image_sizes[packet * 2];
    const int image_width = graph.samples.image_sizes[packet * 2 + 1];
    const int macroblock_height = (image_height + 15) >> 4;
    const int macroblock_width = (image_width + 15) >> 4;
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      return;
    }
    const std::int64_t predecessor_unique = avc_sample_storage_row(
        graph.samples,packet,row * macroblock_width + column);
    if (predecessor_unique < 0 ||
        predecessor_unique >= graph.samples.unique_capacity) {
      atomicMax(graph.samples.status,31);
      return;
    }
    const int predecessor_phase =
        (requirement & kAvcDeblockedSamples) != 0
            ? kAvcFinalizePhase
            : ((requirement & kAvcFilterSamples) != 0
                   ? kAvcFilterPhase
                   : kAvcReconstructPhase);
    const int required_bit = predecessor_phase == kAvcFinalizePhase
        ? kAvcDeblockedSamples
        : (predecessor_phase == kAvcFilterPhase
               ? kAvcFilterSamples
               : kAvcPredeblockSamples);
    if ((graph.samples.requirements[predecessor_unique] & required_bit) == 0) {
      atomicMax(graph.samples.status,32);
      return;
    }
    const std::int64_t predecessor_task =
        predecessor_unique * kAvcSampleTaskPhases + predecessor_phase;
    if (!graph.write) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(
              graph.predecessor_counts + predecessor_task),1ull);
      atomicAdd(graph.task_indegrees + successor_task,1);
      atomicAdd(
          reinterpret_cast<unsigned long long*>(graph.edge_count),1ull);
      return;
    }
    const std::int64_t local = atomicAdd(
        reinterpret_cast<unsigned long long*>(
            graph.successor_cursors + predecessor_task),1ull);
    const std::int64_t edge =
        graph.successor_offsets[predecessor_task] + local;
    if (edge < 0 || edge >= graph.successor_capacity) {
      return;
    }
    graph.successors[edge] = static_cast<std::int32_t>(successor_task);
  }
};

template <typename Emitter>
__device__ inline void enumerate_avc_sample_task_dependencies(
    std::int64_t unique,
    int phase,
    const AvcSampleDependencyGraphStorage& graph,
    Emitter* emitter) {
  const std::int64_t key = graph.samples.unique_keys[unique];
  const std::int64_t packet = key >> 32;
  const int address = static_cast<int>(key & 0xffffffffll);
  if (packet < 0 || packet >= graph.samples.packet_capacity) {
    atomicMax(graph.samples.status,34);
    return;
  }
  const int image_height = graph.samples.image_sizes[packet * 2];
  const int image_width = graph.samples.image_sizes[packet * 2 + 1];
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  const int macroblock_y = address / macroblock_width;
  const int macroblock_x = address - macroblock_y * macroblock_width;
  const std::int64_t topology_row =
      packet * graph.samples.macroblocks_per_packet + address;
  if (topology_row < 0 ||
      topology_row >= graph.samples.topology_capacity) {
    atomicMax(graph.samples.status,35);
    return;
  }
  const AvcMacroblockTopologyRow macroblock =
      graph.samples.topology[topology_row];
  if (macroblock.valid == 0) {
    atomicMax(graph.samples.status,36);
    return;
  }
  if (phase == kAvcFilterPhase || phase == kAvcFinalizePhase) {
    if (macroblock.nal >= graph.metadata.slice_capacity) {
      atomicMax(graph.samples.status,37);
      return;
    }
    const int disable = static_cast<int>(graph.metadata.slices[
        macroblock.nal * kAvcSliceHeaderWidth +
        slice_disable_deblocking_filter_idc]);
    if (phase == kAvcFilterPhase) {
      emit_avc_filter_dependencies(
          macroblock,macroblock_y,macroblock_x,
          macroblock_height,macroblock_width,disable,packet,
          graph.samples.topology,graph.samples.topology_capacity,
          graph.samples.macroblocks_per_packet,emitter);
    } else {
      emit_avc_finalization_dependencies(
          macroblock,macroblock_y,macroblock_x,
          macroblock_height,macroblock_width,disable,packet,
          graph.samples.topology,graph.samples.topology_capacity,
          graph.samples.macroblocks_per_packet,emitter);
    }
    return;
  }
  const std::int64_t prediction_begin = macroblock.prediction_begin;
  const std::int64_t prediction_terminal =
      prediction_begin + macroblock.prediction_count;
  if (prediction_terminal > graph.prediction_capacity) {
    atomicMax(graph.samples.status,38);
    return;
  }
  const auto* predictions = graph.predictions + prediction_begin;
  if (macroblock.kind <= avc_mb_intra16 || macroblock.kind == avc_mb_pcm) {
    emit_avc_intra_dependencies(
        macroblock,predictions,address,image_height,image_width,
        packet,emitter);
    return;
  }
  if (macroblock.nal >= graph.metadata.slice_capacity) {
    atomicMax(graph.samples.status,39);
    return;
  }
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = predictions[item];
    for (int list = 0; list < 2; ++list) {
      if ((prediction.list_mask & (1 << list)) == 0) continue;
      const int reference = list == 0
          ? prediction.reference0 : prediction.reference1;
      if (reference < 0 || reference >= 32) {
        atomicMax(graph.samples.status,40);
        continue;
      }
      const std::int64_t reference_packet =
          graph.metadata.slice_reference_ids[
              (static_cast<std::int64_t>(macroblock.nal) * 2 + list) * 32 +
              reference];
      emit_avc_inter_dependencies(
          prediction,list,reference_packet,macroblock_x,macroblock_y,
          image_height,image_width,emitter);
    }
  }
}

__global__ void initialize_avc_sample_dependency_graph_kernel(
    std::int64_t* predecessor_counts,
    std::int64_t* successor_cursors,
    std::int32_t* task_indegrees,
    std::int64_t task_capacity,
    std::int64_t* edge_count) {
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t task = thread; task < task_capacity; task += stride) {
    predecessor_counts[task] = 0;
    successor_cursors[task] = 0;
    task_indegrees[task] = 0;
  }
  if (thread == 0) {
    predecessor_counts[task_capacity] = 0;
    *edge_count = 0;
  }
}

__global__ void compile_avc_sample_dependency_graph_kernel(
    const std::int64_t* unique_count,
    AvcSampleDependencyGraphStorage graph) {
  const std::int64_t terminal = *unique_count < graph.samples.unique_capacity
      ? *unique_count : graph.samples.unique_capacity;
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t unique = thread; unique < terminal; unique += stride) {
    const int requirements = graph.samples.requirements[unique];
    for (int phase = 0; phase < kAvcSampleTaskPhases; ++phase) {
      const int bit = phase == kAvcReconstructPhase
          ? kAvcPredeblockSamples
          : (phase == kAvcFilterPhase
                 ? kAvcFilterSamples
                 : kAvcDeblockedSamples);
      if ((requirements & bit) == 0) continue;
      AvcSampleDependencyGraphEmitter emitter{
          graph,unique * kAvcSampleTaskPhases + phase};
      enumerate_avc_sample_task_dependencies(unique,phase,graph,&emitter);
    }
  }
}

std::size_t dependency_scan_workspace_bytes(
    std::int64_t count,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),count,stream);
  return bytes;
}

std::int64_t avc_sample_dependency_scan_workspace_bytes_cuda(
    const at::Tensor& counts) {
  const auto guard = c10::cuda::CUDAGuard(counts.device());
  return static_cast<std::int64_t>(dependency_scan_workspace_bytes(
      counts.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_sample_dependency_graph_cuda_out(
    const at::Tensor& unique_count,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_requirements,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& image_sizes,
    const at::Tensor& topology,
    const at::Tensor& predictions,
    const at::Tensor& slices,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& predecessor_counts,
    const at::Tensor& successor_offsets,
    const at::Tensor& successor_cursors,
    const at::Tensor& task_indegrees,
    const at::Tensor& successors,
    const at::Tensor& edge_count,
    const at::Tensor& scan_workspace,
    const at::Tensor& status) {
  const std::int64_t unique_capacity = unique_keys.numel();
  const std::int64_t task_capacity =
      kAvcSampleTaskPhases * unique_capacity;
  TORCH_CHECK(
      unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1 && unique_keys.is_cuda() &&
          unique_keys.scalar_type() == at::kLong &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_capacity,
      "AVC dependency graph requires one counted unique relation");
  TORCH_CHECK(
      predecessor_counts.is_cuda() &&
          predecessor_counts.scalar_type() == at::kLong &&
          predecessor_counts.numel() == task_capacity + 1 &&
          successor_offsets.is_cuda() &&
          successor_offsets.scalar_type() == at::kLong &&
          successor_offsets.numel() == task_capacity + 1 &&
          successor_cursors.is_cuda() &&
          successor_cursors.scalar_type() == at::kLong &&
          successor_cursors.numel() == task_capacity &&
          task_indegrees.is_cuda() &&
          task_indegrees.scalar_type() == at::kInt &&
          task_indegrees.numel() == task_capacity && successors.is_cuda() &&
          successors.scalar_type() == at::kInt && edge_count.is_cuda() &&
          edge_count.scalar_type() == at::kLong && edge_count.numel() == 1,
      "AVC dependency graph outputs have incompatible capacities");
  TORCH_CHECK(
      task_capacity <= std::numeric_limits<std::int32_t>::max() &&
          hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel() &&
          image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          topology.is_cuda() && topology.scalar_type() == at::kByte &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          scan_workspace.is_cuda() &&
          scan_workspace.scalar_type() == at::kByte && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC dependency graph operands are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(
      (task_capacity + kAvcDependencyGraphThreads - 1) /
      kAvcDependencyGraphThreads);
  initialize_avc_sample_dependency_graph_kernel<<<
      blocks,kAvcDependencyGraphThreads,0,stream>>>(
      predecessor_counts.data_ptr<std::int64_t>(),
      successor_cursors.data_ptr<std::int64_t>(),
      task_indegrees.data_ptr<std::int32_t>(),task_capacity,
      edge_count.data_ptr<std::int64_t>());
  AvcSparseSampleStorage samples{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_capacity,
      nullptr,nullptr,
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,image_sizes.data_ptr<std::int64_t>(),
      image_sizes.size(0),status.data_ptr<std::int32_t>()};
  AvcSamplePredictionMetadata metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),nullptr,0,nullptr,nullptr,
      nullptr,nullptr,slice_reference_ids.data_ptr<std::int64_t>(),nullptr,
      nullptr};
  AvcSampleDependencyGraphStorage graph{
      samples,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      predecessor_counts.data_ptr<std::int64_t>(),
      successor_offsets.data_ptr<std::int64_t>(),
      successor_cursors.data_ptr<std::int64_t>(),
      task_indegrees.data_ptr<std::int32_t>(),successors.data_ptr<std::int32_t>(),
      successors.numel(),edge_count.data_ptr<std::int64_t>(),false};
  compile_avc_sample_dependency_graph_kernel<<<
      blocks,kAvcDependencyGraphThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),graph);
  std::size_t scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,
      predecessor_counts.data_ptr<std::int64_t>(),
      successor_offsets.data_ptr<std::int64_t>(),
      predecessor_counts.numel(),stream);
  graph.write = true;
  compile_avc_sample_dependency_graph_kernel<<<
      blocks,kAvcDependencyGraphThreads,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),graph);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sample_dependency_scan_workspace_bytes(Tensor counts) -> int");
  library.def(
      "compile_avc_sample_dependency_graph_out(Tensor unique_count, "
      "Tensor unique_keys, Tensor unique_requirements, Tensor hash_keys, "
      "Tensor hash_rows, int macroblocks_per_packet, Tensor image_sizes, "
      "Tensor topology, Tensor predictions, Tensor slices, "
      "Tensor slice_reference_ids, Tensor(a!) predecessor_counts, "
      "Tensor(b!) successor_offsets, Tensor(c!) successor_cursors, "
      "Tensor(d!) task_indegrees, Tensor(e!) successors, "
      "Tensor(f!) edge_count, Tensor scan_workspace, Tensor(g!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sample_dependency_scan_workspace_bytes",
      &attn_demo::video::avc_sample_dependency_scan_workspace_bytes_cuda);
  library.impl(
      "compile_avc_sample_dependency_graph_out",
      &attn_demo::video::compile_avc_sample_dependency_graph_cuda_out);
}
