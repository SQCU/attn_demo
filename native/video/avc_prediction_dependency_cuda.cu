#include "avc_program_cuda.cuh"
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

namespace attn_demo::video {
namespace {

constexpr int kAvcPredeblockSamples = 1;
constexpr int kAvcDeblockedSamples = 2;
constexpr int kAvcQueuedRequirement = 1 << 8;

__device__ inline int avc_floor_divide4(int value) {
  return value >= 0 ? value >> 2 : -((-value + 3) >> 2);
}

struct AvcDependencyClosure {
  std::int64_t* hash_keys;
  std::int64_t* hash_rows;
  std::int64_t hash_capacity;
  std::int64_t* unique_keys;
  std::int64_t* unique_program_rows;
  std::int32_t* unique_sample_requirements;
  std::int32_t* processed_sample_requirements;
  std::int32_t* predeblock_depths;
  std::int32_t* deblocked_depths;
  std::int32_t* processed_predeblock_depths;
  std::int32_t* processed_deblocked_depths;
  std::int64_t* unique_count;
  std::int64_t unique_capacity;
  std::int64_t* inserted_count;
  std::int64_t* changed_count;
  std::int64_t* next_frontier_rows;
  std::int32_t* status;
  const AvcMacroblockTopologyRow* topology_macroblocks;
  std::int64_t topology_macroblock_capacity;
  std::int64_t topology_macroblocks_per_packet;
};

__device__ inline void insert_avc_macroblock_dependency(
    std::int64_t packet,
    int row,
    int column,
    int macroblock_height,
    int macroblock_width,
    int sample_requirement,
    int predeblock_depth,
    int deblocked_depth,
    AvcDependencyClosure closure) {
  if (packet < 0 || row < 0 || row >= macroblock_height ||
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
      closure.unique_capacity,closure.inserted_count,closure.status,&inserted);
  if (unique < 0) return;
  const int prior = atomicOr(
      closure.unique_sample_requirements + unique,sample_requirement);
  bool changed = inserted ||
      (prior & sample_requirement) != sample_requirement;
  if ((sample_requirement & kAvcPredeblockSamples) != 0) {
    const int prior_depth = atomicMax(
        closure.predeblock_depths + unique,predeblock_depth);
    changed |= predeblock_depth > prior_depth;
  }
  if ((sample_requirement & kAvcDeblockedSamples) != 0) {
    const int prior_depth = atomicMax(
        closure.deblocked_depths + unique,deblocked_depth);
    changed |= deblocked_depth > prior_depth;
  }
  if (changed) {
    const int queued = atomicOr(
        closure.processed_sample_requirements + unique,
        kAvcQueuedRequirement);
    if ((queued & kAvcQueuedRequirement) == 0) {
      const std::int64_t frontier = atomicAdd(
          reinterpret_cast<unsigned long long*>(closure.changed_count),1ull);
      if (frontier < closure.unique_capacity) {
        closure.next_frontier_rows[frontier] = unique;
      } else {
        atomicExch(closure.status,6);
      }
    }
  }
  if (inserted) closure.unique_program_rows[unique] = topology_row;
}

__device__ inline void insert_avc_deblocking_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    int macroblock_y,
    int macroblock_x,
    int macroblock_height,
    int macroblock_width,
    int disable_deblocking_filter_idc,
    std::int64_t packet,
    int dependency_depth,
    AvcDependencyClosure closure) {
  if (disable_deblocking_filter_idc == 1) return;
  constexpr int offsets[4][2] = {{0,-1},{0,1},{-1,0},{1,0}};
  for (int neighbor = 0; neighbor < 4; ++neighbor) {
    const int row = macroblock_y + offsets[neighbor][0];
    const int column = macroblock_x + offsets[neighbor][1];
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      continue;
    }
    const std::int64_t address =
        static_cast<std::int64_t>(row) * macroblock_width + column;
    const std::int64_t topology_row =
        packet * closure.topology_macroblocks_per_packet + address;
    if (topology_row < 0 ||
        topology_row >= closure.topology_macroblock_capacity) {
      continue;
    }
    const AvcMacroblockTopologyRow adjacent =
        closure.topology_macroblocks[topology_row];
    if (adjacent.valid == 0 ||
        (disable_deblocking_filter_idc == 2 &&
         adjacent.nal != macroblock.nal)) {
      continue;
    }
    insert_avc_macroblock_dependency(
        packet,row,column,macroblock_height,macroblock_width,
        kAvcPredeblockSamples,dependency_depth,-1,closure);
  }
}

__device__ inline void insert_avc_intra_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    int address,
    int image_height,
    int image_width,
    std::int64_t packet,
    int dependency_depth,
    AvcDependencyClosure closure) {
  bool needs_left = false;
  bool needs_top = false;
  bool needs_top_left = false;
  bool needs_top_right = false;
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = predictions[item];
    const int mode = prediction.mode;
    const bool vertical = mode == 0;
    const bool horizontal = mode == 1;
    const bool dc = mode == 2;
    const bool diagonal_left = mode == 3 || mode == 7;
    const bool diagonal_right = mode == 4 || mode == 5 || mode == 6;
    const bool horizontal_up = mode == 8;
    needs_top |= prediction.y4 == 0 &&
        (vertical || dc || diagonal_left || diagonal_right);
    needs_left |= prediction.x4 == 0 &&
        (horizontal || dc || diagonal_right || horizontal_up);
    needs_top_left |= prediction.x4 == 0 && prediction.y4 == 0 &&
        diagonal_right;
    needs_top_right |= prediction.y4 == 0 &&
        prediction.x4 + prediction.width4 == 4 && diagonal_left;
  }
  const int chroma = macroblock.chroma_prediction_mode;
  needs_left |= chroma == 0 || chroma == 1 || chroma == 3;
  needs_top |= chroma == 0 || chroma == 2 || chroma == 3;
  needs_top_left |= chroma == 3;
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  const int y = address / macroblock_width;
  const int x = address - y * macroblock_width;
  if (needs_left) insert_avc_macroblock_dependency(
      packet,y,x - 1,macroblock_height,macroblock_width,
      kAvcPredeblockSamples,dependency_depth,-1,closure);
  if (needs_top) insert_avc_macroblock_dependency(
      packet,y - 1,x,macroblock_height,macroblock_width,
      kAvcPredeblockSamples,dependency_depth,-1,closure);
  if (needs_top_left) insert_avc_macroblock_dependency(
      packet,y - 1,x - 1,macroblock_height,macroblock_width,
      kAvcPredeblockSamples,dependency_depth,-1,closure);
  if (needs_top_right) insert_avc_macroblock_dependency(
      packet,y - 1,x + 1,macroblock_height,macroblock_width,
      kAvcPredeblockSamples,dependency_depth,-1,closure);
}

__device__ inline void insert_avc_inter_dependencies(
    const AvcPredictionProgramRow& prediction,
    int list,
    std::int64_t reference_packet,
    int macroblock_x,
    int macroblock_y,
    int image_height,
    int image_width,
    int dependency_depth,
    AvcDependencyClosure closure) {
  const int motion_x = list == 0 ? prediction.motion_x0 : prediction.motion_x1;
  const int motion_y = list == 0 ? prediction.motion_y0 : prediction.motion_y1;
  const int x0 = macroblock_x * 16 + prediction.x4 * 4;
  const int y0 = macroblock_y * 16 + prediction.y4 * 4;
  const int x1 = x0 + prediction.width4 * 4 - 1;
  const int y1 = y0 + prediction.height4 * 4 - 1;
  const int source_x0 = avc_floor_divide4(x0 * 4 + motion_x);
  const int source_y0 = avc_floor_divide4(y0 * 4 + motion_y);
  const int source_x1 = avc_floor_divide4(x1 * 4 + motion_x);
  const int source_y1 = avc_floor_divide4(y1 * 4 + motion_y);
  // The same relation serves luma's six-tap interpolation and chroma's
  // eighth-sample bilinear interpolation.  Chroma can cross a macroblock
  // boundary even when the luma quarter-sample fraction is zero, so closure
  // and the prepared reference cache share this conservative footprint.
  int left = source_x0 - 2;
  int top = source_y0 - 2;
  int right = source_x1 + 3;
  int bottom = source_y1 + 3;
  left = left < 0 ? 0 : (left >= image_width ? image_width - 1 : left);
  top = top < 0 ? 0 : (top >= image_height ? image_height - 1 : top);
  right = right < 0 ? 0 : (
      right >= image_width ? image_width - 1 : right);
  bottom = bottom < 0 ? 0 : (
      bottom >= image_height ? image_height - 1 : bottom);
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  for (int row = top >> 4; row <= (bottom >> 4); ++row) {
    for (int column = left >> 4; column <= (right >> 4); ++column) {
      insert_avc_macroblock_dependency(
          reference_packet,row,column,macroblock_height,macroblock_width,
          kAvcPredeblockSamples | kAvcDeblockedSamples,
          dependency_depth + 1,dependency_depth,closure);
    }
  }
}

__global__ void close_avc_prediction_dependencies_kernel(
    const AvcMacroblockTopologyRow* topology_macroblocks,
    std::int64_t topology_macroblock_capacity,
    const AvcPredictionProgramRow* program_predictions,
    std::int64_t program_prediction_capacity,
    const std::int64_t* slices,
    std::int64_t slice_capacity,
    std::int64_t topology_macroblocks_per_packet,
    const std::int64_t* slice_reference_ids,
    std::int64_t nal_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    AvcDependencyClosure closure,
    std::int64_t* frontier_rows,
    std::int64_t* next_frontier_rows,
    std::int64_t* frontier_size,
    std::int64_t* initial_unique_count,
    std::uint8_t* complete) {
  namespace cg = cooperative_groups;
  const cg::grid_group grid = cg::this_grid();
  const std::int64_t global_thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t global_stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  if (global_thread == 0) {
    *initial_unique_count = *closure.unique_count;
    *closure.inserted_count = 0;
    *closure.changed_count = 0;
    *frontier_size = 0;
    *complete = 0;
  }
  for (std::int64_t unique = global_thread;
       unique < closure.unique_capacity;
       unique += global_stride) {
    closure.predeblock_depths[unique] = -1;
    closure.deblocked_depths[unique] = -1;
    closure.processed_predeblock_depths[unique] = -1;
    closure.processed_deblocked_depths[unique] = -1;
  }
  grid.sync();
  for (std::int64_t unique = global_thread;
       unique < *closure.unique_count;
       unique += global_stride) {
    frontier_rows[unique] = unique;
    const int requirement = closure.unique_sample_requirements[unique];
    if ((requirement & kAvcPredeblockSamples) != 0) {
      closure.predeblock_depths[unique] = 0;
    }
    if ((requirement & kAvcDeblockedSamples) != 0) {
      closure.deblocked_depths[unique] = 0;
    }
    atomicOr(
        closure.processed_sample_requirements + unique,
        kAvcQueuedRequirement);
  }
  grid.sync();
  std::int64_t frontier_count = *initial_unique_count;
  while (true) {
    closure.next_frontier_rows = next_frontier_rows;
    for (std::int64_t frontier = global_thread;
         frontier < frontier_count;
         frontier += global_stride) {
      const std::int64_t unique = frontier_rows[frontier];
      atomicAnd(
          closure.processed_sample_requirements + unique,
          ~kAvcQueuedRequirement);
      const int requirement = closure.unique_sample_requirements[unique];
      atomicOr(closure.processed_sample_requirements + unique,requirement);
      const int predeblock_depth = closure.predeblock_depths[unique];
      const int deblocked_depth = closure.deblocked_depths[unique];
      const int prior_predeblock_depth = atomicMax(
          closure.processed_predeblock_depths + unique,predeblock_depth);
      const int prior_deblocked_depth = atomicMax(
          closure.processed_deblocked_depths + unique,deblocked_depth);
      const bool pending_predeblock =
          (requirement & kAvcPredeblockSamples) != 0 &&
          predeblock_depth > prior_predeblock_depth;
      const bool pending_deblocked =
          (requirement & kAvcDeblockedSamples) != 0 &&
          deblocked_depth > prior_deblocked_depth;
      if (!pending_predeblock && !pending_deblocked) continue;
      const std::int64_t key = closure.unique_keys[unique];
      const std::int64_t packet = key >> 32;
      const int address = static_cast<int>(key & 0xffffffffll);
      if (packet >= 0 && packet < packet_capacity) {
        const std::int64_t topology_row =
            packet * topology_macroblocks_per_packet + address;
        if (topology_row >= 0 && topology_row < topology_macroblock_capacity) {
          const AvcMacroblockTopologyRow macroblock =
              topology_macroblocks[topology_row];
          if (macroblock.valid == 0) continue;
          const int image_height = packet_image_sizes[packet * 2];
          const int image_width = packet_image_sizes[packet * 2 + 1];
          const int macroblock_width = (image_width + 15) >> 4;
          const int macroblock_height = (image_height + 15) >> 4;
          const int macroblock_y = address / macroblock_width;
          const int macroblock_x = address - macroblock_y * macroblock_width;
          const std::int64_t prediction_begin = macroblock.prediction_begin;
          if (pending_predeblock &&
              prediction_begin + macroblock.prediction_count <=
                  program_prediction_capacity) {
            const auto* predictions = program_predictions + prediction_begin;
            if (macroblock.kind <= avc_mb_intra16 ||
                macroblock.kind == avc_mb_pcm) {
              insert_avc_intra_dependencies(
                  macroblock,predictions,address,image_height,image_width,
                  packet,predeblock_depth + 1,closure);
            } else if (macroblock.nal < nal_capacity) {
              for (int item = 0; item < macroblock.prediction_count; ++item) {
                const AvcPredictionProgramRow prediction = predictions[item];
                for (int list = 0; list < 2; ++list) {
                  if ((prediction.list_mask & (1 << list)) == 0) continue;
                  const int reference = list == 0
                      ? prediction.reference0 : prediction.reference1;
                  if (reference < 0 || reference >= 32) continue;
                  const std::int64_t reference_packet = slice_reference_ids[
                      (static_cast<std::int64_t>(macroblock.nal) * 2 + list) *
                          32 + reference];
                  insert_avc_inter_dependencies(
                      prediction,list,reference_packet,
                      macroblock_x,macroblock_y,image_height,image_width,
                      predeblock_depth + 1,closure);
                }
              }
            }
          }
          if (pending_deblocked &&
              macroblock.nal < slice_capacity) {
            insert_avc_macroblock_dependency(
                packet,macroblock_y,macroblock_x,
                macroblock_height,macroblock_width,
                kAvcPredeblockSamples,deblocked_depth + 1,-1,closure);
            insert_avc_deblocking_dependencies(
                macroblock,macroblock_y,macroblock_x,
                macroblock_height,macroblock_width,
                static_cast<int>(
                    slices[macroblock.nal * kAvcSliceHeaderWidth +
                           slice_disable_deblocking_filter_idc]),
                packet,deblocked_depth + 1,closure);
          }
        }
      }
    }
    grid.sync();
    if (global_thread == 0) {
      const std::int64_t next_count = *closure.changed_count;
      *frontier_size = next_count;
      *complete = next_count == 0 ? 1 : 0;
      *closure.changed_count = 0;
    }
    grid.sync();
    if (*complete != 0) return;
    frontier_count = *frontier_size;
    std::int64_t* swap = frontier_rows;
    frontier_rows = next_frontier_rows;
    next_frontier_rows = swap;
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
    const at::Tensor& predeblock_depths,
    const at::Tensor& deblocked_depths,
    const at::Tensor& processed_predeblock_depths,
    const at::Tensor& processed_deblocked_depths,
    const at::Tensor& unique_count,
    const at::Tensor& frontier_rows,
    const at::Tensor& next_frontier_rows,
    const at::Tensor& frontier_size,
    const at::Tensor& initial_unique_count,
    const at::Tensor& inserted_count,
    const at::Tensor& changed_count,
    const at::Tensor& complete,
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
          predeblock_depths.is_cuda() &&
          predeblock_depths.scalar_type() == at::kInt &&
          deblocked_depths.is_cuda() &&
          deblocked_depths.scalar_type() == at::kInt &&
          processed_predeblock_depths.is_cuda() &&
          processed_predeblock_depths.scalar_type() == at::kInt &&
          processed_deblocked_depths.is_cuda() &&
          processed_deblocked_depths.scalar_type() == at::kInt &&
          predeblock_depths.numel() == unique_keys.numel() &&
          deblocked_depths.numel() == unique_keys.numel() &&
          processed_predeblock_depths.numel() == unique_keys.numel() &&
          processed_deblocked_depths.numel() == unique_keys.numel() &&
          frontier_rows.is_cuda() && frontier_rows.scalar_type() == at::kLong &&
          next_frontier_rows.is_cuda() &&
          next_frontier_rows.scalar_type() == at::kLong &&
          frontier_rows.numel() == unique_keys.numel() &&
          next_frontier_rows.numel() == unique_keys.numel(),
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
      predeblock_depths.data_ptr<std::int32_t>(),
      deblocked_depths.data_ptr<std::int32_t>(),
      processed_predeblock_depths.data_ptr<std::int32_t>(),
      processed_deblocked_depths.data_ptr<std::int32_t>(),
      unique_count.data_ptr<std::int64_t>(),capacity,
      inserted_count.data_ptr<std::int64_t>(),
      changed_count.data_ptr<std::int64_t>(),
      next_frontier_rows.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>(),topology_macroblock_rows,
      topology_macroblocks.size(0),
      topology_macroblocks_per_packet};
  std::int64_t topology_macroblock_count = topology_macroblocks.size(0);
  const auto* program_prediction_rows =
      reinterpret_cast<const AvcPredictionProgramRow*>(
          program_predictions.data_ptr<std::uint8_t>());
  std::int64_t program_prediction_count = program_predictions.size(0);
  const auto* slice_rows = slices.data_ptr<std::int64_t>();
  std::int64_t slice_capacity = slices.size(0);
  const auto* reference_ids = slice_reference_ids.data_ptr<std::int64_t>();
  std::int64_t nal_capacity = slice_reference_ids.size(0);
  const auto* image_sizes = packet_image_sizes.data_ptr<std::int64_t>();
  std::int64_t packet_capacity = packet_image_sizes.size(0);
  auto* initial = initial_unique_count.data_ptr<std::int64_t>();
  auto* complete_flag = complete.data_ptr<std::uint8_t>();
  auto* frontier = frontier_rows.data_ptr<std::int64_t>();
  auto* next_frontier = next_frontier_rows.data_ptr<std::int64_t>();
  auto* frontier_size_pointer = frontier_size.data_ptr<std::int64_t>();
  void* arguments[] = {
      &topology_macroblock_rows,&topology_macroblock_count,
      &program_prediction_rows,&program_prediction_count,
      &slice_rows,&slice_capacity,
      &topology_macroblocks_per_packet,&reference_ids,&nal_capacity,
      &image_sizes,&packet_capacity,&closure,
      &frontier,&next_frontier,&frontier_size_pointer,&initial,&complete_flag};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(close_avc_prediction_dependencies_kernel),
      dim3(static_cast<unsigned>(worker_blocks)),dim3(256),arguments,0,stream));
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
      "Tensor(f!) processed_sample_requirements, "
      "Tensor(g!) predeblock_depths, Tensor(h!) deblocked_depths, "
      "Tensor(i!) processed_predeblock_depths, "
      "Tensor(j!) processed_deblocked_depths, Tensor(k!) unique_count, "
      "Tensor(l!) frontier_rows, Tensor(m!) next_frontier_rows, "
      "Tensor(n!) frontier_size, Tensor(o!) initial_unique_count, "
      "Tensor(p!) inserted_count, Tensor(q!) changed_count, "
      "Tensor(r!) complete, Tensor(s!) status, "
      "int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "close_avc_prediction_dependencies_out",
      &attn_demo::video::close_avc_prediction_dependencies_cuda_out);
}
