#include "avc_moment_prediction_adjoint_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"
#include "device_transition_program.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcMomentTransitionThreads = 256;
constexpr int kAvcMomentTransitionRowsPerTask = 1;
constexpr int kAvcMomentTransitionColumnsPerTask = 32;

struct AvcMomentWorkRelation {
  std::int64_t* query_ids;
  std::int64_t* packet_ids;
  std::int32_t* bounds;
  std::int64_t* free_rows;
  std::int64_t* free_count;
  std::int64_t* active_count;
  std::int64_t* peak_count;
  std::int64_t capacity;
};

struct AvcMomentCorrectionRelation {
  std::int64_t* hash_keys;
  std::int64_t* hash_rows;
  std::int64_t hash_capacity;
  std::int64_t* unique_keys;
  std::int64_t* unique_program_rows;
  std::int32_t* unique_requirements;
  std::int32_t* processed_requirements;
  std::int64_t* unique_count;
  std::int64_t unique_capacity;
  std::int64_t* contribution_query_ids;
  std::int64_t* contribution_unique_rows;
  std::int32_t* contribution_bounds;
  std::int64_t* contribution_count;
  std::int64_t contribution_capacity;
};

__device__ inline std::int64_t acquire_avc_moment_work(
    AvcMomentWorkRelation work,
    std::int32_t* status) {
  const std::int64_t prior = atomicAdd(
      reinterpret_cast<unsigned long long*>(work.free_count),~0ull);
  if (prior <= 0 || prior > work.capacity) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(work.free_count),1ull);
    atomicCAS(status,0,51);
    return -1;
  }
  const std::int64_t row = work.free_rows[prior - 1];
  const std::int64_t active = atomicAdd(
      reinterpret_cast<unsigned long long*>(work.active_count),1ull) + 1;
  atomicMax(
      reinterpret_cast<unsigned long long*>(work.peak_count),
      static_cast<unsigned long long>(active));
  return row;
}

__device__ inline void release_avc_moment_work(
    AvcMomentWorkRelation work,
    std::int64_t row,
    std::int32_t* status) {
  const std::int64_t position = atomicAdd(
      reinterpret_cast<unsigned long long*>(work.free_count),1ull);
  if (position < 0 || position >= work.capacity) {
    atomicCAS(status,0,53);
    return;
  }
  work.free_rows[position] = row;
  atomicAdd(
      reinterpret_cast<unsigned long long*>(work.active_count),~0ull);
}

__device__ inline std::int64_t publish_avc_moment_work(
    AvcMomentWorkRelation work,
    std::int64_t current_row,
    int* reuse_claimed,
    std::int64_t query,
    std::int64_t packet,
    int y0,
    int x0,
    int y1,
    int x1,
    DeviceTransitionQueue queue) {
  const bool reuse = atomicCAS(reuse_claimed,0,1) == 0;
  const std::int64_t row = reuse
      ? current_row : acquire_avc_moment_work(work,queue.status);
  if (row < 0) return -1;
  work.query_ids[row] = query;
  work.packet_ids[row] = packet;
  work.bounds[row * 4] = y0;
  work.bounds[row * 4 + 1] = x0;
  work.bounds[row * 4 + 2] = y1;
  work.bounds[row * 4 + 3] = x1;
  device_transition_enqueue(queue,row);
  return row;
}

__device__ inline void append_avc_moment_correction(
    AvcMomentCorrectionRelation correction,
    std::int64_t query,
    std::int64_t packet,
    int address,
    std::int64_t topology_row,
    int y0,
    int x0,
    int y1,
    int x1,
    std::int32_t* status) {
  bool inserted = false;
  const std::int64_t unique = avc_sparse_demand_insert(
      (packet << 32) | (static_cast<std::int64_t>(address) & 0xffffffffll),
      correction.hash_keys,correction.hash_rows,correction.hash_capacity,
      correction.unique_keys,correction.unique_program_rows,
      correction.unique_count,correction.unique_capacity,nullptr,status,
      &inserted);
  if (unique < 0) return;
  atomicOr(correction.unique_requirements + unique,
           kAvcPredeblockSamples | kAvcDeblockedSamples);
  if (inserted) correction.unique_program_rows[unique] = topology_row;
  const std::int64_t contribution = atomicAdd(
      reinterpret_cast<unsigned long long*>(correction.contribution_count),
      1ull);
  if (contribution < 0 || contribution >= correction.contribution_capacity) {
    atomicCAS(status,0,52);
    return;
  }
  correction.contribution_query_ids[contribution] = query;
  correction.contribution_unique_rows[contribution] = unique;
  correction.contribution_bounds[contribution * 4] = y0;
  correction.contribution_bounds[contribution * 4 + 1] = x0;
  correction.contribution_bounds[contribution * 4 + 2] = y1;
  correction.contribution_bounds[contribution * 4 + 3] = x1;
}

struct AvcMomentTransitionProgram {
  static constexpr int kThreads = kAvcMomentTransitionThreads;
  static constexpr int kWorkerBlocks = 1;
  static constexpr int kCohortThreads = 32;

  const std::int64_t* query_documents;
  const std::int32_t* query_bounds;
  const std::uint8_t* query_valid;
  std::int64_t query_capacity;
  const std::int64_t* document_packet_ids;
  std::int64_t document_capacity;
  AvcMomentWorkRelation work;
  AvcMomentCorrectionRelation correction;
  AvcSparseSampleStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  std::int64_t* translated_count;

  __device__ inline std::int64_t initial_row(std::int64_t slot) const {
    return slot;
  }

  __device__ inline void initialize(std::int64_t slot) const {
    if (slot >= query_capacity) return;
    const std::int64_t document = query_documents[slot];
    work.query_ids[slot] = slot;
    work.packet_ids[slot] =
        document >= 0 && document < document_capacity
        ? document_packet_ids[document] : -1;
    for (int component = 0; component < 4; ++component) {
      work.bounds[slot * 4 + component] =
          query_bounds[slot * 4 + component];
    }
  }

  __device__ inline void initialize_control() const {
    *work.free_count = work.capacity - query_capacity;
    *work.active_count = query_capacity;
    *work.peak_count = query_capacity;
    *translated_count = 0;
  }

  __device__ inline void operator()(
      std::int64_t work_row,
      DeviceTransitionQueue queue) const {
    constexpr int kWarps = kThreads / 32;
    __shared__ int reuse_claims[kWarps];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    std::int64_t query = -1;
    std::int64_t packet = -1;
    int y0 = 0;
    int x0 = 0;
    int y1 = 0;
    int x1 = 0;
    int macroblock_y0 = 0;
    int macroblock_x0 = 0;
    int macroblock_rows = 0;
    int macroblock_columns = 0;
    int execute = 0;
    if (lane == 0) {
      execute = 0;
      reuse_claims[warp] = 0;
      if (work_row >= 0 && work_row < work.capacity) {
        query = work.query_ids[work_row];
        packet = work.packet_ids[work_row];
        y0 = work.bounds[work_row * 4];
        x0 = work.bounds[work_row * 4 + 1];
        y1 = work.bounds[work_row * 4 + 2];
        x1 = work.bounds[work_row * 4 + 3];
        if (query >= 0 && query < query_capacity && query_valid[query] != 0 &&
            packet >= 0 && packet < storage.packet_capacity &&
            y0 < y1 && x0 < x1) {
          macroblock_y0 = y0 >> 4;
          macroblock_x0 = x0 >> 4;
          macroblock_rows = ((y1 + 15) >> 4) - macroblock_y0;
          macroblock_columns = ((x1 + 15) >> 4) - macroblock_x0;
          execute = 1;
        }
      }
    }
    query = __shfl_sync(0xffffffffu,query,0);
    packet = __shfl_sync(0xffffffffu,packet,0);
    y0 = __shfl_sync(0xffffffffu,y0,0);
    x0 = __shfl_sync(0xffffffffu,x0,0);
    y1 = __shfl_sync(0xffffffffu,y1,0);
    x1 = __shfl_sync(0xffffffffu,x1,0);
    macroblock_y0 = __shfl_sync(0xffffffffu,macroblock_y0,0);
    macroblock_x0 = __shfl_sync(0xffffffffu,macroblock_x0,0);
    macroblock_rows = __shfl_sync(0xffffffffu,macroblock_rows,0);
    macroblock_columns = __shfl_sync(0xffffffffu,macroblock_columns,0);
    execute = __shfl_sync(0xffffffffu,execute,0);
    if (execute == 0 || *queue.status != 0) {
      if (lane == 0) {
        release_avc_moment_work(work,work_row,queue.status);
      }
      return;
    }
    if (macroblock_rows > kAvcMomentTransitionRowsPerTask ||
        macroblock_columns > kAvcMomentTransitionColumnsPerTask) {
      if (lane == 0) {
        if (macroblock_columns > kAvcMomentTransitionColumnsPerTask &&
            macroblock_columns >= macroblock_rows * 4) {
          const int split_column =
              (macroblock_x0 + macroblock_columns / 2) * 16;
          publish_avc_moment_work(
              work,work_row,reuse_claims + warp,
              query,packet,y0,x0,y1,split_column,queue);
          publish_avc_moment_work(
              work,work_row,reuse_claims + warp,
              query,packet,y0,split_column,y1,x1,queue);
        } else {
          const int split_row =
              (macroblock_y0 + macroblock_rows / 2) * 16;
          publish_avc_moment_work(
              work,work_row,reuse_claims + warp,
              query,packet,y0,x0,split_row,x1,queue);
          publish_avc_moment_work(
              work,work_row,reuse_claims + warp,
              query,packet,split_row,x0,y1,x1,queue);
        }
      }
      return;
    }
    const bool live = lane < macroblock_columns;
    const int macroblock_y = macroblock_y0;
    const int macroblock_x = macroblock_x0 + lane;
    const int image_width = static_cast<int>(
        storage.image_sizes[packet * 2 + 1]);
    const int macroblock_width = (image_width + 15) >> 4;
    const int address = macroblock_y * macroblock_width + macroblock_x;
    const std::int64_t topology_row =
        packet * storage.macroblocks_per_packet + address;
    int local_y0 = max(y0,macroblock_y * 16);
    int local_x0 = max(x0,macroblock_x * 16);
    int local_y1 = min(y1,macroblock_y * 16 + 16);
    int local_x1 = min(x1,macroblock_x * 16 + 16);
    AvcExactTranslation translation{-1,0,0,false};
    if (live && local_y0 < local_y1 && local_x0 < local_x1) {
      translation = avc_exact_translation_adjoint(
          storage,metadata,predictions,prediction_capacity,packet,address);
      if (translation.valid) {
        const int reference_height = static_cast<int>(
            storage.image_sizes[translation.reference_packet * 2]);
        const int reference_width = static_cast<int>(
            storage.image_sizes[translation.reference_packet * 2 + 1]);
        const int source_y0 = local_y0 + translation.delta_y;
        const int source_x0 = local_x0 + translation.delta_x;
        const int source_y1 = local_y1 + translation.delta_y;
        const int source_x1 = local_x1 + translation.delta_x;
        translation.valid = source_y0 >= 0 && source_x0 >= 0 &&
            source_y1 <= reference_height && source_x1 <= reference_width;
      }
    }
    if (live && !translation.valid) {
      append_avc_moment_correction(
          correction,query,packet,address,topology_row,
          local_y0,local_x0,local_y1,local_x1,queue.status);
    }
    const unsigned active = __ballot_sync(0xffffffffu,
        live && translation.valid);
    if ((active & (1u << lane)) != 0) {
    const std::int64_t prior_reference = __shfl_up_sync(
        active,translation.reference_packet,1);
    const int prior_delta_x = __shfl_up_sync(active,translation.delta_x,1);
    const int prior_delta_y = __shfl_up_sync(active,translation.delta_y,1);
    const bool boundary = lane == 0 ||
        (active & (1u << (lane - 1))) == 0 ||
        prior_reference != translation.reference_packet ||
        prior_delta_x != translation.delta_x ||
        prior_delta_y != translation.delta_y;
    const unsigned boundaries = __ballot_sync(active,boundary);
      if (boundary) {
        const unsigned later = lane == 31
            ? 0u : boundaries & (~0u << (lane + 1));
        const int terminal_lane = later == 0
            ? macroblock_columns : (__ffs(later) - 1);
        const int run_x0 = max(x0,(macroblock_x0 + lane) * 16);
        const int run_x1 = min(x1,(macroblock_x0 + terminal_lane) * 16);
        publish_avc_moment_work(
            work,work_row,reuse_claims + warp,
            query,translation.reference_packet,
            local_y0 + translation.delta_y,run_x0 + translation.delta_x,
            local_y1 + translation.delta_y,run_x1 + translation.delta_x,queue);
        atomicAdd(
            reinterpret_cast<unsigned long long*>(translated_count),1ull);
      }
    }
    __syncwarp();
    if (lane == 0 && reuse_claims[warp] == 0) {
      release_avc_moment_work(work,work_row,queue.status);
    }
  }
};

__global__ void initialize_avc_moment_transition_storage_kernel(
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int32_t* processed_requirements,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::int64_t* contribution_count,
    std::int64_t* work_free_rows,
    std::int64_t work_capacity,
    std::int64_t query_capacity,
    std::int64_t* work_free_count,
    std::int64_t* work_active_count,
    std::int64_t* work_peak_count,
    std::int64_t* translated_count,
    std::int32_t* status) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *unique_count = 0;
    *contribution_count = 0;
    *work_free_count = work_capacity - query_capacity;
    *work_active_count = query_capacity;
    *work_peak_count = query_capacity;
    *translated_count = 0;
    *status = 0;
  }
  if (row < hash_capacity) {
    hash_keys[row] = kAvcSparseDemandEmptyKey;
    hash_rows[row] = -1;
  }
  if (row < unique_capacity) {
    unique_keys[row] = kAvcSparseDemandEmptyKey;
    unique_program_rows[row] = -1;
    unique_requirements[row] = 0;
    processed_requirements[row] = 0;
  }
  if (row < work_capacity - query_capacity) {
    work_free_rows[row] = query_capacity + row;
  }
}

std::int64_t avc_moment_transition_worker_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC moment transition properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int blocks_per_multiprocessor = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,
      execute_device_transition_program_kernel<AvcMomentTransitionProgram>,
      kAvcMomentTransitionThreads,0));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties,reference.get_device()));
  return static_cast<std::int64_t>(blocks_per_multiprocessor) *
      properties.multiProcessorCount;
}

void compile_avc_moment_transitions_cuda_out(
    const at::Tensor& query_documents,
    const at::Tensor& query_bounds,
    const at::Tensor& query_valid,
    const at::Tensor& document_packet_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& topology,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& predictions,
    const at::Tensor& slices,
    const at::Tensor& pictures,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& work_query_ids,
    const at::Tensor& work_packet_ids,
    const at::Tensor& work_bounds,
    const at::Tensor& work_free_rows,
    const at::Tensor& work_free_count,
    const at::Tensor& work_active_count,
    const at::Tensor& work_peak_count,
    const at::Tensor& correction_hash_keys,
    const at::Tensor& correction_hash_rows,
    const at::Tensor& correction_unique_keys,
    const at::Tensor& correction_unique_program_rows,
    const at::Tensor& correction_unique_requirements,
    const at::Tensor& correction_processed_requirements,
    const at::Tensor& correction_unique_count,
    const at::Tensor& contribution_query_ids,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& contribution_bounds,
    const at::Tensor& contribution_count,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    const at::Tensor& translated_count,
    const at::Tensor& status,
    std::int64_t worker_blocks) {
  const std::int64_t query_capacity = query_documents.numel();
  TORCH_CHECK(
      query_documents.is_cuda() && query_documents.scalar_type() == at::kLong &&
          query_bounds.is_cuda() && query_bounds.scalar_type() == at::kInt &&
          query_bounds.dim() == 2 && query_bounds.size(0) == query_capacity &&
          query_bounds.size(1) == 4 && query_valid.is_cuda() &&
          query_valid.scalar_type() == at::kByte &&
          query_valid.numel() == query_capacity &&
          document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong,
      "AVC moment transition query operands are invalid");
  TORCH_CHECK(
      packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2 &&
          topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.dim() == 2 &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          predictions.dim() == 2 &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 && slices.size(1) == kAvcSliceHeaderWidth &&
          pictures.is_cuda() && pictures.scalar_type() == at::kLong &&
          pictures.dim() == 2 &&
          pictures.size(1) == kAvcPictureParameterWidth &&
          slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          macroblocks_per_packet > 0,
      "AVC moment transition syntax operands are invalid");
  const std::int64_t work_capacity = work_query_ids.numel();
  TORCH_CHECK(
      work_query_ids.is_cuda() && work_query_ids.scalar_type() == at::kLong &&
          work_packet_ids.is_cuda() &&
          work_packet_ids.scalar_type() == at::kLong &&
          work_packet_ids.numel() == work_capacity && work_bounds.is_cuda() &&
          work_bounds.scalar_type() == at::kInt && work_bounds.dim() == 2 &&
          work_bounds.size(0) == work_capacity && work_bounds.size(1) == 4 &&
          work_free_rows.is_cuda() &&
          work_free_rows.scalar_type() == at::kLong &&
          work_free_rows.numel() == work_capacity &&
          work_free_count.is_cuda() &&
          work_free_count.scalar_type() == at::kLong &&
          work_free_count.numel() == 1 && work_active_count.is_cuda() &&
          work_active_count.scalar_type() == at::kLong &&
          work_active_count.numel() == 1 && work_peak_count.is_cuda() &&
          work_peak_count.scalar_type() == at::kLong &&
          work_peak_count.numel() == 1 && work_capacity >= query_capacity,
      "AVC moment transition work storage is invalid");
  const std::int64_t unique_capacity = correction_unique_keys.numel();
  TORCH_CHECK(
      correction_hash_keys.is_cuda() &&
          correction_hash_keys.scalar_type() == at::kLong &&
          correction_hash_rows.is_cuda() &&
          correction_hash_rows.scalar_type() == at::kLong &&
          correction_hash_rows.numel() == correction_hash_keys.numel() &&
          (correction_hash_keys.numel() &
           (correction_hash_keys.numel() - 1)) == 0 &&
          correction_unique_keys.is_cuda() &&
          correction_unique_keys.scalar_type() == at::kLong &&
          correction_unique_program_rows.is_cuda() &&
          correction_unique_program_rows.scalar_type() == at::kLong &&
          correction_unique_program_rows.numel() == unique_capacity &&
          correction_unique_requirements.is_cuda() &&
          correction_unique_requirements.scalar_type() == at::kInt &&
          correction_unique_requirements.numel() == unique_capacity &&
          correction_processed_requirements.is_cuda() &&
          correction_processed_requirements.scalar_type() == at::kInt &&
          correction_processed_requirements.numel() == unique_capacity &&
          correction_unique_count.is_cuda() &&
          correction_unique_count.scalar_type() == at::kLong &&
          correction_unique_count.numel() == 1,
      "AVC moment correction identity storage is invalid");
  const std::int64_t contribution_capacity = contribution_query_ids.numel();
  TORCH_CHECK(
      contribution_query_ids.is_cuda() &&
          contribution_query_ids.scalar_type() == at::kLong &&
          contribution_unique_rows.is_cuda() &&
          contribution_unique_rows.scalar_type() == at::kLong &&
          contribution_unique_rows.numel() == contribution_capacity &&
          contribution_bounds.is_cuda() &&
          contribution_bounds.scalar_type() == at::kInt &&
          contribution_bounds.dim() == 2 &&
          contribution_bounds.size(0) == contribution_capacity &&
          contribution_bounds.size(1) == 4 && contribution_count.is_cuda() &&
          contribution_count.scalar_type() == at::kLong &&
          contribution_count.numel() == 1,
      "AVC moment correction contribution storage is invalid");
  TORCH_CHECK(
      transition_rows.is_cuda() && transition_rows.scalar_type() == at::kLong &&
          transition_rows.numel() == work_capacity &&
          transition_sequence.is_cuda() &&
          transition_sequence.scalar_type() == at::kLong &&
          transition_sequence.numel() == work_capacity &&
          transition_head.is_cuda() && transition_head.numel() == 1 &&
          transition_tail.is_cuda() && transition_tail.numel() == 1 &&
          transition_outstanding.is_cuda() &&
          transition_outstanding.numel() == 1 &&
          transition_complete.is_cuda() &&
          transition_complete.scalar_type() == at::kByte &&
          transition_complete.numel() == 1 && translated_count.is_cuda() &&
          translated_count.scalar_type() == at::kLong &&
          translated_count.numel() == 1 && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1 &&
          worker_blocks > 0,
      "AVC moment transition execution storage is invalid");
  const auto guard = c10::cuda::CUDAGuard(query_documents.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t initialize_capacity = std::max(
      std::max(correction_hash_keys.numel(),unique_capacity),work_capacity);
  initialize_avc_moment_transition_storage_kernel<<<
      static_cast<unsigned>((initialize_capacity + 255) / 256),256,0,stream>>>(
      correction_hash_keys.data_ptr<std::int64_t>(),
      correction_hash_rows.data_ptr<std::int64_t>(),
      correction_hash_keys.numel(),
      correction_unique_keys.data_ptr<std::int64_t>(),
      correction_unique_program_rows.data_ptr<std::int64_t>(),
      correction_unique_requirements.data_ptr<std::int32_t>(),
      correction_processed_requirements.data_ptr<std::int32_t>(),
      unique_capacity,correction_unique_count.data_ptr<std::int64_t>(),
      contribution_count.data_ptr<std::int64_t>(),
      work_free_rows.data_ptr<std::int64_t>(),work_capacity,query_capacity,
      work_free_count.data_ptr<std::int64_t>(),
      work_active_count.data_ptr<std::int64_t>(),
      work_peak_count.data_ptr<std::int64_t>(),
      translated_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  const AvcMomentWorkRelation work{
      work_query_ids.data_ptr<std::int64_t>(),
      work_packet_ids.data_ptr<std::int64_t>(),
      work_bounds.data_ptr<std::int32_t>(),
      work_free_rows.data_ptr<std::int64_t>(),
      work_free_count.data_ptr<std::int64_t>(),
      work_active_count.data_ptr<std::int64_t>(),
      work_peak_count.data_ptr<std::int64_t>(),work_capacity};
  const AvcMomentCorrectionRelation correction{
      correction_hash_keys.data_ptr<std::int64_t>(),
      correction_hash_rows.data_ptr<std::int64_t>(),
      correction_hash_keys.numel(),
      correction_unique_keys.data_ptr<std::int64_t>(),
      correction_unique_program_rows.data_ptr<std::int64_t>(),
      correction_unique_requirements.data_ptr<std::int32_t>(),
      correction_processed_requirements.data_ptr<std::int32_t>(),
      correction_unique_count.data_ptr<std::int64_t>(),unique_capacity,
      contribution_query_ids.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_bounds.data_ptr<std::int32_t>(),
      contribution_count.data_ptr<std::int64_t>(),contribution_capacity};
  const AvcSparseSampleStorage storage{
      correction.hash_keys,correction.hash_rows,correction.hash_capacity,
      correction.unique_keys,correction.unique_requirements,
      correction.unique_capacity,nullptr,nullptr,
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),status.data_ptr<std::int32_t>()};
  const AvcSamplePredictionMetadata metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      nullptr,nullptr,nullptr,nullptr,
      slice_reference_ids.data_ptr<std::int64_t>(),nullptr,nullptr};
  const AvcMomentTransitionProgram program{
      query_documents.data_ptr<std::int64_t>(),
      query_bounds.data_ptr<std::int32_t>(),
      query_valid.data_ptr<std::uint8_t>(),query_capacity,
      document_packet_ids.data_ptr<std::int64_t>(),
      document_packet_ids.numel(),work,correction,storage,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      translated_count.data_ptr<std::int64_t>()};
  DeviceTransitionQueue queue{
      transition_rows.data_ptr<std::int64_t>(),
      reinterpret_cast<unsigned long long*>(
          transition_sequence.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_head.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_tail.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_outstanding.data_ptr<std::int64_t>()),
      work_capacity,transition_complete.data_ptr<std::uint8_t>(),
      status.data_ptr<std::int32_t>()};
  launch_device_transition_program(
      program,queue,DeviceTransitionInitialCount{nullptr,query_capacity},
      static_cast<int>(worker_blocks),stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_moment_transition_worker_blocks(Tensor reference) -> int");
  library.def(
      "compile_avc_moment_transitions_out(Tensor query_documents, "
      "Tensor query_bounds, Tensor query_valid, Tensor document_packet_ids, "
      "Tensor packet_image_sizes, Tensor topology, "
      "int macroblocks_per_packet, Tensor predictions, Tensor slices, "
      "Tensor pictures, Tensor slice_reference_ids, "
      "Tensor(a!) work_query_ids, Tensor(b!) work_packet_ids, "
      "Tensor(c!) work_bounds, Tensor(d!) work_free_rows, "
      "Tensor(e!) work_free_count, Tensor(f!) work_active_count, "
      "Tensor(g!) work_peak_count, "
      "Tensor(h!) correction_hash_keys, Tensor(i!) correction_hash_rows, "
      "Tensor(j!) correction_unique_keys, "
      "Tensor(k!) correction_unique_program_rows, "
      "Tensor(l!) correction_unique_requirements, "
      "Tensor(m!) correction_processed_requirements, "
      "Tensor(n!) correction_unique_count, "
      "Tensor(o!) contribution_query_ids, "
      "Tensor(p!) contribution_unique_rows, "
      "Tensor(q!) contribution_bounds, Tensor(r!) contribution_count, "
      "Tensor(s!) transition_rows, Tensor(t!) transition_sequence, "
      "Tensor(u!) transition_head, Tensor(v!) transition_tail, "
      "Tensor(w!) transition_outstanding, Tensor(x!) transition_complete, "
      "Tensor(y!) translated_count, Tensor(z!) status, "
      "int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_moment_transitions_out",
      &attn_demo::video::compile_avc_moment_transitions_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_moment_transition_worker_blocks",
      &attn_demo::video::avc_moment_transition_worker_blocks_cuda);
}
