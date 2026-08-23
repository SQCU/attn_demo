#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_prediction_dependency_geometry_cuda.cuh"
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

struct AvcReconstructionShared {
  AvcPreparedMacroblockPrediction macroblock;
  AvcIntraReferenceSamples reference;
  AvcPreparedInterPrediction inter;
  std::uint8_t inter_windows[2 * kAvcInterReferenceWindowSamples];
};

struct AvcDependencyReadiness {
  AvcSparseSampleStorage storage;
  bool ready;

  __device__ inline void emit(
      std::int64_t packet,
      int row,
      int column,
      int requirement) {
    if (!ready) return;
    if (packet < 0 || packet >= storage.packet_capacity) {
      atomicCAS(storage.status,0,4);
      return;
    }
    const int image_height = storage.image_sizes[packet * 2];
    const int image_width = storage.image_sizes[packet * 2 + 1];
    const int macroblock_height = (image_height + 15) >> 4;
    const int macroblock_width = (image_width + 15) >> 4;
    if (row < 0 || row >= macroblock_height ||
        column < 0 || column >= macroblock_width) {
      return;
    }
    const std::int64_t unique = avc_sample_storage_row(
        storage,packet,row * macroblock_width + column);
    const int required_state =
        (requirement & kAvcDeblockedSamples) != 0 ? 2 : 1;
    ready = unique >= 0 && unique < storage.unique_capacity &&
        storage.states[unique] >= required_state;
  }
};

struct AvcSparseReconstructionProgram {
  static constexpr int kThreads = kAvcReconstructionThreads;
  static constexpr int kWorkerBlocks = 1;
  static constexpr int kCohortThreads = kAvcReconstructionThreads;

  const std::int64_t* ordered_unique_rows;
  AvcSparseSampleStorage storage;
  AvcSamplePredictionMetadata metadata;
  const AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  const AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  const std::int16_t* residuals;

  __device__ inline std::int64_t initial_row(std::int64_t slot) const {
    return (ordered_unique_rows[slot >> 1] << 1) | (slot & 1);
  }

  __device__ inline void initialize(std::int64_t) const {}
  __device__ inline void initialize_control() const {}

  __device__ inline bool predeblock_ready(
      std::int64_t packet,
      int address,
      const AvcMacroblockTopologyRow& macroblock) const {
    const int image_height = storage.image_sizes[packet * 2];
    const int image_width = storage.image_sizes[packet * 2 + 1];
    const int macroblock_width = (image_width + 15) >> 4;
    const int macroblock_y = address / macroblock_width;
    const int macroblock_x = address - macroblock_y * macroblock_width;
    AvcDependencyReadiness readiness{storage,true};
    const std::int64_t prediction_begin = macroblock.prediction_begin;
    const std::int64_t prediction_terminal =
        prediction_begin + macroblock.prediction_count;
    if (prediction_begin < 0 || prediction_terminal > prediction_capacity) {
      atomicCAS(storage.status,0,6);
      return true;
    }
    const auto* dependency_predictions =
        predictions + prediction_begin;
    if (macroblock.kind <= avc_mb_intra16 ||
        macroblock.kind == avc_mb_pcm) {
      emit_avc_intra_dependencies(
          macroblock,dependency_predictions,address,image_height,image_width,
          packet,&readiness);
    } else if (macroblock.nal < metadata.slice_capacity) {
      for (int item = 0; item < macroblock.prediction_count; ++item) {
        const AvcPredictionProgramRow prediction =
            dependency_predictions[item];
        for (int list = 0; list < 2; ++list) {
          if ((prediction.list_mask & (1 << list)) == 0) continue;
          const int reference = list == 0
              ? prediction.reference0 : prediction.reference1;
          if (reference < 0 || reference >= 32) continue;
          const std::int64_t reference_packet = metadata.slice_reference_ids[
              (static_cast<std::int64_t>(macroblock.nal) * 2 + list) * 32 +
              reference];
          emit_avc_inter_dependencies(
              prediction,list,reference_packet,macroblock_x,macroblock_y,
              image_height,image_width,&readiness);
        }
      }
    }
    return readiness.ready;
  }

  __device__ inline bool deblocked_ready(
      std::int64_t unique,
      std::int64_t packet,
      int address,
      const AvcMacroblockTopologyRow& macroblock) const {
    if (storage.states[unique] < 1 ||
        macroblock.nal >= metadata.slice_capacity) return false;
    const int image_height = storage.image_sizes[packet * 2];
    const int image_width = storage.image_sizes[packet * 2 + 1];
    const int macroblock_height = (image_height + 15) >> 4;
    const int macroblock_width = (image_width + 15) >> 4;
    const int macroblock_y = address / macroblock_width;
    const int macroblock_x = address - macroblock_y * macroblock_width;
    const int disable = static_cast<int>(
        metadata.slices[
            macroblock.nal * kAvcSliceHeaderWidth +
            slice_disable_deblocking_filter_idc]);
    AvcDependencyReadiness readiness{storage,true};
    emit_avc_deblocking_dependencies(
        macroblock,macroblock_y,macroblock_x,
        macroblock_height,macroblock_width,disable,packet,
        storage.topology,storage.topology_capacity,
        storage.macroblocks_per_packet,&readiness);
    constexpr int ordered_neighbors[2][2] = {{0,-1},{-1,0}};
    for (int neighbor = 0; neighbor < 2 && readiness.ready; ++neighbor) {
      const int row = macroblock_y + ordered_neighbors[neighbor][0];
      const int column = macroblock_x + ordered_neighbors[neighbor][1];
      if (row < 0 || column < 0) continue;
      const std::int64_t adjacent = avc_sample_storage_row(
          storage,packet,row * macroblock_width + column);
      if (adjacent >= 0 && adjacent < storage.unique_capacity &&
          (storage.requirements[adjacent] & kAvcDeblockedSamples) != 0) {
        readiness.ready = storage.states[adjacent] >= 2;
      }
    }
    return readiness.ready;
  }

  __device__ inline void operator()(
      std::int64_t task,
      DeviceTransitionQueue queue) const {
    __shared__ AvcReconstructionShared shared;
    __shared__ std::int64_t unique;
    __shared__ std::int64_t packet;
    __shared__ int address;
    __shared__ int action;
    if (threadIdx.x == 0) {
      unique = task >> 1;
      action = 0;
      if (unique < 0 || unique >= storage.unique_capacity) {
        atomicCAS(storage.status,0,4);
      } else {
        const int phase = static_cast<int>(task & 1);
        const int requirement = phase == 0
            ? kAvcPredeblockSamples : kAvcDeblockedSamples;
        if ((storage.requirements[unique] & requirement) != 0 &&
            storage.states[unique] < (phase == 0 ? 1 : 2)) {
          const std::int64_t key = storage.unique_keys[unique];
          packet = key >> 32;
          address = static_cast<int>(key & 0xffffffffll);
          const std::int64_t topology_row =
              packet * storage.macroblocks_per_packet + address;
          if (packet < 0 || packet >= storage.packet_capacity ||
              topology_row < 0 || topology_row >= storage.topology_capacity ||
              storage.topology[topology_row].valid == 0) {
            atomicCAS(storage.status,0,5);
          } else {
            const AvcMacroblockTopologyRow macroblock =
                storage.topology[topology_row];
            const bool ready = phase == 0
                ? predeblock_ready(packet,address,macroblock)
                : deblocked_ready(unique,packet,address,macroblock);
            action = ready ? phase + 2 : 1;
          }
        }
      }
    }
    __syncthreads();
    if (action == 1) {
      if (threadIdx.x == 0) device_transition_enqueue(queue,task);
      return;
    }
    if (action == 2) {
      avc_reconstruct_macroblock_samples_at(
          storage,metadata,predictions,prediction_capacity,
          residuals + unique * kAvcMacroblockSampleCount,
          packet,address,unique,&shared.macroblock,&shared.reference,
          &shared.inter,shared.inter_windows,
          threadIdx.x >> 5,kAvcReconstructionWarps);
    } else if (action == 3 && threadIdx.x < 32) {
      avc_deblock_macroblock_samples_at(
          storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,packet,address,unique);
    }
  }
};

void reconstruct_avc_sparse_samples_cuda_out(
    const at::Tensor& ordered_unique_rows,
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
    const at::Tensor& residuals,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& status,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    std::int64_t resident_worker_blocks) {
  TORCH_CHECK(
      ordered_unique_rows.is_cuda() &&
          ordered_unique_rows.scalar_type() == at::kLong &&
          unique_count.is_cuda() &&
          unique_count.scalar_type() == at::kLong && unique_count.numel() == 1,
      "AVC sparse reconstruction requires one counted task relation");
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
      ordered_unique_rows.numel() == unique_keys.numel() &&
          macroblocks_per_packet > 0 && resident_worker_blocks > 0,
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
          residuals.is_cuda() && residuals.scalar_type() == at::kShort &&
          residuals.sizes() == sample_values.sizes(),
      "AVC sparse reconstruction values must share one counted capacity");
  TORCH_CHECK(
      status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1 && transition_rows.is_cuda() &&
          transition_rows.scalar_type() == at::kLong &&
          transition_rows.numel() == 2 * unique_keys.numel() &&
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
      "AVC sparse reconstruction transition storage is invalid");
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
      status.data_ptr(),0,sizeof(std::int32_t),stream));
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
  AvcSparseReconstructionProgram reconstruction{
      ordered_unique_rows.data_ptr<std::int64_t>(),storage,metadata,
      prediction_rows,prediction_capacity,transform_rows,transform_capacity,
      residuals.data_ptr<std::int16_t>()};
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
      reconstruction,transitions,
      DeviceTransitionInitialCount{
          unique_count.data_ptr<std::int64_t>(),0,2},
      static_cast<int>(resident_worker_blocks),stream);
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
      execute_device_transition_program_kernel<AvcSparseReconstructionProgram>,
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
      "reconstruct_avc_sparse_samples_out(Tensor ordered_unique_rows, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) status, Tensor(d!) transition_rows, "
      "Tensor(e!) transition_sequence, Tensor(f!) transition_head, "
      "Tensor(g!) transition_tail, Tensor(h!) transition_outstanding, "
      "Tensor(i!) transition_complete, int resident_worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_sample_reconstruction_worker_blocks",
      &attn_demo::video::avc_sparse_sample_reconstruction_worker_blocks_cuda);
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
