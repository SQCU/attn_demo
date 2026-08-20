#include "avc_macroblock_deblocking_cuda.cuh"
#include "avc_macroblock_prediction_cuda.cuh"
#include "avc_program_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/block/block_radix_sort.cuh>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcReconstructionThreads = 256;
constexpr int kAvcReconstructionItemsPerThread = 16;
constexpr int kAvcReconstructionTileRows =
    kAvcReconstructionThreads * kAvcReconstructionItemsPerThread;
using AvcReconstructionSort = cub::BlockRadixSort<
    std::uint32_t,kAvcReconstructionThreads,
    kAvcReconstructionItemsPerThread,std::int32_t>;

union AvcReconstructionShared {
  typename AvcReconstructionSort::TempStorage sort;
  struct {
    std::uint32_t keys[kAvcReconstructionTileRows];
    std::int32_t rows[kAvcReconstructionTileRows];
    std::int32_t group_begin;
    std::int32_t group_end;
    AvcIntraReferenceSamples references[kAvcReconstructionThreads / 32];
  } values;
};

__device__ inline int avc_schedule_tile_count(
    const std::int64_t* tile_offsets,
    std::int64_t bucket,
    std::int64_t* begin) {
  const std::int64_t first = tile_offsets[bucket];
  const std::int64_t terminal = tile_offsets[bucket + 1];
  *begin = first;
  const std::int64_t count = terminal - first;
  return count < kAvcReconstructionTileRows
      ? static_cast<int>(count) : kAvcReconstructionTileRows;
}

__device__ inline int avc_sort_schedule_tile(
    const AvcSparseSampleStorage& storage,
    const std::int64_t* tile_offsets,
    const std::int64_t* tile_rows,
    std::int64_t bucket,
    bool prediction_order,
    AvcReconstructionShared* shared) {
  std::int64_t source_begin = 0;
  const int count = avc_schedule_tile_count(
      tile_offsets,bucket,&source_begin);
  if (tile_offsets[bucket + 1] - source_begin > kAvcReconstructionTileRows) {
    if (threadIdx.x == 0) atomicCAS(storage.status,0,9);
  }
  std::uint32_t keys[kAvcReconstructionItemsPerThread];
  std::int32_t rows[kAvcReconstructionItemsPerThread];
  for (int item = 0; item < kAvcReconstructionItemsPerThread; ++item) {
    const int index = threadIdx.x * kAvcReconstructionItemsPerThread + item;
    if (index < count) {
      const std::int64_t unique = tile_rows[source_begin + index];
      if (unique < 0 || unique > 0x7fffffffll) {
        atomicCAS(storage.status,0,10);
        rows[item] = -1;
        keys[item] = 0xffffffffu;
        continue;
      }
      rows[item] = static_cast<std::int32_t>(unique);
      const int address = static_cast<int>(
          storage.unique_keys[unique] & 0xffffffffll);
      if (prediction_order) {
        const std::int64_t packet = storage.unique_keys[unique] >> 32;
        const int image_width =
            static_cast<int>(storage.image_sizes[packet * 2 + 1]);
        const int macroblock_width = (image_width + 15) >> 4;
        const int y = address / macroblock_width;
        const int x = address - y * macroblock_width;
        keys[item] = (static_cast<std::uint32_t>(2 * y + x) << 12) |
            static_cast<std::uint32_t>(address & 4095);
      } else {
        keys[item] = static_cast<std::uint32_t>(address);
      }
    } else {
      keys[item] = 0xffffffffu;
      rows[item] = -1;
    }
  }
  AvcReconstructionSort(shared->sort).Sort(keys,rows);
  __syncthreads();
  for (int item = 0; item < kAvcReconstructionItemsPerThread; ++item) {
    const int index = threadIdx.x * kAvcReconstructionItemsPerThread + item;
    shared->values.keys[index] = keys[item];
    shared->values.rows[index] = rows[item];
  }
  __syncthreads();
  return count;
}

__device__ inline void avc_prepare_schedule_group(
    AvcReconstructionShared* shared,
    int count) {
  if (threadIdx.x == 0) {
    const std::uint32_t level =
        shared->values.keys[shared->values.group_begin] >> 12;
    int terminal = shared->values.group_begin + 1;
    while (terminal < count &&
           (shared->values.keys[terminal] >> 12) == level) {
      ++terminal;
    }
    shared->values.group_end = terminal;
  }
  __syncthreads();
}

__device__ inline void avc_advance_schedule_group(
    AvcReconstructionShared* shared) {
  __syncthreads();
  if (threadIdx.x == 0) {
    shared->values.group_begin = shared->values.group_end;
  }
  __syncthreads();
}

__global__ void reconstruct_avc_sparse_samples_kernel(
    const std::int64_t* demand_offsets,
    std::int64_t demand_count,
    const std::int64_t* tile_offsets,
    const std::int64_t* tile_rows,
    std::int64_t tile_count,
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::int32_t* residuals,
    std::int32_t* demand_status) {
  const std::int64_t demand = blockIdx.x;
  if (demand >= demand_count) return;
  __shared__ AvcReconstructionShared shared;
  storage.status = demand_status + demand;
  for (std::int64_t packet = demand_offsets[demand];
       packet < demand_offsets[demand + 1];
       ++packet) {
    for (std::int64_t tile = 0; tile < tile_count; ++tile) {
      const std::int64_t bucket = packet * tile_count + tile;
      const int count = avc_sort_schedule_tile(
          storage,tile_offsets,tile_rows,bucket,true,&shared);
      if (threadIdx.x == 0) {
        shared.values.group_begin = 0;
        shared.values.group_end = 0;
      }
      __syncthreads();
      while (shared.values.group_begin < count) {
        avc_prepare_schedule_group(&shared,count);
        const int warp = threadIdx.x >> 5;
        for (int item = shared.values.group_begin + warp;
             item < shared.values.group_end;
             item += kAvcReconstructionThreads / 32) {
          avc_reconstruct_macroblock_samples(
              storage,metadata,predictions,prediction_capacity,residuals,
              shared.values.rows[item],shared.values.references + warp);
        }
        avc_advance_schedule_group(&shared);
      }
    }
    for (std::int64_t tile = 0; tile < tile_count; ++tile) {
      const std::int64_t bucket = packet * tile_count + tile;
      const int count = avc_sort_schedule_tile(
          storage,tile_offsets,tile_rows,bucket,true,&shared);
      if (threadIdx.x == 0) {
        shared.values.group_begin = 0;
        shared.values.group_end = 0;
      }
      __syncthreads();
      while (shared.values.group_begin < count) {
        avc_prepare_schedule_group(&shared,count);
        const int warp = threadIdx.x >> 5;
        for (int item = shared.values.group_begin + warp;
             item < shared.values.group_end;
             item += kAvcReconstructionThreads / 32) {
          avc_deblock_macroblock_samples(
              storage,metadata,predictions,prediction_capacity,
              transforms,transform_capacity,shared.values.rows[item]);
        }
        avc_advance_schedule_group(&shared);
      }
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
    const at::Tensor& tile_offsets,
    const at::Tensor& tile_rows,
    std::int64_t tile_count,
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
    const at::Tensor& demand_status) {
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
      tile_offsets.is_cuda() && tile_offsets.scalar_type() == at::kLong &&
          tile_rows.is_cuda() && tile_rows.scalar_type() == at::kLong &&
          tile_rows.numel() == unique_keys.numel() && tile_count > 0 &&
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
          residuals.is_cuda() && residuals.scalar_type() == at::kInt &&
          residuals.sizes() == sample_values.sizes(),
      "AVC sparse reconstruction values must share one counted capacity");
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
  reconstruct_avc_sparse_samples_kernel<<<
      static_cast<unsigned>(demand_offsets.numel() - 1),
      kAvcReconstructionThreads,0,stream>>>(
      demand_offsets.data_ptr<std::int64_t>(),demand_offsets.numel() - 1,
      tile_offsets.data_ptr<std::int64_t>(),tile_rows.data_ptr<std::int64_t>(),
      tile_count,storage,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      residuals.data_ptr<std::int32_t>(),
      demand_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "reconstruct_avc_sparse_samples_out(Tensor demand_offsets, "
      "Tensor unique_count, Tensor unique_keys, Tensor unique_requirements, "
      "Tensor hash_keys, Tensor hash_rows, Tensor tile_offsets, "
      "Tensor tile_rows, int tile_count, int macroblocks_per_packet, "
      "Tensor image_sizes, Tensor topology, Tensor predictions, "
      "Tensor transforms, Tensor slices, Tensor pictures, "
      "Tensor prediction_weights, Tensor prediction_weight_page_lengths, "
      "Tensor prediction_weight_page_next, Tensor metadata_nal_page_heads, "
      "Tensor slice_reference_ids, Tensor frame_poc, Tensor frame_long_term, "
      "Tensor residuals, Tensor(a!) sample_values, Tensor(b!) sample_states, "
      "Tensor(c!) demand_status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "reconstruct_avc_sparse_samples_out",
      &attn_demo::video::reconstruct_avc_sparse_samples_cuda_out);
}
