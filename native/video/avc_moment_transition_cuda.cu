#include "avc_moment_prediction_adjoint_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcMomentTransitionThreads = 256;
constexpr int kAvcMomentTransitionWarps =
    kAvcMomentTransitionThreads / 32;

__global__ void initialize_avc_moment_contribution_storage_kernel(
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int32_t* processed_requirements,
    std::int64_t unique_capacity,
    std::int64_t* unique_count,
    std::int64_t* raw_count,
    std::int64_t* contribution_count,
    std::int64_t* translated_count) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *unique_count = 0;
    *raw_count = 0;
    *contribution_count = 0;
    *translated_count = 0;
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
}

__global__ void map_avc_query_prediction_regions_kernel(
    const std::int64_t* query_documents,
    const std::int32_t* query_bounds,
    const std::uint8_t* query_valid,
    std::int64_t query_capacity,
    const std::int64_t* document_packet_ids,
    std::int64_t document_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    std::int64_t* mapped_packet_ids,
    std::int32_t* mapped_bounds,
    std::int64_t* query_lengths,
    std::int32_t* status) {
  const std::int64_t query = blockIdx.x;
  if (query >= query_capacity) return;
  __shared__ std::int64_t packet;
  __shared__ int bounds[4];
  __shared__ int active;
  __shared__ std::uint8_t warp_state[kAvcMomentTransitionWarps];
  __shared__ std::int64_t warp_reference[kAvcMomentTransitionWarps];
  __shared__ int warp_delta_x[kAvcMomentTransitionWarps];
  __shared__ int warp_delta_y[kAvcMomentTransitionWarps];
  if (threadIdx.x == 0) {
    const std::int64_t document = query_documents[query];
    bounds[0] = 0;
    bounds[1] = 0;
    bounds[2] = 0;
    bounds[3] = 0;
    active = query_valid[query] != 0 && document >= 0 &&
        document < document_capacity;
    packet = active ? document_packet_ids[document] : -1;
    if (active && (packet < 0 || packet >= packet_capacity)) {
      atomicCAS(status,0,3501);
      active = 0;
    }
    if (active) {
      const int height = static_cast<int>(packet_image_sizes[packet * 2]);
      const int width = static_cast<int>(packet_image_sizes[packet * 2 + 1]);
      bounds[0] = max(query_bounds[query * 4],0);
      bounds[1] = max(query_bounds[query * 4 + 1],0);
      bounds[2] = min(query_bounds[query * 4 + 2],height);
      bounds[3] = min(query_bounds[query * 4 + 3],width);
      active = bounds[0] < bounds[2] && bounds[1] < bounds[3];
    }
  }
  __syncthreads();
  for (std::int64_t hop = 0; hop < packet_capacity && active != 0; ++hop) {
    const int height = static_cast<int>(packet_image_sizes[packet * 2]);
    const int width = static_cast<int>(packet_image_sizes[packet * 2 + 1]);
    const int macroblock_width = (width + 15) >> 4;
    const int row_begin = bounds[0] >> 4;
    const int row_terminal = (bounds[2] + 15) >> 4;
    const int column_begin = bounds[1] >> 4;
    const int column_terminal = (bounds[3] + 15) >> 4;
    const std::int64_t row_width = column_terminal - column_begin;
    const std::int64_t count =
        static_cast<std::int64_t>(row_terminal - row_begin) * row_width;
    std::uint8_t state = 0;
    std::int64_t reference = -1;
    int delta_x = 0;
    int delta_y = 0;
    for (std::int64_t local = threadIdx.x;
         local < count;
         local += blockDim.x) {
      const int row = row_begin + static_cast<int>(local / row_width);
      const int column =
          column_begin + static_cast<int>(local -
              static_cast<std::int64_t>(row - row_begin) * row_width);
      const int address = row * macroblock_width + column;
      const std::int32_t overlap[4] = {
          max(bounds[0],row * 16),max(bounds[1],column * 16),
          min(bounds[2],row * 16 + 16),min(bounds[3],column * 16 + 16)};
      const AvcExactTranslation item = avc_exact_translation_adjoint(
          storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,packet,address,overlap);
      if (!item.valid) {
        state = 2;
        continue;
      }
      if (state == 0) {
        reference = item.reference_packet;
        delta_x = item.delta_x;
        delta_y = item.delta_y;
        state = 1;
      } else if (reference != item.reference_packet ||
                 delta_x != item.delta_x || delta_y != item.delta_y) {
        state = 2;
      }
    }
    const unsigned full_mask = 0xffffffffu;
    const unsigned invalid_mask = __ballot_sync(full_mask,state == 2);
    const unsigned translated_mask = __ballot_sync(full_mask,state == 1);
    const int leader = __ffs(translated_mask) - 1;
    const std::int64_t common_reference = leader >= 0
        ? __shfl_sync(full_mask,reference,leader) : -1;
    const int common_delta_x = leader >= 0
        ? __shfl_sync(full_mask,delta_x,leader) : 0;
    const int common_delta_y = leader >= 0
        ? __shfl_sync(full_mask,delta_y,leader) : 0;
    const unsigned mismatch_mask = __ballot_sync(
        full_mask,state == 1 &&
        (reference != common_reference || delta_x != common_delta_x ||
         delta_y != common_delta_y));
    if ((threadIdx.x & 31) == 0) {
      const int warp = threadIdx.x >> 5;
      warp_state[warp] = invalid_mask != 0 || mismatch_mask != 0
          ? 2 : (translated_mask != 0 ? 1 : 0);
      warp_reference[warp] = common_reference;
      warp_delta_x[warp] = common_delta_x;
      warp_delta_y[warp] = common_delta_y;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::int64_t reference_packet = -1;
      int common_delta_x = 0;
      int common_delta_y = 0;
      bool uniform = count > 0;
      for (int warp = 0; warp < kAvcMomentTransitionWarps; ++warp) {
        if (warp_state[warp] == 0) continue;
        if (warp_state[warp] == 2) {
          uniform = false;
          break;
        }
        if (reference_packet < 0) {
          reference_packet = warp_reference[warp];
          common_delta_x = warp_delta_x[warp];
          common_delta_y = warp_delta_y[warp];
        } else if (reference_packet != warp_reference[warp] ||
                   common_delta_x != warp_delta_x[warp] ||
                   common_delta_y != warp_delta_y[warp]) {
          uniform = false;
          break;
        }
      }
      if (uniform && reference_packet >= 0 &&
          reference_packet < packet_capacity) {
        const int next_height = static_cast<int>(
            packet_image_sizes[reference_packet * 2]);
        const int next_width = static_cast<int>(
            packet_image_sizes[reference_packet * 2 + 1]);
        const int y0 = bounds[0] + common_delta_y;
        const int x0 = bounds[1] + common_delta_x;
        const int y1 = bounds[2] + common_delta_y;
        const int x1 = bounds[3] + common_delta_x;
        if (y0 >= 0 && x0 >= 0 && y1 <= next_height && x1 <= next_width) {
          packet = reference_packet;
          bounds[0] = y0;
          bounds[1] = x0;
          bounds[2] = y1;
          bounds[3] = x1;
        } else {
          active = 0;
        }
      } else {
        active = 0;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    mapped_packet_ids[query] = packet;
    for (int axis = 0; axis < 4; ++axis) {
      mapped_bounds[query * 4 + axis] = bounds[axis];
    }
    std::int64_t count = 0;
    if (packet >= 0 && packet < packet_capacity &&
        bounds[0] < bounds[2] && bounds[1] < bounds[3]) {
      count = static_cast<std::int64_t>(
          ((bounds[2] + 15) >> 4) - (bounds[0] >> 4)) *
          (((bounds[3] + 15) >> 4) - (bounds[1] >> 4));
    }
    query_lengths[query] = count;
  }
}

__global__ void finish_avc_raw_moment_count_kernel(
    const std::int64_t* lengths,
    const std::int64_t* offsets,
    std::int64_t count,
    std::int64_t capacity,
    std::int64_t* terminal,
    std::int64_t* terminal_offset,
    std::int32_t* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const std::int64_t total = count == 0
      ? 0 : offsets[count - 1] + lengths[count - 1];
  terminal_offset[count] = total;
  *terminal = total;
  if (total > capacity) atomicCAS(status,0,3502);
}

__global__ void scatter_avc_raw_moment_contributions_kernel(
    const std::int64_t* mapped_packet_ids,
    const std::int32_t* mapped_bounds,
    const std::uint8_t* query_valid,
    const std::int64_t* query_begins,
    const std::int64_t* query_lengths,
    std::int64_t query_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t* raw_query_ids,
    std::int64_t* raw_packet_ids,
    std::int64_t* raw_addresses,
    std::int32_t* raw_bounds,
    std::int64_t raw_capacity) {
  const std::int64_t query =
      static_cast<std::int64_t>(blockIdx.x) * kAvcMomentTransitionWarps +
      (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (query >= query_capacity || query_valid[query] == 0) return;
  const std::int64_t count = query_lengths[query];
  if (count == 0) return;
  const std::int64_t packet = mapped_packet_ids[query];
  const int image_width = static_cast<int>(
      packet_image_sizes[packet * 2 + 1]);
  const int macroblock_width = (image_width + 15) >> 4;
  const int y0 = mapped_bounds[query * 4];
  const int x0 = mapped_bounds[query * 4 + 1];
  const int y1 = mapped_bounds[query * 4 + 2];
  const int x1 = mapped_bounds[query * 4 + 3];
  const int row_begin = y0 >> 4;
  const int column_begin = x0 >> 4;
  const int column_count = ((x1 + 15) >> 4) - column_begin;
  const std::int64_t begin = query_begins[query];
  for (std::int64_t local = lane; local < count; local += 32) {
    const std::int64_t target = begin + local;
    if (target >= raw_capacity) continue;
    const int row = row_begin + static_cast<int>(local / column_count);
    const int column = column_begin + static_cast<int>(local % column_count);
    raw_query_ids[target] = query;
    raw_packet_ids[target] = packet;
    raw_addresses[target] = row * macroblock_width + column;
    raw_bounds[target * 4] = max(y0,row * 16);
    raw_bounds[target * 4 + 1] = max(x0,column * 16);
    raw_bounds[target * 4 + 2] = min(y1,row * 16 + 16);
    raw_bounds[target * 4 + 3] = min(x1,column * 16 + 16);
  }
}

__global__ void map_avc_prediction_adjoint_kernel(
    const std::int64_t* raw_count,
    std::int64_t raw_capacity,
    std::int64_t* raw_packet_ids,
    std::int64_t* raw_addresses,
    std::int32_t* raw_bounds,
    std::int64_t* output_lengths,
    AvcSparseSampleStorage storage,
    AvcSamplePredictionMetadata metadata,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    std::int64_t* translated_count) {
  const std::int64_t terminal = *raw_count < raw_capacity
      ? *raw_count : raw_capacity;
  for (std::int64_t row =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < raw_capacity;
       row += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (row >= terminal) {
      output_lengths[row] = 0;
      continue;
    }
    std::int64_t packet = raw_packet_ids[row];
    int address = static_cast<int>(raw_addresses[row]);
    for (std::int64_t hop = 0; hop < storage.packet_capacity; ++hop) {
      AvcExactTranslation translation = avc_exact_translation_adjoint(
          storage,metadata,predictions,prediction_capacity,
          transforms,transform_capacity,packet,address,raw_bounds + row * 4);
      if (!translation.valid) break;
      const int y0 = raw_bounds[row * 4] + translation.delta_y;
      const int x0 = raw_bounds[row * 4 + 1] + translation.delta_x;
      const int y1 = raw_bounds[row * 4 + 2] + translation.delta_y;
      const int x1 = raw_bounds[row * 4 + 3] + translation.delta_x;
      const int height = static_cast<int>(
          storage.image_sizes[translation.reference_packet * 2]);
      const int width = static_cast<int>(
          storage.image_sizes[translation.reference_packet * 2 + 1]);
      if (y0 < 0 || x0 < 0 || y1 > height || x1 > width) break;
      packet = translation.reference_packet;
      raw_packet_ids[row] = packet;
      raw_bounds[row * 4] = y0;
      raw_bounds[row * 4 + 1] = x0;
      raw_bounds[row * 4 + 2] = y1;
      raw_bounds[row * 4 + 3] = x1;
      atomicAdd(
          reinterpret_cast<unsigned long long*>(translated_count),1ull);
      const int macroblock_y = y0 >> 4;
      const int macroblock_x = x0 >> 4;
      if (macroblock_y != ((y1 - 1) >> 4) ||
          macroblock_x != ((x1 - 1) >> 4)) break;
      const int macroblock_width = (width + 15) >> 4;
      address = macroblock_y * macroblock_width + macroblock_x;
      raw_addresses[row] = address;
    }
    const int y0 = raw_bounds[row * 4];
    const int x0 = raw_bounds[row * 4 + 1];
    const int y1 = raw_bounds[row * 4 + 2];
    const int x1 = raw_bounds[row * 4 + 3];
    const int column_count = ((x1 + 15) >> 4) - (x0 >> 4);
    output_lengths[row] =
        static_cast<std::int64_t>(((y1 + 15) >> 4) - (y0 >> 4)) *
        column_count;
  }
}

__global__ void scatter_avc_final_moment_contributions_kernel(
    const std::int64_t* raw_count,
    std::int64_t raw_capacity,
    const std::int64_t* raw_query_ids,
    const std::int64_t* raw_packet_ids,
    const std::int32_t* raw_bounds,
    const std::int64_t* output_lengths,
    const std::int64_t* output_offsets,
    std::int64_t* correction_hash_keys,
    std::int64_t* correction_hash_rows,
    std::int64_t correction_hash_capacity,
    std::int64_t* correction_unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t macroblocks_per_packet,
    std::int32_t* status,
    std::int64_t* contribution_query_ids,
    std::int64_t* contribution_unique_rows,
    std::int32_t* contribution_bounds,
    std::int64_t contribution_capacity) {
  const std::int64_t terminal = *raw_count < raw_capacity
      ? *raw_count : raw_capacity;
  for (std::int64_t raw =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       raw < terminal;
       raw += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t packet = raw_packet_ids[raw];
    const int y0 = raw_bounds[raw * 4];
    const int x0 = raw_bounds[raw * 4 + 1];
    const int y1 = raw_bounds[raw * 4 + 2];
    const int x1 = raw_bounds[raw * 4 + 3];
    const int macroblock_width =
        (static_cast<int>(packet_image_sizes[packet * 2 + 1]) + 15) >> 4;
    const int row_begin = y0 >> 4;
    const int column_begin = x0 >> 4;
    const int column_count = ((x1 + 15) >> 4) - column_begin;
    const std::int64_t count = output_lengths[raw];
    #pragma unroll 4
    for (int local = 0; local < 4; ++local) {
      if (local >= count) continue;
      const std::int64_t target = output_offsets[raw] + local;
      if (target >= contribution_capacity) continue;
      const int row = row_begin + local / column_count;
      const int column = column_begin + local % column_count;
      const int address = row * macroblock_width + column;
      const std::int64_t topology_row =
          packet * macroblocks_per_packet + address;
      bool inserted = false;
      const std::int64_t unique = avc_sparse_demand_insert(
          (packet << 32) |
              (static_cast<std::int64_t>(address) & 0xffffffffll),
          correction_hash_keys,correction_hash_rows,correction_hash_capacity,
          correction_unique_keys,unique_program_rows,unique_count,
          unique_capacity,nullptr,status,&inserted);
      if (unique < 0) continue;
      atomicOr(
          unique_requirements + unique,
          kAvcPredeblockSamples | kAvcDeblockedSamples);
      if (inserted) unique_program_rows[unique] = topology_row;
      contribution_query_ids[target] = raw_query_ids[raw];
      contribution_unique_rows[target] = unique;
      contribution_bounds[target * 4] = max(y0,row * 16);
      contribution_bounds[target * 4 + 1] = max(x0,column * 16);
      contribution_bounds[target * 4 + 2] = min(y1,row * 16 + 16);
      contribution_bounds[target * 4 + 3] = min(x1,column * 16 + 16);
    }
  }
}

std::size_t avc_moment_transition_scan_workspace_bytes(
    std::int64_t capacity,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,
      static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),
      static_cast<int>(capacity),stream);
  return bytes;
}

std::int64_t avc_moment_transition_scan_workspace_bytes_cuda(
    const at::Tensor& values) {
  const auto guard = c10::cuda::CUDAGuard(values.device());
  return static_cast<std::int64_t>(avc_moment_transition_scan_workspace_bytes(
      values.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_moment_transitions_cuda_out(
    const at::Tensor& query_documents,
    const at::Tensor& query_bounds,
    const at::Tensor& query_valid,
    const at::Tensor& query_begins,
    const at::Tensor& query_lengths,
    const at::Tensor& document_packet_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& topology,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& predictions,
    const at::Tensor& transforms,
    const at::Tensor& slices,
    const at::Tensor& pictures,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& mapped_packet_ids,
    const at::Tensor& mapped_bounds,
    const at::Tensor& raw_query_ids,
    const at::Tensor& raw_packet_ids,
    const at::Tensor& raw_addresses,
    const at::Tensor& raw_bounds,
    const at::Tensor& output_lengths,
    const at::Tensor& output_offsets,
    const at::Tensor& scan_workspace,
    const at::Tensor& raw_count,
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
    const at::Tensor& translated_count,
    const at::Tensor& status) {
  const std::int64_t query_capacity = query_documents.numel();
  const std::int64_t raw_capacity = raw_query_ids.numel();
  const std::int64_t unique_capacity = correction_unique_keys.numel();
  const std::int64_t contribution_capacity = contribution_query_ids.numel();
  TORCH_CHECK(
      query_documents.is_cuda() && query_documents.scalar_type() == at::kLong &&
          query_bounds.is_cuda() && query_bounds.scalar_type() == at::kInt &&
          query_bounds.dim() == 2 && query_bounds.size(0) == query_capacity &&
          query_bounds.size(1) == 4 && query_valid.is_cuda() &&
          query_valid.scalar_type() == at::kByte &&
          query_valid.numel() == query_capacity && query_begins.is_cuda() &&
          query_begins.scalar_type() == at::kLong &&
          query_begins.numel() == query_capacity + 1 &&
          query_lengths.is_cuda() && query_lengths.scalar_type() == at::kLong &&
          query_lengths.numel() == query_capacity,
      "AVC moment transition query relation is invalid");
  TORCH_CHECK(
      document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2 &&
          topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          macroblocks_per_packet > 0 && predictions.is_cuda() &&
          predictions.scalar_type() == at::kByte &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.size(1) == sizeof(AvcTransformProgramRow) &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.size(1) == kAvcSliceHeaderWidth && pictures.is_cuda() &&
          pictures.scalar_type() == at::kLong &&
          pictures.size(1) == kAvcPictureParameterWidth &&
          slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong,
      "AVC moment transition syntax relation is invalid");
  TORCH_CHECK(
      mapped_packet_ids.is_cuda() &&
          mapped_packet_ids.scalar_type() == at::kLong &&
          mapped_packet_ids.numel() == query_capacity &&
          mapped_bounds.is_cuda() && mapped_bounds.scalar_type() == at::kInt &&
          mapped_bounds.dim() == 2 && mapped_bounds.size(0) == query_capacity &&
          mapped_bounds.size(1) == 4 && raw_query_ids.is_cuda() &&
          raw_query_ids.scalar_type() == at::kLong &&
          raw_packet_ids.is_cuda() && raw_packet_ids.scalar_type() == at::kLong &&
          raw_packet_ids.numel() == raw_capacity && raw_addresses.is_cuda() &&
          raw_addresses.scalar_type() == at::kLong &&
          raw_addresses.numel() == raw_capacity && raw_bounds.is_cuda() &&
          raw_bounds.scalar_type() == at::kInt && raw_bounds.dim() == 2 &&
          raw_bounds.size(0) == raw_capacity && raw_bounds.size(1) == 4 &&
          output_lengths.is_cuda() &&
          output_lengths.scalar_type() == at::kLong &&
          output_lengths.numel() == raw_capacity && output_offsets.is_cuda() &&
          output_offsets.scalar_type() == at::kLong &&
          output_offsets.numel() == raw_capacity + 1 &&
          scan_workspace.is_cuda() && scan_workspace.scalar_type() == at::kByte &&
          raw_count.is_cuda() && raw_count.scalar_type() == at::kLong &&
          raw_count.numel() == 1,
      "AVC moment transition scratch relation is invalid");
  TORCH_CHECK(
      correction_hash_keys.is_cuda() &&
          correction_hash_keys.scalar_type() == at::kLong &&
          correction_hash_rows.is_cuda() &&
      correction_hash_rows.scalar_type() == at::kLong &&
          correction_hash_rows.numel() == correction_hash_keys.numel() &&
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
      "AVC moment transition identity relation is invalid");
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
          contribution_count.numel() == 1 && translated_count.is_cuda() &&
          translated_count.scalar_type() == at::kLong &&
          translated_count.numel() == 1 && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC moment transition output relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(query_documents.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t initialize_capacity = std::max(
      correction_hash_keys.numel(),unique_capacity);
  initialize_avc_moment_contribution_storage_kernel<<<
      static_cast<unsigned>((initialize_capacity + 255) / 256),256,0,stream>>>(
      correction_hash_keys.data_ptr<std::int64_t>(),
      correction_hash_rows.data_ptr<std::int64_t>(),
      correction_hash_keys.numel(),
      correction_unique_keys.data_ptr<std::int64_t>(),
      correction_unique_program_rows.data_ptr<std::int64_t>(),
      correction_unique_requirements.data_ptr<std::int32_t>(),
      correction_processed_requirements.data_ptr<std::int32_t>(),
      unique_capacity,correction_unique_count.data_ptr<std::int64_t>(),
      raw_count.data_ptr<std::int64_t>(),
      contribution_count.data_ptr<std::int64_t>(),
      translated_count.data_ptr<std::int64_t>());
  const AvcSparseSampleStorage storage{
      correction_hash_keys.data_ptr<std::int64_t>(),
      correction_hash_rows.data_ptr<std::int64_t>(),
      correction_hash_keys.numel(),
      correction_unique_keys.data_ptr<std::int64_t>(),
      correction_unique_requirements.data_ptr<std::int32_t>(),unique_capacity,
      nullptr,nullptr,
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),status.data_ptr<std::int32_t>()};
  const AvcSamplePredictionMetadata metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      nullptr,nullptr,nullptr,nullptr,
      slice_reference_ids.data_ptr<std::int64_t>(),nullptr,nullptr};
  map_avc_query_prediction_regions_kernel<<<
      static_cast<unsigned>(query_capacity),kAvcMomentTransitionThreads,
      0,stream>>>(
      query_documents.data_ptr<std::int64_t>(),
      query_bounds.data_ptr<std::int32_t>(),query_valid.data_ptr<std::uint8_t>(),
      query_capacity,document_packet_ids.data_ptr<std::int64_t>(),
      document_packet_ids.numel(),packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),storage,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      mapped_packet_ids.data_ptr<std::int64_t>(),
      mapped_bounds.data_ptr<std::int32_t>(),
      query_lengths.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  std::size_t temporary_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),temporary_bytes,
      query_lengths.data_ptr<std::int64_t>(),
      query_begins.data_ptr<std::int64_t>(),
      static_cast<int>(query_capacity),stream);
  finish_avc_raw_moment_count_kernel<<<1,1,0,stream>>>(
      query_lengths.data_ptr<std::int64_t>(),
      query_begins.data_ptr<std::int64_t>(),query_capacity,raw_capacity,
      raw_count.data_ptr<std::int64_t>(),
      query_begins.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  scatter_avc_raw_moment_contributions_kernel<<<
      static_cast<unsigned>((query_capacity + kAvcMomentTransitionWarps - 1) /
          kAvcMomentTransitionWarps),kAvcMomentTransitionThreads,0,stream>>>(
      mapped_packet_ids.data_ptr<std::int64_t>(),
      mapped_bounds.data_ptr<std::int32_t>(),query_valid.data_ptr<std::uint8_t>(),
      query_begins.data_ptr<std::int64_t>(),
      query_lengths.data_ptr<std::int64_t>(),query_capacity,
      packet_image_sizes.data_ptr<std::int64_t>(),
      raw_query_ids.data_ptr<std::int64_t>(),
      raw_packet_ids.data_ptr<std::int64_t>(),
      raw_addresses.data_ptr<std::int64_t>(),raw_bounds.data_ptr<std::int32_t>(),
      raw_capacity);
  map_avc_prediction_adjoint_kernel<<<
      static_cast<unsigned>((raw_capacity + 255) / 256),256,0,stream>>>(
      raw_count.data_ptr<std::int64_t>(),raw_capacity,
      raw_packet_ids.data_ptr<std::int64_t>(),
      raw_addresses.data_ptr<std::int64_t>(),raw_bounds.data_ptr<std::int32_t>(),
      output_lengths.data_ptr<std::int64_t>(),storage,metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      translated_count.data_ptr<std::int64_t>());
  temporary_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),temporary_bytes,
      output_lengths.data_ptr<std::int64_t>(),
      output_offsets.data_ptr<std::int64_t>(),
      static_cast<int>(raw_capacity),stream);
  finish_avc_raw_moment_count_kernel<<<1,1,0,stream>>>(
      output_lengths.data_ptr<std::int64_t>(),
      output_offsets.data_ptr<std::int64_t>(),raw_capacity,
      contribution_capacity,contribution_count.data_ptr<std::int64_t>(),
      output_offsets.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  scatter_avc_final_moment_contributions_kernel<<<
      static_cast<unsigned>((raw_capacity + 255) / 256),256,0,stream>>>(
      raw_count.data_ptr<std::int64_t>(),raw_capacity,
      raw_query_ids.data_ptr<std::int64_t>(),
      raw_packet_ids.data_ptr<std::int64_t>(),raw_bounds.data_ptr<std::int32_t>(),
      output_lengths.data_ptr<std::int64_t>(),
      output_offsets.data_ptr<std::int64_t>(),
      correction_hash_keys.data_ptr<std::int64_t>(),
      correction_hash_rows.data_ptr<std::int64_t>(),
      correction_hash_keys.numel(),
      correction_unique_keys.data_ptr<std::int64_t>(),
      correction_unique_program_rows.data_ptr<std::int64_t>(),
      correction_unique_requirements.data_ptr<std::int32_t>(),
      correction_unique_count.data_ptr<std::int64_t>(),unique_capacity,
      packet_image_sizes.data_ptr<std::int64_t>(),macroblocks_per_packet,
      status.data_ptr<std::int32_t>(),
      contribution_query_ids.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_bounds.data_ptr<std::int32_t>(),contribution_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_moment_transition_scan_workspace_bytes(Tensor values) -> int");
  library.def(
      "compile_avc_moment_transitions_out(Tensor query_documents, "
      "Tensor query_bounds, Tensor query_valid, Tensor(a!) query_begins, "
      "Tensor(b!) query_lengths, Tensor document_packet_ids, "
      "Tensor packet_image_sizes, Tensor topology, "
      "int macroblocks_per_packet, Tensor predictions, Tensor transforms, "
      "Tensor slices, "
      "Tensor pictures, Tensor slice_reference_ids, "
      "Tensor(c!) mapped_packet_ids, Tensor(d!) mapped_bounds, "
      "Tensor(e!) raw_query_ids, Tensor(f!) raw_packet_ids, "
      "Tensor(g!) raw_addresses, Tensor(h!) raw_bounds, "
      "Tensor(i!) output_lengths, Tensor(j!) output_offsets, "
      "Tensor scan_workspace, Tensor(k!) raw_count, "
      "Tensor(l!) correction_hash_keys, Tensor(m!) correction_hash_rows, "
      "Tensor(n!) correction_unique_keys, "
      "Tensor(o!) correction_unique_program_rows, "
      "Tensor(p!) correction_unique_requirements, "
      "Tensor(q!) correction_processed_requirements, "
      "Tensor(r!) correction_unique_count, "
      "Tensor(s!) contribution_query_ids, "
      "Tensor(t!) contribution_unique_rows, Tensor(u!) contribution_bounds, "
      "Tensor(v!) contribution_count, Tensor(w!) translated_count, "
      "Tensor(x!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_moment_transition_scan_workspace_bytes",
      &attn_demo::video::avc_moment_transition_scan_workspace_bytes_cuda);
  library.impl(
      "compile_avc_moment_transitions_out",
      &attn_demo::video::compile_avc_moment_transitions_cuda_out);
}
