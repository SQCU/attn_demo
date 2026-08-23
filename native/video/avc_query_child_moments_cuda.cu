#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcMomentThreads = 128;
constexpr int kAvcMomentWarps = kAvcMomentThreads / 32;
constexpr int kAvcMomentChannels = 3;

__global__ void accumulate_avc_query_child_moments_kernel(
    const std::int64_t* query_document_ids,
    const std::int64_t* query_work_ids,
    const std::int32_t* query_cells,
    const std::int32_t* query_quadrants,
    const std::int32_t* query_bounds,
    std::int64_t query_capacity,
    const std::int64_t* contribution_query_ids,
    const std::int64_t* contribution_unique_rows,
    const std::int32_t* contribution_bounds,
    const std::int64_t* contribution_count,
    std::int64_t contribution_capacity,
    const std::int64_t* query_unique_keys,
    std::int64_t query_unique_capacity,
    const std::int64_t* sample_hash_keys,
    const std::int64_t* sample_hash_rows,
    std::int64_t sample_hash_capacity,
    const std::int64_t* image_sizes,
    std::int64_t packet_capacity,
    const std::uint8_t* sample_values,
    const std::uint8_t* sample_states,
    std::int64_t sample_capacity,
    const float* color_transform,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    float* child_sums,
    float* pixel_square_sums,
    std::int64_t* pixel_counts,
    std::int32_t* status) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::int64_t terminal = *contribution_count < contribution_capacity
      ? *contribution_count : contribution_capacity;
  for (std::int64_t contribution =
           static_cast<std::int64_t>(blockIdx.x) * kAvcMomentWarps + warp;
       contribution < terminal;
       contribution +=
           static_cast<std::int64_t>(gridDim.x) * kAvcMomentWarps) {
    const std::int64_t query = contribution_query_ids[contribution];
    const std::int64_t query_unique =
        contribution_unique_rows[contribution];
    if (query < 0 || query >= query_capacity ||
        query_unique < 0 || query_unique >= query_unique_capacity) {
      if (lane == 0) atomicCAS(status,0,2);
      continue;
    }
    const std::int64_t work = query_work_ids[query];
    const int cell = query_cells[query];
    const int quadrant = query_quadrants[query];
    if (work < 0 || work >= work_capacity || cell < 0 ||
        cell >= cells_per_brick || quadrant < 0 || quadrant >= 4) {
      if (lane == 0) atomicCAS(status,0,3);
      continue;
    }
    const std::int64_t key = query_unique_keys[query_unique];
    const std::int64_t sample = avc_sparse_demand_find(
        key,sample_hash_keys,sample_hash_rows,sample_hash_capacity);
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    if (sample < 0 || sample >= sample_capacity ||
        sample_states[sample] < kAvcSampleFinal) {
      if (lane == 0) atomicCAS(status,0,2);
      continue;
    }
    const std::int64_t document = query_document_ids[query];
    if (packet < 0 || packet >= packet_capacity || document < 0 ||
        document >= document_capacity) {
      if (lane == 0) atomicCAS(status,0,4);
      continue;
    }
    const int macroblock_width =
        (static_cast<int>(image_sizes[packet * 2 + 1]) + 15) >> 4;
    if (macroblock_width < 1) {
      if (lane == 0) atomicCAS(status,0,5);
      continue;
    }
    const int macroblock_y = address / macroblock_width;
    const int macroblock_x = address - macroblock_y * macroblock_width;
    const int row_begin = contribution_bounds[contribution * 4];
    const int column_begin = contribution_bounds[contribution * 4 + 1];
    const int row_terminal = contribution_bounds[contribution * 4 + 2];
    const int column_terminal = contribution_bounds[contribution * 4 + 3];
    const int height = max(row_terminal - row_begin,0);
    const int width = max(column_terminal - column_begin,0);
    const int area = height * width;
    float channel_sum[kAvcMomentChannels] = {0.0f,0.0f,0.0f};
    float square_sum = 0.0f;
    for (int pixel = lane; pixel < area; pixel += 32) {
      const int y = row_begin + pixel / width;
      const int x = column_begin + pixel % width;
      const int local_y = y - macroblock_y * 16;
      const int local_x = x - macroblock_x * 16;
      const std::uint8_t* values =
          sample_values + sample * kAvcMacroblockSampleCount;
      const float luma = static_cast<float>(values[local_y * 16 + local_x]);
      const int chroma_y = local_y >> 1;
      const int chroma_x = local_x >> 1;
      const float cb = static_cast<float>(
          values[avc_sample_plane_offset(1) + chroma_y * 8 + chroma_x]);
      const float cr = static_cast<float>(
          values[avc_sample_plane_offset(2) + chroma_y * 8 + chroma_x]);
      for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
        const float* transform =
            color_transform + (document * kAvcMomentChannels + channel) * 4;
        const float value = transform[0] * luma + transform[1] * cb +
            transform[2] * cr + transform[3];
        channel_sum[channel] += value;
        square_sum += value * value;
      }
    }
    for (int stride = 16; stride > 0; stride >>= 1) {
      for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
        channel_sum[channel] += __shfl_down_sync(
            0xffffffffu,channel_sum[channel],stride);
      }
      square_sum += __shfl_down_sync(0xffffffffu,square_sum,stride);
    }
    if (lane == 0) {
      const std::int64_t child =
          ((work * cells_per_brick + cell) * 4 + quadrant) *
          kAvcMomentChannels;
      for (int channel = 0; channel < kAvcMomentChannels; ++channel) {
        atomicAdd(child_sums + child + channel,channel_sum[channel]);
      }
      const std::int64_t moment = work * cells_per_brick + cell;
      atomicAdd(pixel_square_sums + moment,square_sum);
      atomicAdd(
          reinterpret_cast<unsigned long long*>(pixel_counts + moment),
          static_cast<unsigned long long>(area * kAvcMomentChannels));
    }
  }
}

__global__ void collect_avc_document_moments_kernel(
    const std::int64_t* query_document_ids,
    const std::int64_t* query_work_ids,
    const std::int32_t* query_cells,
    const std::int32_t* query_quadrants,
    const float* query_normalization_spans,
    const std::uint8_t* query_valid,
    std::int64_t query_capacity,
    const std::int64_t* work_group_ids,
    const std::int64_t* active_scale_count,
    std::int64_t document_capacity,
    int cells_per_brick,
    const float* pixel_square_sums,
    const std::int64_t* pixel_counts,
    float* normalization_spans,
    float* document_square_sums,
    std::int64_t* document_pixel_counts,
    std::int32_t* status) {
  for (std::int64_t query =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       query < query_capacity;
       query += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (query_valid[query] == 0 || query_quadrants[query] != 0) continue;
    const std::int64_t document = query_document_ids[query];
    const std::int64_t work = query_work_ids[query];
    const int cell = query_cells[query];
    if (document < 0 || document >= document_capacity || work < 0 ||
        work >= query_capacity / (cells_per_brick * 4) ||
        cell < 0 || cell >= cells_per_brick) {
      atomicCAS(status,0,5);
      continue;
    }
    const std::int64_t moment = work * cells_per_brick + cell;
    normalization_spans[moment] = query_normalization_spans[query];
    const std::int64_t group = work_group_ids[work];
    const std::int64_t scale = group / document_capacity;
    if (scale != *active_scale_count - 1) continue;
    atomicAdd(document_square_sums + document,pixel_square_sums[moment]);
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            document_pixel_counts + document),
        static_cast<unsigned long long>(pixel_counts[moment]));
  }
}

__global__ void finish_avc_document_rms_kernel(
    const float* document_square_sums,
    const std::int64_t* document_pixel_counts,
    float* document_rms,
    std::int64_t document_capacity) {
  for (std::int64_t document =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       document < document_capacity;
       document += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t count = document_pixel_counts[document];
    document_rms[document] = count > 0
        ? sqrtf(document_square_sums[document] / static_cast<float>(count))
        : 0.0f;
  }
}

std::int64_t avc_query_child_moment_worker_blocks_cuda(
    const at::Tensor& reference) {
  TORCH_CHECK(reference.is_cuda(),
              "AVC moment compiled properties require CUDA storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  int blocks_per_multiprocessor = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,
      accumulate_avc_query_child_moments_kernel,
      kAvcMomentThreads,0));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(
      &properties,reference.get_device()));
  return static_cast<std::int64_t>(blocks_per_multiprocessor) *
      properties.multiProcessorCount;
}

void avc_query_child_moments_cuda_out(
    const at::Tensor& query_document_ids,
    const at::Tensor& query_work_ids,
    const at::Tensor& query_cells,
    const at::Tensor& query_quadrants,
    const at::Tensor& query_bounds,
    const at::Tensor& query_normalization_spans,
    const at::Tensor& query_valid,
    const at::Tensor& contribution_query_ids,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& contribution_bounds,
    const at::Tensor& contribution_count,
    const at::Tensor& query_unique_keys,
    const at::Tensor& sample_hash_keys,
    const at::Tensor& sample_hash_rows,
    const at::Tensor& image_sizes,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& sample_status,
    const at::Tensor& work_group_ids,
    const at::Tensor& active_scale_count,
    const at::Tensor& color_transform,
    std::int64_t document_capacity,
    const at::Tensor& child_sums,
    const at::Tensor& normalization_spans,
    const at::Tensor& pixel_square_sums,
    const at::Tensor& pixel_counts,
    const at::Tensor& document_square_sums,
    const at::Tensor& document_pixel_counts,
    const at::Tensor& document_rms,
    const at::Tensor& status,
    std::int64_t worker_blocks) {
  const std::int64_t query_capacity = query_work_ids.numel();
  TORCH_CHECK(
      query_document_ids.is_cuda() &&
          query_document_ids.scalar_type() == at::kLong &&
          query_document_ids.numel() == query_capacity && query_cells.is_cuda() &&
          query_cells.scalar_type() == at::kInt &&
          query_cells.numel() == query_capacity && query_quadrants.is_cuda() &&
          query_quadrants.scalar_type() == at::kInt &&
          query_quadrants.numel() == query_capacity && query_bounds.is_cuda() &&
          query_bounds.scalar_type() == at::kInt &&
          query_bounds.size(0) == query_capacity && query_bounds.size(1) == 4 &&
          query_normalization_spans.is_cuda() &&
          query_normalization_spans.scalar_type() == at::kFloat &&
          query_valid.is_cuda() && query_valid.scalar_type() == at::kByte,
      "AVC child moment query relation is invalid");
  TORCH_CHECK(
      contribution_query_ids.is_cuda() &&
          contribution_query_ids.scalar_type() == at::kLong &&
          contribution_unique_rows.is_cuda() &&
          contribution_unique_rows.scalar_type() == at::kLong &&
          contribution_unique_rows.numel() == contribution_query_ids.numel() &&
          contribution_bounds.is_cuda() &&
          contribution_bounds.scalar_type() == at::kInt &&
          contribution_bounds.dim() == 2 &&
          contribution_bounds.size(0) == contribution_query_ids.numel() &&
          contribution_bounds.size(1) == 4 &&
          contribution_count.is_cuda() &&
          contribution_count.scalar_type() == at::kLong &&
      contribution_count.numel() == 1 && query_unique_keys.is_cuda() &&
          query_unique_keys.scalar_type() == at::kLong &&
          sample_hash_keys.is_cuda() &&
          sample_hash_keys.scalar_type() == at::kLong &&
          sample_hash_rows.is_cuda() &&
          sample_hash_rows.scalar_type() == at::kLong &&
          sample_hash_rows.numel() == sample_hash_keys.numel() &&
          image_sizes.is_cuda() &&
          image_sizes.scalar_type() == at::kLong && image_sizes.dim() == 2 &&
          image_sizes.size(1) == 2,
      "AVC child moment contribution relation is invalid");
  TORCH_CHECK(
      sample_values.is_cuda() && sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == sample_values.size(0) &&
          sample_status.is_cuda() &&
          sample_status.scalar_type() == at::kInt &&
          sample_status.numel() == 1 &&
          color_transform.is_cuda() &&
          color_transform.scalar_type() == at::kFloat &&
          color_transform.dim() == 3 && color_transform.size(0) ==
              document_capacity && color_transform.size(1) == 3 &&
          color_transform.size(2) == 4,
      "AVC child moment sample/color operands are invalid");
  TORCH_CHECK(
      child_sums.is_cuda() && child_sums.scalar_type() == at::kFloat &&
          child_sums.dim() == 4 && child_sums.size(2) == 4 &&
          child_sums.size(3) == kAvcMomentChannels &&
          normalization_spans.is_cuda() &&
          normalization_spans.scalar_type() == at::kFloat &&
          normalization_spans.dim() == 2 &&
          normalization_spans.size(0) == child_sums.size(0) &&
          normalization_spans.size(1) == child_sums.size(1) &&
          pixel_square_sums.is_cuda() &&
          pixel_square_sums.scalar_type() == at::kFloat &&
          pixel_square_sums.sizes() == normalization_spans.sizes() &&
          pixel_counts.is_cuda() && pixel_counts.scalar_type() == at::kLong &&
          pixel_counts.sizes() == normalization_spans.sizes(),
      "AVC child moment work carriers are invalid");
  TORCH_CHECK(
      work_group_ids.is_cuda() && work_group_ids.scalar_type() == at::kLong &&
          work_group_ids.numel() == child_sums.size(0) &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 && document_capacity > 0 &&
          document_square_sums.is_cuda() &&
          document_square_sums.scalar_type() == at::kFloat &&
          document_square_sums.numel() == document_capacity &&
          document_pixel_counts.is_cuda() &&
          document_pixel_counts.scalar_type() == at::kLong &&
          document_pixel_counts.numel() == document_capacity &&
          document_rms.is_cuda() && document_rms.scalar_type() == at::kFloat &&
          document_rms.numel() == document_capacity && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1 &&
          worker_blocks > 0,
      "AVC child moment document carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(sample_values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      child_sums.data_ptr(),0,child_sums.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      normalization_spans.data_ptr(),0,normalization_spans.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      pixel_square_sums.data_ptr(),0,pixel_square_sums.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      pixel_counts.data_ptr(),0,pixel_counts.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      document_square_sums.data_ptr(),0,document_square_sums.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      document_pixel_counts.data_ptr(),0,document_pixel_counts.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemcpyAsync(
      status.data_ptr(),sample_status.data_ptr(),sizeof(std::int32_t),
      cudaMemcpyDeviceToDevice,stream));
  accumulate_avc_query_child_moments_kernel<<<
      static_cast<unsigned>(worker_blocks),
      kAvcMomentThreads,0,stream>>>(
      query_document_ids.data_ptr<std::int64_t>(),
      query_work_ids.data_ptr<std::int64_t>(),
      query_cells.data_ptr<std::int32_t>(),
      query_quadrants.data_ptr<std::int32_t>(),
      query_bounds.data_ptr<std::int32_t>(),query_capacity,
      contribution_query_ids.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_bounds.data_ptr<std::int32_t>(),
      contribution_count.data_ptr<std::int64_t>(),
      contribution_unique_rows.numel(),
      query_unique_keys.data_ptr<std::int64_t>(),query_unique_keys.numel(),
      sample_hash_keys.data_ptr<std::int64_t>(),
      sample_hash_rows.data_ptr<std::int64_t>(),sample_hash_keys.numel(),
      image_sizes.data_ptr<std::int64_t>(),
      image_sizes.size(0),sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),sample_values.size(0),
      color_transform.data_ptr<float>(),
      child_sums.size(0),document_capacity,child_sums.size(1),
      child_sums.data_ptr<float>(),
      pixel_square_sums.data_ptr<float>(),pixel_counts.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  const int query_blocks = static_cast<int>(
      (query_capacity + kAvcMomentThreads - 1) / kAvcMomentThreads);
  collect_avc_document_moments_kernel<<<
      query_blocks,kAvcMomentThreads,0,stream>>>(
      query_document_ids.data_ptr<std::int64_t>(),
      query_work_ids.data_ptr<std::int64_t>(),query_cells.data_ptr<std::int32_t>(),
      query_quadrants.data_ptr<std::int32_t>(),
      query_normalization_spans.data_ptr<float>(),
      query_valid.data_ptr<std::uint8_t>(),query_capacity,
      work_group_ids.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),document_capacity,
      child_sums.size(1),pixel_square_sums.data_ptr<float>(),
      pixel_counts.data_ptr<std::int64_t>(),normalization_spans.data_ptr<float>(),
      document_square_sums.data_ptr<float>(),
      document_pixel_counts.data_ptr<std::int64_t>(),
      status.data_ptr<std::int32_t>());
  const int document_blocks = static_cast<int>(
      (document_capacity + kAvcMomentThreads - 1) / kAvcMomentThreads);
  finish_avc_document_rms_kernel<<<
      document_blocks,kAvcMomentThreads,0,stream>>>(
      document_square_sums.data_ptr<float>(),
      document_pixel_counts.data_ptr<std::int64_t>(),
      document_rms.data_ptr<float>(),document_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_query_child_moment_worker_blocks(Tensor reference) -> int");
  library.def(
      "avc_query_child_moments_out(Tensor query_document_ids, "
      "Tensor query_work_ids, Tensor query_cells, Tensor query_quadrants, "
      "Tensor query_bounds, Tensor query_normalization_spans, "
      "Tensor query_valid, Tensor contribution_query_ids, "
      "Tensor contribution_unique_rows, Tensor contribution_bounds, "
      "Tensor contribution_count, "
      "Tensor query_unique_keys, Tensor sample_hash_keys, "
      "Tensor sample_hash_rows, Tensor image_sizes, "
      "Tensor sample_values, Tensor sample_states, Tensor sample_status, "
      "Tensor work_group_ids, Tensor active_scale_count, "
      "Tensor color_transform, int document_capacity, "
      "Tensor(a!) child_sums, Tensor(b!) normalization_spans, "
      "Tensor(c!) pixel_square_sums, Tensor(d!) pixel_counts, "
      "Tensor(e!) document_square_sums, Tensor(f!) document_pixel_counts, "
      "Tensor(g!) document_rms, Tensor(h!) status, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_query_child_moments_out",
      &attn_demo::video::avc_query_child_moments_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_query_child_moment_worker_blocks",
      &attn_demo::video::avc_query_child_moment_worker_blocks_cuda);
}
