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
        work >= query_capacity / (cells_per_brick * 4) || cell < 0 ||
        cell >= cells_per_brick) {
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
        reinterpret_cast<unsigned long long*>(document_pixel_counts + document),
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

void initialize_avc_query_child_moment_storage_cuda_out(
    const at::Tensor& child_sums,
    const at::Tensor& normalization_spans,
    const at::Tensor& pixel_square_sums,
    const at::Tensor& pixel_counts,
    const at::Tensor& document_square_sums,
    const at::Tensor& document_pixel_counts,
    const at::Tensor& status) {
  const auto guard = c10::cuda::CUDAGuard(child_sums.device());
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
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
}

void finish_avc_query_child_moment_storage_cuda_out(
    const at::Tensor& query_document_ids,
    const at::Tensor& query_work_ids,
    const at::Tensor& query_cells,
    const at::Tensor& query_quadrants,
    const at::Tensor& query_normalization_spans,
    const at::Tensor& query_valid,
    const at::Tensor& work_group_ids,
    const at::Tensor& active_scale_count,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& pixel_square_sums,
    const at::Tensor& pixel_counts,
    const at::Tensor& normalization_spans,
    const at::Tensor& document_square_sums,
    const at::Tensor& document_pixel_counts,
    const at::Tensor& document_rms,
    const at::Tensor& status) {
  const auto guard = c10::cuda::CUDAGuard(query_work_ids.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t query_capacity = query_work_ids.numel();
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
      static_cast<int>(cells_per_brick),pixel_square_sums.data_ptr<float>(),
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
      "initialize_avc_query_child_moment_storage_out(Tensor(a!) child_sums, "
      "Tensor(b!) normalization_spans, Tensor(c!) pixel_square_sums, "
      "Tensor(d!) pixel_counts, Tensor(e!) document_square_sums, "
      "Tensor(f!) document_pixel_counts, Tensor(g!) status) -> ()");
  library.def(
      "finish_avc_query_child_moment_storage_out(Tensor query_document_ids, "
      "Tensor query_work_ids, Tensor query_cells, Tensor query_quadrants, "
      "Tensor query_normalization_spans, Tensor query_valid, "
      "Tensor work_group_ids, Tensor active_scale_count, "
      "int document_capacity, int cells_per_brick, Tensor pixel_square_sums, "
      "Tensor pixel_counts, Tensor(a!) normalization_spans, "
      "Tensor(b!) document_square_sums, Tensor(c!) document_pixel_counts, "
      "Tensor(d!) document_rms, Tensor(e!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "initialize_avc_query_child_moment_storage_out",
      &attn_demo::video::initialize_avc_query_child_moment_storage_cuda_out);
  library.impl(
      "finish_avc_query_child_moment_storage_out",
      &attn_demo::video::finish_avc_query_child_moment_storage_cuda_out);
}
