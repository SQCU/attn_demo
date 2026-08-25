#include "avc_sparse_demand_cuda.cuh"
#include "avc_sparse_brick_geometry_cuda.cuh"
#include "avc_sparse_moment_transition_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseDemandThreads = 256;

__global__ void append_avc_sparse_brick_demands_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* group_offsets,
    std::int64_t work_count,
    std::int64_t document_capacity,
    std::int64_t scale_capacity,
    int cells_per_brick,
    const std::int64_t* document_packet_ids,
    AvcSparseMomentTransitionView transition,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int32_t* unique_requirements,
    std::int64_t* unique_count,
    std::int64_t unique_capacity) {
  const std::int64_t work = blockIdx.x;
  if (work >= work_count) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  std::int64_t low = 0;
  std::int64_t high = scale_capacity * document_capacity;
  while (low + 1 < high) {
    const std::int64_t middle = (low + high) >> 1;
    if (group_offsets[middle] <= work) low = middle;
    else high = middle;
  }
  const std::int64_t group = low;
  const std::int64_t local_unit = work - group_offsets[group];
  const int children_per_brick = cells_per_brick * 4;
  for (int local_child = warp; local_child < children_per_brick;
       local_child += kAvcSparseDemandThreads / 32) {
    const AvcSparseBrickChild child = avc_sparse_brick_child_from_group(
        image_sizes,levels,active_document_count,active_scale_count,
        document_capacity,cells_per_brick,work,group,local_unit,local_child);
    AvcSparseMomentRectangle rectangle = avc_sparse_moment_rectangle(
        child,document_packet_ids,transition.samples.packet_capacity);
    rectangle = avc_follow_exact_sparse_moment_rectangle(
        transition,rectangle);
    const std::int64_t count =
        avc_sparse_moment_rectangle_sample_count(rectangle);
    for (std::int64_t local = lane; local < count; local += 32) {
      const AvcSparseMomentSample sample =
          avc_sparse_moment_rectangle_sample(
              rectangle,local,transition.samples.image_sizes,
              transition.samples.packet_capacity,
              transition.samples.macroblocks_per_packet);
      if (!sample.valid) __trap();
      bool inserted = false;
      const std::int64_t unique = avc_sparse_demand_insert(
          (sample.packet << 32) |
              (static_cast<std::int64_t>(sample.address) & 0xffffffffll),
          hash_keys,hash_rows,hash_capacity,unique_keys,unique_program_rows,
          unique_count,unique_capacity,nullptr,&inserted);
      if (inserted) {
        unique_program_rows[unique] =
            sample.packet * transition.samples.macroblocks_per_packet +
            sample.address;
      }
      atomicOr(
          unique_requirements + unique,
          kAvcPredeblockSamples | kAvcDeblockedSamples);
    }
  }
}

void append_avc_sparse_brick_demands_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& group_offsets,
    std::int64_t work_count,
    std::int64_t document_capacity,
    std::int64_t cells_per_brick,
    const at::Tensor& document_packet_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& topology_macroblocks,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& program_predictions,
    const at::Tensor& program_transforms,
    const at::Tensor& slices,
    const at::Tensor& pictures,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_requirements,
    const at::Tensor& unique_count) {
  const std::int64_t hash_capacity = hash_keys.numel();
  const std::int64_t unique_capacity = unique_keys.numel();
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          image_sizes.size(0) == document_capacity && levels.is_cuda() &&
          levels.scalar_type() == at::kLong &&
          levels.numel() == document_capacity &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 && group_offsets.is_cuda() &&
          group_offsets.scalar_type() == at::kLong &&
          group_offsets.numel() > 1 &&
          (group_offsets.numel() - 1) % document_capacity == 0 &&
          document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          document_packet_ids.numel() == document_capacity &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2 &&
          topology_macroblocks.is_cuda() &&
          topology_macroblocks.scalar_type() == at::kByte &&
          topology_macroblocks.dim() == 2 &&
          macroblocks_per_packet > 0 &&
          program_predictions.is_cuda() &&
          program_predictions.scalar_type() == at::kByte &&
          program_predictions.dim() == 2 &&
          program_transforms.is_cuda() &&
          program_transforms.scalar_type() == at::kByte &&
          program_transforms.dim() == 2 &&
          slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 &&
          pictures.is_cuda() && pictures.scalar_type() == at::kLong &&
          pictures.dim() == 2 &&
          slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          cells_per_brick > 0,
      "AVC resident sparse brick geometry is invalid");
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_capacity && hash_capacity > 0 &&
          (hash_capacity & (hash_capacity - 1)) == 0 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong &&
          unique_program_rows.numel() == unique_capacity &&
          unique_requirements.is_cuda() &&
          unique_requirements.scalar_type() == at::kInt &&
          unique_requirements.numel() == unique_capacity &&
          unique_count.is_cuda() && unique_count.scalar_type() == at::kLong &&
          unique_count.numel() == 1,
      "AVC resident sparse demand relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  TORCH_CHECK(work_count >= 0, "AVC sparse brick work count is invalid");
  const AvcSparseSampleStorage sample_storage{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_capacity,unique_keys.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),unique_capacity,
      nullptr,nullptr,
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>()),
      topology_macroblocks.size(0),macroblocks_per_packet,
      packet_image_sizes.data_ptr<std::int64_t>(),packet_image_sizes.size(0)};
  const AvcSamplePredictionMetadata prediction_metadata{
      slices.data_ptr<std::int64_t>(),slices.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      nullptr,nullptr,nullptr,nullptr,
      slice_reference_ids.data_ptr<std::int64_t>(),nullptr,nullptr};
  const AvcSparseMomentTransitionView transition{
      sample_storage,prediction_metadata,
      reinterpret_cast<const AvcPredictionProgramRow*>(
          program_predictions.data_ptr<std::uint8_t>()),
      program_predictions.size(0),
      reinterpret_cast<const AvcTransformProgramRow*>(
          program_transforms.data_ptr<std::uint8_t>()),
      program_transforms.size(0)};
  const int blocks = static_cast<int>(std::max<std::int64_t>(work_count,1));
  append_avc_sparse_brick_demands_kernel<<<
      blocks,kAvcSparseDemandThreads,0,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      group_offsets.data_ptr<std::int64_t>(),work_count,document_capacity,
      (group_offsets.numel() - 1) / document_capacity,
      static_cast<int>(cells_per_brick),
      document_packet_ids.data_ptr<std::int64_t>(),
      transition,hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_capacity,
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_requirements.data_ptr<std::int32_t>(),
      unique_count.data_ptr<std::int64_t>(),unique_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "append_avc_sparse_brick_demands_out(Tensor image_sizes, "
      "Tensor levels, Tensor active_document_count, "
      "Tensor active_scale_count, Tensor group_offsets, "
      "int work_count, "
      "int document_capacity, int cells_per_brick, "
      "Tensor document_packet_ids, Tensor packet_image_sizes, "
      "Tensor topology_macroblocks, int macroblocks_per_packet, "
      "Tensor program_predictions, Tensor program_transforms, "
      "Tensor slices, Tensor pictures, Tensor slice_reference_ids, "
      "Tensor(a!) hash_keys, "
      "Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_requirements, "
      "Tensor(f!) unique_count) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "append_avc_sparse_brick_demands_out",
      &attn_demo::video::append_avc_sparse_brick_demands_cuda_out);
}
