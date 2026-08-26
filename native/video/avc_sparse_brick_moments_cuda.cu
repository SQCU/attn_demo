#include "avc_sparse_brick_geometry_cuda.cuh"
#include "avc_sparse_moment_transition_cuda.cuh"
#include "avc_sparse_sample_moments_cuda.cuh"
#include "avc_sparse_sample_storage_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kAvcSparseMomentThreads = 256;
constexpr int kAvcSparseMomentWarps = kAvcSparseMomentThreads / 32;
constexpr int kAvcSparseMomentChannels = 3;

__global__ void accumulate_avc_sparse_brick_moments_kernel(
    const std::int64_t* image_sizes,
    const std::int64_t* levels,
    const std::int64_t* active_document_count,
    const std::int64_t* active_scale_count,
    const std::int64_t* work_group_ids,
    const std::int64_t* work_local_units,
    std::int64_t work_capacity,
    std::int64_t document_capacity,
    int cells_per_brick,
    const std::int64_t* document_packet_ids,
    AvcSparseMomentTransitionView transition,
    const std::uint8_t* sample_values,
    const std::uint8_t* sample_states,
    const std::int32_t* sample_moments,
    const float* color_transform,
    float* child_sums,
    float* normalization_spans,
    float* document_square_sums,
    std::int64_t* document_pixel_counts) {
  const std::int64_t work = blockIdx.x;
  if (work >= work_capacity) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  extern __shared__ unsigned char storage[];
  float* shared_child_sums = reinterpret_cast<float*>(storage);
  float* shared_square_sums =
      shared_child_sums + cells_per_brick * 4 * kAvcSparseMomentChannels;
  const std::size_t float_bytes = static_cast<std::size_t>(
      cells_per_brick * (4 * kAvcSparseMomentChannels + 1) * sizeof(float));
  auto* shared_pixel_counts = reinterpret_cast<unsigned long long*>(
      storage + ((float_bytes + 7) & ~std::size_t{7}));
  const int child_values =
      cells_per_brick * 4 * kAvcSparseMomentChannels;
  for (int value = threadIdx.x; value < child_values;
       value += blockDim.x) {
    shared_child_sums[value] = 0.0f;
  }
  for (int cell = threadIdx.x; cell < cells_per_brick;
       cell += blockDim.x) {
    shared_square_sums[cell] = 0.0f;
    shared_pixel_counts[cell] = 0;
  }
  __syncthreads();

  const std::int64_t group = work_group_ids[work];
  const std::int64_t scale = group / document_capacity;
  const std::int64_t document = group - scale * document_capacity;
  const int children_per_brick = cells_per_brick * 4;

  for (int local_child = warp; local_child < children_per_brick;
       local_child += kAvcSparseMomentWarps) {
    const int cell = local_child >> 2;
    const int quadrant = local_child & 3;
    const AvcSparseBrickChild child = avc_sparse_brick_child(
        image_sizes,levels,active_document_count,active_scale_count,
        work_group_ids,work_local_units,work_capacity,document_capacity,
        cells_per_brick,work,local_child);
    AvcSparseMomentRectangle rectangle = avc_sparse_moment_rectangle(
        child,document_packet_ids,transition.samples.packet_capacity);
    rectangle = avc_follow_exact_sparse_moment_rectangle(
        transition,rectangle);
    const std::int64_t sample_count =
        avc_sparse_moment_rectangle_sample_count(rectangle);
    for (std::int64_t local = 0; local < sample_count; ++local) {
      const AvcSparseMomentSample sample =
          avc_sparse_moment_rectangle_sample(
              rectangle,local,transition.samples.image_sizes,
              transition.samples.packet_capacity,
              transition.samples.macroblocks_per_packet);
      if (!sample.valid) __trap();
      const std::int64_t unique = avc_sparse_demand_find(
          (sample.packet << 32) |
              (static_cast<std::int64_t>(sample.address) & 0xffffffffll),
          transition.samples.hash_keys,transition.samples.hash_rows,
          transition.samples.hash_capacity);
      if (unique < 0 || unique >= transition.samples.unique_capacity ||
          document < 0 || document >= *active_document_count ||
          sample_states[unique] < kAvcSampleFinal) {
        __trap();
      }
      const int image_width =
          static_cast<int>(image_sizes[document * 2 + 1]);
      const int macroblock_width = (image_width + 15) >> 4;
      const int macroblock_y = sample.address / macroblock_width;
      const int macroblock_x =
          sample.address - macroblock_y * macroblock_width;
      const int row_begin = sample.bounds[0];
      const int column_begin = sample.bounds[1];
      const int row_terminal = sample.bounds[2];
      const int column_terminal = sample.bounds[3];
      const int height = max(row_terminal - row_begin,0);
      const int width = max(column_terminal - column_begin,0);
      const int area = height * width;
      float channel_sum[kAvcSparseMomentChannels] = {0.0f,0.0f,0.0f};
      float square_sum = 0.0f;
      const std::uint8_t* values =
          sample_values + unique * kAvcMacroblockSampleCount;
      const int image_height =
          static_cast<int>(image_sizes[document * 2]);
      const int macroblock_row = macroblock_y * 16;
      const int macroblock_column = macroblock_x * 16;
      const bool complete_macroblock =
          row_begin == macroblock_row &&
          column_begin == macroblock_column &&
          row_terminal == min(macroblock_row + 16,image_height) &&
          column_terminal == min(macroblock_column + 16,image_width);
      if (complete_macroblock) {
        if (lane == 0) {
          avc_transform_sparse_sample_moments(
              sample_moments + unique * kAvcSparseSampleMomentWidth,
              color_transform + document * 12,channel_sum,&square_sum);
        }
      } else {
        for (int pixel = lane; pixel < area; pixel += 32) {
          const int y = row_begin + pixel / width;
          const int x = column_begin + pixel % width;
          const int local_y = y - macroblock_y * 16;
          const int local_x = x - macroblock_x * 16;
          const float luma =
              static_cast<float>(values[local_y * 16 + local_x]);
          const int chroma_y = local_y >> 1;
          const int chroma_x = local_x >> 1;
          const float cb = static_cast<float>(values[
              avc_sample_plane_offset(1) + chroma_y * 8 + chroma_x]);
          const float cr = static_cast<float>(values[
              avc_sample_plane_offset(2) + chroma_y * 8 + chroma_x]);
#pragma unroll
          for (int channel = 0; channel < kAvcSparseMomentChannels;
               ++channel) {
            const float* transform = color_transform +
                (document * kAvcSparseMomentChannels + channel) * 4;
            const float value = transform[0] * luma + transform[1] * cb +
                transform[2] * cr + transform[3];
            channel_sum[channel] += value;
            square_sum += value * value;
          }
        }
      }
      for (int stride = 16; stride > 0; stride >>= 1) {
#pragma unroll
        for (int channel = 0; channel < kAvcSparseMomentChannels;
             ++channel) {
          channel_sum[channel] += __shfl_down_sync(
              0xffffffffu,channel_sum[channel],stride);
        }
        square_sum += __shfl_down_sync(0xffffffffu,square_sum,stride);
      }
      if (lane == 0) {
        const int child_index =
            (cell * 4 + quadrant) * kAvcSparseMomentChannels;
#pragma unroll
        for (int channel = 0; channel < kAvcSparseMomentChannels;
             ++channel) {
          atomicAdd(
              shared_child_sums + child_index + channel,
              channel_sum[channel]);
        }
        atomicAdd(shared_square_sums + cell,square_sum);
        atomicAdd(
            shared_pixel_counts + cell,
            static_cast<unsigned long long>(area * kAvcSparseMomentChannels));
      }
    }
  }
  __syncthreads();

  for (int value = threadIdx.x; value < child_values;
       value += blockDim.x) {
    child_sums[work * child_values + value] = shared_child_sums[value];
  }
  if (scale >= 1 && scale < *active_scale_count &&
      document >= 0 && document < *active_document_count) {
    const std::int64_t level = levels[document];
    const std::int64_t exponent = scale <= 1 ? level : level - scale + 1;
    const float span = static_cast<float>(
        std::int64_t{1} << (exponent > 0 ? exponent : 0));
    for (int cell = threadIdx.x; cell < cells_per_brick;
         cell += blockDim.x) {
      normalization_spans[work * cells_per_brick + cell] = span;
      if (scale == *active_scale_count - 1) {
        atomicAdd(document_square_sums + document,shared_square_sums[cell]);
        atomicAdd(
            reinterpret_cast<unsigned long long*>(
                document_pixel_counts + document),
            shared_pixel_counts[cell]);
      }
    }
  }
}

__global__ void finish_avc_sparse_document_rms_kernel(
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

void avc_sparse_brick_moments_cuda_out(
    const at::Tensor& image_sizes,
    const at::Tensor& levels,
    const at::Tensor& active_document_count,
    const at::Tensor& active_scale_count,
    const at::Tensor& work_group_ids,
    const at::Tensor& work_local_units,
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
    std::int64_t unique_capacity,
    const at::Tensor& sample_values,
    const at::Tensor& sample_states,
    const at::Tensor& sample_moments,
    const at::Tensor& color_transform,
    const at::Tensor& child_sums,
    const at::Tensor& normalization_spans,
    const at::Tensor& document_square_sums,
    const at::Tensor& document_pixel_counts,
    const at::Tensor& document_rms) {
  const std::int64_t work_capacity = work_group_ids.numel();
  const std::int64_t hash_capacity = hash_keys.numel();
  TORCH_CHECK(
      image_sizes.is_cuda() && image_sizes.scalar_type() == at::kLong &&
          image_sizes.dim() == 2 && image_sizes.size(1) == 2 &&
          levels.is_cuda() && levels.scalar_type() == at::kLong &&
          levels.numel() == document_capacity &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          active_scale_count.is_cuda() &&
          active_scale_count.scalar_type() == at::kLong &&
          active_scale_count.numel() == 1 &&
          work_group_ids.is_cuda() &&
          work_group_ids.scalar_type() == at::kLong &&
          work_local_units.is_cuda() &&
          work_local_units.scalar_type() == at::kLong &&
          work_local_units.numel() == work_capacity &&
          cells_per_brick > 0,
      "AVC sparse moment geometry relation is invalid");
  TORCH_CHECK(
      document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          document_packet_ids.numel() == document_capacity &&
          packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 &&
          packet_image_sizes.size(1) == 2 &&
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
          hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_capacity && hash_capacity > 0 &&
          (hash_capacity & (hash_capacity - 1)) == 0 &&
          unique_capacity > 0 &&
          sample_values.is_cuda() && sample_values.scalar_type() == at::kByte &&
          sample_values.dim() == 2 &&
          sample_values.size(0) == unique_capacity &&
          sample_values.size(1) == kAvcMacroblockSampleCount &&
          sample_states.is_cuda() && sample_states.scalar_type() == at::kByte &&
          sample_states.numel() == unique_capacity &&
          sample_moments.is_cuda() &&
          sample_moments.scalar_type() == at::kInt &&
          sample_moments.dim() == 2 &&
          sample_moments.size(0) == unique_capacity &&
          sample_moments.size(1) == kAvcSparseSampleMomentWidth &&
          color_transform.is_cuda() &&
          color_transform.scalar_type() == at::kFloat &&
          color_transform.dim() == 3 &&
          color_transform.size(0) == document_capacity &&
          color_transform.size(1) == kAvcSparseMomentChannels &&
          color_transform.size(2) == 4,
      "AVC sparse moment sample relation is invalid");
  TORCH_CHECK(
      child_sums.is_cuda() && child_sums.scalar_type() == at::kFloat &&
          child_sums.dim() == 4 && child_sums.size(0) == work_capacity &&
          child_sums.size(1) == cells_per_brick &&
          child_sums.size(2) == 4 &&
          child_sums.size(3) == kAvcSparseMomentChannels &&
          normalization_spans.is_cuda() &&
          normalization_spans.scalar_type() == at::kFloat &&
          normalization_spans.numel() == work_capacity * cells_per_brick &&
          document_square_sums.is_cuda() &&
          document_square_sums.scalar_type() == at::kFloat &&
          document_square_sums.numel() == document_capacity &&
          document_pixel_counts.is_cuda() &&
          document_pixel_counts.scalar_type() == at::kLong &&
          document_pixel_counts.numel() == document_capacity &&
          document_rms.is_cuda() && document_rms.scalar_type() == at::kFloat &&
          document_rms.numel() == document_capacity,
      "AVC sparse moment output relation is invalid");

  const auto guard = c10::cuda::CUDAGuard(image_sizes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      child_sums.data_ptr(),0,child_sums.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      normalization_spans.data_ptr(),0,normalization_spans.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      document_square_sums.data_ptr(),0,document_square_sums.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(
      document_pixel_counts.data_ptr(),0,document_pixel_counts.nbytes(),stream));
  const std::size_t float_bytes = static_cast<std::size_t>(
      cells_per_brick * (4 * kAvcSparseMomentChannels + 1) * sizeof(float));
  const std::size_t shared_bytes = ((float_bytes + 7) & ~std::size_t{7}) +
      cells_per_brick * sizeof(unsigned long long);
  const AvcSparseSampleStorage sample_storage{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_capacity,nullptr,nullptr,unique_capacity,
      const_cast<std::uint8_t*>(sample_values.data_ptr<std::uint8_t>()),
      const_cast<std::uint8_t*>(sample_states.data_ptr<std::uint8_t>()),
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
  accumulate_avc_sparse_brick_moments_kernel<<<
      static_cast<unsigned>(work_capacity),kAvcSparseMomentThreads,
      shared_bytes,stream>>>(
      image_sizes.data_ptr<std::int64_t>(),levels.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      active_scale_count.data_ptr<std::int64_t>(),
      work_group_ids.data_ptr<std::int64_t>(),
      work_local_units.data_ptr<std::int64_t>(),
      work_capacity,document_capacity,static_cast<int>(cells_per_brick),
      document_packet_ids.data_ptr<std::int64_t>(),
      transition,
      sample_values.data_ptr<std::uint8_t>(),
      sample_states.data_ptr<std::uint8_t>(),
      sample_moments.data_ptr<std::int32_t>(),color_transform.data_ptr<float>(),
      child_sums.data_ptr<float>(),normalization_spans.data_ptr<float>(),
      document_square_sums.data_ptr<float>(),
      document_pixel_counts.data_ptr<std::int64_t>());
  finish_avc_sparse_document_rms_kernel<<<
      static_cast<unsigned>((document_capacity + 255) / 256),256,0,stream>>>(
      document_square_sums.data_ptr<float>(),
      document_pixel_counts.data_ptr<std::int64_t>(),
      document_rms.data_ptr<float>(),document_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_sparse_brick_moments_out(Tensor image_sizes, Tensor levels, "
      "Tensor active_document_count, Tensor active_scale_count, "
      "Tensor work_group_ids, Tensor work_local_units, "
      "int document_capacity, int cells_per_brick, "
      "Tensor document_packet_ids, Tensor packet_image_sizes, "
      "Tensor topology_macroblocks, int macroblocks_per_packet, "
      "Tensor program_predictions, Tensor program_transforms, "
      "Tensor slices, Tensor pictures, Tensor slice_reference_ids, "
      "Tensor hash_keys, Tensor hash_rows, "
      "int unique_capacity, Tensor sample_values, Tensor sample_states, "
      "Tensor sample_moments, Tensor color_transform, Tensor(a!) child_sums, "
      "Tensor(b!) normalization_spans, Tensor(c!) document_square_sums, "
      "Tensor(d!) document_pixel_counts, Tensor(e!) document_rms) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_sparse_brick_moments_out",
      &attn_demo::video::avc_sparse_brick_moments_cuda_out);
}
