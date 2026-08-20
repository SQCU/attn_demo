#include "avc_inverse_transform_cuda.cuh"
#include "avc_program_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

__global__ void inverse_avc_transform_program_kernel(
    const AvcTransformProgramRow* transforms,
    std::int64_t transform_capacity,
    const std::uint8_t* coefficient_positions,
    const std::int32_t* coefficient_values,
    const std::int64_t* page_counts,
    const std::int32_t* page_lengths,
    std::int32_t* spatial_values) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= transform_capacity) return;
  const std::int64_t page = row / kAvcProgramPageRows;
  const int within = static_cast<int>(row % kAvcProgramPageRows);
  if (page >= page_counts[2] || within >= page_lengths[page]) return;
  const AvcTransformProgramRow transform = transforms[row];
  int coefficients[64]{};
  int output[64]{};
  const bool ac_only =
      transform.category == 2 || transform.category == 9 ||
      transform.category == 10;
  for (int item = 0; item < transform.coefficient_count; ++item) {
    const int scan = coefficient_positions[transform.coefficient_begin + item];
    int position;
    if (transform.category == 7 || transform.category == 8 ||
        transform.category == 11) {
      position = scan;
    } else if (transform.transform_log2 == 3) {
      position = avc_scan8_position(scan);
    } else {
      position = avc_scan4_position(scan,ac_only);
    }
    coefficients[position] =
        coefficient_values[transform.coefficient_begin + item];
  }
  if (transform.category == 11) {
    for (int index = 0; index < 16; ++index) output[index] = coefficients[index];
  } else if (transform.category == 1) {
    avc_inverse_luma_dc(coefficients,transform.qp,output);
  } else if (transform.category == 7 || transform.category == 8) {
    avc_inverse_chroma_dc(coefficients,transform.qp,output);
  } else if (transform.transform_log2 == 3) {
    const int shift = transform.qp / 6 - 6;
    for (int position = 0; position < 64; ++position) {
      coefficients[position] = avc_shift_dequantized(
          coefficients[position],
          avc_dequant8_scale(transform.qp % 6,position),shift);
    }
    avc_inverse_transform8(coefficients,output);
  } else {
    const int shift = transform.qp / 6 - 4;
    for (int position = 0; position < 16; ++position) {
      coefficients[position] = avc_shift_dequantized(
          coefficients[position],
          avc_dequant4_scale(transform.qp % 6,position),shift);
    }
    avc_inverse_transform4(coefficients,output);
  }
  std::int32_t* target = spatial_values + row * 64;
  for (int position = 0; position < 64; ++position) {
    target[position] = output[position];
  }
}

void inverse_avc_transform_program_cuda_out(
    const at::Tensor& transforms,
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& page_counts,
    const at::Tensor& page_lengths,
    const at::Tensor& spatial_values) {
  TORCH_CHECK(
      transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
          transforms.dim() == 2 &&
          transforms.size(1) == sizeof(AvcTransformProgramRow),
      "AVC transform program must be its native CUDA byte relation");
  TORCH_CHECK(
      coefficient_positions.is_cuda() &&
          coefficient_positions.scalar_type() == at::kByte &&
          coefficient_values.is_cuda() &&
          coefficient_values.scalar_type() == at::kInt,
      "AVC coefficient program must be CUDA uint8/int32");
  TORCH_CHECK(
      page_counts.is_cuda() && page_counts.scalar_type() == at::kLong &&
          page_counts.numel() >= 3 && page_lengths.is_cuda() &&
          page_lengths.scalar_type() == at::kInt,
      "AVC transform page relation must be CUDA int64/int32");
  TORCH_CHECK(
      spatial_values.is_cuda() && spatial_values.scalar_type() == at::kInt &&
          spatial_values.dim() == 2 && spatial_values.size(0) == transforms.size(0) &&
          spatial_values.size(1) == 64,
      "AVC spatial transform output must be capacity-matched CUDA int32[64]");
  const auto guard = c10::cuda::CUDAGuard(transforms.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t capacity = transforms.size(0);
  inverse_avc_transform_program_kernel<<<
      static_cast<unsigned>((capacity + 255) / 256),256,0,stream>>>(
      reinterpret_cast<const AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),capacity,
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      page_counts.data_ptr<std::int64_t>(),page_lengths.data_ptr<std::int32_t>(),
      spatial_values.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "inverse_avc_transform_program_out(Tensor transforms, "
      "Tensor coefficient_positions, Tensor coefficient_values, "
      "Tensor page_counts, Tensor page_lengths, "
      "Tensor(a!) spatial_values) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "inverse_avc_transform_program_out",
      &attn_demo::video::inverse_avc_transform_program_cuda_out);
}
