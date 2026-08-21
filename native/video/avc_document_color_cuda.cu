#include "avc_parameter_sets.h"
#include "avc_slice_headers.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kColorThreads = 256;

__device__ const std::int64_t* find_parameter_row(
    const std::int64_t* rows,
    std::int64_t count,
    std::int64_t width,
    std::int64_t identity) {
  for (std::int64_t row = 0; row < count; ++row) {
    const std::int64_t* values = rows + row * width;
    if (values[0] == identity) return values;
  }
  return nullptr;
}

__global__ void map_packet_sequence_rows_kernel(
    const std::int64_t* slices,
    const std::uint8_t* slice_valid,
    std::int64_t slice_capacity,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* pictures,
    std::int64_t picture_count,
    std::int64_t packet_capacity,
    std::int64_t* packet_sequence_rows,
    std::int32_t* status) {
  for (std::int64_t slice =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       slice < slice_capacity;
       slice += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    if (slice_valid[slice] == 0) continue;
    const std::int64_t* values = slices + slice * kAvcSliceHeaderWidth;
    const std::int64_t packet = values[slice_packet_id];
    if (packet < 0 || packet >= packet_capacity) {
      atomicCAS(status,0,1);
      continue;
    }
    const std::int64_t* picture = find_parameter_row(
        pictures,picture_count,kAvcPictureParameterWidth,
        values[slice_picture_parameter_id]);
    if (picture == nullptr) {
      atomicCAS(status,0,2);
      continue;
    }
    const std::int64_t sequence_id = picture[pps_sequence_id];
    std::int64_t sequence_row = -1;
    for (std::int64_t row = 0; row < sequence_count; ++row) {
      if (sequences[row * kAvcSequenceParameterWidth + sps_id] == sequence_id) {
        sequence_row = row;
        break;
      }
    }
    if (sequence_row < 0) {
      atomicCAS(status,0,3);
      continue;
    }
    const auto previous = atomicCAS(
        reinterpret_cast<unsigned long long*>(packet_sequence_rows + packet),
        static_cast<unsigned long long>(-1),
        static_cast<unsigned long long>(sequence_row));
    if (previous != static_cast<unsigned long long>(-1) &&
        previous != static_cast<unsigned long long>(sequence_row)) {
      atomicCAS(status,0,4);
    }
  }
}

__device__ bool color_primaries(
    std::int64_t matrix,
    float* kr,
    float* kb) {
  switch (matrix) {
    case 1:  // ITU-R BT.709
      *kr = 0.2126f;
      *kb = 0.0722f;
      return true;
    case 4:  // FCC
      *kr = 0.3000f;
      *kb = 0.1100f;
      return true;
    case 5:  // ITU-R BT.470BG
    case 6:  // SMPTE 170M
      *kr = 0.2990f;
      *kb = 0.1140f;
      return true;
    case 7:  // SMPTE 240M
      *kr = 0.2120f;
      *kb = 0.0870f;
      return true;
    case 9:  // ITU-R BT.2020 non-constant luminance
      *kr = 0.2627f;
      *kb = 0.0593f;
      return true;
    default:
      return false;
  }
}

__device__ void write_color_transform(
    float kr,
    float kb,
    bool full_range,
    float* output) {
  const float kg = 1.0f - kr - kb;
  const float y_scale = full_range ? 1.0f / 255.0f : 1.0f / 219.0f;
  const float c_scale = full_range ? 1.0f / 255.0f : 1.0f / 224.0f;
  const float y_offset = full_range ? 0.0f : 16.0f;
  const float c_offset = 128.0f;
  const float red_cr = 2.0f * (1.0f - kr) * c_scale;
  const float blue_cb = 2.0f * (1.0f - kb) * c_scale;
  const float green_cb = -2.0f * kb * (1.0f - kb) / kg * c_scale;
  const float green_cr = -2.0f * kr * (1.0f - kr) / kg * c_scale;

  output[0] = y_scale;
  output[1] = 0.0f;
  output[2] = red_cr;
  output[3] = -y_offset * y_scale - c_offset * red_cr;
  output[4] = y_scale;
  output[5] = green_cb;
  output[6] = green_cr;
  output[7] = -y_offset * y_scale - c_offset * (green_cb + green_cr);
  output[8] = y_scale;
  output[9] = blue_cb;
  output[10] = 0.0f;
  output[11] = -y_offset * y_scale - c_offset * blue_cb;
}

__global__ void compile_document_color_transforms_kernel(
    const std::int64_t* document_packet_ids,
    const std::int64_t* active_document_count,
    std::int64_t document_capacity,
    const std::int64_t* packet_sequence_rows,
    std::int64_t packet_capacity,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* unspecified_stream_values,
    float* transforms,
    std::int32_t* status) {
  for (std::int64_t document =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       document < document_capacity;
       document += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    float* output = transforms + document * 12;
    if (document >= *active_document_count) {
      for (int value = 0; value < 12; ++value) output[value] = 0.0f;
      continue;
    }
    const std::int64_t packet = document_packet_ids[document];
    if (packet < 0 || packet >= packet_capacity) {
      atomicCAS(status,0,5);
      continue;
    }
    const std::int64_t sequence_row = packet_sequence_rows[packet];
    if (sequence_row < 0 || sequence_row >= sequence_count) {
      atomicCAS(status,0,6);
      continue;
    }
    const std::int64_t* sequence =
        sequences + sequence_row * kAvcSequenceParameterWidth;
    std::int64_t matrix = sequence[sps_matrix_coefficients];
    if (matrix == 2) matrix = unspecified_stream_values[0];
    float kr = 0.0f;
    float kb = 0.0f;
    if (!color_primaries(matrix,&kr,&kb)) {
      atomicCAS(status,0,7);
      continue;
    }
    const bool full_range = sequence[sps_vui_present] != 0
        ? sequence[sps_video_full_range] != 0
        : unspecified_stream_values[1] != 0;
    write_color_transform(kr,kb,full_range,output);
  }
}

void compile_avc_document_color_transforms_out(
    const at::Tensor& slices,
    const at::Tensor& slice_valid,
    const at::Tensor& sequences,
    const at::Tensor& pictures,
    const at::Tensor& document_packet_ids,
    const at::Tensor& active_document_count,
    const at::Tensor& unspecified_stream_values,
    const at::Tensor& packet_sequence_rows,
    const at::Tensor& transforms,
    const at::Tensor& status) {
  TORCH_CHECK(
      slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 && slices.size(1) == kAvcSliceHeaderWidth &&
          slice_valid.is_cuda() && slice_valid.scalar_type() == at::kByte &&
          slice_valid.numel() == slices.size(0),
      "AVC slice color relation is invalid");
  TORCH_CHECK(
      sequences.is_cuda() && sequences.scalar_type() == at::kLong &&
          sequences.dim() == 2 &&
          sequences.size(1) == kAvcSequenceParameterWidth &&
          pictures.is_cuda() && pictures.scalar_type() == at::kLong &&
          pictures.dim() == 2 &&
          pictures.size(1) == kAvcPictureParameterWidth,
      "AVC parameter-set color relation is invalid");
  TORCH_CHECK(
      document_packet_ids.is_cuda() &&
          document_packet_ids.scalar_type() == at::kLong &&
          active_document_count.is_cuda() &&
          active_document_count.scalar_type() == at::kLong &&
          active_document_count.numel() == 1 &&
          unspecified_stream_values.is_cuda() &&
          unspecified_stream_values.scalar_type() == at::kLong &&
          unspecified_stream_values.numel() == 2,
      "AVC document color operands are invalid");
  TORCH_CHECK(
      packet_sequence_rows.is_cuda() &&
          packet_sequence_rows.scalar_type() == at::kLong &&
          transforms.is_cuda() && transforms.scalar_type() == at::kFloat &&
          transforms.dim() == 3 &&
          transforms.size(0) == document_packet_ids.numel() &&
          transforms.size(1) == 3 && transforms.size(2) == 4 &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC document color output is invalid");

  const auto guard = c10::cuda::CUDAGuard(slices.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      packet_sequence_rows.data_ptr(),0xff,packet_sequence_rows.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
  const int slice_blocks = static_cast<int>(
      (slices.size(0) + kColorThreads - 1) / kColorThreads);
  map_packet_sequence_rows_kernel<<<slice_blocks,kColorThreads,0,stream>>>(
      slices.data_ptr<std::int64_t>(),slice_valid.data_ptr<std::uint8_t>(),
      slices.size(0),sequences.data_ptr<std::int64_t>(),sequences.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      packet_sequence_rows.numel(),
      packet_sequence_rows.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  const int document_blocks = static_cast<int>(
      (document_packet_ids.numel() + kColorThreads - 1) / kColorThreads);
  compile_document_color_transforms_kernel<<<
      document_blocks,kColorThreads,0,stream>>>(
      document_packet_ids.data_ptr<std::int64_t>(),
      active_document_count.data_ptr<std::int64_t>(),
      document_packet_ids.numel(),packet_sequence_rows.data_ptr<std::int64_t>(),
      packet_sequence_rows.numel(),sequences.data_ptr<std::int64_t>(),
      sequences.size(0),unspecified_stream_values.data_ptr<std::int64_t>(),
      transforms.data_ptr<float>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "compile_avc_document_color_transforms_out(Tensor slices, "
      "Tensor slice_valid, Tensor sequences, Tensor pictures, "
      "Tensor document_packet_ids, Tensor active_document_count, "
      "Tensor unspecified_stream_values, Tensor(a!) packet_sequence_rows, "
      "Tensor(b!) transforms, Tensor(c!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_document_color_transforms_out",
      &attn_demo::video::compile_avc_document_color_transforms_out);
}
