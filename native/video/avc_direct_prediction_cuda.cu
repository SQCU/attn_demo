#include "avc_parameter_sets.h"
#include "avc_program_cuda.cuh"
#include "avc_slice_headers.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kDirectThreads = 256;

__device__ inline const std::int64_t* direct_parameter_row(
    const std::int64_t* rows,
    std::int64_t count,
    std::int64_t width,
    std::int64_t identity) {
  for (std::int64_t row = 0; row < count; ++row) {
    if (rows[row * width] == identity) return rows + row * width;
  }
  return nullptr;
}

__device__ inline const AvcPredictionProgramRow* direct_prediction_at(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    int x4,
    int y4) {
  const std::int64_t terminal =
      static_cast<std::int64_t>(macroblock.prediction_begin) +
      macroblock.prediction_count;
  if (terminal > prediction_capacity) return nullptr;
  for (std::int64_t row = macroblock.prediction_begin;
       row < terminal;
       ++row) {
    const auto& prediction = predictions[row];
    if (x4 >= prediction.x4 && x4 < prediction.x4 + prediction.width4 &&
        y4 >= prediction.y4 && y4 < prediction.y4 + prediction.height4) {
      return predictions + row;
    }
  }
  return nullptr;
}

__device__ inline int clip_direct_distance(int value) {
  return value < -128 ? -128 : (value > 127 ? 127 : value);
}

__device__ inline int clip_direct_scale(int value) {
  return value < -1024 ? -1024 : (value > 1023 ? 1023 : value);
}

__device__ inline int map_colocated_reference(
    std::int64_t colocated_nal,
    int colocated_list,
    int colocated_reference,
    std::int64_t current_nal,
    const std::int64_t* slice_reference_ids,
    const std::uint8_t* slice_reference_counts) {
  if (colocated_reference < 0 || colocated_reference >= 32) return 0;
  const std::int64_t packet = slice_reference_ids[
      (colocated_nal * 2 + colocated_list) * 32 + colocated_reference];
  const int count = slice_reference_counts[current_nal * 2];
  for (int reference = 0; reference < count; ++reference) {
    if (slice_reference_ids[(current_nal * 2) * 32 + reference] == packet) {
      return reference;
    }
  }
  return -1;
}

__global__ void resolve_avc_direct_predictions_kernel(
    const AvcMacroblockTopologyRow* topology,
    std::int64_t topology_capacity,
    std::int64_t macroblocks_per_packet,
    AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int64_t* slices,
    std::int64_t slice_capacity,
    const std::int64_t* sequence_values,
    std::int64_t sequence_count,
    const std::int64_t* picture_values,
    std::int64_t picture_count,
    const std::int64_t* slice_reference_ids,
    const std::uint8_t* slice_reference_counts,
    const std::int32_t* frame_poc,
    const std::uint8_t* frame_long_term,
    std::int64_t packet_capacity,
    std::int32_t* status) {
  for (std::int64_t topology_row =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       topology_row < topology_capacity;
       topology_row += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const auto macroblock = topology[topology_row];
    if (macroblock.valid == 0 || macroblock.nal >= slice_capacity) continue;
    const std::int64_t packet = topology_row / macroblocks_per_packet;
    const std::int64_t address =
        topology_row - packet * macroblocks_per_packet;
    if (packet < 0 || packet >= packet_capacity) {
      atomicCAS(status,0,1);
      continue;
    }
    const std::int64_t* slice =
        slices + macroblock.nal * kAvcSliceHeaderWidth;
    const std::int64_t* picture = direct_parameter_row(
        picture_values,picture_count,kAvcPictureParameterWidth,
        slice[slice_picture_parameter_id]);
    const std::int64_t* sequence = picture == nullptr
        ? nullptr
        : direct_parameter_row(
            sequence_values,sequence_count,kAvcSequenceParameterWidth,
            picture[pps_sequence_id]);
    if (picture == nullptr || sequence == nullptr ||
        sequence[sps_frame_macroblocks_only] == 0 ||
        sequence[sps_direct_8x8_inference] == 0) {
      atomicCAS(status,0,2);
      continue;
    }
    const std::int64_t prediction_terminal =
        static_cast<std::int64_t>(macroblock.prediction_begin) +
        macroblock.prediction_count;
    if (prediction_terminal > prediction_capacity) {
      atomicCAS(status,0,3);
      continue;
    }
    const std::int64_t colocated_packet = slice_reference_ids[
        (static_cast<std::int64_t>(macroblock.nal) * 2 + 1) * 32];
    const bool colocated_packet_valid =
        colocated_packet >= 0 && colocated_packet < packet_capacity;
    AvcMacroblockTopologyRow colocated_macroblock{};
    if (colocated_packet_valid) {
      const std::int64_t colocated_row =
          colocated_packet * macroblocks_per_packet + address;
      if (colocated_row >= 0 && colocated_row < topology_capacity) {
        colocated_macroblock = topology[colocated_row];
      }
    }
    for (std::int64_t prediction_row = macroblock.prediction_begin;
         prediction_row < prediction_terminal;
         ++prediction_row) {
      auto& prediction = predictions[prediction_row];
      if (prediction.kind != avc_mb_direct) continue;
      const AvcPredictionProgramRow* colocated =
          colocated_macroblock.valid == 0
          ? nullptr
          : direct_prediction_at(
              colocated_macroblock,predictions,prediction_capacity,
              prediction.x4,prediction.y4);
      int colocated_list = 0;
      int colocated_reference = -1;
      int colocated_motion_x = 0;
      int colocated_motion_y = 0;
      if (colocated != nullptr && (colocated->list_mask & 1) != 0) {
        colocated_reference = colocated->reference0;
        colocated_motion_x = colocated->motion_x0;
        colocated_motion_y = colocated->motion_y0;
      } else if (colocated != nullptr && (colocated->list_mask & 2) != 0) {
        colocated_list = 1;
        colocated_reference = colocated->reference1;
        colocated_motion_x = colocated->motion_x1;
        colocated_motion_y = colocated->motion_y1;
      }
      if (slice[slice_direct_spatial_mv_prediction] != 0) {
        const bool colocated_zero = colocated_packet_valid &&
            frame_long_term[colocated_packet] == 0 &&
            colocated_reference == 0 &&
            colocated_motion_x >= -1 && colocated_motion_x <= 1 &&
            colocated_motion_y >= -1 && colocated_motion_y <= 1;
        if (colocated_zero) {
          if ((prediction.list_mask & 1) != 0 && prediction.reference0 == 0) {
            prediction.motion_x0 = 0;
            prediction.motion_y0 = 0;
          }
          if ((prediction.list_mask & 2) != 0 && prediction.reference1 == 0) {
            prediction.motion_x1 = 0;
            prediction.motion_y1 = 0;
          }
        }
        continue;
      }
      int reference0 = 0;
      if (colocated != nullptr && colocated_reference >= 0) {
        reference0 = map_colocated_reference(
            colocated_macroblock.nal,colocated_list,colocated_reference,
            macroblock.nal,slice_reference_ids,slice_reference_counts);
        if (reference0 < 0) {
          atomicCAS(status,0,4);
          continue;
        }
      }
      const std::int64_t packet0 = slice_reference_ids[
          (static_cast<std::int64_t>(macroblock.nal) * 2) * 32 + reference0];
      const std::int64_t packet1 = slice_reference_ids[
          (static_cast<std::int64_t>(macroblock.nal) * 2 + 1) * 32];
      if (packet0 < 0 || packet0 >= packet_capacity ||
          packet1 < 0 || packet1 >= packet_capacity) {
        atomicCAS(status,0,5);
        continue;
      }
      int motion_x0 = colocated_motion_x;
      int motion_y0 = colocated_motion_y;
      int motion_x1 = 0;
      int motion_y1 = 0;
      const int td = clip_direct_distance(frame_poc[packet1] - frame_poc[packet0]);
      if (frame_long_term[packet0] == 0 && td != 0) {
        const int tb = clip_direct_distance(frame_poc[packet] - frame_poc[packet0]);
        const int tx = (16384 + (td < 0 ? -td : td) / 2) / td;
        const int scale = clip_direct_scale((tb * tx + 32) >> 6);
        motion_x0 = (scale * colocated_motion_x + 128) >> 8;
        motion_y0 = (scale * colocated_motion_y + 128) >> 8;
        motion_x1 = motion_x0 - colocated_motion_x;
        motion_y1 = motion_y0 - colocated_motion_y;
      }
      prediction.list_mask = 3;
      prediction.reference0 = static_cast<std::int8_t>(reference0);
      prediction.reference1 = 0;
      prediction.motion_x0 = static_cast<std::int16_t>(motion_x0);
      prediction.motion_y0 = static_cast<std::int16_t>(motion_y0);
      prediction.motion_x1 = static_cast<std::int16_t>(motion_x1);
      prediction.motion_y1 = static_cast<std::int16_t>(motion_y1);
    }
  }
}

void resolve_avc_direct_predictions_cuda_out(
    const at::Tensor& topology,
    std::int64_t macroblocks_per_packet,
    const at::Tensor& predictions,
    const at::Tensor& slices,
    const at::Tensor& sequence_values,
    const at::Tensor& picture_values,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& slice_reference_counts,
    const at::Tensor& frame_poc,
    const at::Tensor& frame_long_term,
    const at::Tensor& status) {
  TORCH_CHECK(
      topology.is_cuda() && topology.scalar_type() == at::kByte &&
          topology.dim() == 2 &&
          topology.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          predictions.dim() == 2 &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow) &&
          macroblocks_per_packet > 0,
      "AVC direct prediction program carriers are invalid");
  TORCH_CHECK(
      slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 && slices.size(1) == kAvcSliceHeaderWidth &&
          sequence_values.is_cuda() &&
          sequence_values.scalar_type() == at::kLong &&
          sequence_values.size(1) == kAvcSequenceParameterWidth &&
          picture_values.is_cuda() &&
          picture_values.scalar_type() == at::kLong &&
          picture_values.size(1) == kAvcPictureParameterWidth,
      "AVC direct prediction parameter carriers are invalid");
  TORCH_CHECK(
      slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          slice_reference_ids.size(1) == 2 &&
          slice_reference_ids.size(2) == 32 &&
          slice_reference_counts.is_cuda() &&
          slice_reference_counts.scalar_type() == at::kByte &&
          slice_reference_counts.dim() == 2 &&
          slice_reference_counts.size(1) == 2 &&
          frame_poc.is_cuda() && frame_poc.scalar_type() == at::kInt &&
          frame_long_term.is_cuda() &&
          frame_long_term.scalar_type() == at::kByte &&
          frame_poc.numel() == frame_long_term.numel() &&
          status.is_cuda() && status.scalar_type() == at::kInt &&
          status.numel() == 1,
      "AVC direct prediction reference carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(topology.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
  const int blocks = static_cast<int>((topology.size(0) + kDirectThreads - 1) /
      kDirectThreads);
  resolve_avc_direct_predictions_kernel<<<blocks,kDirectThreads,0,stream>>>(
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology.data_ptr<std::uint8_t>()),topology.size(0),
      macroblocks_per_packet,
      reinterpret_cast<AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      slices.data_ptr<std::int64_t>(),slices.size(0),
      sequence_values.data_ptr<std::int64_t>(),sequence_values.size(0),
      picture_values.data_ptr<std::int64_t>(),picture_values.size(0),
      slice_reference_ids.data_ptr<std::int64_t>(),
      slice_reference_counts.data_ptr<std::uint8_t>(),
      frame_poc.data_ptr<std::int32_t>(),
      frame_long_term.data_ptr<std::uint8_t>(),frame_poc.numel(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "resolve_avc_direct_predictions_out(Tensor topology, "
      "int macroblocks_per_packet, Tensor(a!) predictions, Tensor slices, "
      "Tensor sequence_values, Tensor picture_values, "
      "Tensor slice_reference_ids, Tensor slice_reference_counts, "
      "Tensor frame_poc, Tensor frame_long_term, Tensor(b!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "resolve_avc_direct_predictions_out",
      &attn_demo::video::resolve_avc_direct_predictions_cuda_out);
}
