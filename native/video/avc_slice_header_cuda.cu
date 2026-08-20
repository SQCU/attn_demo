#include "avc_parameter_sets.h"
#include "avc_prediction_metadata_cuda.cuh"
#include "avc_slice_headers.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kHeaderThreads = 256;

struct DeviceBits {
  const std::uint8_t* bytes;
  std::int64_t size;
  std::int64_t bit;
  std::int32_t error;

  __device__ std::uint64_t read(unsigned count) {
    if (count > 64 || bit + static_cast<std::int64_t>(count) > size * 8) {
      error = 1;
      return 0;
    }
    std::uint64_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 1) |
          ((bytes[bit >> 3] >> (7 - (bit & 7))) & 1);
      ++bit;
    }
    return value;
  }

  __device__ bool flag() { return read(1) != 0; }

  __device__ std::uint64_t ue() {
    unsigned leading = 0;
    while (!flag() && error == 0) {
      ++leading;
      if (leading > 63) {
        error = 2;
      }
    }
    if (error != 0) {
      return 0;
    }
    const std::uint64_t suffix = leading == 0 ? 0 : read(leading);
    return ((std::uint64_t{1} << leading) - 1) + suffix;
  }

  __device__ std::int64_t se() {
    const std::uint64_t code = ue();
    const std::int64_t magnitude = static_cast<std::int64_t>((code + 1) >> 1);
    return (code & 1) != 0 ? magnitude : -magnitude;
  }

  __device__ void cabac_alignment() {
    while ((bit & 7) != 0 && error == 0) {
      if (!flag()) {
        error = 3;
      }
    }
  }
};

__device__ const std::int64_t* find_row(
    const std::int64_t* rows,
    std::int64_t count,
    std::int64_t width,
    std::int64_t identity) {
  for (std::int64_t row = 0; row < count; ++row) {
    if (rows[row * width] == identity) {
      return rows + row * width;
    }
  }
  return nullptr;
}

__device__ void parse_reference_list(
    DeviceBits* bits,
    std::int64_t slice_type,
    std::int64_t nal,
    AvcPredictionMetadataWriter* metadata) {
  if (slice_type == 2 || slice_type == 4) {
    return;
  }
  const int lists = slice_type == 1 ? 2 : 1;
  for (int list = 0; list < lists; ++list) {
    if (!bits->flag()) {
      continue;
    }
    while (bits->error == 0) {
      const std::uint64_t operation = bits->ue();
      if (operation == 3) {
        break;
      }
      if (operation > 2) {
        bits->error = 4;
        break;
      }
      const std::int64_t operand = bits->ue();
      publish_avc_reference_modification(
          metadata,nal,list,static_cast<int>(operation),operand);
    }
  }
}

__device__ void parse_prediction_weight_list(
    DeviceBits* bits,
    std::int64_t count,
    std::int64_t chroma_array_type,
    std::int64_t nal,
    int list,
    int luma_denom,
    int chroma_denom,
    AvcPredictionMetadataWriter* metadata) {
  for (std::int64_t reference = 0;
       reference < count && bits->error == 0;
       ++reference) {
    const bool luma_present = bits->flag();
    int luma_weight = 1 << luma_denom;
    int luma_offset = 0;
    if (luma_present) {
      luma_weight = static_cast<int>(bits->se());
      luma_offset = static_cast<int>(bits->se());
    }
    bool chroma_present = false;
    int chroma_weight[2] = {1 << chroma_denom,1 << chroma_denom};
    int chroma_offset[2] = {0,0};
    if (chroma_array_type != 0) {
      chroma_present = bits->flag();
    }
    if (chroma_present) {
      for (int component = 0; component < 2; ++component) {
        chroma_weight[component] = static_cast<int>(bits->se());
        chroma_offset[component] = static_cast<int>(bits->se());
      }
    }
    publish_avc_prediction_weight(
        metadata,nal,list,static_cast<int>(reference),
        luma_weight,luma_offset,
        chroma_weight[0],chroma_offset[0],
        chroma_weight[1],chroma_offset[1],
        static_cast<int>(luma_present) |
            (static_cast<int>(chroma_present) << 1));
  }
}

__device__ void parse_prediction_weights(
    DeviceBits* bits,
    const std::int64_t* sequence,
    std::int64_t slice_type,
    std::int64_t l0,
    std::int64_t l1,
    std::int64_t nal,
    std::int64_t* values,
    AvcPredictionMetadataWriter* metadata) {
  const int luma_denom = static_cast<int>(bits->ue());
  const std::int64_t chroma = sequence[sps_separate_colour_plane]
      ? 0
      : sequence[sps_chroma_format_idc];
  int chroma_denom = 0;
  if (chroma != 0) {
    chroma_denom = static_cast<int>(bits->ue());
  }
  values[slice_luma_log2_weight_denom] = luma_denom;
  values[slice_chroma_log2_weight_denom] = chroma_denom;
  parse_prediction_weight_list(
      bits,l0,chroma,nal,0,luma_denom,chroma_denom,metadata);
  if (slice_type == 1) {
    parse_prediction_weight_list(
        bits,l1,chroma,nal,1,luma_denom,chroma_denom,metadata);
  }
}

__device__ void parse_reference_marking(
    DeviceBits* bits,
    std::int64_t nal_type,
    std::int64_t nal,
    AvcPredictionMetadataWriter* metadata) {
  if (nal_type == 5) {
    const std::int64_t no_output_of_prior_pics = bits->flag();
    const std::int64_t long_term_reference = bits->flag();
    publish_avc_reference_marking(
        metadata,nal,7,no_output_of_prior_pics,0,0,0);
    publish_avc_reference_marking(
        metadata,nal,8,long_term_reference,0,0,0);
    return;
  }
  if (!bits->flag()) {
    return;
  }
  while (bits->error == 0) {
    const std::uint64_t operation = bits->ue();
    if (operation == 0) {
      break;
    }
    std::int64_t difference = 0;
    std::int64_t long_term_pic_num = 0;
    std::int64_t long_term_frame_idx = 0;
    std::int64_t max_long_term_frame_idx_plus1 = 0;
    if (operation == 1 || operation == 3) difference = bits->ue();
    if (operation == 2) long_term_pic_num = bits->ue();
    if (operation == 3 || operation == 6) long_term_frame_idx = bits->ue();
    if (operation == 4) max_long_term_frame_idx_plus1 = bits->ue();
    if (operation > 6) {
      bits->error = 5;
      return;
    }
    publish_avc_reference_marking(
        metadata,nal,static_cast<int>(operation),difference,
        long_term_pic_num,long_term_frame_idx,
        max_long_term_frame_idx_plus1);
  }
}

__global__ void parse_avc_slice_headers_kernel(
    const std::uint8_t* rbsp,
    const std::int64_t* nal_offsets,
    const std::int64_t* rbsp_sizes,
    const std::int64_t* nal_packet_ids,
    std::int64_t nal_count,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* pictures,
    std::int64_t picture_count,
    AvcPredictionMetadataOutput metadata,
    std::int64_t* slices,
    std::uint8_t* valid,
    std::int32_t* status) {
  const std::int64_t nal =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (nal >= nal_count) {
    return;
  }
  std::int64_t* values = slices + nal * kAvcSliceHeaderWidth;
  AvcPredictionMetadataWriter metadata_writer;
  initialize_avc_prediction_metadata_writer(
      &metadata_writer,&metadata,nal);
  for (std::size_t field = 0; field < kAvcSliceHeaderWidth; ++field) {
    values[field] = 0;
  }
  valid[nal] = 0;
  status[nal] = 0;
  const std::int64_t size = rbsp_sizes[nal];
  if (size == 0) {
    return;
  }
  if (size == 1) {
    status[nal] = -1;
    return;
  }
  const std::uint8_t* bytes = rbsp + nal_offsets[nal];
  const std::int64_t nal_type = bytes[0] & 0x1f;
  if (nal_type != 1 && nal_type != 5) {
    return;
  }
  const std::int64_t reference_idc = (bytes[0] >> 5) & 3;
  DeviceBits bits{bytes + 1, size - 1, 0, 0};
  values[slice_packet_id] = nal_packet_ids[nal];
  values[slice_nal_id] = nal;
  values[slice_nal_type] = nal_type;
  values[slice_nal_reference_idc] = reference_idc;
  values[slice_first_macroblock] = bits.ue();
  values[slice_type] = static_cast<std::int64_t>(bits.ue() % 5);
  values[slice_picture_parameter_id] = bits.ue();
  const std::int64_t* picture = find_row(
      pictures,
      picture_count,
      kAvcPictureParameterWidth,
      values[slice_picture_parameter_id]);
  if (picture == nullptr) {
    status[nal] = -2;
    return;
  }
  const std::int64_t* sequence = find_row(
      sequences,
      sequence_count,
      kAvcSequenceParameterWidth,
      picture[pps_sequence_id]);
  if (sequence == nullptr) {
    status[nal] = -3;
    return;
  }
  if (sequence[sps_separate_colour_plane] != 0) {
    bits.read(2);
  }
  values[slice_frame_num] = bits.read(
      static_cast<unsigned>(sequence[sps_log2_max_frame_num]));
  if (sequence[sps_frame_macroblocks_only] == 0) {
    values[slice_field_picture] = bits.flag();
    if (values[slice_field_picture] != 0) {
      values[slice_bottom_field] = bits.flag();
    }
  }
  if (nal_type == 5) {
    values[slice_idr_picture_id] = bits.ue();
  }
  if (sequence[sps_pic_order_count_type] == 0) {
    values[slice_pic_order_count_lsb] = bits.read(
        static_cast<unsigned>(sequence[sps_log2_max_pic_order_count_lsb]));
    if (picture[pps_bottom_field_order_present] != 0 &&
        values[slice_field_picture] == 0) {
      values[slice_delta_pic_order_bottom] = bits.se();
    }
  } else if (sequence[sps_pic_order_count_type] == 1 &&
             sequence[sps_delta_pic_order_always_zero] == 0) {
    values[slice_delta_pic_order_0] = bits.se();
    if (picture[pps_bottom_field_order_present] != 0 &&
        values[slice_field_picture] == 0) {
      values[slice_delta_pic_order_1] = bits.se();
    }
  }
  if (picture[pps_redundant_picture_count_present] != 0) {
    values[slice_redundant_picture_count] = bits.ue();
  }
  if (values[slice_type] == 1) {
    values[slice_direct_spatial_mv_prediction] = bits.flag();
  }
  values[slice_reference_count_l0] = picture[pps_num_ref_idx_l0_default];
  values[slice_reference_count_l1] = picture[pps_num_ref_idx_l1_default];
  if (values[slice_type] == 0 || values[slice_type] == 1 ||
      values[slice_type] == 3) {
    if (bits.flag()) {
      values[slice_reference_count_l0] = bits.ue() + 1;
      if (values[slice_type] == 1) {
        values[slice_reference_count_l1] = bits.ue() + 1;
      }
    }
  }
  parse_reference_list(&bits,values[slice_type],nal,&metadata_writer);
  const bool weighted =
      (picture[pps_weighted_prediction] != 0 &&
       (values[slice_type] == 0 || values[slice_type] == 3)) ||
      (picture[pps_weighted_bipred_idc] == 1 && values[slice_type] == 1);
  if (weighted) {
    parse_prediction_weights(
        &bits,
        sequence,
        values[slice_type],
        values[slice_reference_count_l0],
        values[slice_reference_count_l1],
        nal,
        values,
        &metadata_writer);
  }
  if (reference_idc != 0) {
    parse_reference_marking(&bits,nal_type,nal,&metadata_writer);
  }
  if (picture[pps_entropy_coding_mode] != 0 &&
      values[slice_type] != 2 && values[slice_type] != 4) {
    values[slice_cabac_init_idc] = bits.ue();
  }
  values[slice_qp] = picture[pps_initial_qp] + bits.se();
  if (values[slice_type] == 3 || values[slice_type] == 4) {
    if (values[slice_type] == 3) {
      values[slice_sp_for_switch] = bits.flag();
    }
    values[slice_qs] = picture[pps_initial_qs] + bits.se();
  }
  if (picture[pps_deblocking_filter_control_present] != 0) {
    values[slice_disable_deblocking_filter_idc] = bits.ue();
    if (values[slice_disable_deblocking_filter_idc] != 1) {
      values[slice_alpha_c0_offset] = bits.se() * 2;
      values[slice_beta_offset] = bits.se() * 2;
    }
  }
  if (picture[pps_num_slice_groups] > 1 &&
      picture[pps_slice_group_map_type] >= 3 &&
      picture[pps_slice_group_map_type] <= 5) {
    bits.error = 6;
  }
  values[slice_entropy_coding_mode] = picture[pps_entropy_coding_mode];
  if (picture[pps_entropy_coding_mode] != 0) {
    bits.cabac_alignment();
  }
  values[slice_data_bit_offset] = bits.bit;
  if (bits.error != 0) {
    status[nal] = bits.error;
    return;
  }
  valid[nal] = 1;
}

void parse_avc_slice_headers_cuda_out(
    const at::Tensor& rbsp,
    const at::Tensor& nal_offsets,
    const at::Tensor& rbsp_sizes,
    const at::Tensor& nal_packet_ids,
    const at::Tensor& sequences,
    const at::Tensor& pictures,
    const at::Tensor& reference_modifications,
    const at::Tensor& prediction_weights,
    const at::Tensor& reference_markings,
    const at::Tensor& metadata_logical_counts,
    const at::Tensor& metadata_page_counts,
    const at::Tensor& reference_modification_page_lengths,
    const at::Tensor& prediction_weight_page_lengths,
    const at::Tensor& reference_marking_page_lengths,
    const at::Tensor& reference_modification_page_next,
    const at::Tensor& prediction_weight_page_next,
    const at::Tensor& reference_marking_page_next,
    const at::Tensor& metadata_nal_page_heads,
    const at::Tensor& metadata_overflow_status,
    const at::Tensor& slices,
    const at::Tensor& valid,
    const at::Tensor& status) {
  TORCH_CHECK(rbsp.is_cuda() && rbsp.scalar_type() == at::kByte,
              "AVC RBSP must be CUDA uint8");
  TORCH_CHECK(nal_offsets.is_cuda() && nal_offsets.scalar_type() == at::kLong,
              "AVC NAL offsets must be CUDA int64");
  TORCH_CHECK(rbsp_sizes.is_cuda() && rbsp_sizes.scalar_type() == at::kLong,
              "AVC RBSP sizes must be CUDA int64");
  TORCH_CHECK(nal_packet_ids.is_cuda() &&
                  nal_packet_ids.scalar_type() == at::kLong,
              "AVC packet ids must be CUDA int64");
  TORCH_CHECK(sequences.is_cuda() && sequences.scalar_type() == at::kLong &&
                  sequences.size(1) == kAvcSequenceParameterWidth,
              "AVC SPS relation must be CUDA int64 with its public width");
  TORCH_CHECK(pictures.is_cuda() && pictures.scalar_type() == at::kLong &&
                  pictures.size(1) == kAvcPictureParameterWidth,
              "AVC PPS relation must be CUDA int64 with its public width");
  TORCH_CHECK(
      reference_modifications.is_cuda() &&
          reference_modifications.scalar_type() == at::kByte &&
          reference_modifications.dim() == 2 &&
          reference_modifications.size(1) ==
              sizeof(AvcReferenceListModificationRow),
      "AVC reference-list modifications have the wrong carrier");
  TORCH_CHECK(
      prediction_weights.is_cuda() &&
          prediction_weights.scalar_type() == at::kByte &&
          prediction_weights.dim() == 2 &&
          prediction_weights.size(1) == sizeof(AvcPredictionWeightRow),
      "AVC prediction weights have the wrong carrier");
  TORCH_CHECK(
      reference_markings.is_cuda() &&
          reference_markings.scalar_type() == at::kByte &&
          reference_markings.dim() == 2 &&
          reference_markings.size(1) == sizeof(AvcReferenceMarkingRow),
      "AVC reference markings have the wrong carrier");
  TORCH_CHECK(
      metadata_logical_counts.is_cuda() &&
          metadata_logical_counts.scalar_type() == at::kLong &&
          metadata_logical_counts.numel() == 3 &&
          metadata_page_counts.is_cuda() &&
          metadata_page_counts.scalar_type() == at::kLong &&
          metadata_page_counts.numel() == 3 &&
          metadata_overflow_status.is_cuda() &&
          metadata_overflow_status.scalar_type() == at::kInt &&
          metadata_overflow_status.numel() == 1,
      "AVC prediction metadata count state is invalid");
  TORCH_CHECK(
      reference_modification_page_lengths.is_cuda() &&
          reference_modification_page_lengths.scalar_type() == at::kInt &&
          prediction_weight_page_lengths.is_cuda() &&
          prediction_weight_page_lengths.scalar_type() == at::kInt &&
          reference_marking_page_lengths.is_cuda() &&
          reference_marking_page_lengths.scalar_type() == at::kInt &&
          reference_modification_page_next.is_cuda() &&
          reference_modification_page_next.scalar_type() == at::kLong &&
          prediction_weight_page_next.is_cuda() &&
          prediction_weight_page_next.scalar_type() == at::kLong &&
          reference_marking_page_next.is_cuda() &&
          reference_marking_page_next.scalar_type() == at::kLong &&
          metadata_nal_page_heads.is_cuda() &&
          metadata_nal_page_heads.scalar_type() == at::kLong &&
          metadata_nal_page_heads.dim() == 2 &&
          metadata_nal_page_heads.size(1) == 3,
      "AVC prediction metadata page relation is invalid");
  TORCH_CHECK(slices.is_cuda() && slices.scalar_type() == at::kLong &&
                  slices.size(1) == kAvcSliceHeaderWidth,
              "AVC slice output must be CUDA int64 with its public width");
  TORCH_CHECK(valid.is_cuda() && valid.scalar_type() == at::kByte,
              "AVC slice validity must be CUDA uint8");
  TORCH_CHECK(status.is_cuda() && status.scalar_type() == at::kInt,
              "AVC slice status must be CUDA int32");
  const std::int64_t count = rbsp_sizes.numel();
  TORCH_CHECK(nal_offsets.numel() == count &&
                  nal_packet_ids.numel() == count &&
                  slices.size(0) >= count && valid.numel() >= count &&
                  status.numel() >= count,
              "AVC device slice relation capacities disagree");
  const auto guard = c10::cuda::CUDAGuard(rbsp.device());
  if (count == 0) {
    return;
  }
  C10_CUDA_CHECK(cudaMemsetAsync(
      metadata_logical_counts.data_ptr<std::int64_t>(),0,
      3 * sizeof(std::int64_t),c10::cuda::getCurrentCUDAStream()));
  C10_CUDA_CHECK(cudaMemsetAsync(
      metadata_page_counts.data_ptr<std::int64_t>(),0,
      3 * sizeof(std::int64_t),c10::cuda::getCurrentCUDAStream()));
  C10_CUDA_CHECK(cudaMemsetAsync(
      metadata_overflow_status.data_ptr<std::int32_t>(),0,
      sizeof(std::int32_t),c10::cuda::getCurrentCUDAStream()));
  const unsigned blocks = static_cast<unsigned>(
      (count + kHeaderThreads - 1) / kHeaderThreads);
  parse_avc_slice_headers_kernel<<<
      blocks,
      kHeaderThreads,
      0,
      c10::cuda::getCurrentCUDAStream()>>>(
      rbsp.data_ptr<std::uint8_t>(),
      nal_offsets.data_ptr<std::int64_t>(),
      rbsp_sizes.data_ptr<std::int64_t>(),
      nal_packet_ids.data_ptr<std::int64_t>(),
      count,
      sequences.data_ptr<std::int64_t>(),
      sequences.size(0),
      pictures.data_ptr<std::int64_t>(),
      pictures.size(0),
      AvcPredictionMetadataOutput{
          reinterpret_cast<AvcReferenceListModificationRow*>(
              reference_modifications.data_ptr<std::uint8_t>()),
          reference_modifications.size(0),
          reinterpret_cast<AvcPredictionWeightRow*>(
              prediction_weights.data_ptr<std::uint8_t>()),
          prediction_weights.size(0),
          reinterpret_cast<AvcReferenceMarkingRow*>(
              reference_markings.data_ptr<std::uint8_t>()),
          reference_markings.size(0),
          metadata_logical_counts.data_ptr<std::int64_t>(),
          metadata_page_counts.data_ptr<std::int64_t>(),
          reference_modification_page_lengths.data_ptr<std::int32_t>(),
          prediction_weight_page_lengths.data_ptr<std::int32_t>(),
          reference_marking_page_lengths.data_ptr<std::int32_t>(),
          reference_modification_page_next.data_ptr<std::int64_t>(),
          prediction_weight_page_next.data_ptr<std::int64_t>(),
          reference_marking_page_next.data_ptr<std::int64_t>(),
          metadata_nal_page_heads.data_ptr<std::int64_t>(),
          metadata_overflow_status.data_ptr<std::int32_t>()},
      slices.data_ptr<std::int64_t>(),
      valid.data_ptr<std::uint8_t>(),
      status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "parse_avc_slice_headers_out(Tensor rbsp, Tensor nal_offsets, "
      "Tensor rbsp_sizes, Tensor nal_packet_ids, Tensor sequences, "
      "Tensor pictures, Tensor(a!) reference_modifications, "
      "Tensor(b!) prediction_weights, Tensor(c!) reference_markings, "
      "Tensor(d!) metadata_logical_counts, "
      "Tensor(e!) metadata_page_counts, "
      "Tensor(f!) reference_modification_page_lengths, "
      "Tensor(g!) prediction_weight_page_lengths, "
      "Tensor(h!) reference_marking_page_lengths, "
      "Tensor(i!) reference_modification_page_next, "
      "Tensor(j!) prediction_weight_page_next, "
      "Tensor(k!) reference_marking_page_next, "
      "Tensor(l!) metadata_nal_page_heads, "
      "Tensor(m!) metadata_overflow_status, Tensor(n!) slices, "
      "Tensor(o!) valid, Tensor(p!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "parse_avc_slice_headers_out",
      &attn_demo::video::parse_avc_slice_headers_cuda_out);
}
