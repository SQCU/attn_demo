#pragma once

#include "avc_parameter_sets.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace attn_demo::video {

constexpr std::size_t kAvcSliceHeaderWidth = 30;

enum AvcSliceField : std::size_t {
  slice_packet_id = 0,
  slice_nal_id,
  slice_nal_type,
  slice_nal_reference_idc,
  slice_first_macroblock,
  slice_type,
  slice_picture_parameter_id,
  slice_frame_num,
  slice_field_picture,
  slice_bottom_field,
  slice_idr_picture_id,
  slice_pic_order_count_lsb,
  slice_delta_pic_order_bottom,
  slice_delta_pic_order_0,
  slice_delta_pic_order_1,
  slice_redundant_picture_count,
  slice_reference_count_l0,
  slice_reference_count_l1,
  slice_cabac_init_idc,
  slice_qp,
  slice_disable_deblocking_filter_idc,
  slice_alpha_c0_offset,
  slice_beta_offset,
  slice_data_bit_offset,
  slice_direct_spatial_mv_prediction,
  slice_sp_for_switch,
  slice_qs,
  slice_entropy_coding_mode,
  slice_luma_log2_weight_denom,
  slice_chroma_log2_weight_denom,
};

using AvcSliceValues = std::array<std::int64_t, kAvcSliceHeaderWidth>;

std::vector<AvcSliceValues> parse_avc_slice_headers(
    const std::uint8_t* packet_bytes,
    const std::int64_t* nal_offsets,
    const std::int64_t* nal_sizes,
    const std::int64_t* nal_packet_ids,
    std::size_t nal_count,
    const std::vector<AvcSequenceValues>& sequence,
    const std::vector<AvcPictureValues>& picture);

}  // namespace attn_demo::video
