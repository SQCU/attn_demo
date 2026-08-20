#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace attn_demo::video {

constexpr std::size_t kAvcSequenceParameterWidth = 36;
constexpr std::size_t kAvcPictureParameterWidth = 24;

enum AvcSequenceField : std::size_t {
  sps_id = 0,
  sps_profile_idc,
  sps_level_idc,
  sps_chroma_format_idc,
  sps_separate_colour_plane,
  sps_bit_depth_luma,
  sps_bit_depth_chroma,
  sps_transform_bypass,
  sps_log2_max_frame_num,
  sps_pic_order_count_type,
  sps_log2_max_pic_order_count_lsb,
  sps_delta_pic_order_always_zero,
  sps_offset_non_ref,
  sps_offset_top_bottom,
  sps_num_ref_cycle,
  sps_expected_delta_per_cycle,
  sps_max_reference_frames,
  sps_gaps_allowed,
  sps_width_macroblocks,
  sps_height_map_units,
  sps_frame_macroblocks_only,
  sps_mb_adaptive_frame_field,
  sps_direct_8x8_inference,
  sps_crop_left,
  sps_crop_right,
  sps_crop_top,
  sps_crop_bottom,
  sps_coded_width,
  sps_coded_height,
  sps_display_width,
  sps_display_height,
  sps_vui_present,
  sps_video_full_range,
  sps_colour_primaries,
  sps_transfer_characteristics,
  sps_matrix_coefficients,
};

enum AvcPictureField : std::size_t {
  pps_id = 0,
  pps_sequence_id,
  pps_entropy_coding_mode,
  pps_bottom_field_order_present,
  pps_num_slice_groups,
  pps_slice_group_map_type,
  pps_num_ref_idx_l0_default,
  pps_num_ref_idx_l1_default,
  pps_weighted_prediction,
  pps_weighted_bipred_idc,
  pps_initial_qp,
  pps_initial_qs,
  pps_chroma_qp_offset,
  pps_deblocking_filter_control_present,
  pps_constrained_intra_prediction,
  pps_redundant_picture_count_present,
  pps_transform_8x8_mode,
  pps_second_chroma_qp_offset,
};

using AvcSequenceValues = std::array<std::int64_t, kAvcSequenceParameterWidth>;
using AvcPictureValues = std::array<std::int64_t, kAvcPictureParameterWidth>;

struct AvcParameterSetRelation {
  std::vector<AvcSequenceValues> sequence;
  std::vector<AvcPictureValues> picture;
};

AvcParameterSetRelation parse_avc_decoder_configuration(
    const std::uint8_t* bytes,
    std::size_t size);

}  // namespace attn_demo::video
