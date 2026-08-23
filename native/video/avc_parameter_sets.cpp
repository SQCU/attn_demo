#include "avc_parameter_sets.h"

#include "rbsp.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace attn_demo::video {
namespace {

std::uint16_t read_u16(const std::uint8_t* bytes) {
  return static_cast<std::uint16_t>(
      (static_cast<std::uint16_t>(bytes[0]) << 8) | bytes[1]);
}

bool extended_profile(std::int64_t profile) {
  switch (profile) {
    case 44:
    case 83:
    case 86:
    case 100:
    case 110:
    case 118:
    case 122:
    case 128:
    case 134:
    case 135:
    case 138:
    case 139:
    case 244:
      return true;
    default:
      return false;
  }
}

void validate_admitted_sequence(const AvcSequenceValues& values) {
  if (values[sps_chroma_format_idc] != 1 ||
      values[sps_separate_colour_plane] != 0 ||
      values[sps_bit_depth_luma] != 8 ||
      values[sps_bit_depth_chroma] != 8 ||
      values[sps_transform_bypass] != 0 ||
      values[sps_frame_macroblocks_only] != 1 ||
      values[sps_pic_order_count_type] != 0) {
    throw std::runtime_error(
        "direct AVC compiler admits progressive 8-bit 4:2:0 with POC type 0");
  }
}

void validate_admitted_picture(const AvcPictureValues& values) {
  if (values[pps_entropy_coding_mode] != 1 ||
      values[pps_num_slice_groups] != 1) {
    throw std::runtime_error(
        "direct AVC compiler admits CABAC with one slice group");
  }
}

AvcSequenceValues parse_sequence(const std::uint8_t* nal, std::size_t size) {
  if (size < 2 || (nal[0] & 0x1f) != 7) {
    throw std::runtime_error("AVC configuration contains an invalid SPS NAL");
  }
  RbspBitReader bits(remove_emulation_prevention(nal + 1, size - 1));
  AvcSequenceValues values{};
  values[sps_profile_idc] = static_cast<std::int64_t>(bits.read_bits(8));
  bits.read_bits(8);
  values[sps_level_idc] = static_cast<std::int64_t>(bits.read_bits(8));
  values[sps_id] = static_cast<std::int64_t>(bits.read_ue());
  values[sps_chroma_format_idc] = 1;
  values[sps_bit_depth_luma] = 8;
  values[sps_bit_depth_chroma] = 8;
  values[sps_colour_primaries] = 2;
  values[sps_transfer_characteristics] = 2;
  values[sps_matrix_coefficients] = 2;
  if (extended_profile(values[sps_profile_idc])) {
    values[sps_chroma_format_idc] = static_cast<std::int64_t>(bits.read_ue());
    if (values[sps_chroma_format_idc] == 3) {
      values[sps_separate_colour_plane] = bits.read_flag();
    }
    values[sps_bit_depth_luma] = static_cast<std::int64_t>(bits.read_ue()) + 8;
    values[sps_bit_depth_chroma] = static_cast<std::int64_t>(bits.read_ue()) + 8;
    values[sps_transform_bypass] = bits.read_flag();
    if (bits.read_flag()) {
      const unsigned count = values[sps_chroma_format_idc] == 3 ? 12 : 8;
      for (unsigned index = 0; index < count; ++index) {
        if (bits.read_flag()) {
          throw std::runtime_error(
              "direct AVC compiler does not admit custom SPS scaling lists");
        }
      }
    }
  }
  values[sps_log2_max_frame_num] = static_cast<std::int64_t>(bits.read_ue()) + 4;
  values[sps_pic_order_count_type] = static_cast<std::int64_t>(bits.read_ue());
  if (values[sps_pic_order_count_type] == 0) {
    values[sps_log2_max_pic_order_count_lsb] =
        static_cast<std::int64_t>(bits.read_ue()) + 4;
  } else if (values[sps_pic_order_count_type] == 1) {
    values[sps_delta_pic_order_always_zero] = bits.read_flag();
    values[sps_offset_non_ref] = bits.read_se();
    values[sps_offset_top_bottom] = bits.read_se();
    values[sps_num_ref_cycle] = static_cast<std::int64_t>(bits.read_ue());
    std::int64_t expected = 0;
    for (std::int64_t index = 0; index < values[sps_num_ref_cycle]; ++index) {
      expected += bits.read_se();
    }
    values[sps_expected_delta_per_cycle] = expected;
  }
  values[sps_max_reference_frames] = static_cast<std::int64_t>(bits.read_ue());
  values[sps_gaps_allowed] = bits.read_flag();
  values[sps_width_macroblocks] = static_cast<std::int64_t>(bits.read_ue()) + 1;
  values[sps_height_map_units] = static_cast<std::int64_t>(bits.read_ue()) + 1;
  values[sps_frame_macroblocks_only] = bits.read_flag();
  if (!values[sps_frame_macroblocks_only]) {
    values[sps_mb_adaptive_frame_field] = bits.read_flag();
  }
  values[sps_direct_8x8_inference] = bits.read_flag();
  if (bits.read_flag()) {
    values[sps_crop_left] = static_cast<std::int64_t>(bits.read_ue());
    values[sps_crop_right] = static_cast<std::int64_t>(bits.read_ue());
    values[sps_crop_top] = static_cast<std::int64_t>(bits.read_ue());
    values[sps_crop_bottom] = static_cast<std::int64_t>(bits.read_ue());
  }
  values[sps_vui_present] = bits.read_flag();
  if (values[sps_vui_present]) {
    if (bits.read_flag()) {
      const std::uint32_t aspect_ratio_idc = bits.read_bits(8);
      if (aspect_ratio_idc == 255) {
        bits.read_bits(16);
        bits.read_bits(16);
      }
    }
    if (bits.read_flag()) {
      bits.read_flag();
    }
    if (bits.read_flag()) {
      bits.read_bits(3);
      values[sps_video_full_range] = bits.read_flag();
      if (bits.read_flag()) {
        values[sps_colour_primaries] = bits.read_bits(8);
        values[sps_transfer_characteristics] = bits.read_bits(8);
        values[sps_matrix_coefficients] = bits.read_bits(8);
      }
    }
  }
  values[sps_coded_width] = values[sps_width_macroblocks] * 16;
  values[sps_coded_height] = values[sps_height_map_units] *
      (2 - values[sps_frame_macroblocks_only]) * 16;
  const std::int64_t chroma = values[sps_chroma_format_idc];
  const std::int64_t separate = values[sps_separate_colour_plane];
  const std::int64_t chroma_array = separate ? 0 : chroma;
  const std::int64_t sub_width = chroma_array == 1 || chroma_array == 2 ? 2 : 1;
  const std::int64_t sub_height = chroma_array == 1 ? 2 : 1;
  const std::int64_t crop_unit_x = chroma_array == 0 ? 1 : sub_width;
  const std::int64_t crop_unit_y = chroma_array == 0
      ? 2 - values[sps_frame_macroblocks_only]
      : sub_height * (2 - values[sps_frame_macroblocks_only]);
  values[sps_display_width] = values[sps_coded_width] - crop_unit_x *
      (values[sps_crop_left] + values[sps_crop_right]);
  values[sps_display_height] = values[sps_coded_height] - crop_unit_y *
      (values[sps_crop_top] + values[sps_crop_bottom]);
  validate_admitted_sequence(values);
  return values;
}

AvcPictureValues parse_picture(
    const std::uint8_t* nal,
    std::size_t size,
    const std::unordered_map<std::int64_t, AvcSequenceValues>& sequences) {
  if (size < 2 || (nal[0] & 0x1f) != 8) {
    throw std::runtime_error("AVC configuration contains an invalid PPS NAL");
  }
  RbspBitReader bits(remove_emulation_prevention(nal + 1, size - 1));
  AvcPictureValues values{};
  values[pps_id] = static_cast<std::int64_t>(bits.read_ue());
  values[pps_sequence_id] = static_cast<std::int64_t>(bits.read_ue());
  values[pps_entropy_coding_mode] = bits.read_flag();
  values[pps_bottom_field_order_present] = bits.read_flag();
  values[pps_num_slice_groups] = static_cast<std::int64_t>(bits.read_ue()) + 1;
  if (values[pps_num_slice_groups] > 1) {
    values[pps_slice_group_map_type] = static_cast<std::int64_t>(bits.read_ue());
    const std::int64_t group_count = values[pps_num_slice_groups];
    if (values[pps_slice_group_map_type] == 0) {
      for (std::int64_t group = 0; group < group_count; ++group) {
        bits.read_ue();
      }
    } else if (values[pps_slice_group_map_type] == 2) {
      for (std::int64_t group = 0; group + 1 < group_count; ++group) {
        bits.read_ue();
        bits.read_ue();
      }
    } else if (
        values[pps_slice_group_map_type] == 3 ||
        values[pps_slice_group_map_type] == 4 ||
        values[pps_slice_group_map_type] == 5) {
      bits.read_flag();
      bits.read_ue();
    } else if (values[pps_slice_group_map_type] == 6) {
      const std::int64_t map_size = static_cast<std::int64_t>(bits.read_ue()) + 1;
      unsigned width = 0;
      while ((std::int64_t{1} << width) < group_count) {
        ++width;
      }
      for (std::int64_t index = 0; index < map_size; ++index) {
        bits.read_bits(width);
      }
    }
  }
  values[pps_num_ref_idx_l0_default] = static_cast<std::int64_t>(bits.read_ue()) + 1;
  values[pps_num_ref_idx_l1_default] = static_cast<std::int64_t>(bits.read_ue()) + 1;
  values[pps_weighted_prediction] = bits.read_flag();
  values[pps_weighted_bipred_idc] = static_cast<std::int64_t>(bits.read_bits(2));
  values[pps_initial_qp] = bits.read_se() + 26;
  values[pps_initial_qs] = bits.read_se() + 26;
  values[pps_chroma_qp_offset] = bits.read_se();
  values[pps_deblocking_filter_control_present] = bits.read_flag();
  values[pps_constrained_intra_prediction] = bits.read_flag();
  values[pps_redundant_picture_count_present] = bits.read_flag();
  values[pps_second_chroma_qp_offset] = values[pps_chroma_qp_offset];
  if (bits.more_rbsp_data()) {
    values[pps_transform_8x8_mode] = bits.read_flag();
    if (bits.read_flag()) {
      const auto sequence = sequences.find(values[pps_sequence_id]);
      if (sequence == sequences.end()) {
        throw std::runtime_error("PPS references an absent SPS");
      }
      const std::int64_t chroma = sequence->second[sps_chroma_format_idc];
      const unsigned count = 6 +
          (values[pps_transform_8x8_mode] ? (chroma != 3 ? 2 : 6) : 0);
      for (unsigned index = 0; index < count; ++index) {
        if (bits.read_flag()) {
          throw std::runtime_error(
              "direct AVC compiler does not admit custom PPS scaling lists");
        }
      }
    }
    values[pps_second_chroma_qp_offset] = bits.read_se();
  }
  validate_admitted_picture(values);
  return values;
}

}  // namespace

AvcParameterSetRelation parse_avc_decoder_configuration(
    const std::uint8_t* bytes,
    std::size_t size) {
  if (size < 7 || bytes[0] != 1) {
    throw std::runtime_error("invalid AVCDecoderConfigurationRecord");
  }
  std::size_t offset = 5;
  const unsigned sequence_count = bytes[offset++] & 0x1f;
  std::vector<std::pair<const std::uint8_t*, std::size_t>> sequence_nals;
  sequence_nals.reserve(sequence_count);
  for (unsigned index = 0; index < sequence_count; ++index) {
    if (offset + 2 > size) {
      throw std::runtime_error("truncated AVC SPS length");
    }
    const std::size_t length = read_u16(bytes + offset);
    offset += 2;
    if (offset + length > size) {
      throw std::runtime_error("truncated AVC SPS payload");
    }
    sequence_nals.emplace_back(bytes + offset, length);
    offset += length;
  }
  if (offset >= size) {
    throw std::runtime_error("AVC configuration has no PPS count");
  }
  const unsigned picture_count = bytes[offset++];
  std::vector<std::pair<const std::uint8_t*, std::size_t>> picture_nals;
  picture_nals.reserve(picture_count);
  for (unsigned index = 0; index < picture_count; ++index) {
    if (offset + 2 > size) {
      throw std::runtime_error("truncated AVC PPS length");
    }
    const std::size_t length = read_u16(bytes + offset);
    offset += 2;
    if (offset + length > size) {
      throw std::runtime_error("truncated AVC PPS payload");
    }
    picture_nals.emplace_back(bytes + offset, length);
    offset += length;
  }
  AvcParameterSetRelation relation;
  std::unordered_map<std::int64_t, AvcSequenceValues> sequences;
  relation.sequence.reserve(sequence_nals.size());
  relation.picture.reserve(picture_nals.size());
  for (const auto& [nal, length] : sequence_nals) {
    AvcSequenceValues values = parse_sequence(nal, length);
    sequences.emplace(values[sps_id], values);
    relation.sequence.push_back(values);
  }
  for (const auto& [nal, length] : picture_nals) {
    relation.picture.push_back(parse_picture(nal, length, sequences));
  }
  return relation;
}

}  // namespace attn_demo::video
