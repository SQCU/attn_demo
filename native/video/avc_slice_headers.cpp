#include "avc_slice_headers.h"

#include "rbsp.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace attn_demo::video {
namespace {

using SequenceMap = std::unordered_map<std::int64_t, AvcSequenceValues>;
using PictureMap = std::unordered_map<std::int64_t, AvcPictureValues>;

void skip_ref_pic_list_modification(
    RbspBitReader* bits,
    std::int64_t normalized_slice_type) {
  if (normalized_slice_type == 2 || normalized_slice_type == 4) {
    return;
  }
  if (bits->read_flag()) {
    while (true) {
      const std::uint64_t operation = bits->read_ue();
      if (operation == 3) {
        break;
      }
      if (operation > 2) {
        throw std::runtime_error("unsupported AVC reference list operation");
      }
      bits->read_ue();
    }
  }
  if (normalized_slice_type == 1 && bits->read_flag()) {
    while (true) {
      const std::uint64_t operation = bits->read_ue();
      if (operation == 3) {
        break;
      }
      if (operation > 2) {
        throw std::runtime_error("unsupported AVC reference list operation");
      }
      bits->read_ue();
    }
  }
}

void skip_prediction_weights_for_list(
    RbspBitReader* bits,
    std::int64_t count,
    std::int64_t chroma_array_type) {
  for (std::int64_t reference = 0; reference < count; ++reference) {
    if (bits->read_flag()) {
      bits->read_se();
      bits->read_se();
    }
    if (chroma_array_type != 0 && bits->read_flag()) {
      for (unsigned component = 0; component < 2; ++component) {
        bits->read_se();
        bits->read_se();
      }
    }
  }
}

void skip_prediction_weight_table(
    RbspBitReader* bits,
    const AvcSequenceValues& sequence,
    std::int64_t normalized_slice_type,
    std::int64_t reference_count_l0,
    std::int64_t reference_count_l1) {
  bits->read_ue();
  const std::int64_t chroma_array_type = sequence[sps_separate_colour_plane]
      ? 0
      : sequence[sps_chroma_format_idc];
  if (chroma_array_type != 0) {
    bits->read_ue();
  }
  skip_prediction_weights_for_list(
      bits, reference_count_l0, chroma_array_type);
  if (normalized_slice_type == 1) {
    skip_prediction_weights_for_list(
        bits, reference_count_l1, chroma_array_type);
  }
}

void skip_decoded_reference_picture_marking(
    RbspBitReader* bits,
    std::int64_t nal_type) {
  if (nal_type == 5) {
    bits->read_flag();
    bits->read_flag();
    return;
  }
  if (!bits->read_flag()) {
    return;
  }
  while (true) {
    const std::uint64_t operation = bits->read_ue();
    if (operation == 0) {
      break;
    }
    if (operation == 1 || operation == 3) {
      bits->read_ue();
    }
    if (operation == 2) {
      bits->read_ue();
    }
    if (operation == 3 || operation == 6) {
      bits->read_ue();
    }
    if (operation == 4) {
      bits->read_ue();
    }
    if (operation > 6) {
      throw std::runtime_error("invalid AVC memory management operation");
    }
  }
}

AvcSliceValues parse_slice(
    const std::uint8_t* nal,
    std::size_t size,
    std::int64_t nal_id,
    std::int64_t packet_id,
    const SequenceMap& sequences,
    const PictureMap& pictures) {
  const std::int64_t nal_type = nal[0] & 0x1f;
  const std::int64_t nal_reference_idc = (nal[0] >> 5) & 0x03;
  RbspBitReader bits(remove_emulation_prevention(nal + 1, size - 1));
  AvcSliceValues values{};
  values[slice_packet_id] = packet_id;
  values[slice_nal_id] = nal_id;
  values[slice_nal_type] = nal_type;
  values[slice_nal_reference_idc] = nal_reference_idc;
  values[slice_first_macroblock] = static_cast<std::int64_t>(bits.read_ue());
  const std::int64_t coded_slice_type = static_cast<std::int64_t>(bits.read_ue());
  values[slice_type] = coded_slice_type % 5;
  values[slice_picture_parameter_id] = static_cast<std::int64_t>(bits.read_ue());
  const auto picture_iterator = pictures.find(values[slice_picture_parameter_id]);
  if (picture_iterator == pictures.end()) {
    throw std::runtime_error("AVC slice references an absent PPS");
  }
  const AvcPictureValues& picture = picture_iterator->second;
  const auto sequence_iterator = sequences.find(picture[pps_sequence_id]);
  if (sequence_iterator == sequences.end()) {
    throw std::runtime_error("AVC PPS references an absent SPS");
  }
  const AvcSequenceValues& sequence = sequence_iterator->second;
  if (sequence[sps_separate_colour_plane]) {
    bits.read_bits(2);
  }
  values[slice_frame_num] = static_cast<std::int64_t>(
      bits.read_bits(static_cast<unsigned>(sequence[sps_log2_max_frame_num])));
  if (!sequence[sps_frame_macroblocks_only]) {
    values[slice_field_picture] = bits.read_flag();
    if (values[slice_field_picture]) {
      values[slice_bottom_field] = bits.read_flag();
    }
  }
  if (nal_type == 5) {
    values[slice_idr_picture_id] = static_cast<std::int64_t>(bits.read_ue());
  }
  if (sequence[sps_pic_order_count_type] == 0) {
    values[slice_pic_order_count_lsb] = static_cast<std::int64_t>(bits.read_bits(
        static_cast<unsigned>(sequence[sps_log2_max_pic_order_count_lsb])));
    if (picture[pps_bottom_field_order_present] && !values[slice_field_picture]) {
      values[slice_delta_pic_order_bottom] = bits.read_se();
    }
  } else if (
      sequence[sps_pic_order_count_type] == 1 &&
      !sequence[sps_delta_pic_order_always_zero]) {
    values[slice_delta_pic_order_0] = bits.read_se();
    if (picture[pps_bottom_field_order_present] && !values[slice_field_picture]) {
      values[slice_delta_pic_order_1] = bits.read_se();
    }
  }
  if (picture[pps_redundant_picture_count_present]) {
    values[slice_redundant_picture_count] = static_cast<std::int64_t>(bits.read_ue());
  }
  if (values[slice_type] == 1) {
    values[slice_direct_spatial_mv_prediction] = bits.read_flag();
  }
  values[slice_reference_count_l0] = picture[pps_num_ref_idx_l0_default];
  values[slice_reference_count_l1] = picture[pps_num_ref_idx_l1_default];
  if (values[slice_type] == 0 || values[slice_type] == 1 || values[slice_type] == 3) {
    if (bits.read_flag()) {
      values[slice_reference_count_l0] = static_cast<std::int64_t>(bits.read_ue()) + 1;
      if (values[slice_type] == 1) {
        values[slice_reference_count_l1] = static_cast<std::int64_t>(bits.read_ue()) + 1;
      }
    }
  }
  skip_ref_pic_list_modification(&bits, values[slice_type]);
  const bool weighted =
      (picture[pps_weighted_prediction] &&
       (values[slice_type] == 0 || values[slice_type] == 3)) ||
      (picture[pps_weighted_bipred_idc] == 1 && values[slice_type] == 1);
  if (weighted) {
    skip_prediction_weight_table(
        &bits,
        sequence,
        values[slice_type],
        values[slice_reference_count_l0],
        values[slice_reference_count_l1]);
  }
  if (nal_reference_idc != 0) {
    skip_decoded_reference_picture_marking(&bits, nal_type);
  }
  if (picture[pps_entropy_coding_mode] &&
      values[slice_type] != 2 && values[slice_type] != 4) {
    values[slice_cabac_init_idc] = static_cast<std::int64_t>(bits.read_ue());
  }
  values[slice_qp] = picture[pps_initial_qp] + bits.read_se();
  if (values[slice_type] == 3 || values[slice_type] == 4) {
    if (values[slice_type] == 3) {
      values[slice_sp_for_switch] = bits.read_flag();
    }
    values[slice_qs] = picture[pps_initial_qs] + bits.read_se();
  }
  if (picture[pps_deblocking_filter_control_present]) {
    values[slice_disable_deblocking_filter_idc] =
        static_cast<std::int64_t>(bits.read_ue());
    if (values[slice_disable_deblocking_filter_idc] != 1) {
      values[slice_alpha_c0_offset] = bits.read_se() * 2;
      values[slice_beta_offset] = bits.read_se() * 2;
    }
  }
  if (picture[pps_num_slice_groups] > 1 &&
      picture[pps_slice_group_map_type] >= 3 &&
      picture[pps_slice_group_map_type] <= 5) {
    throw std::runtime_error("AVC dynamic slice groups are not admitted");
  }
  values[slice_entropy_coding_mode] = picture[pps_entropy_coding_mode];
  if (picture[pps_entropy_coding_mode]) {
    bits.consume_cabac_alignment();
  }
  values[slice_data_bit_offset] = static_cast<std::int64_t>(bits.bit_position());
  return values;
}

}  // namespace

std::vector<AvcSliceValues> parse_avc_slice_headers(
    const std::uint8_t* packet_bytes,
    const std::int64_t* nal_offsets,
    const std::int64_t* nal_sizes,
    const std::int64_t* nal_packet_ids,
    std::size_t nal_count,
    const std::vector<AvcSequenceValues>& sequence,
    const std::vector<AvcPictureValues>& picture) {
  SequenceMap sequences;
  PictureMap pictures;
  for (const AvcSequenceValues& values : sequence) {
    sequences.emplace(values[sps_id], values);
  }
  for (const AvcPictureValues& values : picture) {
    pictures.emplace(values[pps_id], values);
  }
  std::vector<AvcSliceValues> output;
  output.reserve(nal_count);
  for (std::size_t nal = 0; nal < nal_count; ++nal) {
    const std::uint8_t* bytes = packet_bytes + nal_offsets[nal];
    const std::int64_t type = bytes[0] & 0x1f;
    if (type != 1 && type != 5) {
      continue;
    }
    output.push_back(parse_slice(
        bytes,
        static_cast<std::size_t>(nal_sizes[nal]),
        static_cast<std::int64_t>(nal),
        nal_packet_ids[nal],
        sequences,
        pictures));
  }
  return output;
}

}  // namespace attn_demo::video
