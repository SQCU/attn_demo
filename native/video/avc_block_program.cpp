#include "avc_block_program.h"

#include "avc_macroblock_syntax.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace attn_demo::video {

AvcBlockProgramRelation decode_avc_intra_block_program(
    const std::uint8_t* packet_bytes,
    const std::int64_t* nal_offsets,
    const std::int64_t* nal_sizes,
    std::size_t nal_count,
    const std::vector<AvcSliceValues>& slices,
    const std::vector<AvcSequenceValues>& sequences,
    const std::vector<AvcPictureValues>& pictures) {
  std::unordered_map<std::int64_t, const AvcSequenceValues*> sequence_by_id;
  std::unordered_map<std::int64_t, const AvcPictureValues*> picture_by_id;
  for (const AvcSequenceValues& sequence : sequences) {
    sequence_by_id.emplace(sequence[sps_id], &sequence);
  }
  for (const AvcPictureValues& picture : pictures) {
    picture_by_id.emplace(picture[pps_id], &picture);
  }

  AvcBlockProgramRelation output{};
  output.transform_coefficient_offsets.push_back(0);
  for (const AvcSliceValues& slice : slices) {
    if (slice[slice_type] != 2) {
      continue;
    }
    const std::int64_t nal_id = slice[slice_nal_id];
    if (nal_id < 0 || static_cast<std::size_t>(nal_id) >= nal_count) {
      throw std::runtime_error("AVC slice NAL index is outside its relation");
    }
    const auto picture_iterator = picture_by_id.find(
        slice[slice_picture_parameter_id]);
    if (picture_iterator == picture_by_id.end()) {
      throw std::runtime_error("AVC block program references an absent PPS");
    }
    const AvcPictureValues& picture = *picture_iterator->second;
    const auto sequence_iterator = sequence_by_id.find(
        picture[pps_sequence_id]);
    if (sequence_iterator == sequence_by_id.end()) {
      throw std::runtime_error("AVC block program references an absent SPS");
    }
    const AvcIntraSliceBlockProgram program = decode_avc_intra_cabac_slice(
        packet_bytes + nal_offsets[nal_id],
        static_cast<std::size_t>(nal_sizes[nal_id]),
        slice,
        *sequence_iterator->second,
        picture);
    const std::int64_t transform_base = static_cast<std::int64_t>(
        output.transform_blocks.size());
    for (const AvcIntraMacroblockSyntax& macroblock : program.macroblocks) {
      AvcMacroblockProgramRow row{};
      row[0] = slice[slice_packet_id];
      row[1] = nal_id;
      row[2] = macroblock.address;
      row[3] = static_cast<std::int64_t>(macroblock.kind);
      row[4] = macroblock.coded_block_pattern;
      row[5] = macroblock.luma_prediction_mode;
      row[6] = macroblock.chroma_prediction_mode;
      row[7] = macroblock.luma_quantization_parameter;
      row[8] = transform_base + macroblock.transform_begin;
      row[9] = transform_base + macroblock.transform_end;
      for (std::size_t mode = 0;
           mode < macroblock.luma_prediction_mode_syntax.size();
           ++mode) {
        row[10 + mode] = macroblock.luma_prediction_mode_syntax[mode];
        row[26 + mode] = macroblock.luma_prediction_modes[mode];
      }
      output.macroblocks.push_back(row);
    }
    for (const AvcTransformBlockSyntax& block : program.transform_blocks) {
      AvcTransformProgramRow row{};
      row[0] = slice[slice_packet_id];
      row[1] = nal_id;
      row[2] = block.macroblock_address;
      row[3] = block.plane;
      row[4] = block.block_index;
      row[5] = block.transform_log2;
      row[6] = block.quantization_parameter;
      row[7] = static_cast<std::int64_t>(block.category);
      row[8] = block.residual.nonzero_count;
      output.transform_blocks.push_back(row);
      const bool excludes_dc =
          block.category == AvcResidualCategory::luma_intra16_ac ||
          block.category == AvcResidualCategory::chroma_ac ||
          block.category == AvcResidualCategory::chroma_u_ac ||
          block.category == AvcResidualCategory::chroma_v_ac;
      for (std::size_t scan = 0;
           scan < block.residual.coefficient_capacity;
           ++scan) {
        const std::int32_t coefficient =
            block.residual.scan_coefficients[scan];
        if (coefficient == 0) {
          continue;
        }
        output.coefficient_scan_positions.push_back(
            static_cast<std::uint8_t>(scan + (excludes_dc ? 1 : 0)));
        output.coefficient_values.push_back(coefficient);
      }
      output.transform_coefficient_offsets.push_back(
          static_cast<std::int64_t>(output.coefficient_values.size()));
    }
  }
  return output;
}

}  // namespace attn_demo::video
