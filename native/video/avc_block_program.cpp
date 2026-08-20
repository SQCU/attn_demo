#include "avc_block_program.h"

#include "avc_macroblock_syntax.h"

#include <ATen/Parallel.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace attn_demo::video {
namespace {

struct AvcSliceDecodeOperands {
  const AvcSequenceValues* sequence{};
  const AvcPictureValues* picture{};
  std::int64_t nal_id{-1};
};

struct AvcSliceProgramCount {
  std::int64_t macroblocks{};
  std::int64_t transforms{};
  std::int64_t coefficients{};
};

AvcSliceProgramCount count_program(const AvcIntraSliceBlockProgram& program) {
  AvcSliceProgramCount count{
      static_cast<std::int64_t>(program.macroblocks.size()),
      static_cast<std::int64_t>(program.transform_blocks.size()),
      0};
  for (const AvcTransformBlockSyntax& block : program.transform_blocks) {
    count.coefficients += block.residual.nonzero_count;
  }
  return count;
}

}  // namespace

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

  std::vector<AvcSliceDecodeOperands> operands(slices.size());
  for (std::size_t slice_index = 0; slice_index < slices.size(); ++slice_index) {
    const AvcSliceValues& slice = slices[slice_index];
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
    operands[slice_index] = AvcSliceDecodeOperands{
        sequence_iterator->second, &picture, nal_id};
  }

  std::vector<AvcIntraSliceBlockProgram> programs(slices.size());
  std::vector<AvcSliceProgramCount> counts(slices.size());
  at::parallel_for(
      0,
      static_cast<std::int64_t>(slices.size()),
      1,
      [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t slice_index = begin;
             slice_index < end;
             ++slice_index) {
          const AvcSliceDecodeOperands& operand = operands[slice_index];
          if (operand.nal_id < 0) {
            continue;
          }
          programs[slice_index] = decode_avc_intra_cabac_slice(
              packet_bytes + nal_offsets[operand.nal_id],
              static_cast<std::size_t>(nal_sizes[operand.nal_id]),
              slices[slice_index],
              *operand.sequence,
              *operand.picture);
          counts[slice_index] = count_program(programs[slice_index]);
        }
      });

  std::vector<std::int64_t> macroblock_offsets(slices.size() + 1, 0);
  std::vector<std::int64_t> transform_offsets(slices.size() + 1, 0);
  std::vector<std::int64_t> coefficient_offsets(slices.size() + 1, 0);
  for (std::size_t slice_index = 0; slice_index < slices.size(); ++slice_index) {
    macroblock_offsets[slice_index + 1] =
        macroblock_offsets[slice_index] + counts[slice_index].macroblocks;
    transform_offsets[slice_index + 1] =
        transform_offsets[slice_index] + counts[slice_index].transforms;
    coefficient_offsets[slice_index + 1] =
        coefficient_offsets[slice_index] + counts[slice_index].coefficients;
  }

  AvcBlockProgramRelation output{};
  output.macroblocks.resize(
      static_cast<std::size_t>(macroblock_offsets.back()));
  output.transform_blocks.resize(
      static_cast<std::size_t>(transform_offsets.back()));
  output.transform_coefficient_offsets.resize(
      static_cast<std::size_t>(transform_offsets.back() + 1));
  output.coefficient_scan_positions.resize(
      static_cast<std::size_t>(coefficient_offsets.back()));
  output.coefficient_values.resize(
      static_cast<std::size_t>(coefficient_offsets.back()));
  output.transform_coefficient_offsets[0] = 0;

  at::parallel_for(
      0,
      static_cast<std::int64_t>(slices.size()),
      1,
      [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t slice_index = begin;
             slice_index < end;
             ++slice_index) {
          const AvcSliceDecodeOperands& operand = operands[slice_index];
          if (operand.nal_id < 0) {
            continue;
          }
          const AvcSliceValues& slice = slices[slice_index];
          const AvcIntraSliceBlockProgram& program = programs[slice_index];
          const std::int64_t macroblock_base = macroblock_offsets[slice_index];
          const std::int64_t transform_base = transform_offsets[slice_index];
          std::int64_t coefficient_cursor = coefficient_offsets[slice_index];
          for (std::size_t macroblock_index = 0;
               macroblock_index < program.macroblocks.size();
               ++macroblock_index) {
            const AvcIntraMacroblockSyntax& macroblock =
                program.macroblocks[macroblock_index];
            AvcMacroblockProgramRow row{};
            row[0] = slice[slice_packet_id];
            row[1] = operand.nal_id;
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
              row[10 + mode] =
                  macroblock.luma_prediction_mode_syntax[mode];
              row[26 + mode] = macroblock.luma_prediction_modes[mode];
            }
            output.macroblocks[macroblock_base + macroblock_index] = row;
          }
          for (std::size_t transform_index = 0;
               transform_index < program.transform_blocks.size();
               ++transform_index) {
            const AvcTransformBlockSyntax& block =
                program.transform_blocks[transform_index];
            AvcTransformProgramRow row{};
            row[0] = slice[slice_packet_id];
            row[1] = operand.nal_id;
            row[2] = block.macroblock_address;
            row[3] = block.plane;
            row[4] = block.block_index;
            row[5] = block.transform_log2;
            row[6] = block.quantization_parameter;
            row[7] = static_cast<std::int64_t>(block.category);
            row[8] = block.residual.nonzero_count;
            output.transform_blocks[transform_base + transform_index] = row;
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
              output.coefficient_scan_positions[coefficient_cursor] =
                  static_cast<std::uint8_t>(scan + (excludes_dc ? 1 : 0));
              output.coefficient_values[coefficient_cursor] = coefficient;
              ++coefficient_cursor;
            }
            output.transform_coefficient_offsets[
                transform_base + transform_index + 1] = coefficient_cursor;
          }
        }
      });
  return output;
}

}  // namespace attn_demo::video
