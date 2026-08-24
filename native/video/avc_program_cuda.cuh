#pragma once

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcProgramPageRows = 64;
constexpr int kAvcMaximumPredictionsPerMacroblock = 16;
constexpr int kAvcMaximumTransformsPerMacroblock = 32;
constexpr int kAvcMaximumCoefficientsPerMacroblock = 384;

enum AvcDeviceMacroblockKind : std::uint8_t {
  avc_mb_intra4 = 0,
  avc_mb_intra8 = 1,
  avc_mb_intra16 = 2,
  avc_mb_inter = 3,
  avc_mb_direct = 4,
  avc_mb_skip = 5,
  avc_mb_pcm = 6,
};

struct AvcMacroblockDeviceState {
  std::uint8_t decoded;
  std::uint8_t kind;
  std::uint8_t syntax_type;
  std::uint8_t skipped;
  std::uint8_t direct;
  std::uint8_t coded_block_pattern;
  std::uint8_t transform_8x8;
  std::uint8_t chroma_prediction_mode;
  std::int8_t luma_prediction_modes[16];
  std::uint8_t dc_nonzero[3];
  std::uint8_t ac_nonzero[24];
  std::int8_t reference_index[2][16];
  std::int16_t motion_difference[2][16][2];
  std::uint8_t direct_cell[16];
};

struct AvcMotionVectorDeviceState {
  std::int16_t values[2][16][2];
};

struct AvcMotionVectorDeviceView {
  const std::int16_t* values;
  std::int64_t component_stride;
};

struct alignas(8) AvcMacroblockProgramRow {
  std::int64_t identity;
  std::int64_t packet;
  std::int64_t prediction_begin;
  std::int64_t transform_begin;
  std::uint16_t x;
  std::uint16_t y;
  std::int16_t qp;
  std::uint8_t slice_type;
  std::uint8_t kind;
  std::uint8_t syntax_type;
  std::uint8_t coded_block_pattern;
  std::uint8_t transform_8x8;
  std::uint8_t chroma_prediction_mode;
  std::uint16_t run_length;
  std::uint16_t prediction_count;
  std::uint16_t transform_count;
  std::uint32_t entropy_bit_begin;
  std::uint16_t entropy_range_begin;
  std::uint16_t entropy_offset_begin;
  std::uint8_t entropy_context_404_begin;
  std::uint8_t first_motion_x_exit_range_minus_256;
  std::uint16_t first_motion_x_exit_offset;
};

struct alignas(8) AvcPredictionProgramRow {
  std::int64_t macroblock_identity;
  std::int16_t motion_x0;
  std::int16_t motion_y0;
  std::int16_t motion_x1;
  std::int16_t motion_y1;
  std::int8_t reference0;
  std::int8_t reference1;
  std::uint8_t kind;
  std::uint8_t x4;
  std::uint8_t y4;
  std::uint8_t width4;
  std::uint8_t height4;
  std::uint8_t list_mask;
  std::int8_t mode;
  std::uint8_t motion_y_context_terminal_bit[2];
  std::uint8_t motion_y_terminal_bit[2];
  std::uint8_t motion_y_bypass_bits[2];
  std::uint8_t motion_y_bypass_count;
};

struct alignas(8) AvcTransformProgramRow {
  std::int64_t macroblock_identity;
  std::int64_t coefficient_begin;
  std::int16_t block;
  std::int16_t qp;
  std::uint8_t plane;
  std::uint8_t transform_log2;
  std::uint8_t category;
  std::uint8_t coefficient_count;
  std::uint8_t scan_count;
  std::uint8_t entropy_context_404_begin;
  std::uint16_t entropy_bit_begin_low16;
  std::uint16_t entropy_range_begin;
  std::uint16_t entropy_offset_begin;
};

struct alignas(4) AvcMacroblockTopologyRow {
  std::uint32_t prediction_begin;
  std::uint32_t transform_begin;
  std::uint32_t nal;
  std::uint16_t prediction_count;
  std::uint16_t transform_count;
  std::int16_t qp;
  std::uint8_t kind;
  std::uint8_t chroma_prediction_mode;
  std::uint8_t transform_8x8;
  std::uint8_t coded_block_pattern;
  std::uint8_t valid;
  std::uint8_t reserved;
};

static_assert(sizeof(AvcMacroblockProgramRow) == 64);
static_assert(sizeof(AvcPredictionProgramRow) == 32);
static_assert(sizeof(AvcTransformProgramRow) == 32);
static_assert(sizeof(AvcMacroblockTopologyRow) == 24);

__host__ __device__ inline void avc_luma_block_coordinates(
    int block,
    int* x,
    int* y) {
  const int group = block >> 2;
  const int within = block & 3;
  *x = ((group & 1) << 1) + (within & 1);
  *y = (group & 2) + (within >> 1);
}

struct AvcProgramDeviceOutput {
  AvcMacroblockProgramRow* macroblocks;
  std::int64_t macroblock_capacity;
  AvcPredictionProgramRow* predictions;
  std::int64_t prediction_capacity;
  AvcTransformProgramRow* transforms;
  std::int64_t transform_capacity;
  std::uint8_t* coefficient_positions;
  std::int32_t* coefficient_values;
  std::int64_t coefficient_capacity;
  AvcMacroblockTopologyRow* topology_macroblocks;
  std::int64_t topology_macroblock_capacity;
  std::int64_t topology_macroblocks_per_packet;
  std::int64_t* logical_counts;
  std::int64_t* page_counts;
  std::int32_t* overflow_status;
  std::int32_t* macroblock_page_lengths;
  std::int32_t* prediction_page_lengths;
  std::int32_t* transform_page_lengths;
  std::int32_t* coefficient_page_lengths;
};

struct AvcProgramDeviceWriter {
  AvcProgramDeviceOutput* output;
  std::int32_t* status;
  bool enabled;
  bool topology_enabled;
  std::int64_t topology_macroblock_row;
  std::int64_t publication_unique;
  std::int64_t* publication_program_rows;
  std::int64_t page[4];
  std::int32_t used[4];
  std::int64_t count[4];
};

__device__ inline std::int64_t avc_program_capacity(
    const AvcProgramDeviceOutput& output,
    int kind) {
  if (kind == 0) return output.macroblock_capacity;
  if (kind == 1) return output.prediction_capacity;
  if (kind == 2) return output.transform_capacity;
  return output.coefficient_capacity;
}

__device__ inline std::int32_t* avc_program_page_lengths(
    const AvcProgramDeviceOutput& output,
    int kind) {
  if (kind == 0) return output.macroblock_page_lengths;
  if (kind == 1) return output.prediction_page_lengths;
  if (kind == 2) return output.transform_page_lengths;
  return output.coefficient_page_lengths;
}

__device__ inline void initialize_avc_program_writer(
    AvcProgramDeviceWriter* writer,
    AvcProgramDeviceOutput* output,
    std::int32_t* status) {
  writer->output = output;
  writer->status = status;
  writer->enabled = true;
  writer->topology_enabled = false;
  writer->topology_macroblock_row = -1;
  writer->publication_unique = -1;
  writer->publication_program_rows = nullptr;
  for (int kind = 0; kind < 4; ++kind) {
    writer->page[kind] = -1;
    writer->used[kind] = 0;
    writer->count[kind] = 0;
  }
}

__device__ inline bool avc_program_require_page(
    AvcProgramDeviceWriter* writer,
    int kind,
    int count) {
  if (writer->page[kind] != -1 &&
      writer->used[kind] + count <= kAvcProgramPageRows) {
    return writer->page[kind] >= 0;
  }
  if (writer->page[kind] >= 0) {
    avc_program_page_lengths(*writer->output,kind)[writer->page[kind]] =
        writer->used[kind];
  }
  const std::int64_t page = atomicAdd(
      reinterpret_cast<unsigned long long*>(
          writer->output->page_counts + kind),
      1ull);
  const std::int64_t page_capacity =
      avc_program_capacity(*writer->output,kind) / kAvcProgramPageRows;
  if (page < 0 || page >= page_capacity) {
    atomicCAS(writer->output->overflow_status,0,-20);
    // Continue entropy lowering in a virtual page.  Program publication is
    // suppressed, but the writer still advances one exact page/count receipt
    // for the outer grow-and-replay boundary.  Capacity is not a CABAC syntax
    // error and therefore must not terminate the entropy lane.
    writer->page[kind] = -2;
    writer->used[kind] = 0;
    return false;
  }
  writer->page[kind] = page;
  writer->used[kind] = 0;
  return true;
}

__device__ inline std::int64_t avc_program_reserve(
    AvcProgramDeviceWriter* writer,
  int kind,
  int count) {
  if (!writer->enabled && !(writer->topology_enabled && kind != 0)) return -1;
  if (count > kAvcProgramPageRows) {
    *writer->status = -21;
    return -1;
  }
  const bool resident = avc_program_require_page(writer,kind,count);
  const std::int64_t row = resident
      ? writer->page[kind] * kAvcProgramPageRows + writer->used[kind]
      : -1;
  writer->used[kind] += count;
  writer->count[kind] += count;
  if (!resident) return -1;
  return row;
}

__device__ inline std::int64_t avc_program_begin_contiguous(
    AvcProgramDeviceWriter* writer,
    int kind,
    int maximum_count) {
  if (!writer->enabled && !(writer->topology_enabled && kind != 0)) return -1;
  if (maximum_count > kAvcProgramPageRows) {
    *writer->status = -21;
    return -1;
  }
  if (!avc_program_require_page(writer,kind,maximum_count)) return -1;
  return writer->page[kind] * kAvcProgramPageRows + writer->used[kind];
}

__device__ inline void finalize_avc_program_writer(
    AvcProgramDeviceWriter* writer) {
  for (int kind = 0; kind < 4; ++kind) {
    if (writer->page[kind] >= 0) {
      avc_program_page_lengths(*writer->output,kind)[writer->page[kind]] =
          writer->used[kind];
    }
    if (writer->count[kind] != 0) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(
              writer->output->logical_counts + kind),
          static_cast<unsigned long long>(writer->count[kind]));
    }
  }
}

__device__ inline std::int64_t avc_macroblock_identity(
    std::int64_t nal,
    std::int64_t address) {
  return (nal << 32) | (address & 0xffffffffll);
}

__device__ inline void publish_avc_macroblock(
    AvcProgramDeviceWriter* writer,
    std::int64_t packet,
    std::int64_t nal,
    std::int64_t address,
    std::int64_t x,
    std::int64_t y,
    std::int64_t slice_type,
    const AvcMacroblockDeviceState& state,
    std::int64_t qp,
    std::int64_t prediction_begin,
    std::int64_t prediction_count,
    std::int64_t transform_begin,
    std::int64_t transform_count,
    std::uint32_t entropy_bit_begin,
    std::uint16_t entropy_range_begin,
    std::uint16_t entropy_offset_begin,
    std::uint8_t entropy_context_404_begin,
    std::uint16_t first_motion_x_exit_range,
    std::uint16_t first_motion_x_exit_offset,
    std::int64_t run_length = 1) {
  if (writer->topology_enabled && writer->topology_macroblock_row >= 0 &&
      writer->topology_macroblock_row <
          writer->output->topology_macroblock_capacity) {
    writer->output->topology_macroblocks[writer->topology_macroblock_row] =
        AvcMacroblockTopologyRow{
            static_cast<std::uint32_t>(prediction_begin),
            static_cast<std::uint32_t>(transform_begin),
            static_cast<std::uint32_t>(nal),
            static_cast<std::uint16_t>(prediction_count),
            static_cast<std::uint16_t>(transform_count),
            static_cast<std::int16_t>(qp),state.kind,
            state.chroma_prediction_mode,state.transform_8x8,
            state.coded_block_pattern,1,0};
  }
  if (writer->topology_enabled) {
    if (writer->publication_unique >= 0 &&
        writer->publication_program_rows != nullptr) {
      writer->publication_program_rows[writer->publication_unique] =
          writer->topology_macroblock_row;
    }
    return;
  }
  const std::int64_t row = avc_program_reserve(writer,0,1);
  if (row < 0) {
    return;
  }
  writer->output->macroblocks[row] = AvcMacroblockProgramRow{
      avc_macroblock_identity(nal,address),packet,
      prediction_begin,transform_begin,
      static_cast<std::uint16_t>(x),static_cast<std::uint16_t>(y),
      static_cast<std::int16_t>(qp),static_cast<std::uint8_t>(slice_type),
      state.kind,state.syntax_type,state.coded_block_pattern,
      state.transform_8x8,state.chroma_prediction_mode,
      static_cast<std::uint16_t>(run_length),
      static_cast<std::uint16_t>(prediction_count),
      static_cast<std::uint16_t>(transform_count),
      entropy_bit_begin,entropy_range_begin,entropy_offset_begin,
      entropy_context_404_begin,
      static_cast<std::uint8_t>(first_motion_x_exit_range - 256),
      first_motion_x_exit_offset};
  if (writer->publication_unique >= 0 &&
      writer->publication_program_rows != nullptr) {
    writer->publication_program_rows[writer->publication_unique] = row;
  }
}

__device__ inline std::int64_t publish_avc_prediction(
    AvcProgramDeviceWriter* writer,
    std::int64_t macroblock_identity,
    std::int64_t kind,
    std::int64_t x4,
    std::int64_t y4,
    std::int64_t width4,
    std::int64_t height4,
    std::int64_t list_mask,
    std::int64_t reference0,
    std::int64_t reference1,
    std::int64_t motion_x0,
    std::int64_t motion_y0,
    std::int64_t motion_x1,
    std::int64_t motion_y1,
    std::int64_t mode) {
  const std::int64_t row = avc_program_reserve(writer,1,1);
  if (row < 0) {
    return -1;
  }
  writer->output->predictions[row] = AvcPredictionProgramRow{
      macroblock_identity,
      static_cast<std::int16_t>(motion_x0),static_cast<std::int16_t>(motion_y0),
      static_cast<std::int16_t>(motion_x1),static_cast<std::int16_t>(motion_y1),
      static_cast<std::int8_t>(reference0),
      static_cast<std::int8_t>(reference1),
      static_cast<std::uint8_t>(kind),static_cast<std::uint8_t>(x4),
      static_cast<std::uint8_t>(y4),static_cast<std::uint8_t>(width4),
      static_cast<std::uint8_t>(height4),
      static_cast<std::uint8_t>(list_mask),static_cast<std::int8_t>(mode),
      {0,0},{0,0},{0,0},0};
  return row;
}

__device__ inline void publish_avc_pcm_block(
    AvcProgramDeviceWriter* writer,
    std::int64_t macroblock_identity,
    int plane,
    int block,
    const std::uint8_t* samples,
    int source_stride) {
  constexpr int count = 16;
  const std::int64_t coefficient_begin = avc_program_reserve(writer,3,count);
  const std::int64_t transform_row = avc_program_reserve(writer,2,1);
  if (coefficient_begin < 0 || transform_row < 0) {
    return;
  }
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 4; ++x) {
      const int index = y * 4 + x;
      writer->output->coefficient_positions[coefficient_begin + index] =
          static_cast<std::uint8_t>(index);
      writer->output->coefficient_values[coefficient_begin + index] =
          samples[y * source_stride + x];
    }
  }
  writer->output->transforms[transform_row] = AvcTransformProgramRow{
      macroblock_identity,coefficient_begin,static_cast<std::int16_t>(block),
      0,static_cast<std::uint8_t>(plane),2,11,count,count,
      0,0,0,0};
}

}  // namespace attn_demo::video
