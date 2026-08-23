#pragma once

#include <cstdint>

namespace attn_demo::video {

constexpr int kAvcPredictionMetadataPageRows = 16;

struct alignas(8) AvcReferenceListModificationRow {
  std::int64_t nal;
  std::int32_t operand;
  std::uint8_t list;
  std::uint8_t operation;
  std::uint8_t reserved[2];
};

struct alignas(8) AvcPredictionWeightRow {
  std::int64_t nal;
  std::int16_t reference;
  std::int16_t luma_weight;
  std::int16_t luma_offset;
  std::int16_t chroma_weight_u;
  std::int16_t chroma_offset_u;
  std::int16_t chroma_weight_v;
  std::int16_t chroma_offset_v;
  std::uint8_t list;
  std::uint8_t flags;
  std::uint8_t reserved[6];
};

struct alignas(8) AvcReferenceMarkingRow {
  std::int64_t nal;
  std::int32_t difference_of_pic_nums_minus1;
  std::int32_t long_term_pic_num;
  std::int32_t long_term_frame_idx;
  std::int32_t max_long_term_frame_idx_plus1;
  std::uint8_t operation;
  std::uint8_t reserved[7];
};

static_assert(sizeof(AvcReferenceListModificationRow) == 16);
static_assert(sizeof(AvcPredictionWeightRow) == 32);
static_assert(sizeof(AvcReferenceMarkingRow) == 32);

struct AvcPredictionMetadataOutput {
  AvcReferenceListModificationRow* reference_modifications;
  std::int64_t reference_modification_capacity;
  AvcPredictionWeightRow* prediction_weights;
  std::int64_t prediction_weight_capacity;
  AvcReferenceMarkingRow* reference_markings;
  std::int64_t reference_marking_capacity;
  std::int64_t* logical_counts;
  std::int64_t* page_counts;
  std::int32_t* reference_modification_page_lengths;
  std::int32_t* prediction_weight_page_lengths;
  std::int32_t* reference_marking_page_lengths;
  std::int64_t* reference_modification_page_next;
  std::int64_t* prediction_weight_page_next;
  std::int64_t* reference_marking_page_next;
  std::int64_t* nal_page_heads;
  std::int32_t* overflow_status;
};

struct AvcPredictionMetadataWriter {
  AvcPredictionMetadataOutput* output;
  std::int64_t nal;
  std::int64_t page[3];
  std::int32_t used[3];
};

__device__ inline std::int32_t* avc_prediction_metadata_page_lengths(
    AvcPredictionMetadataOutput* output,
    int kind) {
  return kind == 0
      ? output->reference_modification_page_lengths
      : (kind == 1
         ? output->prediction_weight_page_lengths
         : output->reference_marking_page_lengths);
}

__device__ inline std::int64_t* avc_prediction_metadata_page_next(
    AvcPredictionMetadataOutput* output,
    int kind) {
  return kind == 0
      ? output->reference_modification_page_next
      : (kind == 1
         ? output->prediction_weight_page_next
         : output->reference_marking_page_next);
}

__device__ inline std::int64_t avc_prediction_metadata_capacity(
    AvcPredictionMetadataOutput* output,
    int kind) {
  return kind == 0
      ? output->reference_modification_capacity
      : (kind == 1
         ? output->prediction_weight_capacity
         : output->reference_marking_capacity);
}

__device__ inline void initialize_avc_prediction_metadata_writer(
    AvcPredictionMetadataWriter* writer,
    AvcPredictionMetadataOutput* output,
    std::int64_t nal) {
  writer->output = output;
  writer->nal = nal;
  for (int kind = 0; kind < 3; ++kind) {
    writer->page[kind] = -1;
    writer->used[kind] = 0;
    output->nal_page_heads[nal * 3 + kind] = -1;
  }
}

__device__ inline std::int64_t reserve_avc_prediction_metadata(
    AvcPredictionMetadataWriter* writer,
    int kind) {
  AvcPredictionMetadataOutput* output = writer->output;
  const std::int64_t page_capacity =
      avc_prediction_metadata_capacity(output,kind) /
      kAvcPredictionMetadataPageRows;
  if (writer->page[kind] == -1 ||
      writer->used[kind] == kAvcPredictionMetadataPageRows) {
    const std::int64_t page = atomicAdd(
        reinterpret_cast<unsigned long long*>(output->page_counts + kind),
        1ull);
    if (page >= page_capacity) {
      atomicExch(output->overflow_status,kind + 1);
      // A virtual page preserves the exact page demand without publishing
      // beyond the resident relation.  The outer slot scheduler grows once
      // from this receipt and replays the identical header lowering.
      writer->page[kind] = -2;
      writer->used[kind] = 0;
    } else {
      std::int64_t* next = avc_prediction_metadata_page_next(output,kind);
      std::int32_t* lengths = avc_prediction_metadata_page_lengths(output,kind);
      next[page] = -1;
      lengths[page] = 0;
      if (writer->page[kind] == -1) {
        output->nal_page_heads[writer->nal * 3 + kind] = page;
      } else if (writer->page[kind] >= 0) {
        next[writer->page[kind]] = page;
      }
      writer->page[kind] = page;
      writer->used[kind] = 0;
    }
  }
  const std::int64_t row = atomicAdd(
      reinterpret_cast<unsigned long long*>(output->logical_counts + kind),
      1ull);
  if (writer->page[kind] < 0) {
    ++writer->used[kind];
    return -1;
  }
  const std::int64_t physical =
      writer->page[kind] * kAvcPredictionMetadataPageRows +
      writer->used[kind]++;
  avc_prediction_metadata_page_lengths(output,kind)[writer->page[kind]] =
      writer->used[kind];
  return physical;
}

__device__ inline void publish_avc_reference_modification(
    AvcPredictionMetadataWriter* writer,
    std::int64_t nal,
    int list,
    int operation,
    std::int64_t operand) {
  const std::int64_t row = reserve_avc_prediction_metadata(writer,0);
  if (row < 0) return;
  writer->output->reference_modifications[row] = AvcReferenceListModificationRow{
      nal,static_cast<std::int32_t>(operand),
      static_cast<std::uint8_t>(list),static_cast<std::uint8_t>(operation),
      {0,0}};
}

__device__ inline void publish_avc_prediction_weight(
    AvcPredictionMetadataWriter* writer,
    std::int64_t nal,
    int list,
    int reference,
    int luma_weight,
    int luma_offset,
    int chroma_weight_u,
    int chroma_offset_u,
    int chroma_weight_v,
    int chroma_offset_v,
    int flags) {
  const std::int64_t row = reserve_avc_prediction_metadata(writer,1);
  if (row < 0) return;
  writer->output->prediction_weights[row] = AvcPredictionWeightRow{
      nal,static_cast<std::int16_t>(reference),
      static_cast<std::int16_t>(luma_weight),
      static_cast<std::int16_t>(luma_offset),
      static_cast<std::int16_t>(chroma_weight_u),
      static_cast<std::int16_t>(chroma_offset_u),
      static_cast<std::int16_t>(chroma_weight_v),
      static_cast<std::int16_t>(chroma_offset_v),
      static_cast<std::uint8_t>(list),static_cast<std::uint8_t>(flags),
      {0,0,0,0,0,0}};
}

__device__ inline void publish_avc_reference_marking(
    AvcPredictionMetadataWriter* writer,
    std::int64_t nal,
    int operation,
    std::int64_t difference,
    std::int64_t long_term_pic_num,
    std::int64_t long_term_frame_idx,
    std::int64_t max_long_term_frame_idx_plus1) {
  const std::int64_t row = reserve_avc_prediction_metadata(writer,2);
  if (row < 0) return;
  writer->output->reference_markings[row] = AvcReferenceMarkingRow{
      nal,static_cast<std::int32_t>(difference),
      static_cast<std::int32_t>(long_term_pic_num),
      static_cast<std::int32_t>(long_term_frame_idx),
      static_cast<std::int32_t>(max_long_term_frame_idx_plus1),
      static_cast<std::uint8_t>(operation),{0,0,0,0,0,0,0}};
}

}  // namespace attn_demo::video
