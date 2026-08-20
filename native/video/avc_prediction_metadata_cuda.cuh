#pragma once

#include <cstdint>

namespace attn_demo::video {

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
  std::int32_t* overflow_status;
};

__device__ inline std::int64_t reserve_avc_prediction_metadata(
    AvcPredictionMetadataOutput* output,
    int kind) {
  const std::int64_t row = atomicAdd(
      reinterpret_cast<unsigned long long*>(output->logical_counts + kind),
      1ull);
  const std::int64_t capacity = kind == 0
      ? output->reference_modification_capacity
      : (kind == 1
         ? output->prediction_weight_capacity
         : output->reference_marking_capacity);
  if (row >= capacity) {
    atomicExch(output->overflow_status, kind + 1);
    return -1;
  }
  return row;
}

__device__ inline void publish_avc_reference_modification(
    AvcPredictionMetadataOutput* output,
    std::int64_t nal,
    int list,
    int operation,
    std::int64_t operand) {
  const std::int64_t row = reserve_avc_prediction_metadata(output,0);
  if (row < 0) return;
  output->reference_modifications[row] = AvcReferenceListModificationRow{
      nal,static_cast<std::int32_t>(operand),
      static_cast<std::uint8_t>(list),static_cast<std::uint8_t>(operation),
      {0,0}};
}

__device__ inline void publish_avc_prediction_weight(
    AvcPredictionMetadataOutput* output,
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
  const std::int64_t row = reserve_avc_prediction_metadata(output,1);
  if (row < 0) return;
  output->prediction_weights[row] = AvcPredictionWeightRow{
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
    AvcPredictionMetadataOutput* output,
    std::int64_t nal,
    int operation,
    std::int64_t difference,
    std::int64_t long_term_pic_num,
    std::int64_t long_term_frame_idx,
    std::int64_t max_long_term_frame_idx_plus1) {
  const std::int64_t row = reserve_avc_prediction_metadata(output,2);
  if (row < 0) return;
  output->reference_markings[row] = AvcReferenceMarkingRow{
      nal,static_cast<std::int32_t>(difference),
      static_cast<std::int32_t>(long_term_pic_num),
      static_cast<std::int32_t>(long_term_frame_idx),
      static_cast<std::int32_t>(max_long_term_frame_idx_plus1),
      static_cast<std::uint8_t>(operation),{0,0,0,0,0,0,0}};
}

}  // namespace attn_demo::video
