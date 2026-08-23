#include "avc_parameter_sets.h"
#include "avc_prediction_metadata_cuda.cuh"
#include "avc_slice_headers.h"
#include "device_transition_program.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>

namespace attn_demo::video {
namespace {

constexpr int kAvcMaximumReferenceFrames = 32;
constexpr int kAvcSampleRingSlots = kAvcMaximumReferenceFrames + 1;
constexpr int kReferenceInitThreads = 256;

struct AvcDPBEntry {
  std::int64_t packet;
  int frame_num;
  int pic_num;
  int poc;
  int long_term_index;
  int sample_slot;
  bool long_term;
};

struct AvcReferenceTransitionState {
  AvcDPBEntry dpb[kAvcMaximumReferenceFrames];
  std::int64_t packet;
  int dpb_count;
  int previous_poc_msb;
  int previous_poc_lsb;
};

__device__ const std::int64_t* find_parameter_row(
    const std::int64_t* rows,
    std::int64_t count,
    std::int64_t width,
    std::int64_t identity) {
  for (std::int64_t row = 0; row < count; ++row) {
    if (rows[row * width] == identity) return rows + row * width;
  }
  return nullptr;
}

__device__ inline int wrap_frame_num(
    int frame_num,
    int current_frame_num,
    int maximum_frame_num) {
  return frame_num > current_frame_num
      ? frame_num - maximum_frame_num
      : frame_num;
}

__device__ inline void remove_dpb_row(
    AvcDPBEntry* dpb,
    int* count,
    int row) {
  for (int index = row; index + 1 < *count; ++index) {
    dpb[index] = dpb[index + 1];
  }
  --*count;
}

__device__ inline int find_short_pic_num(
    const AvcDPBEntry* dpb,
    int count,
    int pic_num) {
  for (int row = 0; row < count; ++row) {
    if (!dpb[row].long_term && dpb[row].pic_num == pic_num) return row;
  }
  return -1;
}

__device__ inline int find_long_term_pic_num(
    const AvcDPBEntry* dpb,
    int count,
    int long_term_pic_num) {
  for (int row = 0; row < count; ++row) {
    if (dpb[row].long_term &&
        dpb[row].long_term_index == long_term_pic_num) return row;
  }
  return -1;
}

__device__ inline void append_sorted_short_descending(
    const AvcDPBEntry* dpb,
    int count,
    std::int64_t* output,
    int* output_count) {
  bool consumed[kAvcMaximumReferenceFrames]{};
  for (int destination = 0; destination < count; ++destination) {
    int selected = -1;
    for (int row = 0; row < count; ++row) {
      if (consumed[row] || dpb[row].long_term) continue;
      if (selected < 0 || dpb[row].pic_num > dpb[selected].pic_num) {
        selected = row;
      }
    }
    if (selected < 0) break;
    consumed[selected] = true;
    output[(*output_count)++] = dpb[selected].packet;
  }
}

__device__ inline void append_sorted_long_ascending(
    const AvcDPBEntry* dpb,
    int count,
    std::int64_t* output,
    int* output_count) {
  bool consumed[kAvcMaximumReferenceFrames]{};
  for (int destination = 0; destination < count; ++destination) {
    int selected = -1;
    for (int row = 0; row < count; ++row) {
      if (consumed[row] || !dpb[row].long_term) continue;
      if (selected < 0 ||
          dpb[row].long_term_index < dpb[selected].long_term_index) {
        selected = row;
      }
    }
    if (selected < 0) break;
    consumed[selected] = true;
    output[(*output_count)++] = dpb[selected].packet;
  }
}

__device__ inline void append_sorted_poc_side(
    const AvcDPBEntry* dpb,
    int count,
    int current_poc,
    bool past,
    std::int64_t* output,
    int* output_count) {
  bool consumed[kAvcMaximumReferenceFrames]{};
  for (int destination = 0; destination < count; ++destination) {
    int selected = -1;
    for (int row = 0; row < count; ++row) {
      if (consumed[row] || dpb[row].long_term ||
          (past ? dpb[row].poc >= current_poc
                : dpb[row].poc <= current_poc)) continue;
      if (selected < 0 ||
          (past ? dpb[row].poc > dpb[selected].poc
                : dpb[row].poc < dpb[selected].poc)) {
        selected = row;
      }
    }
    if (selected < 0) break;
    consumed[selected] = true;
    output[(*output_count)++] = dpb[selected].packet;
  }
}

__device__ inline void insert_reference(
    std::int64_t* references,
    int* count,
    int position,
    std::int64_t packet) {
  int write = position < *count ? *count : position;
  if (write >= kAvcMaximumReferenceFrames) {
    write = kAvcMaximumReferenceFrames - 1;
  }
  for (; write > position; --write) {
    references[write] = references[write - 1];
  }
  references[position] = packet;
  if (*count < kAvcMaximumReferenceFrames) ++*count;
  int destination = position + 1;
  for (int source = position + 1; source < *count; ++source) {
    if (references[source] != packet) {
      references[destination++] = references[source];
    }
  }
  *count = destination;
}

__device__ inline void apply_reference_modifications(
    std::int64_t nal,
    int list,
    int current_frame_num,
    int maximum_frame_num,
    const AvcDPBEntry* dpb,
    int dpb_count,
    const AvcReferenceListModificationRow* rows,
    const std::int32_t* page_lengths,
    const std::int64_t* page_next,
    const std::int64_t* nal_page_heads,
    std::int64_t* references,
    int* reference_count) {
  int reference_index = 0;
  int predicted_pic_num = current_frame_num;
  std::int64_t page = nal_page_heads[nal * 3];
  while (page >= 0) {
    const int length = page_lengths[page];
    for (int within = 0; within < length; ++within) {
      const auto& modification =
          rows[page * kAvcPredictionMetadataPageRows + within];
      if (modification.list != list) continue;
      int selected = -1;
      if (modification.operation < 2) {
        const int difference = modification.operand + 1;
        predicted_pic_num = modification.operation == 0
            ? predicted_pic_num - difference
            : predicted_pic_num + difference;
        if (predicted_pic_num < 0) predicted_pic_num += maximum_frame_num;
        if (predicted_pic_num >= maximum_frame_num) {
          predicted_pic_num -= maximum_frame_num;
        }
        const int pic_num = predicted_pic_num > current_frame_num
            ? predicted_pic_num - maximum_frame_num
            : predicted_pic_num;
        selected = find_short_pic_num(dpb,dpb_count,pic_num);
      } else {
        selected = find_long_term_pic_num(
            dpb,dpb_count,modification.operand);
      }
      if (selected >= 0 && reference_index < kAvcMaximumReferenceFrames) {
        insert_reference(
            references,reference_count,reference_index,dpb[selected].packet);
        ++reference_index;
      }
    }
    page = page_next[page];
  }
}

__device__ inline int derive_picture_order_count(
    const std::int64_t* slice,
    const std::int64_t* sequence,
    int* previous_msb,
    int* previous_lsb) {
  if (slice[slice_nal_type] == 5) {
    *previous_msb = 0;
    *previous_lsb = 0;
  }
  if (sequence[sps_pic_order_count_type] != 0) {
    return static_cast<int>(slice[slice_frame_num] * 2 +
        slice[slice_delta_pic_order_0]);
  }
  const int maximum = 1 << sequence[sps_log2_max_pic_order_count_lsb];
  const int lsb = static_cast<int>(slice[slice_pic_order_count_lsb]);
  int msb = *previous_msb;
  if (lsb < *previous_lsb && *previous_lsb - lsb >= maximum / 2) {
    msb += maximum;
  } else if (lsb > *previous_lsb && lsb - *previous_lsb > maximum / 2) {
    msb -= maximum;
  }
  const int top = msb + lsb;
  const int bottom = top + static_cast<int>(slice[slice_delta_pic_order_bottom]);
  if (slice[slice_nal_reference_idc] != 0) {
    *previous_msb = msb;
    *previous_lsb = lsb;
  }
  return top < bottom ? top : bottom;
}

__device__ inline bool reference_marking_has_operation(
    std::int64_t nal,
    int operation,
    const AvcReferenceMarkingRow* rows,
    const std::int32_t* page_lengths,
    const std::int64_t* page_next,
    const std::int64_t* nal_page_heads) {
  std::int64_t page = nal_page_heads[nal * 3 + 2];
  while (page >= 0) {
    const int length = page_lengths[page];
    for (int within = 0; within < length; ++within) {
      const auto& row = rows[page * kAvcPredictionMetadataPageRows + within];
      if (row.operation == operation) return row.difference_of_pic_nums_minus1 != 0;
    }
    page = page_next[page];
  }
  return false;
}

__device__ inline void apply_reference_marking(
    std::int64_t nal,
    std::int64_t packet,
    const std::int64_t* slice,
    const std::int64_t* sequence,
    const AvcReferenceMarkingRow* rows,
    const std::int32_t* page_lengths,
    const std::int64_t* page_next,
    const std::int64_t* nal_page_heads,
    AvcDPBEntry* dpb,
    int* dpb_count,
    int poc,
    int current_sample_slot) {
  if (slice[slice_nal_reference_idc] == 0) return;
  const int maximum_frame_num = 1 << sequence[sps_log2_max_frame_num];
  const int frame_num = static_cast<int>(slice[slice_frame_num]);
  if (slice[slice_nal_type] == 5) {
    *dpb_count = 0;
    const bool long_term = reference_marking_has_operation(
        nal,8,rows,page_lengths,page_next,nal_page_heads);
    dpb[(*dpb_count)++] = AvcDPBEntry{
        packet,frame_num,frame_num,poc,long_term ? 0 : -1,
        current_sample_slot,long_term};
    return;
  }
  for (int row = 0; row < *dpb_count; ++row) {
    if (!dpb[row].long_term) {
      dpb[row].pic_num = wrap_frame_num(
          dpb[row].frame_num,frame_num,maximum_frame_num);
    }
  }
  bool adaptive = false;
  bool current_long_term = false;
  int current_long_term_index = -1;
  std::int64_t page = nal_page_heads[nal * 3 + 2];
  while (page >= 0) {
    const int length = page_lengths[page];
    for (int within = 0; within < length; ++within) {
      const auto& marking =
          rows[page * kAvcPredictionMetadataPageRows + within];
      if (marking.operation < 1 || marking.operation > 6) continue;
      adaptive = true;
      if (marking.operation == 1 || marking.operation == 3) {
        const int pic_num = frame_num -
            (marking.difference_of_pic_nums_minus1 + 1);
        const int selected = find_short_pic_num(dpb,*dpb_count,pic_num);
        if (selected >= 0) {
          if (marking.operation == 1) {
            remove_dpb_row(dpb,dpb_count,selected);
          } else {
            const int prior_long = find_long_term_pic_num(
                dpb,*dpb_count,marking.long_term_frame_idx);
            if (prior_long >= 0 && prior_long != selected) {
              remove_dpb_row(dpb,dpb_count,prior_long);
            }
            const int refreshed = find_short_pic_num(dpb,*dpb_count,pic_num);
            if (refreshed >= 0) {
              dpb[refreshed].long_term = true;
              dpb[refreshed].long_term_index = marking.long_term_frame_idx;
            }
          }
        }
      } else if (marking.operation == 2) {
        const int selected = find_long_term_pic_num(
            dpb,*dpb_count,marking.long_term_pic_num);
        if (selected >= 0) remove_dpb_row(dpb,dpb_count,selected);
      } else if (marking.operation == 4) {
        for (int row = *dpb_count - 1; row >= 0; --row) {
          if (dpb[row].long_term &&
              dpb[row].long_term_index >=
                  marking.max_long_term_frame_idx_plus1) {
            remove_dpb_row(dpb,dpb_count,row);
          }
        }
      } else if (marking.operation == 5) {
        *dpb_count = 0;
      } else if (marking.operation == 6) {
        const int prior = find_long_term_pic_num(
            dpb,*dpb_count,marking.long_term_frame_idx);
        if (prior >= 0) remove_dpb_row(dpb,dpb_count,prior);
        current_long_term = true;
        current_long_term_index = marking.long_term_frame_idx;
      }
    }
    page = page_next[page];
  }
  if (!adaptive && *dpb_count >= sequence[sps_max_reference_frames]) {
    int oldest = -1;
    for (int row = 0; row < *dpb_count; ++row) {
      if (!dpb[row].long_term &&
          (oldest < 0 || dpb[row].pic_num < dpb[oldest].pic_num)) {
        oldest = row;
      }
    }
    if (oldest >= 0) remove_dpb_row(dpb,dpb_count,oldest);
  }
  if (*dpb_count < kAvcMaximumReferenceFrames) {
    dpb[(*dpb_count)++] = AvcDPBEntry{
        packet,frame_num,frame_num,poc,current_long_term_index,
        current_sample_slot,current_long_term};
  }
}

__device__ inline int unused_sample_slot(
    const AvcDPBEntry* dpb,
    int dpb_count) {
  bool used[kAvcSampleRingSlots]{};
  for (int row = 0; row < dpb_count; ++row) {
    const int slot = dpb[row].sample_slot;
    if (slot >= 0 && slot < kAvcSampleRingSlots) used[slot] = true;
  }
  for (int slot = 0; slot < kAvcSampleRingSlots; ++slot) {
    if (!used[slot]) return slot;
  }
  return -1;
}

__global__ void initialize_avc_reference_program_kernel(
    std::int32_t* frame_poc,
    std::uint8_t* frame_reference,
    std::uint8_t* frame_long_term,
    std::int32_t* frame_sample_slots,
    std::int32_t* packet_demand_ids,
    std::int64_t packet_capacity,
    std::int64_t* slice_reference_ids,
    std::uint8_t* slice_reference_counts,
    std::int64_t nal_capacity,
    std::int32_t* demand_status,
    std::int64_t demand_capacity) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < packet_capacity) {
    frame_poc[row] = 0;
    frame_reference[row] = 0;
    frame_long_term[row] = 0;
    frame_sample_slots[row] = -1;
    packet_demand_ids[row] = -1;
  }
  if (row < nal_capacity * 2 * kAvcMaximumReferenceFrames) {
    slice_reference_ids[row] = -1;
  }
  if (row < nal_capacity * 2) slice_reference_counts[row] = 0;
  if (row < demand_capacity) demand_status[row] = 0;
}

__device__ bool resolve_avc_reference_transition(
    const std::int64_t* demand_access_unit_offsets,
    std::int64_t demand_count,
    const std::int64_t* nal_packet_offsets,
    const std::uint8_t* slice_valid,
    const std::int64_t* slices,
    std::int64_t nal_capacity,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* pictures,
    std::int64_t picture_count,
    const AvcReferenceListModificationRow* reference_modifications,
    const AvcReferenceMarkingRow* reference_markings,
    const std::int32_t* reference_modification_page_lengths,
    const std::int32_t* reference_marking_page_lengths,
    const std::int64_t* reference_modification_page_next,
    const std::int64_t* reference_marking_page_next,
    const std::int64_t* nal_page_heads,
    std::int32_t* frame_poc,
    std::uint8_t* frame_reference,
    std::uint8_t* frame_long_term,
    std::int32_t* frame_sample_slots,
    std::int32_t* packet_demand_ids,
    std::int64_t* slice_reference_ids,
    std::uint8_t* slice_reference_counts,
    std::int32_t* demand_status,
    AvcReferenceTransitionState* states,
    std::int64_t demand,
    DeviceTransitionQueue queue) {
  if (demand >= demand_count) return false;
  auto& state = states[demand];
  auto* dpb = state.dpb;
  auto& dpb_count = state.dpb_count;
  auto& previous_poc_msb = state.previous_poc_msb;
  auto& previous_poc_lsb = state.previous_poc_lsb;
  const std::int64_t packet = state.packet;
  const std::int64_t packet_terminal = demand_access_unit_offsets[demand + 1];
  if (packet < packet_terminal) {
    packet_demand_ids[packet] = static_cast<std::int32_t>(demand);
    const std::int64_t nal_begin = nal_packet_offsets[packet];
    const std::int64_t nal_terminal = nal_packet_offsets[packet + 1];
    std::int64_t first_slice = -1;
    for (std::int64_t nal = nal_begin; nal < nal_terminal; ++nal) {
      if (nal < nal_capacity && slice_valid[nal] != 0) {
        first_slice = nal;
        break;
      }
    }
    if (first_slice < 0) {
      ++state.packet;
      return state.packet < packet_terminal;
    }
    const std::int64_t* first = slices + first_slice * kAvcSliceHeaderWidth;
    const std::int64_t* picture = find_parameter_row(
        pictures,picture_count,kAvcPictureParameterWidth,
        first[slice_picture_parameter_id]);
    const std::int64_t* sequence = picture == nullptr ? nullptr :
        find_parameter_row(
            sequences,sequence_count,kAvcSequenceParameterWidth,
            picture[pps_sequence_id]);
    if (picture == nullptr || sequence == nullptr) {
      demand_status[demand] = 1;
      ++state.packet;
      return state.packet < packet_terminal;
    }
    const int current_frame_num = static_cast<int>(first[slice_frame_num]);
    const int maximum_frame_num = 1 << sequence[sps_log2_max_frame_num];
    for (int row = 0; row < dpb_count; ++row) {
      if (!dpb[row].long_term) {
        dpb[row].pic_num = wrap_frame_num(
            dpb[row].frame_num,current_frame_num,maximum_frame_num);
      }
    }
    const int poc = derive_picture_order_count(
        first,sequence,&previous_poc_msb,&previous_poc_lsb);
    const int current_sample_slot = unused_sample_slot(dpb,dpb_count);
    if (current_sample_slot < 0) {
      demand_status[demand] = 3;
      ++state.packet;
      return state.packet < packet_terminal;
    }
    frame_poc[packet] = poc;
    frame_reference[packet] = first[slice_nal_reference_idc] != 0;
    frame_sample_slots[packet] = current_sample_slot;
    for (std::int64_t nal = nal_begin; nal < nal_terminal; ++nal) {
      if (nal >= nal_capacity || slice_valid[nal] == 0) continue;
      const std::int64_t* slice = slices + nal * kAvcSliceHeaderWidth;
      const int normalized_slice_type =
          static_cast<int>(slice[attn_demo::video::slice_type]);
      if (normalized_slice_type == 2 || normalized_slice_type == 4) continue;
      std::int64_t list0[kAvcMaximumReferenceFrames]{};
      std::int64_t list1[kAvcMaximumReferenceFrames]{};
      int count0 = 0;
      int count1 = 0;
      if (normalized_slice_type == 1) {
        append_sorted_poc_side(dpb,dpb_count,poc,true,list0,&count0);
        append_sorted_poc_side(dpb,dpb_count,poc,false,list0,&count0);
        append_sorted_long_ascending(dpb,dpb_count,list0,&count0);
        append_sorted_poc_side(dpb,dpb_count,poc,false,list1,&count1);
        append_sorted_poc_side(dpb,dpb_count,poc,true,list1,&count1);
        append_sorted_long_ascending(dpb,dpb_count,list1,&count1);
        if (count0 > 1 && count0 == count1) {
          bool identical = true;
          for (int index = 0; index < count0; ++index) {
            identical &= list0[index] == list1[index];
          }
          if (identical) {
            const std::int64_t swap = list1[0];
            list1[0] = list1[1];
            list1[1] = swap;
          }
        }
      } else {
        append_sorted_short_descending(dpb,dpb_count,list0,&count0);
        append_sorted_long_ascending(dpb,dpb_count,list0,&count0);
      }
      apply_reference_modifications(
          nal,0,current_frame_num,maximum_frame_num,dpb,dpb_count,
          reference_modifications,reference_modification_page_lengths,
          reference_modification_page_next,nal_page_heads,list0,&count0);
      if (normalized_slice_type == 1) {
        apply_reference_modifications(
            nal,1,current_frame_num,maximum_frame_num,dpb,dpb_count,
            reference_modifications,reference_modification_page_lengths,
            reference_modification_page_next,nal_page_heads,list1,&count1);
      }
      const int requested0 = static_cast<int>(slice[slice_reference_count_l0]);
      const int requested1 = normalized_slice_type == 1
          ? static_cast<int>(slice[slice_reference_count_l1])
          : 0;
      const int output0 = count0 < requested0 ? count0 : requested0;
      const int output1 = count1 < requested1 ? count1 : requested1;
      slice_reference_counts[nal * 2] = output0;
      slice_reference_counts[nal * 2 + 1] = output1;
      for (int reference = 0; reference < output0; ++reference) {
        slice_reference_ids[
            (nal * 2) * kAvcMaximumReferenceFrames + reference] =
            list0[reference];
      }
      for (int reference = 0; reference < output1; ++reference) {
        slice_reference_ids[
            (nal * 2 + 1) * kAvcMaximumReferenceFrames + reference] =
            list1[reference];
      }
      if (output0 < requested0 || output1 < requested1) {
        demand_status[demand] = 2;
      }
    }
    apply_reference_marking(
        first_slice,packet,first,sequence,reference_markings,
        reference_marking_page_lengths,reference_marking_page_next,
        nal_page_heads,dpb,&dpb_count,poc,current_sample_slot);
    for (int row = 0; row < dpb_count; ++row) {
      if (dpb[row].packet == packet) {
        frame_long_term[packet] = dpb[row].long_term ? 1 : 0;
        break;
      }
    }
    ++state.packet;
    return state.packet < packet_terminal;
  }
  return false;
}

struct AvcReferenceTransitionProgram {
  static constexpr int kThreads = 256;
  static constexpr int kCohortThreads = 1;

  const std::int64_t* demand_access_unit_offsets;
  std::int64_t demand_count;
  const std::int64_t* nal_packet_offsets;
  const std::uint8_t* slice_valid;
  const std::int64_t* slices;
  std::int64_t nal_capacity;
  const std::int64_t* sequences;
  std::int64_t sequence_count;
  const std::int64_t* pictures;
  std::int64_t picture_count;
  const AvcReferenceListModificationRow* reference_modifications;
  const AvcReferenceMarkingRow* reference_markings;
  const std::int32_t* reference_modification_page_lengths;
  const std::int32_t* reference_marking_page_lengths;
  const std::int64_t* reference_modification_page_next;
  const std::int64_t* reference_marking_page_next;
  const std::int64_t* nal_page_heads;
  std::int32_t* frame_poc;
  std::uint8_t* frame_reference;
  std::uint8_t* frame_long_term;
  std::int32_t* frame_sample_slots;
  std::int32_t* packet_demand_ids;
  std::int64_t* slice_reference_ids;
  std::uint8_t* slice_reference_counts;
  std::int32_t* demand_status;
  AvcReferenceTransitionState* states;

  __device__ inline void initialize_control() const {}
  __device__ inline std::int64_t initial_row(std::int64_t demand) const {
    return demand;
  }
  __device__ inline void initialize(std::int64_t demand) const {
    auto& state = states[demand];
    state.packet = demand_access_unit_offsets[demand];
    state.dpb_count = 0;
    state.previous_poc_msb = 0;
    state.previous_poc_lsb = 0;
  }
  __device__ inline bool operator()(
      std::int64_t demand,
      DeviceTransitionQueue queue) const {
    return resolve_avc_reference_transition(
        demand_access_unit_offsets,demand_count,nal_packet_offsets,
        slice_valid,slices,nal_capacity,sequences,sequence_count,pictures,
        picture_count,reference_modifications,reference_markings,
        reference_modification_page_lengths,reference_marking_page_lengths,
        reference_modification_page_next,reference_marking_page_next,
        nal_page_heads,frame_poc,frame_reference,frame_long_term,
        frame_sample_slots,packet_demand_ids,slice_reference_ids,
        slice_reference_counts,demand_status,states,
        demand,queue);
  }
};

void resolve_avc_reference_program_cuda_out(
    const at::Tensor& demand_access_unit_offsets,
    const at::Tensor& nal_packet_offsets,
    const at::Tensor& slice_valid,
    const at::Tensor& slices,
    const at::Tensor& sequences,
    const at::Tensor& pictures,
    const at::Tensor& reference_modifications,
    const at::Tensor& reference_markings,
    const at::Tensor& reference_modification_page_lengths,
    const at::Tensor& reference_marking_page_lengths,
    const at::Tensor& reference_modification_page_next,
    const at::Tensor& reference_marking_page_next,
    const at::Tensor& nal_page_heads,
    const at::Tensor& frame_poc,
    const at::Tensor& frame_reference,
    const at::Tensor& frame_long_term,
    const at::Tensor& frame_sample_slots,
    const at::Tensor& packet_demand_ids,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& slice_reference_counts,
    const at::Tensor& demand_status,
    const at::Tensor& state_arena,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    std::int64_t worker_blocks) {
  TORCH_CHECK(
      demand_access_unit_offsets.is_cuda() &&
          demand_access_unit_offsets.scalar_type() == at::kLong &&
          demand_access_unit_offsets.numel() >= 2,
      "AVC decode spans must be CUDA int64 offsets");
  TORCH_CHECK(
      nal_packet_offsets.is_cuda() &&
          nal_packet_offsets.scalar_type() == at::kLong,
      "AVC packet-to-NAL relation must be CUDA int64 offsets");
  TORCH_CHECK(
      slices.is_cuda() && slices.scalar_type() == at::kLong &&
          slices.dim() == 2 && slices.size(1) == kAvcSliceHeaderWidth &&
          slice_valid.is_cuda() && slice_valid.scalar_type() == at::kByte,
      "AVC reference resolution requires the public slice relation");
  TORCH_CHECK(
      reference_modifications.is_cuda() &&
          reference_modifications.scalar_type() == at::kByte &&
          reference_modifications.size(1) ==
              sizeof(AvcReferenceListModificationRow) &&
          reference_markings.is_cuda() &&
          reference_markings.scalar_type() == at::kByte &&
          reference_markings.size(1) == sizeof(AvcReferenceMarkingRow),
      "AVC reference resolution metadata carriers are invalid");
  TORCH_CHECK(
      frame_poc.is_cuda() && frame_poc.scalar_type() == at::kInt &&
          frame_reference.is_cuda() &&
          frame_reference.scalar_type() == at::kByte &&
          frame_long_term.is_cuda() &&
          frame_long_term.scalar_type() == at::kByte &&
          frame_long_term.numel() == frame_reference.numel() &&
          frame_sample_slots.is_cuda() &&
          frame_sample_slots.scalar_type() == at::kInt &&
          frame_sample_slots.numel() == frame_reference.numel() &&
          packet_demand_ids.is_cuda() &&
          packet_demand_ids.scalar_type() == at::kInt &&
          packet_demand_ids.numel() == frame_reference.numel() &&
          slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          slice_reference_ids.size(1) == 2 &&
          slice_reference_ids.size(2) == kAvcMaximumReferenceFrames &&
          slice_reference_counts.is_cuda() &&
          slice_reference_counts.scalar_type() == at::kByte &&
          slice_reference_counts.dim() == 2 &&
          slice_reference_counts.size(1) == 2 &&
          demand_status.is_cuda() && demand_status.scalar_type() == at::kInt,
      "AVC resolved reference output carriers are invalid");
  const auto guard = c10::cuda::CUDAGuard(slices.device());
  const std::int64_t packet_capacity = frame_poc.numel();
  const std::int64_t nal_capacity = slices.size(0);
  const std::int64_t demand_count = demand_access_unit_offsets.numel() - 1;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  std::int64_t initialization_rows =
      nal_capacity * 2 * kAvcMaximumReferenceFrames > packet_capacity
      ? nal_capacity * 2 * kAvcMaximumReferenceFrames
      : packet_capacity;
  if (demand_count > initialization_rows) initialization_rows = demand_count;
  initialize_avc_reference_program_kernel<<<
      static_cast<unsigned>((initialization_rows + kReferenceInitThreads - 1) /
          kReferenceInitThreads),
      kReferenceInitThreads,
      0,
      stream>>>(
      frame_poc.data_ptr<std::int32_t>(),
      frame_reference.data_ptr<std::uint8_t>(),
      frame_long_term.data_ptr<std::uint8_t>(),
      frame_sample_slots.data_ptr<std::int32_t>(),
      packet_demand_ids.data_ptr<std::int32_t>(),
      packet_capacity,
      slice_reference_ids.data_ptr<std::int64_t>(),
      slice_reference_counts.data_ptr<std::uint8_t>(),nal_capacity,
      demand_status.data_ptr<std::int32_t>(),demand_count);
  DeviceTransitionQueue transitions{
      transition_rows.data_ptr<std::int64_t>(),
      reinterpret_cast<unsigned long long*>(
          transition_sequence.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_head.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_tail.data_ptr<std::int64_t>()),
      reinterpret_cast<unsigned long long*>(
          transition_outstanding.data_ptr<std::int64_t>()),
      transition_rows.numel(),transition_complete.data_ptr<std::uint8_t>(),
      demand_status.data_ptr<std::int32_t>()};
  const AvcReferenceTransitionProgram reference_program{
      demand_access_unit_offsets.data_ptr<std::int64_t>(),demand_count,
      nal_packet_offsets.data_ptr<std::int64_t>(),
      slice_valid.data_ptr<std::uint8_t>(),slices.data_ptr<std::int64_t>(),
      nal_capacity,sequences.data_ptr<std::int64_t>(),sequences.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      reinterpret_cast<const AvcReferenceListModificationRow*>(
          reference_modifications.data_ptr<std::uint8_t>()),
      reinterpret_cast<const AvcReferenceMarkingRow*>(
          reference_markings.data_ptr<std::uint8_t>()),
      reference_modification_page_lengths.data_ptr<std::int32_t>(),
      reference_marking_page_lengths.data_ptr<std::int32_t>(),
      reference_modification_page_next.data_ptr<std::int64_t>(),
      reference_marking_page_next.data_ptr<std::int64_t>(),
      nal_page_heads.data_ptr<std::int64_t>(),frame_poc.data_ptr<std::int32_t>(),
      frame_reference.data_ptr<std::uint8_t>(),
      frame_long_term.data_ptr<std::uint8_t>(),
      frame_sample_slots.data_ptr<std::int32_t>(),
      packet_demand_ids.data_ptr<std::int32_t>(),
      slice_reference_ids.data_ptr<std::int64_t>(),
      slice_reference_counts.data_ptr<std::uint8_t>(),
      demand_status.data_ptr<std::int32_t>(),
      reinterpret_cast<AvcReferenceTransitionState*>(
          state_arena.data_ptr<std::uint8_t>())};
  launch_device_transition_program(
      reference_program,transitions,demand_count,
      static_cast<int>(worker_blocks),stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_reference_transition_state_bytes() {
  return sizeof(AvcReferenceTransitionState);
}

std::tuple<std::int64_t,std::int64_t> avc_reference_compiled_properties_cuda(
    const at::Tensor& reference) {
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  const int worker_blocks = device_transition_compiled_worker_blocks<
      AvcReferenceTransitionProgram>(reference.get_device());
  return {
      worker_blocks,
      static_cast<std::int64_t>(worker_blocks) *
          AvcReferenceTransitionProgram::kThreads};
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_reference_transition_state_bytes() -> int");
  library.def(
      "avc_reference_compiled_properties(Tensor reference) -> (int, int)");
  library.def(
      "resolve_avc_reference_program_out(Tensor demand_access_unit_offsets, "
      "Tensor nal_packet_offsets, Tensor slice_valid, Tensor slices, "
      "Tensor sequences, Tensor pictures, Tensor reference_modifications, "
      "Tensor reference_markings, Tensor reference_modification_page_lengths, "
      "Tensor reference_marking_page_lengths, "
      "Tensor reference_modification_page_next, "
      "Tensor reference_marking_page_next, Tensor nal_page_heads, "
      "Tensor(a!) frame_poc, Tensor(b!) frame_reference, "
      "Tensor(c!) frame_long_term, Tensor(d!) frame_sample_slots, "
      "Tensor(e!) packet_demand_ids, Tensor(f!) slice_reference_ids, "
      "Tensor(g!) slice_reference_counts, Tensor(h!) demand_status, "
      "Tensor(i!) state_arena, Tensor(j!) transition_rows, "
      "Tensor(k!) transition_sequence, Tensor(l!) transition_head, "
      "Tensor(m!) transition_tail, Tensor(n!) transition_outstanding, "
      "Tensor(o!) transition_complete, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_reference_compiled_properties",
      &attn_demo::video::avc_reference_compiled_properties_cuda);
  library.impl(
      "resolve_avc_reference_program_out",
      &attn_demo::video::resolve_avc_reference_program_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_reference_transition_state_bytes",
      &attn_demo::video::avc_reference_transition_state_bytes);
}
