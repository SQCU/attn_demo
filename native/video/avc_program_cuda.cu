#include "avc_syntax_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"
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

constexpr int kMacroblockStateStride = 256;
constexpr int kCabacContextStride =
    static_cast<int>(kAvcCabacContextCount * sizeof(AvcCabacDeviceContext));
static_assert(sizeof(AvcMacroblockDeviceState) <= kMacroblockStateStride);

struct AvcProgramKernelScratch {
  AvcCabacDeviceDecoder decoder;
  AvcProgramDeviceWriter writer;
  AvcMacroblockDeviceState current;
  AvcMacroblockDeviceState left;
  AvcMacroblockDeviceState top_left;
  AvcMotionVectorDeviceState current_motion;
  AvcMotionVectorDeviceState left_motion;
  AvcMotionVectorDeviceState top_left_motion;
  AvcInterPartitionDevice partitions[16];
  AvcResidualDeviceScratch residual;
  std::int64_t next_address;
  std::int64_t macroblock_limit;
  std::int32_t current_qp;
  std::int32_t previous_delta_qp;
  bool left_valid;
  bool top_left_valid;
  bool initialized;
};

__device__ const std::int64_t* avc_find_parameter_row(
    const std::int64_t* rows,
    std::int64_t count,
    std::int64_t width,
    std::int64_t identity) {
  for (std::int64_t row = 0; row < count; ++row) {
    if (rows[row * width] == identity) {
      return rows + row * width;
    }
  }
  return nullptr;
}

__global__ void initialize_avc_program_kernel(
    std::int64_t* slice_count,
    std::int64_t* logical_counts,
    std::int64_t* page_counts,
    std::int32_t* overflow_status,
    std::int32_t* lane_status,
    std::int64_t* lane_error_addresses,
    std::int64_t* lane_error_bits,
    std::int32_t* lane_error_phases,
    std::int64_t lane_capacity) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *slice_count = 0;
    for (int index = 0; index < 4; ++index) {
      logical_counts[index] = 0;
      page_counts[index] = 0;
    }
    *overflow_status = 0;
  }
  if (row < lane_capacity) {
    lane_status[row] = 0;
    lane_error_addresses[row] = -1;
    lane_error_bits[row] = -1;
    lane_error_phases[row] = -1;
  }
}

__global__ void compact_avc_slice_lanes_kernel(
    const std::uint8_t* slice_valid,
    std::int64_t nal_capacity,
    std::int64_t* slice_ids,
    std::int64_t lane_capacity,
    std::int64_t* slice_count,
    std::int32_t* overflow_status) {
  const std::int64_t nal =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (nal >= nal_capacity || slice_valid[nal] == 0) {
    return;
  }
  const std::int64_t lane = atomicAdd(
      reinterpret_cast<unsigned long long*>(slice_count), 1ull);
  if (lane < lane_capacity) {
    slice_ids[lane] = nal;
  } else {
    atomicExch(overflow_status, -10);
  }
}

__global__ void initialize_avc_entropy_lanes_kernel(
    const std::int64_t* slice_count,
    std::int64_t lane_capacity,
    const std::int64_t* slices,
    const std::int64_t* slice_ids,
    std::uint8_t* context_arena,
    std::uint8_t* state_arena,
    std::int64_t maximum_macroblock_width) {
  const std::int64_t item_count =
      maximum_macroblock_width > static_cast<std::int64_t>(
          kAvcCabacContextCount)
      ? maximum_macroblock_width
      : static_cast<std::int64_t>(kAvcCabacContextCount);
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t lane = row / item_count;
  const std::int64_t item = row - lane * item_count;
  if (lane >= lane_capacity || lane >= *slice_count) {
    return;
  }
  const std::int64_t* slice =
      slices + slice_ids[lane] * kAvcSliceHeaderWidth;
  if (item < static_cast<std::int64_t>(kAvcCabacContextCount)) {
    auto* contexts = reinterpret_cast<AvcCabacDeviceContext*>(
        context_arena + lane * kCabacContextStride);
    contexts[item] = initialize_avc_cabac_device_context(
        static_cast<int>(item),slice[slice_type],
        slice[slice_cabac_init_idc],slice[slice_qp]);
  }
  if (item < maximum_macroblock_width) {
    auto* state = reinterpret_cast<AvcMacroblockDeviceState*>(
        state_arena +
        (item * lane_capacity + lane) *
        kMacroblockStateStride);
    initialize_avc_macroblock_state(state);
  }
}

__device__ int avc_chroma_qp(int luma_qp, int offset) {
  constexpr std::uint8_t table[52] = {
      0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
      16,17,18,19,20,21,22,23,24,25,26,27,28,29,
      29,30,31,32,32,33,34,34,35,35,36,36,37,37,
      37,38,38,38,39,39,39,39};
  int index = luma_qp + offset;
  index = index < 0 ? 0 : (index > 51 ? 51 : index);
  return table[index];
}

__device__ void avc_publish_intra_predictions(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContext* contexts,
    AvcProgramDeviceWriter* writer,
    AvcMacroblockDeviceState* current,
    const AvcNeighborDeviceState& neighbor,
    std::int64_t identity,
    int raw_type,
    bool transform_8x8) {
  if (raw_type != 0) {
    constexpr int intra16_mode[4] = {2,1,0,3};
    const int mode = intra16_mode[(raw_type - 1) & 3];
    for (int block = 0; block < 16; ++block) {
      current->luma_prediction_modes[block] = mode;
    }
    publish_avc_prediction(
        writer,identity,avc_mb_intra16,
        0,0,4,4,0,-1,-1,0,0,0,0,mode);
    return;
  }
  const int mode_count = transform_8x8 ? 4 : 16;
  for (int index = 0; index < mode_count; ++index) {
    const int syntax = avc_decode_luma_mode_syntax(decoder, contexts);
    const int first_block = transform_8x8 ? index * 4 : index;
    const int mode = avc_resolve_luma_mode(
        current, neighbor, first_block, syntax);
    int x = 0;
    int y = 0;
    avc_luma_block_xy(first_block, &x, &y);
    if (transform_8x8) {
      for (int within = 1; within < 4; ++within) {
        current->luma_prediction_modes[first_block + within] = mode;
      }
    }
    publish_avc_prediction(
        writer,identity,
        transform_8x8 ? avc_mb_intra8 : avc_mb_intra4,
        x,y,transform_8x8 ? 2 : 1,transform_8x8 ? 2 : 1,
        0,-1,-1,0,0,0,0,mode);
  }
}

__device__ void avc_decode_macroblock_residuals(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContext* contexts,
    AvcProgramDeviceWriter* writer,
    AvcResidualDeviceScratch* scratch,
    AvcMacroblockDeviceState* current,
    const AvcNeighborDeviceState& neighbor,
    std::int64_t identity,
    int qp,
    int qp_u,
    int qp_v,
    bool intra) {
  const int luma_pattern = current->coded_block_pattern & 15;
  const int chroma_pattern = current->coded_block_pattern >> 4;
  if (current->kind == avc_mb_intra16) {
    avc_decode_and_publish_residual(
        decoder,contexts,writer,scratch,current,neighbor,identity,
        0,0,2,qp,1,false,true);
    if (luma_pattern != 0) {
      for (int block = 0; block < 16; ++block) {
        avc_decode_and_publish_residual(
            decoder,contexts,writer,scratch,current,neighbor,identity,
            0,block,2,qp,2,false,true);
      }
    }
  } else if (current->transform_8x8) {
    for (int block = 0; block < 4; ++block) {
      if ((luma_pattern & (1 << block)) != 0) {
        avc_decode_and_publish_residual(
            decoder,contexts,writer,scratch,current,neighbor,identity,
            0,block,3,qp,6,true,intra);
      }
    }
  } else {
    for (int block = 0; block < 16; ++block) {
      if ((luma_pattern & (1 << (block >> 2))) != 0) {
        avc_decode_and_publish_residual(
            decoder,contexts,writer,scratch,current,neighbor,identity,
            0,block,2,qp,3,false,intra);
      }
    }
  }
  if (chroma_pattern != 0) {
    avc_decode_and_publish_residual(
        decoder,contexts,writer,scratch,current,neighbor,identity,
        1,16,2,qp_u,7,false,intra);
    avc_decode_and_publish_residual(
        decoder,contexts,writer,scratch,current,neighbor,identity,
        2,20,2,qp_v,8,false,intra);
  }
  if (chroma_pattern == 2) {
    for (int block = 16; block < 20; ++block) {
      avc_decode_and_publish_residual(
          decoder,contexts,writer,scratch,current,neighbor,identity,
          1,block,2,qp_u,9,false,intra);
    }
    for (int block = 20; block < 24; ++block) {
      avc_decode_and_publish_residual(
          decoder,contexts,writer,scratch,current,neighbor,identity,
          2,block,2,qp_v,10,false,intra);
    }
  }
}

__device__ void avc_decode_and_publish_pcm(
    AvcCabacDeviceDecoder* decoder,
    AvcProgramDeviceWriter* writer,
    AvcMacroblockDeviceState* current,
    std::int64_t identity) {
  const std::uint8_t* samples = decoder->begin_pcm_samples();
  if (decoder->error != 0) {
    return;
  }
  for (int block_y = 0; block_y < 4; ++block_y) {
    for (int block_x = 0; block_x < 4; ++block_x) {
      const int block = block_y * 4 + block_x;
      publish_avc_pcm_block(
          writer,identity,0,block,
          samples + block_y * 4 * 16 + block_x * 4,16);
    }
  }
  const std::uint8_t* chroma_u = samples + 256;
  const std::uint8_t* chroma_v = chroma_u + 64;
  for (int block_y = 0; block_y < 2; ++block_y) {
    for (int block_x = 0; block_x < 2; ++block_x) {
      const int local = block_y * 2 + block_x;
      publish_avc_pcm_block(
          writer,identity,1,16 + local,
          chroma_u + block_y * 4 * 8 + block_x * 4,8);
      publish_avc_pcm_block(
          writer,identity,2,20 + local,
          chroma_v + block_y * 4 * 8 + block_x * 4,8);
    }
  }
  current->kind = avc_mb_pcm;
  current->coded_block_pattern = 47;
  for (int plane = 0; plane < 3; ++plane) {
    current->dc_nonzero[plane] = 1;
  }
  for (int block = 0; block < 24; ++block) {
    current->ac_nonzero[block] = 1;
  }
  decoder->finish_pcm_samples();
}

__device__ bool decode_avc_program_lane(
    const std::uint8_t* rbsp,
    const std::int64_t* nal_offsets,
    const std::int64_t* rbsp_sizes,
    const std::int64_t* nal_packet_ids,
    const std::int64_t* slices,
    const std::int64_t* slice_ids,
    const std::int64_t* slice_count,
    std::int64_t lane_capacity,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* pictures,
    std::int64_t picture_count,
    const std::int64_t* publication_hash_keys,
    const std::int64_t* publication_hash_rows,
    std::int64_t publication_hash_capacity,
    std::int64_t* publication_program_rows,
    const std::uint8_t* publish_all,
    const std::uint8_t* publish_topology,
    std::uint8_t* context_arena,
    std::uint8_t* state_arena,
    std::int16_t* motion_arena,
    std::uint8_t* scratch_arena,
    std::int64_t maximum_macroblock_width,
    AvcProgramDeviceOutput output,
    std::int32_t* lane_status,
    std::int64_t* lane_error_addresses,
    std::int64_t* lane_error_bits,
    std::int32_t* lane_error_phases,
    std::int64_t lane,
    DeviceTransitionQueue queue) {
  if (lane >= lane_capacity || lane >= *slice_count) {
    return false;
  }
  const std::int64_t nal = slice_ids[lane];
  auto* scratch = reinterpret_cast<AvcProgramKernelScratch*>(
      scratch_arena + lane * sizeof(AvcProgramKernelScratch));
  const std::int64_t* slice = slices + nal * kAvcSliceHeaderWidth;
  auto* contexts = reinterpret_cast<AvcCabacDeviceContext*>(
      context_arena + lane * kCabacContextStride);
  std::int32_t* status = lane_status + lane;
  const auto* picture = avc_find_parameter_row(
      pictures,picture_count,kAvcPictureParameterWidth,
      slice[slice_picture_parameter_id]);
  const auto* sequence = picture == nullptr ? nullptr : avc_find_parameter_row(
      sequences,sequence_count,kAvcSequenceParameterWidth,
      picture[pps_sequence_id]);
  if (picture == nullptr || sequence == nullptr) {
    *status = -11;
    return false;
  }
  const std::int64_t width = sequence[sps_width_macroblocks];
  const std::int64_t height = sequence[sps_height_map_units];
  if (slice[slice_entropy_coding_mode] == 0 ||
      sequence[sps_frame_macroblocks_only] == 0 ||
      sequence[sps_chroma_format_idc] != 1 ||
      sequence[sps_separate_colour_plane] != 0 ||
      sequence[sps_bit_depth_luma] != 8 ||
      sequence[sps_bit_depth_chroma] != 8 ||
      picture[pps_num_slice_groups] != 1 ||
      width > maximum_macroblock_width) {
    *status = -12;
    return false;
  }
  if (!scratch->initialized) {
    initialize_avc_program_writer(&scratch->writer,&output,status);
    scratch->writer.publication_program_rows = publication_program_rows;
    scratch->decoder = AvcCabacDeviceDecoder{};
    const std::int64_t size = rbsp_sizes[nal];
    scratch->decoder.initialize(
        rbsp + nal_offsets[nal] + 1,
        size - 1,
        slice[slice_data_bit_offset]);
    scratch->current_qp = slice[slice_qp];
    scratch->previous_delta_qp = 0;
    initialize_avc_macroblock_state(&scratch->left);
    initialize_avc_macroblock_state(&scratch->top_left);
    scratch->left_motion = AvcMotionVectorDeviceState{};
    scratch->top_left_motion = AvcMotionVectorDeviceState{};
    scratch->left_valid = false;
    scratch->top_left_valid = false;
    scratch->next_address = slice[slice_first_macroblock];
    scratch->macroblock_limit = width * height;
    scratch->initialized = true;
  }
  auto& writer = scratch->writer;
  auto& decoder = scratch->decoder;
  writer.output = &output;
  writer.status = status;
  auto& current_qp = scratch->current_qp;
  auto& previous_delta_qp = scratch->previous_delta_qp;
  auto& left_valid = scratch->left_valid;
  auto& top_left_valid = scratch->top_left_valid;
  const std::int64_t address = scratch->next_address;
  if (address < scratch->macroblock_limit &&
      decoder.error == 0 && *status == 0) {
    const std::int64_t x = address % width;
    const std::int64_t y = address / width;
    if (x == 0) {
      left_valid = false;
      top_left_valid = false;
    }
    auto* top_slot = reinterpret_cast<AvcMacroblockDeviceState*>(
        state_arena + (x * lane_capacity + lane) * kMacroblockStateStride);
    const std::int64_t motion_component_stride =
        maximum_macroblock_width * lane_capacity;
    const std::int64_t top_motion_offset = x * lane_capacity + lane;
    auto* top_right_slot = x + 1 < width
        ? reinterpret_cast<AvcMacroblockDeviceState*>(
            state_arena +
            ((x + 1) * lane_capacity + lane) * kMacroblockStateStride)
        : nullptr;
    const AvcNeighborDeviceState neighbor{
        left_valid ? &scratch->left : nullptr,
        y != 0 && top_slot->decoded ? top_slot : nullptr,
        y != 0 && top_right_slot != nullptr && top_right_slot->decoded
            ? top_right_slot : nullptr,
        top_left_valid ? &scratch->top_left : nullptr,
        left_valid ? &scratch->left_motion : nullptr,
        y != 0 && top_slot->decoded
            ? AvcMotionVectorDeviceView{
                motion_arena + top_motion_offset,motion_component_stride}
            : AvcMotionVectorDeviceView{nullptr,0},
        y != 0 && top_right_slot != nullptr && top_right_slot->decoded
            ? AvcMotionVectorDeviceView{
                motion_arena + top_motion_offset + lane_capacity,
                motion_component_stride}
            : AvcMotionVectorDeviceView{nullptr,0},
        top_left_valid ? &scratch->top_left_motion : nullptr};
    AvcMacroblockDeviceState* current = &scratch->current;
    initialize_avc_macroblock_state(current);
    scratch->current_motion = AvcMotionVectorDeviceState{};
    const std::int64_t identity = avc_macroblock_identity(nal,address);
    const std::int64_t publication_key =
        (nal_packet_ids[nal] << 32) | (address & 0xffffffffll);
    writer.topology_enabled = *publish_topology != 0;
    writer.publication_unique = writer.topology_enabled ? -1 :
        avc_sparse_demand_find(
            publication_key,publication_hash_keys,publication_hash_rows,
            publication_hash_capacity);
    writer.enabled = *publish_all != 0 || writer.publication_unique >= 0;
    writer.topology_macroblock_row = writer.topology_enabled
        ? nal_packet_ids[nal] * output.topology_macroblocks_per_packet + address
        : -1;
    const std::int64_t prediction_begin =
        avc_program_begin_contiguous(
            &writer,1,kAvcMaximumPredictionsPerMacroblock);
    const std::int64_t transform_begin =
        avc_program_begin_contiguous(
            &writer,2,kAvcMaximumTransformsPerMacroblock);
    const std::int64_t prediction_count_begin = writer.count[1];
    const std::int64_t transform_count_begin = writer.count[2];
    const std::uint32_t macroblock_entropy_bit_begin =
        static_cast<std::uint32_t>(decoder.bit);
    const std::uint16_t macroblock_entropy_range_begin =
        static_cast<std::uint16_t>(decoder.range);
    const std::uint16_t macroblock_entropy_offset_begin =
        static_cast<std::uint16_t>(decoder.offset);
    const std::uint8_t macroblock_entropy_context_404_begin =
        static_cast<std::uint8_t>(
            contexts[404].probability_state * 2 +
            contexts[404].most_probable_symbol);
    AvcCabacDevicePosition first_motion_x_exit{256,0};
    const int normalized_slice_type = slice[slice_type];
    const bool p_slice = normalized_slice_type == 0;
    const bool b_slice = normalized_slice_type == 1;
    decoder.enter_phase(10);
    if ((p_slice || b_slice) && avc_decode_skip_flag(
            &decoder,contexts,neighbor,b_slice) != 0) {
      current->kind = b_slice ? avc_mb_direct : avc_mb_skip;
      current->skipped = 1;
      current->direct = b_slice;
      AvcInterPartitionDevice skipped{
          0,0,4,4,0,static_cast<std::int8_t>(b_slice ? 0 : 1),
          static_cast<std::int8_t>(b_slice),0};
      if (b_slice) {
        if (slice[slice_direct_spatial_mv_prediction] != 0) {
          avc_resolve_spatial_direct_partition(
              current,&scratch->current_motion,neighbor,&skipped);
        }
        publish_avc_prediction(
            &writer,identity,avc_mb_direct,0,0,4,4,skipped.list_mask,
            current->reference_index[0][0],current->reference_index[1][0],
            scratch->current_motion.values[0][0][0],
            scratch->current_motion.values[0][0][1],
            scratch->current_motion.values[1][0][0],
            scratch->current_motion.values[1][0][1],0);
      } else {
        const AvcMotionCandidate left = avc_motion_candidate(
            *current,scratch->current_motion,neighbor,0,-1,0);
        const AvcMotionCandidate top = avc_motion_candidate(
            *current,scratch->current_motion,neighbor,0,0,-1);
        int motion_x = 0;
        int motion_y = 0;
        const bool zero_left = !left.available ||
            (left.reference == 0 && left.x == 0 && left.y == 0);
        const bool zero_top = !top.available ||
            (top.reference == 0 && top.x == 0 && top.y == 0);
        if (!zero_left && !zero_top) {
          avc_motion_vector_prediction(
              *current,scratch->current_motion,neighbor,
              0,skipped,0,&motion_x,&motion_y);
        }
        avc_fill_partition_state(
            current,&scratch->current_motion,
            0,skipped,0,0,0,motion_x,motion_y);
        publish_avc_prediction(
            &writer,identity,avc_mb_skip,0,0,4,4,1,
            0,-1,motion_x,motion_y,0,0,0);
      }
      previous_delta_qp = 0;
    } else {
      int macroblock_type = 0;
      decoder.enter_phase(11);
      if (p_slice) {
        macroblock_type = avc_decode_p_macroblock_type(&decoder,contexts);
      } else if (b_slice) {
        macroblock_type = avc_decode_b_macroblock_type(
            &decoder,contexts,neighbor);
      } else {
        macroblock_type = avc_decode_intra_type(
            &decoder,contexts,neighbor,3,true);
      }
      current->syntax_type = macroblock_type;
      const bool intra = (!p_slice && !b_slice) ||
          (p_slice && macroblock_type >= 5) ||
          (b_slice && macroblock_type >= 23);
      if (intra) {
        const int raw_type = p_slice
            ? macroblock_type - 5
            : (b_slice ? macroblock_type - 23 : macroblock_type);
        const bool pcm = raw_type == 25;
        if (pcm) {
          avc_decode_and_publish_pcm(
              &decoder,&writer,current,identity);
        } else if (raw_type == 0) {
          current->transform_8x8 = picture[pps_transform_8x8_mode]
              ? avc_decode_transform_8x8(&decoder,contexts,neighbor)
              : 0;
          current->kind = current->transform_8x8
              ? avc_mb_intra8 : avc_mb_intra4;
        } else {
          current->kind = avc_mb_intra16;
        }
        if (!pcm) {
          decoder.enter_phase(12);
          avc_publish_intra_predictions(
              &decoder,contexts,&writer,current,neighbor,
              identity,raw_type,current->transform_8x8);
          decoder.enter_phase(13);
          current->chroma_prediction_mode = avc_decode_chroma_mode(
              &decoder,contexts,neighbor);
          if (raw_type == 0) {
            decoder.enter_phase(14);
            current->coded_block_pattern = avc_decode_coded_block_pattern(
                &decoder,contexts,neighbor,true);
          } else {
            const int pattern = (raw_type - 1) >> 2;
            current->coded_block_pattern =
                (pattern >= 3 ? 15 : 0) | ((pattern % 3) << 4);
          }
        }
      } else {
        current->kind = macroblock_type == 0 && b_slice
            ? avc_mb_direct : avc_mb_inter;
        current->direct = current->kind == avc_mb_direct;
        bool no_small_subpart = true;
        const int part_count = avc_build_inter_partitions(
            &decoder,contexts,normalized_slice_type,macroblock_type,
            scratch->partitions,&no_small_subpart);
        first_motion_x_exit = avc_decode_inter_motion(
            &decoder,contexts,&writer,current,&scratch->current_motion,
            neighbor,identity,
            normalized_slice_type,
            normalized_slice_type == 0 && macroblock_type == 4,
            slice[slice_reference_count_l0],
            slice[slice_reference_count_l1],
            slice[slice_direct_spatial_mv_prediction] != 0,
            scratch->partitions,part_count);
        decoder.enter_phase(14);
        current->coded_block_pattern = avc_decode_coded_block_pattern(
            &decoder,contexts,neighbor,true);
        if ((current->coded_block_pattern & 15) != 0 &&
            picture[pps_transform_8x8_mode] != 0 && no_small_subpart) {
          decoder.enter_phase(15);
          current->transform_8x8 = avc_decode_transform_8x8(
              &decoder,contexts,neighbor);
        }
      }
      if (current->kind == avc_mb_pcm) {
        previous_delta_qp = 0;
      } else if (current->coded_block_pattern != 0 ||
          current->kind == avc_mb_intra16) {
        decoder.enter_phase(16);
        previous_delta_qp = avc_decode_delta_qp(
            &decoder,contexts,previous_delta_qp);
        current_qp = (current_qp + previous_delta_qp + 52) % 52;
      } else {
        previous_delta_qp = 0;
      }
      const int qp_u = avc_chroma_qp(
          current_qp,picture[pps_chroma_qp_offset]);
      const int qp_v = avc_chroma_qp(
          current_qp,picture[pps_second_chroma_qp_offset]);
      if (current->kind != avc_mb_pcm) {
        avc_decode_macroblock_residuals(
            &decoder,contexts,&writer,&scratch->residual,current,neighbor,
            identity,current_qp,qp_u,qp_v,intra);
      }
    }
    current->decoded = 1;
    scratch->top_left.decoded = top_slot->decoded;
    for (int list = 0; list < 2; ++list) {
      scratch->top_left.reference_index[list][15] =
          top_slot->reference_index[list][15];
    }
    if (y != 0 && top_slot->decoded) {
      for (int list = 0; list < 2; ++list) {
        constexpr int cell = 15;
        if (top_slot->reference_index[list][cell] < 0) continue;
        for (int component = 0; component < 2; ++component) {
          const int flat = (list * 16 + cell) * 2 + component;
          scratch->top_left_motion.values[list][cell][component] =
              motion_arena[
                  flat * motion_component_stride + top_motion_offset];
        }
      }
    } else {
      scratch->top_left_motion = AvcMotionVectorDeviceState{};
    }
    top_left_valid = y != 0 && top_slot->decoded;
    *top_slot = *current;
    for (int list = 0; list < 2; ++list) {
      for (int cell = 0; cell < 16; ++cell) {
        if (current->reference_index[list][cell] < 0) continue;
        for (int component = 0; component < 2; ++component) {
          const int flat = (list * 16 + cell) * 2 + component;
          motion_arena[flat * motion_component_stride + top_motion_offset] =
              scratch->current_motion.values[list][cell][component];
        }
      }
    }
    scratch->left = *current;
    scratch->left_motion = scratch->current_motion;
    left_valid = true;
    if (writer.enabled || writer.topology_enabled) {
      publish_avc_macroblock(
          &writer,nal_packet_ids[nal],nal,address,x,y,
          slice[slice_type],*current,current_qp,
          prediction_begin,writer.count[1] - prediction_count_begin,
          transform_begin,writer.count[2] - transform_count_begin,
          macroblock_entropy_bit_begin,macroblock_entropy_range_begin,
          macroblock_entropy_offset_begin,
          macroblock_entropy_context_404_begin,
          first_motion_x_exit.range,first_motion_x_exit.offset);
    }
    decoder.enter_phase(17);
    const bool reached_end = decoder.decode_terminate() != 0;
    if (!reached_end && decoder.error == 0 && *status == 0 &&
        ++scratch->next_address < scratch->macroblock_limit) {
      return true;
    }
    if (!reached_end && decoder.error == 0 && *status == 0) {
      *status = -31;
    }
  }
  if (decoder.error != 0) {
    *status = decoder.error;
    lane_error_addresses[lane] = address;
    lane_error_bits[lane] = decoder.bit;
    lane_error_phases[lane] = decoder.phase;
  } else if (*status != 0) {
    lane_error_addresses[lane] = address;
    lane_error_bits[lane] = decoder.bit;
    lane_error_phases[lane] = decoder.phase;
  }
  if (*status != 0) {
    atomicCAS(output.overflow_status,0,*status);
  }
  finalize_avc_program_writer(&writer);
  return false;
}

struct AvcEntropyTransitionProgram {
  static constexpr int kThreads = 256;
  static constexpr int kCohortThreads = 1;

  const std::uint8_t* rbsp;
  const std::int64_t* nal_offsets;
  const std::int64_t* rbsp_sizes;
  const std::int64_t* nal_packet_ids;
  const std::int64_t* slices;
  const std::int64_t* slice_ids;
  const std::int64_t* slice_count;
  std::int64_t lane_capacity;
  const std::int64_t* sequences;
  std::int64_t sequence_count;
  const std::int64_t* pictures;
  std::int64_t picture_count;
  const std::int64_t* publication_hash_keys;
  const std::int64_t* publication_hash_rows;
  std::int64_t publication_hash_capacity;
  std::int64_t* publication_program_rows;
  const std::uint8_t* publish_all;
  const std::uint8_t* publish_topology;
  std::uint8_t* context_arena;
  std::uint8_t* state_arena;
  std::int16_t* motion_arena;
  std::uint8_t* scratch_arena;
  std::int64_t maximum_macroblock_width;
  AvcProgramDeviceOutput output;
  std::int32_t* lane_status;
  std::int64_t* lane_error_addresses;
  std::int64_t* lane_error_bits;
  std::int32_t* lane_error_phases;

  __device__ inline void initialize_control() const {}
  __device__ inline std::int64_t initial_row(std::int64_t row) const {
    return row;
  }
  __device__ inline void initialize(std::int64_t lane) const {
    auto* scratch = reinterpret_cast<AvcProgramKernelScratch*>(
        scratch_arena + lane * sizeof(AvcProgramKernelScratch));
    scratch->initialized = false;
  }

  __device__ inline bool operator()(
      std::int64_t lane,
      DeviceTransitionQueue queue) const {
    return decode_avc_program_lane(
        rbsp,nal_offsets,rbsp_sizes,nal_packet_ids,slices,slice_ids,
        slice_count,lane_capacity,sequences,sequence_count,pictures,
        picture_count,publication_hash_keys,publication_hash_rows,
        publication_hash_capacity,publication_program_rows,publish_all,
        publish_topology,context_arena,state_arena,motion_arena,scratch_arena,
        maximum_macroblock_width,output,lane_status,lane_error_addresses,
        lane_error_bits,lane_error_phases,lane,queue);
  }
};

void decode_avc_program_cuda_out(
    const at::Tensor& rbsp,
    const at::Tensor& nal_offsets,
    const at::Tensor& rbsp_sizes,
    const at::Tensor& nal_packet_ids,
    const at::Tensor& slices,
    const at::Tensor& slice_valid,
    const at::Tensor& sequences,
    const at::Tensor& pictures,
    const at::Tensor& publication_hash_keys,
    const at::Tensor& publication_hash_rows,
    const at::Tensor& publication_program_rows,
    const at::Tensor& publish_all,
    const at::Tensor& publish_topology,
    const at::Tensor& topology_macroblocks,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& slice_ids,
    const at::Tensor& slice_count,
    const at::Tensor& context_arena,
    const at::Tensor& state_arena,
    const at::Tensor& motion_arena,
    const at::Tensor& scratch_arena,
    const at::Tensor& transition_rows,
    const at::Tensor& transition_sequence,
    const at::Tensor& transition_head,
    const at::Tensor& transition_tail,
    const at::Tensor& transition_outstanding,
    const at::Tensor& transition_complete,
    std::int64_t maximum_macroblock_width,
    const at::Tensor& macroblocks,
    const at::Tensor& predictions,
    const at::Tensor& transforms,
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& logical_counts,
    const at::Tensor& page_counts,
    const at::Tensor& macroblock_page_lengths,
    const at::Tensor& prediction_page_lengths,
    const at::Tensor& transform_page_lengths,
    const at::Tensor& coefficient_page_lengths,
    const at::Tensor& lane_status,
    const at::Tensor& lane_error_addresses,
    const at::Tensor& lane_error_bits,
    const at::Tensor& lane_error_phases,
    const at::Tensor& overflow_status,
    std::int64_t worker_blocks) {
  TORCH_CHECK(rbsp.is_cuda() && rbsp.scalar_type() == at::kByte,
              "AVC RBSP must be CUDA uint8");
  TORCH_CHECK(slices.is_cuda() && slices.scalar_type() == at::kLong &&
                  slices.size(1) == kAvcSliceHeaderWidth,
              "AVC slice relation must be CUDA int64");
  TORCH_CHECK(slice_valid.is_cuda() && slice_valid.scalar_type() == at::kByte,
              "AVC slice validity must be CUDA uint8");
  TORCH_CHECK(
      publication_hash_keys.is_cuda() &&
          publication_hash_keys.scalar_type() == at::kLong &&
          publication_hash_rows.is_cuda() &&
          publication_hash_rows.scalar_type() == at::kLong &&
          publication_hash_rows.numel() == publication_hash_keys.numel() &&
          publication_program_rows.is_cuda() &&
          publication_program_rows.scalar_type() == at::kLong &&
          publication_hash_keys.numel() > 0 &&
          (publication_hash_keys.numel() &
              (publication_hash_keys.numel() - 1)) == 0 &&
          publish_all.is_cuda() && publish_all.scalar_type() == at::kByte &&
          publish_all.numel() == 1 && publish_topology.is_cuda() &&
          publish_topology.scalar_type() == at::kByte &&
          publish_topology.numel() == 1,
      "AVC publication operand must be a device hash and scalar predicate");
  TORCH_CHECK(
      topology_macroblocks.is_cuda() &&
          topology_macroblocks.scalar_type() == at::kByte &&
          topology_macroblocks.dim() == 2 &&
          topology_macroblocks.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          topology_macroblocks_per_packet > 0,
      "AVC topology publication requires direct-address compact carriers");
  TORCH_CHECK(
      state_arena.is_cuda() && state_arena.scalar_type() == at::kByte &&
          state_arena.numel() >=
              slice_ids.numel() * maximum_macroblock_width *
                  kMacroblockStateStride,
      "AVC entropy state arena must be capacity-sized CUDA uint8");
  TORCH_CHECK(
      motion_arena.is_cuda() && motion_arena.scalar_type() == at::kShort &&
          motion_arena.numel() >=
              slice_ids.numel() * maximum_macroblock_width *
                  2 * 16 * 2,
      "AVC motion state arena must be capacity-sized CUDA int16");
  TORCH_CHECK(
      context_arena.is_cuda() && context_arena.scalar_type() == at::kByte &&
          context_arena.numel() >= slice_ids.numel() * kCabacContextStride,
      "AVC CABAC context arena must be capacity-sized CUDA uint8");
  TORCH_CHECK(
      scratch_arena.is_cuda() && scratch_arena.scalar_type() == at::kByte &&
          scratch_arena.numel() >=
              slice_ids.numel() *
                  static_cast<std::int64_t>(sizeof(AvcProgramKernelScratch)),
      "AVC entropy scratch arena must be capacity-sized CUDA uint8");
  TORCH_CHECK(macroblocks.is_cuda() && macroblocks.scalar_type() == at::kByte &&
                  macroblocks.size(1) == sizeof(AvcMacroblockProgramRow),
              "AVC macroblock program has the wrong carrier");
  TORCH_CHECK(predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
                  predictions.size(1) == sizeof(AvcPredictionProgramRow),
              "AVC prediction program has the wrong carrier");
  TORCH_CHECK(transforms.is_cuda() && transforms.scalar_type() == at::kByte &&
                  transforms.size(1) == sizeof(AvcTransformProgramRow),
              "AVC transform program has the wrong carrier");
  TORCH_CHECK(coefficient_positions.is_cuda() &&
                  coefficient_positions.scalar_type() == at::kByte &&
                  coefficient_values.is_cuda() &&
                  coefficient_values.scalar_type() == at::kInt,
              "AVC coefficient program has the wrong carriers");
  TORCH_CHECK(logical_counts.is_cuda() &&
                  logical_counts.scalar_type() == at::kLong &&
                  logical_counts.numel() >= 4,
              "AVC program counts must be four CUDA int64 values");
  TORCH_CHECK(page_counts.is_cuda() &&
                  page_counts.scalar_type() == at::kLong &&
                  page_counts.numel() >= 4,
              "AVC program page counts must be four CUDA int64 values");
  TORCH_CHECK(macroblock_page_lengths.is_cuda() &&
                  macroblock_page_lengths.scalar_type() == at::kInt &&
                  prediction_page_lengths.is_cuda() &&
                  prediction_page_lengths.scalar_type() == at::kInt &&
                  transform_page_lengths.is_cuda() &&
                  transform_page_lengths.scalar_type() == at::kInt &&
                  coefficient_page_lengths.is_cuda() &&
                  coefficient_page_lengths.scalar_type() == at::kInt,
              "AVC program page lengths must be CUDA int32");
  TORCH_CHECK(
      macroblocks.size(0) % kAvcProgramPageRows == 0 &&
          predictions.size(0) % kAvcProgramPageRows == 0 &&
          transforms.size(0) % kAvcProgramPageRows == 0 &&
          coefficient_positions.numel() % kAvcProgramPageRows == 0 &&
          macroblock_page_lengths.numel() ==
              macroblocks.size(0) / kAvcProgramPageRows &&
          prediction_page_lengths.numel() ==
              predictions.size(0) / kAvcProgramPageRows &&
          transform_page_lengths.numel() ==
              transforms.size(0) / kAvcProgramPageRows &&
          coefficient_page_lengths.numel() ==
              coefficient_positions.numel() / kAvcProgramPageRows,
      "AVC program carriers must comprise complete counted pages");
  TORCH_CHECK(slice_ids.is_cuda() && slice_ids.scalar_type() == at::kLong &&
                  slice_count.is_cuda() && slice_count.scalar_type() == at::kLong,
              "AVC entropy lanes must be CUDA int64");
  TORCH_CHECK(lane_status.is_cuda() && lane_status.scalar_type() == at::kInt &&
                  lane_error_addresses.is_cuda() &&
                  lane_error_addresses.scalar_type() == at::kLong &&
                  lane_error_bits.is_cuda() &&
                  lane_error_bits.scalar_type() == at::kLong &&
                  lane_error_phases.is_cuda() &&
                  lane_error_phases.scalar_type() == at::kInt &&
                  overflow_status.is_cuda() &&
                  overflow_status.scalar_type() == at::kInt,
              "AVC program status must be CUDA int32");
  const auto guard = c10::cuda::CUDAGuard(rbsp.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      topology_macroblocks.data_ptr<std::uint8_t>(),0,
      topology_macroblocks.numel(),stream));
  const std::int64_t lane_capacity = slice_ids.numel();
  const int initialize_blocks = static_cast<int>(
      (lane_capacity + 255) / 256);
  initialize_avc_program_kernel<<<initialize_blocks,256,0,stream>>>(
      slice_count.data_ptr<std::int64_t>(),
      logical_counts.data_ptr<std::int64_t>(),
      page_counts.data_ptr<std::int64_t>(),
      overflow_status.data_ptr<std::int32_t>(),
      lane_status.data_ptr<std::int32_t>(),
      lane_error_addresses.data_ptr<std::int64_t>(),
      lane_error_bits.data_ptr<std::int64_t>(),
      lane_error_phases.data_ptr<std::int32_t>(),lane_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const std::int64_t nal_capacity = slice_valid.numel();
  const int compact_blocks = static_cast<int>((nal_capacity + 255) / 256);
  compact_avc_slice_lanes_kernel<<<compact_blocks,256,0,stream>>>(
      slice_valid.data_ptr<std::uint8_t>(),nal_capacity,
      slice_ids.data_ptr<std::int64_t>(),lane_capacity,
      slice_count.data_ptr<std::int64_t>(),
      overflow_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const std::int64_t initialization_items =
      maximum_macroblock_width > static_cast<std::int64_t>(
          kAvcCabacContextCount)
      ? maximum_macroblock_width
      : static_cast<std::int64_t>(kAvcCabacContextCount);
  const std::int64_t initialization_rows =
      lane_capacity * initialization_items;
  const int initialization_blocks = static_cast<int>(
      (initialization_rows + 255) / 256);
  initialize_avc_entropy_lanes_kernel<<<
      initialization_blocks,256,0,stream>>>(
      slice_count.data_ptr<std::int64_t>(),lane_capacity,
      slices.data_ptr<std::int64_t>(),slice_ids.data_ptr<std::int64_t>(),
      context_arena.data_ptr<std::uint8_t>(),
      state_arena.data_ptr<std::uint8_t>(),maximum_macroblock_width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  AvcProgramDeviceOutput output{
      reinterpret_cast<AvcMacroblockProgramRow*>(
          macroblocks.data_ptr<std::uint8_t>()),macroblocks.size(0),
      reinterpret_cast<AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      reinterpret_cast<AvcTransformProgramRow*>(
          transforms.data_ptr<std::uint8_t>()),transforms.size(0),
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      coefficient_positions.numel(),
      reinterpret_cast<AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>()),
      topology_macroblocks.size(0),
      topology_macroblocks_per_packet,
      logical_counts.data_ptr<std::int64_t>(),
      page_counts.data_ptr<std::int64_t>(),
      overflow_status.data_ptr<std::int32_t>(),
      macroblock_page_lengths.data_ptr<std::int32_t>(),
      prediction_page_lengths.data_ptr<std::int32_t>(),
      transform_page_lengths.data_ptr<std::int32_t>(),
      coefficient_page_lengths.data_ptr<std::int32_t>()};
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
      overflow_status.data_ptr<std::int32_t>()};
  const AvcEntropyTransitionProgram entropy_program{
      rbsp.data_ptr<std::uint8_t>(),nal_offsets.data_ptr<std::int64_t>(),
      rbsp_sizes.data_ptr<std::int64_t>(),
      nal_packet_ids.data_ptr<std::int64_t>(),slices.data_ptr<std::int64_t>(),
      slice_ids.data_ptr<std::int64_t>(),slice_count.data_ptr<std::int64_t>(),
      lane_capacity,sequences.data_ptr<std::int64_t>(),sequences.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      publication_hash_keys.data_ptr<std::int64_t>(),
      publication_hash_rows.data_ptr<std::int64_t>(),
      publication_hash_keys.numel(),
      publication_program_rows.data_ptr<std::int64_t>(),
      publish_all.data_ptr<std::uint8_t>(),
      publish_topology.data_ptr<std::uint8_t>(),
      context_arena.data_ptr<std::uint8_t>(),
      state_arena.data_ptr<std::uint8_t>(),motion_arena.data_ptr<std::int16_t>(),
      scratch_arena.data_ptr<std::uint8_t>(),maximum_macroblock_width,output,
      lane_status.data_ptr<std::int32_t>(),
      lane_error_addresses.data_ptr<std::int64_t>(),
      lane_error_bits.data_ptr<std::int64_t>(),
      lane_error_phases.data_ptr<std::int32_t>()};
  launch_device_transition_program(
      entropy_program,transitions,slice_count.data_ptr<std::int64_t>(),
      static_cast<int>(worker_blocks),stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_macroblock_state_bytes() {
  return kMacroblockStateStride;
}

std::int64_t avc_cabac_context_bytes() {
  return kCabacContextStride;
}

std::int64_t avc_program_scratch_bytes() {
  return sizeof(AvcProgramKernelScratch);
}

std::tuple<
    std::int64_t,std::int64_t,std::int64_t,
    std::int64_t,std::int64_t,std::int64_t>
avc_program_entropy_compiled_properties_cuda(const at::Tensor& reference) {
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  const int worker_blocks = device_transition_compiled_worker_blocks<
      AvcEntropyTransitionProgram>(reference.get_device());
  return {
      worker_blocks,
      static_cast<std::int64_t>(worker_blocks) *
          AvcEntropyTransitionProgram::kThreads,
      kAvcProgramPageRows,
      kAvcMaximumPredictionsPerMacroblock,
      kAvcMaximumTransformsPerMacroblock,
      kAvcMaximumCoefficientsPerMacroblock};
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_macroblock_state_bytes() -> int");
  library.def("avc_cabac_context_bytes() -> int");
  library.def("avc_program_scratch_bytes() -> int");
  library.def(
      "avc_program_entropy_compiled_properties(Tensor reference) "
      "-> (int, int, int, int, int, int)");
  library.def(
      "decode_avc_program_out(Tensor rbsp, Tensor nal_offsets, "
      "Tensor rbsp_sizes, Tensor nal_packet_ids, Tensor slices, "
      "Tensor slice_valid, Tensor sequences, Tensor pictures, "
      "Tensor publication_hash_keys, Tensor publication_hash_rows, "
      "Tensor publication_program_rows, Tensor publish_all, "
      "Tensor publish_topology, "
      "Tensor topology_macroblocks, int topology_macroblocks_per_packet, "
      "Tensor slice_ids, Tensor slice_count, Tensor context_arena, "
      "Tensor state_arena, Tensor motion_arena, Tensor scratch_arena, "
      "Tensor transition_rows, Tensor transition_sequence, "
      "Tensor transition_head, Tensor transition_tail, "
      "Tensor transition_outstanding, Tensor transition_complete, "
      "int maximum_macroblock_width, Tensor macroblocks, "
      "Tensor predictions, Tensor transforms, Tensor coefficient_positions, "
      "Tensor coefficient_values, Tensor logical_counts, Tensor page_counts, "
      "Tensor macroblock_page_lengths, Tensor prediction_page_lengths, "
      "Tensor transform_page_lengths, Tensor coefficient_page_lengths, "
      "Tensor lane_status, Tensor lane_error_addresses, "
      "Tensor lane_error_bits, Tensor lane_error_phases, "
      "Tensor overflow_status, int worker_blocks) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "avc_program_entropy_compiled_properties",
      &attn_demo::video::avc_program_entropy_compiled_properties_cuda);
  library.impl(
      "decode_avc_program_out",
      &attn_demo::video::decode_avc_program_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_macroblock_state_bytes",
      &attn_demo::video::avc_macroblock_state_bytes);
  library.impl(
      "avc_cabac_context_bytes",
      &attn_demo::video::avc_cabac_context_bytes);
  library.impl(
      "avc_program_scratch_bytes",
      &attn_demo::video::avc_program_scratch_bytes);
}
