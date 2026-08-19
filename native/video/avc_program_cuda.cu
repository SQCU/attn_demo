#include "avc_syntax_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kEntropyThreads = 256;
constexpr int kEntropyBucketCount = 3 * 8 * 4;
constexpr int kMacroblockStateStride = 256;
constexpr int kCabacContextStride =
    static_cast<int>(kAvcCabacContextCount * sizeof(AvcCabacDeviceContext));
static_assert(sizeof(AvcMacroblockDeviceState) <= kMacroblockStateStride);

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
    std::int32_t* overflow_status,
    std::int32_t* lane_status,
    std::int64_t lane_capacity) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    *slice_count = 0;
    for (int index = 0; index < 4; ++index) {
      logical_counts[index] = 0;
    }
    *overflow_status = 0;
  }
  if (row < lane_capacity) {
    lane_status[row] = 0;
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
    const std::int64_t* slice_ids,
    const std::int64_t* slice_count,
    std::int64_t lane_capacity,
    const std::int64_t* slices,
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
  const std::int64_t nal = slice_ids[lane];
  const std::int64_t* slice = slices + nal * kAvcSliceHeaderWidth;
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
        (lane * maximum_macroblock_width + item) *
        kMacroblockStateStride);
    initialize_avc_macroblock_state(state);
  }
}

__global__ void bucket_avc_entropy_lanes_kernel(
    const std::int64_t* slice_ids,
    const std::int64_t* slice_count,
    std::int64_t lane_capacity,
    const std::int64_t* rbsp_sizes,
    const std::int64_t* slices,
    std::int64_t* bucket_lanes,
    std::int64_t* bucket_counts) {
  const std::int64_t lane =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (lane >= lane_capacity || lane >= *slice_count) {
    return;
  }
  const std::int64_t nal = slice_ids[lane];
  const std::int64_t* slice = slices + nal * kAvcSliceHeaderWidth;
  int type = static_cast<int>(slice[slice_type]);
  type = type < 0 ? 0 : (type > 2 ? 2 : type);
  std::uint64_t size = static_cast<std::uint64_t>(rbsp_sizes[nal]);
  int size_octave = 0;
  while (size > 255 && size_octave < 7) {
    size >>= 1;
    ++size_octave;
  }
  int qp_band = static_cast<int>(slice[slice_qp]) >> 4;
  qp_band = qp_band < 0 ? 0 : (qp_band > 3 ? 3 : qp_band);
  const int bucket = (type * 8 + size_octave) * 4 + qp_band;
  const std::int64_t offset = atomicAdd(
      reinterpret_cast<unsigned long long*>(bucket_counts + bucket),1ull);
  if (offset < lane_capacity) {
    bucket_lanes[static_cast<std::int64_t>(bucket) * lane_capacity + offset] =
        lane;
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
    AvcProgramDeviceOutput* output,
    std::int32_t* status,
    AvcMacroblockDeviceState* current,
    const AvcNeighborDeviceState& neighbor,
    std::int64_t identity,
    int raw_type,
    bool transform_8x8) {
  if (raw_type != 0) {
    const int mode = (raw_type - 1) & 3;
    for (int block = 0; block < 16; ++block) {
      current->luma_prediction_modes[block] = mode;
    }
    publish_avc_prediction(
        output,status,identity,avc_mb_intra16,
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
        output,status,identity,
        transform_8x8 ? avc_mb_intra8 : avc_mb_intra4,
        x,y,transform_8x8 ? 2 : 1,transform_8x8 ? 2 : 1,
        0,-1,-1,0,0,0,0,mode);
  }
}

__device__ void avc_decode_macroblock_residuals(
    AvcCabacDeviceDecoder* decoder,
    AvcCabacDeviceContext* contexts,
    AvcProgramDeviceOutput* output,
    std::int32_t* status,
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
        decoder,contexts,output,status,current,neighbor,identity,
        0,0,2,qp,1,false,true);
    if (luma_pattern != 0) {
      for (int block = 0; block < 16; ++block) {
        avc_decode_and_publish_residual(
            decoder,contexts,output,status,current,neighbor,identity,
            0,block,2,qp,2,false,true);
      }
    }
  } else if (current->transform_8x8) {
    for (int block = 0; block < 4; ++block) {
      if ((luma_pattern & (1 << block)) != 0) {
        avc_decode_and_publish_residual(
            decoder,contexts,output,status,current,neighbor,identity,
            0,block,3,qp,6,true,intra);
      }
    }
  } else {
    for (int block = 0; block < 16; ++block) {
      if ((luma_pattern & (1 << (block >> 2))) != 0) {
        avc_decode_and_publish_residual(
            decoder,contexts,output,status,current,neighbor,identity,
            0,block,2,qp,3,false,intra);
      }
    }
  }
  if (chroma_pattern != 0) {
    avc_decode_and_publish_residual(
        decoder,contexts,output,status,current,neighbor,identity,
        1,16,2,qp_u,7,false,intra);
    avc_decode_and_publish_residual(
        decoder,contexts,output,status,current,neighbor,identity,
        2,20,2,qp_v,8,false,intra);
  }
  if (chroma_pattern == 2) {
    for (int block = 16; block < 20; ++block) {
      avc_decode_and_publish_residual(
          decoder,contexts,output,status,current,neighbor,identity,
          1,block,2,qp_u,9,false,intra);
    }
    for (int block = 20; block < 24; ++block) {
      avc_decode_and_publish_residual(
          decoder,contexts,output,status,current,neighbor,identity,
          2,block,2,qp_v,10,false,intra);
    }
  }
}

__global__ void decode_avc_program_kernel(
    const std::uint8_t* rbsp,
    const std::int64_t* nal_offsets,
    const std::int64_t* rbsp_sizes,
    const std::int64_t* nal_packet_ids,
    const std::int64_t* slices,
    const std::int64_t* slice_ids,
    const std::int64_t* slice_count,
    const std::int64_t* bucket_lanes,
    const std::int64_t* bucket_counts,
    std::int64_t lane_capacity,
    const std::int64_t* sequences,
    std::int64_t sequence_count,
    const std::int64_t* pictures,
    std::int64_t picture_count,
    std::uint8_t* context_arena,
    std::uint8_t* state_arena,
    std::int64_t maximum_macroblock_width,
    AvcProgramDeviceOutput output,
    std::int32_t* lane_status) {
  const std::int64_t chunks = (lane_capacity + 31) / 32;
  const std::int64_t bucket = blockIdx.x / chunks;
  const std::int64_t chunk = blockIdx.x - bucket * chunks;
  const std::int64_t local = chunk * 32 + threadIdx.x;
  if (bucket >= kEntropyBucketCount ||
      local >= lane_capacity || local >= bucket_counts[bucket]) {
    return;
  }
  const std::int64_t lane =
      bucket_lanes[bucket * lane_capacity + local];
  const std::int64_t nal = slice_ids[lane];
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
    return;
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
    return;
  }
  AvcMacroblockDeviceState* top_states =
      reinterpret_cast<AvcMacroblockDeviceState*>(
          state_arena + lane * maximum_macroblock_width *
          kMacroblockStateStride);
  AvcCabacDeviceDecoder decoder{};
  const std::int64_t size = rbsp_sizes[nal];
  decoder.initialize(
      rbsp + nal_offsets[nal] + 1,
      size - 1,
      slice[slice_data_bit_offset]);
  int current_qp = slice[slice_qp];
  int previous_delta_qp = 0;
  AvcMacroblockDeviceState left_state{};
  bool left_valid = false;
  bool reached_end = false;
  const std::int64_t first = slice[slice_first_macroblock];
  const std::int64_t macroblock_limit = width * height;
  for (std::int64_t address = first;
       address < macroblock_limit && decoder.error == 0 && *status == 0;
       ++address) {
    const std::int64_t x = address % width;
    const std::int64_t y = address / width;
    if (x == 0) {
      left_valid = false;
    }
    auto* top_slot = reinterpret_cast<AvcMacroblockDeviceState*>(
        reinterpret_cast<std::uint8_t*>(top_states) +
        x * kMacroblockStateStride);
    const AvcNeighborDeviceState neighbor{
        left_valid ? &left_state : nullptr,
        y != 0 && top_slot->decoded ? top_slot : nullptr};
    AvcMacroblockDeviceState current;
    initialize_avc_macroblock_state(&current);
    const std::int64_t identity = avc_macroblock_identity(nal,address);
    const int normalized_slice_type = slice[slice_type];
    const bool p_slice = normalized_slice_type == 0;
    const bool b_slice = normalized_slice_type == 1;
    if ((p_slice || b_slice) && avc_decode_skip_flag(
            &decoder,contexts,neighbor,b_slice) != 0) {
      current.kind = b_slice ? avc_mb_direct : avc_mb_skip;
      current.skipped = 1;
      current.direct = b_slice;
      AvcInterPartitionDevice skipped{
          0,0,4,4,0,static_cast<std::int8_t>(b_slice ? 0 : 1),
          static_cast<std::int8_t>(b_slice),0};
      if (b_slice) {
        avc_fill_partition_state(&current,0,skipped,0,0,0);
        avc_fill_partition_state(&current,1,skipped,0,0,0);
      } else {
        avc_fill_partition_state(&current,0,skipped,0,0,0);
      }
      publish_avc_prediction(
          &output,status,identity,current.kind,0,0,4,4,
          b_slice ? 0 : 1,b_slice ? -1 : 0,-1,0,0,0,0,0);
      previous_delta_qp = 0;
    } else {
      int macroblock_type = 0;
      if (p_slice) {
        macroblock_type = avc_decode_p_macroblock_type(&decoder,contexts);
      } else if (b_slice) {
        macroblock_type = avc_decode_b_macroblock_type(
            &decoder,contexts,neighbor);
      } else {
        macroblock_type = avc_decode_intra_type(
            &decoder,contexts,neighbor,3,true);
      }
      current.syntax_type = macroblock_type;
      const bool intra = (!p_slice && !b_slice) ||
          (p_slice && macroblock_type >= 5) ||
          (b_slice && macroblock_type >= 23);
      if (intra) {
        const int raw_type = p_slice
            ? macroblock_type - 5
            : (b_slice ? macroblock_type - 23 : macroblock_type);
        if (raw_type == 25) {
          *status = -30;
          break;
        }
        if (raw_type == 0) {
          current.transform_8x8 = picture[pps_transform_8x8_mode]
              ? avc_decode_transform_8x8(&decoder,contexts,neighbor)
              : 0;
          current.kind = current.transform_8x8
              ? avc_mb_intra8 : avc_mb_intra4;
        } else {
          current.kind = avc_mb_intra16;
        }
        avc_publish_intra_predictions(
            &decoder,contexts,&output,status,&current,neighbor,
            identity,raw_type,current.transform_8x8);
        current.chroma_prediction_mode = avc_decode_chroma_mode(
            &decoder,contexts,neighbor);
        if (raw_type == 0) {
          current.coded_block_pattern = avc_decode_coded_block_pattern(
              &decoder,contexts,neighbor,true);
        } else {
          const int pattern = (raw_type - 1) >> 2;
          current.coded_block_pattern =
              (pattern >= 3 ? 15 : 0) | ((pattern % 3) << 4);
        }
      } else {
        current.kind = macroblock_type == 0 && b_slice
            ? avc_mb_direct : avc_mb_inter;
        current.direct = current.kind == avc_mb_direct;
        AvcInterPartitionDevice parts[16];
        bool no_small_subpart = true;
        const int part_count = avc_build_inter_partitions(
            &decoder,contexts,normalized_slice_type,macroblock_type,
            parts,&no_small_subpart);
        avc_decode_inter_motion(
            &decoder,contexts,&output,status,&current,neighbor,identity,
            normalized_slice_type,slice[slice_reference_count_l0],
            slice[slice_reference_count_l1],parts,part_count);
        current.coded_block_pattern = avc_decode_coded_block_pattern(
            &decoder,contexts,neighbor,true);
        if ((current.coded_block_pattern & 15) != 0 &&
            picture[pps_transform_8x8_mode] != 0 && no_small_subpart) {
          current.transform_8x8 = avc_decode_transform_8x8(
              &decoder,contexts,neighbor);
        }
      }
      if (current.coded_block_pattern != 0 ||
          current.kind == avc_mb_intra16) {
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
      avc_decode_macroblock_residuals(
          &decoder,contexts,&output,status,&current,neighbor,
          identity,current_qp,qp_u,qp_v,intra);
    }
    current.decoded = 1;
    *top_slot = current;
    left_state = current;
    left_valid = true;
    publish_avc_macroblock(
        &output,status,nal_packet_ids[nal],nal,address,x,y,
        slice[slice_type],current,current_qp);
    if (decoder.decode_terminate() != 0) {
      reached_end = true;
      break;
    }
  }
  if (decoder.error != 0) {
    *status = decoder.error;
  } else if (!reached_end && *status == 0) {
    *status = -31;
  }
}

void decode_avc_program_cuda_out(
    const at::Tensor& rbsp,
    const at::Tensor& nal_offsets,
    const at::Tensor& rbsp_sizes,
    const at::Tensor& nal_packet_ids,
    const at::Tensor& slices,
    const at::Tensor& slice_valid,
    const at::Tensor& sequences,
    const at::Tensor& pictures,
    const at::Tensor& slice_ids,
    const at::Tensor& slice_count,
    const at::Tensor& bucket_lanes,
    const at::Tensor& bucket_counts,
    const at::Tensor& context_arena,
    const at::Tensor& state_arena,
    std::int64_t maximum_macroblock_width,
    const at::Tensor& macroblocks,
    const at::Tensor& predictions,
    const at::Tensor& transforms,
    const at::Tensor& coefficient_positions,
    const at::Tensor& coefficient_values,
    const at::Tensor& logical_counts,
    const at::Tensor& lane_status,
    const at::Tensor& overflow_status) {
  TORCH_CHECK(rbsp.is_cuda() && rbsp.scalar_type() == at::kByte,
              "AVC RBSP must be CUDA uint8");
  TORCH_CHECK(slices.is_cuda() && slices.scalar_type() == at::kLong &&
                  slices.size(1) == kAvcSliceHeaderWidth,
              "AVC slice relation must be CUDA int64");
  TORCH_CHECK(slice_valid.is_cuda() && slice_valid.scalar_type() == at::kByte,
              "AVC slice validity must be CUDA uint8");
  TORCH_CHECK(state_arena.is_cuda() && state_arena.scalar_type() == at::kByte,
              "AVC entropy state arena must be CUDA uint8");
  TORCH_CHECK(context_arena.is_cuda() &&
                  context_arena.scalar_type() == at::kByte,
              "AVC CABAC context arena must be CUDA uint8");
  TORCH_CHECK(macroblocks.is_cuda() && macroblocks.scalar_type() == at::kLong &&
                  macroblocks.size(1) == kAvcMacroblockProgramWidthDevice,
              "AVC macroblock program has the wrong carrier");
  TORCH_CHECK(predictions.is_cuda() && predictions.scalar_type() == at::kLong &&
                  predictions.size(1) == kAvcPredictionProgramWidthDevice,
              "AVC prediction program has the wrong carrier");
  TORCH_CHECK(transforms.is_cuda() && transforms.scalar_type() == at::kLong &&
                  transforms.size(1) == kAvcTransformProgramWidthDevice,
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
  TORCH_CHECK(slice_ids.is_cuda() && slice_ids.scalar_type() == at::kLong &&
                  slice_count.is_cuda() && slice_count.scalar_type() == at::kLong,
              "AVC entropy lanes must be CUDA int64");
  TORCH_CHECK(bucket_lanes.is_cuda() &&
                  bucket_lanes.scalar_type() == at::kLong &&
                  bucket_lanes.size(0) == kEntropyBucketCount &&
                  bucket_lanes.size(1) == slice_ids.numel() &&
                  bucket_counts.is_cuda() &&
                  bucket_counts.scalar_type() == at::kLong &&
                  bucket_counts.numel() == kEntropyBucketCount,
              "AVC entropy buckets have the wrong device relation");
  TORCH_CHECK(lane_status.is_cuda() && lane_status.scalar_type() == at::kInt &&
                  overflow_status.is_cuda() &&
                  overflow_status.scalar_type() == at::kInt,
              "AVC program status must be CUDA int32");
  const auto guard = c10::cuda::CUDAGuard(rbsp.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t lane_capacity = slice_ids.numel();
  const int initialize_blocks = static_cast<int>(
      (lane_capacity + 255) / 256);
  initialize_avc_program_kernel<<<initialize_blocks,256,0,stream>>>(
      slice_count.data_ptr<std::int64_t>(),
      logical_counts.data_ptr<std::int64_t>(),
      overflow_status.data_ptr<std::int32_t>(),
      lane_status.data_ptr<std::int32_t>(),lane_capacity);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const std::int64_t nal_capacity = slice_valid.numel();
  const int compact_blocks = static_cast<int>((nal_capacity + 255) / 256);
  compact_avc_slice_lanes_kernel<<<compact_blocks,256,0,stream>>>(
      slice_valid.data_ptr<std::uint8_t>(),nal_capacity,
      slice_ids.data_ptr<std::int64_t>(),lane_capacity,
      slice_count.data_ptr<std::int64_t>(),
      overflow_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaMemsetAsync(
      bucket_counts.data_ptr<std::int64_t>(),0,
      kEntropyBucketCount * sizeof(std::int64_t),stream));
  const int bucket_blocks = static_cast<int>((lane_capacity + 255) / 256);
  bucket_avc_entropy_lanes_kernel<<<bucket_blocks,256,0,stream>>>(
      slice_ids.data_ptr<std::int64_t>(),
      slice_count.data_ptr<std::int64_t>(),lane_capacity,
      rbsp_sizes.data_ptr<std::int64_t>(),slices.data_ptr<std::int64_t>(),
      bucket_lanes.data_ptr<std::int64_t>(),
      bucket_counts.data_ptr<std::int64_t>());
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
      slice_ids.data_ptr<std::int64_t>(),
      slice_count.data_ptr<std::int64_t>(),lane_capacity,
      slices.data_ptr<std::int64_t>(),
      context_arena.data_ptr<std::uint8_t>(),
      state_arena.data_ptr<std::uint8_t>(),maximum_macroblock_width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  AvcProgramDeviceOutput output{
      macroblocks.data_ptr<std::int64_t>(),macroblocks.size(0),
      predictions.data_ptr<std::int64_t>(),predictions.size(0),
      transforms.data_ptr<std::int64_t>(),transforms.size(0),
      coefficient_positions.data_ptr<std::uint8_t>(),
      coefficient_values.data_ptr<std::int32_t>(),
      coefficient_positions.numel(),logical_counts.data_ptr<std::int64_t>()};
  const std::int64_t entropy_blocks =
      kEntropyBucketCount * ((lane_capacity + 31) / 32);
  decode_avc_program_kernel<<<entropy_blocks,32,0,stream>>>(
      rbsp.data_ptr<std::uint8_t>(),nal_offsets.data_ptr<std::int64_t>(),
      rbsp_sizes.data_ptr<std::int64_t>(),
      nal_packet_ids.data_ptr<std::int64_t>(),
      slices.data_ptr<std::int64_t>(),slice_ids.data_ptr<std::int64_t>(),
      slice_count.data_ptr<std::int64_t>(),
      bucket_lanes.data_ptr<std::int64_t>(),
      bucket_counts.data_ptr<std::int64_t>(),lane_capacity,
      sequences.data_ptr<std::int64_t>(),sequences.size(0),
      pictures.data_ptr<std::int64_t>(),pictures.size(0),
      context_arena.data_ptr<std::uint8_t>(),
      state_arena.data_ptr<std::uint8_t>(),maximum_macroblock_width,
      output,lane_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::int64_t avc_macroblock_state_bytes() {
  return kMacroblockStateStride;
}

std::int64_t avc_cabac_context_bytes() {
  return kCabacContextStride;
}

std::int64_t avc_entropy_bucket_count() {
  return kEntropyBucketCount;
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def("avc_macroblock_state_bytes() -> int");
  library.def("avc_cabac_context_bytes() -> int");
  library.def("avc_entropy_bucket_count() -> int");
  library.def(
      "decode_avc_program_out(Tensor rbsp, Tensor nal_offsets, "
      "Tensor rbsp_sizes, Tensor nal_packet_ids, Tensor slices, "
      "Tensor slice_valid, Tensor sequences, Tensor pictures, "
      "Tensor slice_ids, Tensor slice_count, Tensor bucket_lanes, "
      "Tensor bucket_counts, Tensor context_arena, "
      "Tensor state_arena, "
      "int maximum_macroblock_width, Tensor macroblocks, "
      "Tensor predictions, Tensor transforms, Tensor coefficient_positions, "
      "Tensor coefficient_values, Tensor logical_counts, Tensor lane_status, "
      "Tensor overflow_status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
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
      "avc_entropy_bucket_count",
      &attn_demo::video::avc_entropy_bucket_count);
}
