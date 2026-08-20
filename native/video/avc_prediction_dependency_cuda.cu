#include "avc_program_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

__device__ inline int avc_floor_divide4(int value) {
  return value >= 0 ? value >> 2 : -((-value + 3) >> 2);
}

__device__ inline void insert_avc_macroblock_dependency(
    std::int64_t packet,
    int row,
    int column,
    int macroblock_height,
    int macroblock_width,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int64_t* inserted_count,
    std::int32_t* status) {
  if (packet < 0 || row < 0 || row >= macroblock_height ||
      column < 0 || column >= macroblock_width) {
    return;
  }
  const std::int64_t address =
      static_cast<std::int64_t>(row) * macroblock_width + column;
  avc_sparse_demand_insert(
      (packet << 32) | (address & 0xffffffffll),
      hash_keys,hash_rows,hash_capacity,unique_keys,unique_program_rows,
      unique_count,unique_capacity,inserted_count,status);
}

__device__ inline void insert_avc_intra_dependencies(
    const AvcMacroblockProgramRow& macroblock,
    const AvcPredictionProgramRow* predictions,
    int image_height,
    int image_width,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int64_t* inserted_count,
    std::int32_t* status) {
  bool needs_left = false;
  bool needs_top = false;
  bool needs_top_left = false;
  bool needs_top_right = false;
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = predictions[item];
    const int mode = prediction.mode;
    const bool vertical = mode == 0;
    const bool horizontal = mode == 1;
    const bool dc = mode == 2;
    const bool diagonal_left = mode == 3 || mode == 7;
    const bool diagonal_right = mode == 4 || mode == 5 || mode == 6;
    const bool horizontal_up = mode == 8;
    needs_top |= prediction.y4 == 0 &&
        (vertical || dc || diagonal_left || diagonal_right);
    needs_left |= prediction.x4 == 0 &&
        (horizontal || dc || diagonal_right || horizontal_up);
    needs_top_left |= prediction.x4 == 0 && prediction.y4 == 0 &&
        diagonal_right;
    needs_top_right |= prediction.y4 == 0 &&
        prediction.x4 + prediction.width4 == 4 && diagonal_left;
  }
  const int chroma = macroblock.chroma_prediction_mode;
  needs_left |= chroma == 0 || chroma == 1 || chroma == 3;
  needs_top |= chroma == 0 || chroma == 2 || chroma == 3;
  needs_top_left |= chroma == 3;
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  if (needs_left) insert_avc_macroblock_dependency(
      macroblock.packet,macroblock.y,macroblock.x - 1,
      macroblock_height,macroblock_width,hash_keys,hash_rows,hash_capacity,
      unique_keys,unique_program_rows,unique_count,unique_capacity,
      inserted_count,status);
  if (needs_top) insert_avc_macroblock_dependency(
      macroblock.packet,macroblock.y - 1,macroblock.x,
      macroblock_height,macroblock_width,hash_keys,hash_rows,hash_capacity,
      unique_keys,unique_program_rows,unique_count,unique_capacity,
      inserted_count,status);
  if (needs_top_left) insert_avc_macroblock_dependency(
      macroblock.packet,macroblock.y - 1,macroblock.x - 1,
      macroblock_height,macroblock_width,hash_keys,hash_rows,hash_capacity,
      unique_keys,unique_program_rows,unique_count,unique_capacity,
      inserted_count,status);
  if (needs_top_right) insert_avc_macroblock_dependency(
      macroblock.packet,macroblock.y - 1,macroblock.x + 1,
      macroblock_height,macroblock_width,hash_keys,hash_rows,hash_capacity,
      unique_keys,unique_program_rows,unique_count,unique_capacity,
      inserted_count,status);
}

__device__ inline void insert_avc_inter_dependency(
    const AvcMacroblockProgramRow& macroblock,
    const AvcPredictionProgramRow& prediction,
    int list,
    std::int64_t reference_packet,
    int image_height,
    int image_width,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int64_t* inserted_count,
    std::int32_t* status) {
  const int motion_x = list == 0 ? prediction.motion_x0 : prediction.motion_x1;
  const int motion_y = list == 0 ? prediction.motion_y0 : prediction.motion_y1;
  const int x0 = macroblock.x * 16 + prediction.x4 * 4;
  const int y0 = macroblock.y * 16 + prediction.y4 * 4;
  const int x1 = x0 + prediction.width4 * 4 - 1;
  const int y1 = y0 + prediction.height4 * 4 - 1;
  const int source_x0 = avc_floor_divide4(x0 * 4 + motion_x);
  const int source_y0 = avc_floor_divide4(y0 * 4 + motion_y);
  const int source_x1 = avc_floor_divide4(x1 * 4 + motion_x);
  const int source_y1 = avc_floor_divide4(y1 * 4 + motion_y);
  const int fraction_x = x0 * 4 + motion_x - source_x0 * 4;
  const int fraction_y = y0 * 4 + motion_y - source_y0 * 4;
  int left = source_x0 - (fraction_x == 0 ? 0 : 2);
  int top = source_y0 - (fraction_y == 0 ? 0 : 2);
  int right = source_x1 + (fraction_x == 0 ? 0 : 3);
  int bottom = source_y1 + (fraction_y == 0 ? 0 : 3);
  left = left < 0 ? 0 : left;
  top = top < 0 ? 0 : top;
  right = right >= image_width ? image_width - 1 : right;
  bottom = bottom >= image_height ? image_height - 1 : bottom;
  const int macroblock_height = (image_height + 15) >> 4;
  const int macroblock_width = (image_width + 15) >> 4;
  for (int row = top >> 4; row <= (bottom >> 4); ++row) {
    for (int column = left >> 4; column <= (right >> 4); ++column) {
      insert_avc_macroblock_dependency(
          reference_packet,row,column,macroblock_height,macroblock_width,
          hash_keys,hash_rows,hash_capacity,unique_keys,unique_program_rows,
          unique_count,unique_capacity,inserted_count,status);
    }
  }
}

__global__ void expand_avc_prediction_dependencies_kernel(
    const std::int64_t* initial_unique_count,
    const std::int64_t* unique_program_rows,
    std::int64_t unique_capacity,
    const AvcMacroblockProgramRow* macroblocks,
    std::int64_t macroblock_capacity,
    const AvcPredictionProgramRow* predictions,
    std::int64_t prediction_capacity,
    const std::int64_t* slice_reference_ids,
    std::int64_t nal_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* mutable_unique_program_rows,
    std::int64_t* unique_count,
    std::int64_t* inserted_count,
    std::int32_t* status) {
  const std::int64_t unique =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (unique >= unique_capacity || unique >= *initial_unique_count) return;
  const std::int64_t macroblock_row = unique_program_rows[unique];
  if (macroblock_row < 0 || macroblock_row >= macroblock_capacity) return;
  const AvcMacroblockProgramRow macroblock = macroblocks[macroblock_row];
  if (macroblock.packet < 0 || macroblock.packet >= packet_capacity) return;
  const int image_height = packet_image_sizes[macroblock.packet * 2];
  const int image_width = packet_image_sizes[macroblock.packet * 2 + 1];
  if (macroblock.prediction_begin < 0 ||
      macroblock.prediction_begin + macroblock.prediction_count >
          prediction_capacity) {
    return;
  }
  const auto* prediction_begin = predictions + macroblock.prediction_begin;
  if (macroblock.kind <= avc_mb_intra16 || macroblock.kind == avc_mb_pcm) {
    insert_avc_intra_dependencies(
        macroblock,prediction_begin,image_height,image_width,
        hash_keys,hash_rows,hash_capacity,unique_keys,
        mutable_unique_program_rows,unique_count,unique_capacity,
        inserted_count,status);
    return;
  }
  const std::int64_t nal = macroblock.identity >> 32;
  if (nal < 0 || nal >= nal_capacity) {
    return;
  }
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionProgramRow prediction = prediction_begin[item];
    for (int list = 0; list < 2; ++list) {
      if ((prediction.list_mask & (1 << list)) == 0) continue;
      const int reference = list == 0
          ? prediction.reference0 : prediction.reference1;
      if (reference < 0 || reference >= 32) continue;
      const std::int64_t reference_packet =
          slice_reference_ids[(nal * 2 + list) * 32 + reference];
      insert_avc_inter_dependency(
          macroblock,prediction,list,reference_packet,
          image_height,image_width,hash_keys,hash_rows,hash_capacity,
          unique_keys,mutable_unique_program_rows,unique_count,unique_capacity,
          inserted_count,status);
    }
  }
}

__global__ void initialize_avc_dependency_expansion_kernel(
    const std::int64_t* unique_count,
    std::int64_t* initial_unique_count,
    std::int64_t* inserted_count) {
  *initial_unique_count = *unique_count;
  *inserted_count = 0;
}

void expand_avc_prediction_dependencies_cuda_out(
    const at::Tensor& macroblocks,
    const at::Tensor& predictions,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_count,
    const at::Tensor& initial_unique_count,
    const at::Tensor& inserted_count,
    const at::Tensor& status) {
  TORCH_CHECK(
      macroblocks.is_cuda() && macroblocks.scalar_type() == at::kByte &&
          macroblocks.size(1) == sizeof(AvcMacroblockProgramRow) &&
          predictions.is_cuda() && predictions.scalar_type() == at::kByte &&
          predictions.size(1) == sizeof(AvcPredictionProgramRow),
      "AVC dependency expansion requires native block-program relations");
  TORCH_CHECK(
      slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          slice_reference_ids.size(1) == 2 &&
          slice_reference_ids.size(2) == 32 && packet_image_sizes.is_cuda() &&
          packet_image_sizes.scalar_type() == at::kLong &&
          packet_image_sizes.dim() == 2 && packet_image_sizes.size(1) == 2,
      "AVC dependency geometry/reference operands are invalid");
  TORCH_CHECK(
      hash_keys.is_cuda() && hash_keys.scalar_type() == at::kLong &&
          hash_rows.is_cuda() && hash_rows.scalar_type() == at::kLong &&
          hash_rows.numel() == hash_keys.numel() &&
          (hash_keys.numel() & (hash_keys.numel() - 1)) == 0 &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong &&
          unique_program_rows.is_cuda() &&
          unique_program_rows.scalar_type() == at::kLong &&
          unique_program_rows.numel() == unique_keys.numel(),
      "AVC dependency publication relation is invalid");
  const auto guard = c10::cuda::CUDAGuard(macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  initialize_avc_dependency_expansion_kernel<<<1,1,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),
      initial_unique_count.data_ptr<std::int64_t>(),
      inserted_count.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const std::int64_t capacity = unique_keys.numel();
  expand_avc_prediction_dependencies_kernel<<<
      static_cast<unsigned>((capacity + 255) / 256),256,0,stream>>>(
      initial_unique_count.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),capacity,
      reinterpret_cast<const AvcMacroblockProgramRow*>(
          macroblocks.data_ptr<std::uint8_t>()),macroblocks.size(0),
      reinterpret_cast<const AvcPredictionProgramRow*>(
          predictions.data_ptr<std::uint8_t>()),predictions.size(0),
      slice_reference_ids.data_ptr<std::int64_t>(),
      slice_reference_ids.size(0),packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),hash_keys.data_ptr<std::int64_t>(),
      hash_rows.data_ptr<std::int64_t>(),hash_keys.numel(),
      unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_count.data_ptr<std::int64_t>(),
      inserted_count.data_ptr<std::int64_t>(),status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "expand_avc_prediction_dependencies_out(Tensor macroblocks, "
      "Tensor predictions, Tensor slice_reference_ids, "
      "Tensor packet_image_sizes, Tensor(a!) hash_keys, Tensor(b!) hash_rows, "
      "Tensor(c!) unique_keys, Tensor(d!) unique_program_rows, "
      "Tensor(e!) unique_count, Tensor(f!) initial_unique_count, "
      "Tensor(g!) inserted_count, Tensor(h!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "expand_avc_prediction_dependencies_out",
      &attn_demo::video::expand_avc_prediction_dependencies_cuda_out);
}
