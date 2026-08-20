#include "avc_program_cuda.cuh"
#include "avc_sparse_demand_cuda.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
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

struct AvcDependencyClosure {
  std::int64_t* hash_keys;
  std::int64_t* hash_rows;
  std::int64_t hash_capacity;
  std::int64_t* unique_keys;
  std::int64_t* unique_program_rows;
  std::int64_t* unique_count;
  std::int64_t unique_capacity;
  std::int64_t* inserted_count;
  std::int64_t* pending_count;
  std::uint8_t* ready;
  std::int32_t* status;
  std::int64_t topology_macroblock_capacity;
  std::int64_t topology_macroblocks_per_packet;
};

__device__ inline void insert_avc_macroblock_dependency(
    std::int64_t packet,
    int row,
    int column,
    int macroblock_height,
    int macroblock_width,
    AvcDependencyClosure closure) {
  if (packet < 0 || row < 0 || row >= macroblock_height ||
      column < 0 || column >= macroblock_width) {
    return;
  }
  const std::int64_t address =
      static_cast<std::int64_t>(row) * macroblock_width + column;
  const std::int64_t topology_row =
      packet * closure.topology_macroblocks_per_packet + address;
  if (topology_row < 0 ||
      topology_row >= closure.topology_macroblock_capacity) {
    atomicExch(closure.status,5);
    return;
  }
  bool inserted = false;
  const std::int64_t unique = avc_sparse_demand_insert(
      (packet << 32) | (address & 0xffffffffll),
      closure.hash_keys,closure.hash_rows,closure.hash_capacity,
      closure.unique_keys,closure.unique_program_rows,closure.unique_count,
      closure.unique_capacity,closure.inserted_count,closure.status,&inserted);
  if (!inserted || unique < 0) return;
  closure.unique_program_rows[unique] = topology_row;
  atomicAdd(
      reinterpret_cast<unsigned long long*>(closure.pending_count),1ull);
  __threadfence();
  closure.ready[unique] = 1;
}

__device__ inline void insert_avc_intra_dependencies(
    const AvcMacroblockTopologyRow& macroblock,
    const AvcPredictionTopologyRow* predictions,
    int address,
    int image_height,
    int image_width,
    std::int64_t packet,
    AvcDependencyClosure closure) {
  bool needs_left = false;
  bool needs_top = false;
  bool needs_top_left = false;
  bool needs_top_right = false;
  for (int item = 0; item < macroblock.prediction_count; ++item) {
    const AvcPredictionTopologyRow prediction = predictions[item];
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
  const int y = address / macroblock_width;
  const int x = address - y * macroblock_width;
  if (needs_left) insert_avc_macroblock_dependency(
      packet,y,x - 1,macroblock_height,macroblock_width,closure);
  if (needs_top) insert_avc_macroblock_dependency(
      packet,y - 1,x,macroblock_height,macroblock_width,closure);
  if (needs_top_left) insert_avc_macroblock_dependency(
      packet,y - 1,x - 1,macroblock_height,macroblock_width,closure);
  if (needs_top_right) insert_avc_macroblock_dependency(
      packet,y - 1,x + 1,macroblock_height,macroblock_width,closure);
}

__device__ inline void insert_avc_inter_dependencies(
    const AvcPredictionTopologyRow& prediction,
    int list,
    std::int64_t reference_packet,
    int macroblock_x,
    int macroblock_y,
    int image_height,
    int image_width,
    AvcDependencyClosure closure) {
  const int motion_x = list == 0 ? prediction.motion_x0 : prediction.motion_x1;
  const int motion_y = list == 0 ? prediction.motion_y0 : prediction.motion_y1;
  const int x0 = macroblock_x * 16 + prediction.x4 * 4;
  const int y0 = macroblock_y * 16 + prediction.y4 * 4;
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
          closure);
    }
  }
}

__global__ void initialize_avc_dependency_closure_kernel(
    const std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::uint8_t* ready,
    std::int64_t* work_head,
    std::int64_t* pending_count,
    std::int64_t* initial_unique_count,
    std::int64_t* inserted_count) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t initial = *unique_count;
  if (row < unique_capacity) ready[row] = row < initial ? 1 : 0;
  if (row == 0) {
    *work_head = 0;
    *pending_count = initial;
    *initial_unique_count = initial;
    *inserted_count = 0;
  }
}

__global__ void close_avc_prediction_dependencies_kernel(
    const AvcMacroblockTopologyRow* topology_macroblocks,
    std::int64_t topology_macroblock_capacity,
    const AvcPredictionTopologyRow* topology_predictions,
    std::int64_t topology_prediction_capacity,
    std::int64_t topology_macroblocks_per_packet,
    const std::int64_t* slice_reference_ids,
    std::int64_t nal_capacity,
    const std::int64_t* packet_image_sizes,
    std::int64_t packet_capacity,
    AvcDependencyClosure closure,
    std::int64_t* work_head) {
  while (true) {
    std::int64_t unique = -1;
    while (unique < 0) {
      const std::int64_t head = *reinterpret_cast<
          volatile std::int64_t*>(work_head);
      const std::int64_t terminal = *reinterpret_cast<
          volatile std::int64_t*>(closure.unique_count);
      if (head < terminal) {
        const auto prior = atomicCAS(
            reinterpret_cast<unsigned long long*>(work_head),
            static_cast<unsigned long long>(head),
            static_cast<unsigned long long>(head + 1));
        if (static_cast<std::int64_t>(prior) == head) unique = head;
      } else if (*reinterpret_cast<volatile std::int64_t*>(
                     closure.pending_count) == 0) {
        return;
      }
    }
    while (*reinterpret_cast<volatile std::uint8_t*>(
               closure.ready + unique) == 0) {}
    const std::int64_t key = closure.unique_keys[unique];
    const std::int64_t packet = key >> 32;
    const int address = static_cast<int>(key & 0xffffffffll);
    if (packet >= 0 && packet < packet_capacity) {
      const std::int64_t topology_row =
          packet * topology_macroblocks_per_packet + address;
      if (topology_row >= 0 && topology_row < topology_macroblock_capacity) {
        const AvcMacroblockTopologyRow macroblock =
            topology_macroblocks[topology_row];
        const std::int64_t prediction_begin = topology_row * 16;
        if (prediction_begin + macroblock.prediction_count <=
            topology_prediction_capacity) {
          const int image_height = packet_image_sizes[packet * 2];
          const int image_width = packet_image_sizes[packet * 2 + 1];
          const int macroblock_width = (image_width + 15) >> 4;
          const int macroblock_y = address / macroblock_width;
          const int macroblock_x = address - macroblock_y * macroblock_width;
          const auto* predictions = topology_predictions + prediction_begin;
          if (macroblock.kind <= avc_mb_intra16 ||
              macroblock.kind == avc_mb_pcm) {
            insert_avc_intra_dependencies(
                macroblock,predictions,address,image_height,image_width,
                packet,closure);
          } else if (macroblock.nal < nal_capacity) {
            for (int item = 0; item < macroblock.prediction_count; ++item) {
              const AvcPredictionTopologyRow prediction = predictions[item];
              for (int list = 0; list < 2; ++list) {
                if ((prediction.list_mask & (1 << list)) == 0) continue;
                const int reference = list == 0
                    ? prediction.reference0 : prediction.reference1;
                if (reference < 0 || reference >= 32) continue;
                const std::int64_t reference_packet = slice_reference_ids[
                    (static_cast<std::int64_t>(macroblock.nal) * 2 + list) *
                        32 + reference];
                insert_avc_inter_dependencies(
                    prediction,list,reference_packet,macroblock_x,macroblock_y,
                    image_height,image_width,closure);
              }
            }
          }
        }
      }
    }
    atomicAdd(
        reinterpret_cast<unsigned long long*>(closure.pending_count),
        static_cast<unsigned long long>(-1ll));
  }
}

void close_avc_prediction_dependencies_cuda_out(
    const at::Tensor& topology_macroblocks,
    const at::Tensor& topology_predictions,
    std::int64_t topology_macroblocks_per_packet,
    const at::Tensor& slice_reference_ids,
    const at::Tensor& packet_image_sizes,
    const at::Tensor& hash_keys,
    const at::Tensor& hash_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& unique_program_rows,
    const at::Tensor& unique_count,
    const at::Tensor& ready,
    const at::Tensor& work_head,
    const at::Tensor& pending_count,
    const at::Tensor& initial_unique_count,
    const at::Tensor& inserted_count,
    const at::Tensor& status) {
  TORCH_CHECK(
      topology_macroblocks.is_cuda() &&
          topology_macroblocks.scalar_type() == at::kByte &&
          topology_macroblocks.size(1) == sizeof(AvcMacroblockTopologyRow) &&
          topology_predictions.is_cuda() &&
          topology_predictions.scalar_type() == at::kByte &&
          topology_predictions.size(1) == sizeof(AvcPredictionTopologyRow) &&
          topology_predictions.size(0) == topology_macroblocks.size(0) * 16,
      "AVC dependency closure requires compact direct-address topology");
  TORCH_CHECK(
      slice_reference_ids.is_cuda() &&
          slice_reference_ids.scalar_type() == at::kLong &&
          slice_reference_ids.dim() == 3 &&
          slice_reference_ids.size(1) == 2 &&
          slice_reference_ids.size(2) == 32 &&
          packet_image_sizes.is_cuda() &&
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
          unique_program_rows.numel() == unique_keys.numel() &&
          ready.is_cuda() && ready.scalar_type() == at::kByte &&
          ready.numel() == unique_keys.numel(),
      "AVC dependency closure requires one counted sparse-key relation");
  const auto guard = c10::cuda::CUDAGuard(topology_macroblocks.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t capacity = unique_keys.numel();
  initialize_avc_dependency_closure_kernel<<<
      static_cast<unsigned>((capacity + 255) / 256),256,0,stream>>>(
      unique_count.data_ptr<std::int64_t>(),capacity,
      ready.data_ptr<std::uint8_t>(),work_head.data_ptr<std::int64_t>(),
      pending_count.data_ptr<std::int64_t>(),
      initial_unique_count.data_ptr<std::int64_t>(),
      inserted_count.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  AvcDependencyClosure closure{
      hash_keys.data_ptr<std::int64_t>(),hash_rows.data_ptr<std::int64_t>(),
      hash_keys.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_program_rows.data_ptr<std::int64_t>(),
      unique_count.data_ptr<std::int64_t>(),capacity,
      inserted_count.data_ptr<std::int64_t>(),
      pending_count.data_ptr<std::int64_t>(),ready.data_ptr<std::uint8_t>(),
      status.data_ptr<std::int32_t>(),topology_macroblocks.size(0),
      topology_macroblocks_per_packet};
  const int blocks = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  close_avc_prediction_dependencies_kernel<<<blocks * 2,256,0,stream>>>(
      reinterpret_cast<const AvcMacroblockTopologyRow*>(
          topology_macroblocks.data_ptr<std::uint8_t>()),
      topology_macroblocks.size(0),
      reinterpret_cast<const AvcPredictionTopologyRow*>(
          topology_predictions.data_ptr<std::uint8_t>()),
      topology_predictions.size(0),topology_macroblocks_per_packet,
      slice_reference_ids.data_ptr<std::int64_t>(),
      slice_reference_ids.size(0),packet_image_sizes.data_ptr<std::int64_t>(),
      packet_image_sizes.size(0),closure,work_head.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "close_avc_prediction_dependencies_out(Tensor topology_macroblocks, "
      "Tensor topology_predictions, int topology_macroblocks_per_packet, "
      "Tensor slice_reference_ids, Tensor packet_image_sizes, "
      "Tensor(a!) hash_keys, Tensor(b!) hash_rows, Tensor(c!) unique_keys, "
      "Tensor(d!) unique_program_rows, Tensor(e!) unique_count, "
      "Tensor(f!) ready, Tensor(g!) work_head, Tensor(h!) pending_count, "
      "Tensor(i!) initial_unique_count, Tensor(j!) inserted_count, "
      "Tensor(k!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "close_avc_prediction_dependencies_out",
      &attn_demo::video::close_avc_prediction_dependencies_cuda_out);
}
