#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kPacketThreads = 256;

__device__ std::uint64_t read_length(
    const std::uint8_t* bytes,
    std::int64_t offset,
    int length_size) {
  std::uint64_t value = 0;
  for (int index = 0; index < length_size; ++index) {
    value = (value << 8) | bytes[offset + index];
  }
  return value;
}

__global__ void count_length_prefixed_avc_kernel(
    const std::uint8_t* bytes,
    const std::int64_t* packet_offsets,
    std::int64_t packet_count,
    int length_size,
    std::int64_t* packet_nal_counts,
    std::int64_t* logical_nal_count,
    std::int32_t* packet_status) {
  const std::int64_t packet =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (packet >= packet_count) {
    return;
  }
  const std::int64_t end = packet_offsets[packet + 1];
  std::int64_t cursor = packet_offsets[packet];
  std::int64_t count = 0;
  packet_status[packet] = 0;
  while (cursor < end) {
    if (cursor + length_size > end) {
      packet_status[packet] = 1;
      count = 0;
      break;
    }
    const std::uint64_t size = read_length(bytes, cursor, length_size);
    cursor += length_size;
    if (size == 0 || size > static_cast<std::uint64_t>(end - cursor)) {
      packet_status[packet] = 2;
      count = 0;
      break;
    }
    ++count;
    cursor += static_cast<std::int64_t>(size);
  }
  packet_nal_counts[packet] = count;
  atomicAdd(
      reinterpret_cast<unsigned long long*>(logical_nal_count),
      static_cast<unsigned long long>(count));
}

__global__ void index_length_prefixed_avc_kernel(
    const std::uint8_t* bytes,
    const std::int64_t* packet_offsets,
    const std::int64_t* packet_nal_offsets,
    std::int64_t packet_count,
    int length_size,
    std::int64_t* nal_offsets,
    std::int64_t* nal_sizes,
    std::int64_t* nal_packet_ids,
    std::uint8_t* nal_types,
    std::uint8_t* nal_valid,
    std::int64_t nal_capacity,
    std::int32_t* packet_status) {
  const std::int64_t packet =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (packet >= packet_count) {
    return;
  }
  const std::int64_t begin = packet_offsets[packet];
  const std::int64_t end = packet_offsets[packet + 1];
  const std::int64_t base = packet_nal_offsets[packet];
  std::int64_t cursor = begin;
  std::int64_t local = 0;
  packet_status[packet] = 0;
  while (cursor < end) {
    if (cursor + length_size > end) {
      packet_status[packet] = 1;
      break;
    }
    const std::uint64_t size = read_length(bytes, cursor, length_size);
    cursor += length_size;
    if (size == 0 || size > static_cast<std::uint64_t>(end - cursor)) {
      packet_status[packet] = 2;
      break;
    }
    const std::int64_t row = base + local;
    if (row >= nal_capacity) {
      packet_status[packet] = 3;
      break;
    }
    nal_offsets[row] = cursor;
    nal_sizes[row] = static_cast<std::int64_t>(size);
    nal_packet_ids[row] = packet;
    nal_types[row] = bytes[cursor] & 0x1f;
    nal_valid[row] = 1;
    ++local;
    cursor += static_cast<std::int64_t>(size);
  }
}

void index_length_prefixed_avc_out(
    const at::Tensor& bytes,
    const at::Tensor& packet_offsets,
    std::int64_t length_size,
    const at::Tensor& packet_nal_counts,
    const at::Tensor& packet_nal_offsets,
    const at::Tensor& nal_offsets,
    const at::Tensor& nal_sizes,
    const at::Tensor& nal_packet_ids,
    const at::Tensor& nal_types,
    const at::Tensor& nal_valid,
    const at::Tensor& logical_nal_count,
    const at::Tensor& packet_status) {
  TORCH_CHECK(bytes.is_cuda() && bytes.scalar_type() == at::kByte,
              "AVC access-unit bytes must be CUDA uint8");
  TORCH_CHECK(packet_offsets.is_cuda() &&
                  packet_offsets.scalar_type() == at::kLong,
              "AVC packet offsets must be CUDA int64");
  TORCH_CHECK(packet_nal_counts.is_cuda() &&
                  packet_nal_counts.scalar_type() == at::kLong &&
                  packet_nal_offsets.is_cuda() &&
                  packet_nal_offsets.scalar_type() == at::kLong,
              "AVC packet NAL relation must be CUDA int64");
  TORCH_CHECK(length_size >= 1 && length_size <= 4,
              "AVC length prefix must contain one through four bytes");
  TORCH_CHECK(nal_offsets.is_cuda() && nal_offsets.scalar_type() == at::kLong &&
                  nal_sizes.is_cuda() && nal_sizes.scalar_type() == at::kLong &&
                  nal_packet_ids.is_cuda() &&
                  nal_packet_ids.scalar_type() == at::kLong &&
                  nal_types.is_cuda() && nal_types.scalar_type() == at::kByte &&
                  nal_valid.is_cuda() && nal_valid.scalar_type() == at::kByte,
              "AVC NAL outputs have invalid device or dtype");
  TORCH_CHECK(logical_nal_count.is_cuda() &&
                  logical_nal_count.scalar_type() == at::kLong &&
                  logical_nal_count.numel() == 1,
              "AVC logical NAL count must be one CUDA int64");
  TORCH_CHECK(packet_status.is_cuda() &&
                  packet_status.scalar_type() == at::kInt,
              "AVC packet status must be CUDA int32");
  TORCH_CHECK(nal_offsets.numel() == nal_sizes.numel() &&
                  nal_offsets.numel() == nal_packet_ids.numel() &&
                  nal_offsets.numel() == nal_types.numel() &&
                  nal_offsets.numel() == nal_valid.numel(),
              "AVC NAL output capacities disagree");
  const std::int64_t packet_count = packet_offsets.numel() - 1;
  TORCH_CHECK(packet_count >= 0 && packet_status.numel() >= packet_count,
              "AVC packet relation capacity disagrees");
  TORCH_CHECK(packet_nal_counts.numel() >= packet_count &&
                  packet_nal_offsets.numel() >= packet_count + 1,
              "AVC packet NAL count capacity disagrees");
  const auto guard = c10::cuda::CUDAGuard(bytes.device());
  nal_sizes.zero_();
  nal_valid.zero_();
  logical_nal_count.zero_();
  if (packet_count == 0) {
    return;
  }
  const unsigned blocks = static_cast<unsigned>(
      (packet_count + kPacketThreads - 1) / kPacketThreads);
  count_length_prefixed_avc_kernel<<<
      blocks,
      kPacketThreads,
      0,
      c10::cuda::getCurrentCUDAStream()>>>(
      bytes.data_ptr<std::uint8_t>(),
      packet_offsets.data_ptr<std::int64_t>(),
      packet_count,
      static_cast<int>(length_size),
      packet_nal_counts.data_ptr<std::int64_t>(),
      logical_nal_count.data_ptr<std::int64_t>(),
      packet_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  packet_nal_offsets.narrow(0, 0, 1).zero_();
  at::Tensor compact_offsets = packet_nal_offsets.narrow(0, 1, packet_count);
  const at::Tensor compact_counts = packet_nal_counts.narrow(0, 0, packet_count);
  at::cumsum_out(
      compact_offsets,
      compact_counts,
      0,
      at::kLong);
  index_length_prefixed_avc_kernel<<<
      blocks,
      kPacketThreads,
      0,
      c10::cuda::getCurrentCUDAStream()>>>(
      bytes.data_ptr<std::uint8_t>(),
      packet_offsets.data_ptr<std::int64_t>(),
      packet_nal_offsets.data_ptr<std::int64_t>(),
      packet_count,
      static_cast<int>(length_size),
      nal_offsets.data_ptr<std::int64_t>(),
      nal_sizes.data_ptr<std::int64_t>(),
      nal_packet_ids.data_ptr<std::int64_t>(),
      nal_types.data_ptr<std::uint8_t>(),
      nal_valid.data_ptr<std::uint8_t>(),
      nal_offsets.numel(),
      packet_status.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "index_length_prefixed_avc_out(Tensor bytes, Tensor packet_offsets, "
      "int length_size, Tensor(a!) packet_nal_counts, "
      "Tensor(b!) packet_nal_offsets, Tensor(c!) nal_offsets, Tensor(d!) nal_sizes, "
      "Tensor(e!) nal_packet_ids, Tensor(f!) nal_types, "
      "Tensor(g!) nal_valid, Tensor(h!) logical_nal_count, "
      "Tensor(i!) packet_status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "index_length_prefixed_avc_out",
      &attn_demo::video::index_length_prefixed_avc_out);
}
