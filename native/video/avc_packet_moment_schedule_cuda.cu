#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/device/device_scan.cuh>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kPacketMomentScheduleThreads = 256;

__global__ void count_packet_moment_contributions_kernel(
    const std::int64_t* contribution_count,
    const std::int64_t* contribution_unique_rows,
    std::int64_t contribution_capacity,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    std::int64_t* packet_counts,
    std::int64_t packet_capacity,
    std::int32_t* status) {
  const std::int64_t terminal = *contribution_count < contribution_capacity
      ? *contribution_count : contribution_capacity;
  for (std::int64_t contribution =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       contribution < terminal;
       contribution += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t unique = contribution_unique_rows[contribution];
    if (unique < 0 || unique >= unique_capacity) {
      atomicCAS(status,0,1);
      continue;
    }
    const std::int64_t packet = unique_keys[unique] >> 32;
    if (packet < 0 || packet >= packet_capacity) {
      atomicCAS(status,0,2);
      continue;
    }
    atomicAdd(
        reinterpret_cast<unsigned long long*>(packet_counts + packet),1ull);
  }
}

__global__ void initialize_packet_moment_cursors_kernel(
    const std::int64_t* packet_counts,
    std::int64_t* packet_offsets,
    std::int64_t* packet_cursors,
    std::int64_t packet_capacity) {
  const std::int64_t packet =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (packet < packet_capacity) packet_cursors[packet] = packet_offsets[packet];
  if (packet == 0) {
    const std::int64_t terminal =
        packet_offsets[packet_capacity - 1] + packet_counts[packet_capacity - 1];
    packet_offsets[packet_capacity] = terminal;
    packet_cursors[packet_capacity] = terminal;
  }
}

__global__ void scatter_packet_moment_contributions_kernel(
    const std::int64_t* contribution_count,
    const std::int64_t* contribution_unique_rows,
    std::int64_t contribution_capacity,
    const std::int64_t* unique_keys,
    std::int64_t unique_capacity,
    std::int64_t* packet_cursors,
    std::int64_t packet_capacity,
    std::int64_t* contribution_rows) {
  const std::int64_t terminal = *contribution_count < contribution_capacity
      ? *contribution_count : contribution_capacity;
  for (std::int64_t contribution =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       contribution < terminal;
       contribution += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t unique = contribution_unique_rows[contribution];
    if (unique < 0 || unique >= unique_capacity) continue;
    const std::int64_t packet = unique_keys[unique] >> 32;
    if (packet < 0 || packet >= packet_capacity) continue;
    const std::int64_t destination = atomicAdd(
        reinterpret_cast<unsigned long long*>(packet_cursors + packet),1ull);
    if (destination < contribution_capacity) {
      contribution_rows[destination] = contribution;
    }
  }
}

std::size_t packet_moment_scan_bytes(
    std::int64_t packet_capacity,
    cudaStream_t stream) {
  std::size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr,bytes,static_cast<const std::int64_t*>(nullptr),
      static_cast<std::int64_t*>(nullptr),packet_capacity,stream);
  return bytes;
}

std::int64_t avc_packet_moment_schedule_workspace_bytes_cuda(
    const at::Tensor& packet_counts) {
  const auto guard = c10::cuda::CUDAGuard(packet_counts.device());
  return static_cast<std::int64_t>(packet_moment_scan_bytes(
      packet_counts.numel(),c10::cuda::getCurrentCUDAStream()));
}

void compile_avc_packet_moment_schedule_cuda_out(
    const at::Tensor& contribution_count,
    const at::Tensor& contribution_unique_rows,
    const at::Tensor& unique_keys,
    const at::Tensor& packet_counts,
    const at::Tensor& packet_offsets,
    const at::Tensor& packet_cursors,
    const at::Tensor& contribution_rows,
    const at::Tensor& scan_workspace,
    const at::Tensor& status) {
  TORCH_CHECK(
      contribution_count.is_cuda() &&
          contribution_count.scalar_type() == at::kLong &&
          contribution_count.numel() == 1 &&
          contribution_unique_rows.is_cuda() &&
          contribution_unique_rows.scalar_type() == at::kLong &&
          unique_keys.is_cuda() && unique_keys.scalar_type() == at::kLong,
      "AVC packet moments require counted CUDA contribution identities");
  TORCH_CHECK(
      packet_counts.is_cuda() && packet_counts.scalar_type() == at::kLong &&
          packet_counts.numel() > 0 && packet_offsets.is_cuda() &&
          packet_offsets.scalar_type() == at::kLong &&
          packet_offsets.numel() == packet_counts.numel() + 1 &&
          packet_cursors.is_cuda() &&
          packet_cursors.scalar_type() == at::kLong &&
          packet_cursors.numel() == packet_offsets.numel() &&
          contribution_rows.is_cuda() &&
          contribution_rows.scalar_type() == at::kLong &&
          contribution_rows.numel() == contribution_unique_rows.numel(),
      "AVC packet moment schedule outputs have inconsistent capacities");
  TORCH_CHECK(
      scan_workspace.is_cuda() &&
          scan_workspace.scalar_type() == at::kByte && status.is_cuda() &&
          status.scalar_type() == at::kInt && status.numel() == 1,
      "AVC packet moment schedule scratch operands are invalid");
  const auto guard = c10::cuda::CUDAGuard(unique_keys.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      packet_counts.data_ptr(),0,packet_counts.nbytes(),stream));
  C10_CUDA_CHECK(cudaMemsetAsync(status.data_ptr(),0,status.nbytes(),stream));
  const int contribution_blocks = static_cast<int>(
      (contribution_unique_rows.numel() + kPacketMomentScheduleThreads - 1) /
      kPacketMomentScheduleThreads);
  count_packet_moment_contributions_kernel<<<
      contribution_blocks,kPacketMomentScheduleThreads,0,stream>>>(
      contribution_count.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_unique_rows.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_keys.numel(),packet_counts.data_ptr<std::int64_t>(),
      packet_counts.numel(),status.data_ptr<std::int32_t>());
  std::size_t scan_bytes = scan_workspace.numel();
  cub::DeviceScan::ExclusiveSum(
      scan_workspace.data_ptr(),scan_bytes,
      packet_counts.data_ptr<std::int64_t>(),
      packet_offsets.data_ptr<std::int64_t>(),packet_counts.numel(),stream);
  const int packet_blocks = static_cast<int>(
      (packet_counts.numel() + kPacketMomentScheduleThreads - 1) /
      kPacketMomentScheduleThreads);
  initialize_packet_moment_cursors_kernel<<<
      packet_blocks,kPacketMomentScheduleThreads,0,stream>>>(
      packet_counts.data_ptr<std::int64_t>(),
      packet_offsets.data_ptr<std::int64_t>(),
      packet_cursors.data_ptr<std::int64_t>(),packet_counts.numel());
  scatter_packet_moment_contributions_kernel<<<
      contribution_blocks,kPacketMomentScheduleThreads,0,stream>>>(
      contribution_count.data_ptr<std::int64_t>(),
      contribution_unique_rows.data_ptr<std::int64_t>(),
      contribution_unique_rows.numel(),unique_keys.data_ptr<std::int64_t>(),
      unique_keys.numel(),packet_cursors.data_ptr<std::int64_t>(),
      packet_counts.numel(),contribution_rows.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "avc_packet_moment_schedule_workspace_bytes(Tensor packet_counts) -> int");
  library.def(
      "compile_avc_packet_moment_schedule_out(Tensor contribution_count, "
      "Tensor contribution_unique_rows, Tensor unique_keys, "
      "Tensor(a!) packet_counts, Tensor(b!) packet_offsets, "
      "Tensor(c!) packet_cursors, Tensor(d!) contribution_rows, "
      "Tensor scan_workspace, Tensor(e!) status) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compile_avc_packet_moment_schedule_out",
      &attn_demo::video::compile_avc_packet_moment_schedule_cuda_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CatchAll, library) {
  library.impl(
      "avc_packet_moment_schedule_workspace_bytes",
      &attn_demo::video::avc_packet_moment_schedule_workspace_bytes_cuda);
}
