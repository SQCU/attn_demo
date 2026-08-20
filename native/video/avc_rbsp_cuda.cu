#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_scan.cuh>
#include <torch/library.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

constexpr int kRbspThreads = 256;

template <int Threads>
__global__ void compact_avc_rbsp_kernel(
    const std::uint8_t* input,
    const std::int64_t* nal_offsets,
    const std::int64_t* nal_sizes,
    std::int64_t nal_count,
    std::uint8_t* output,
    std::int64_t* output_sizes) {
  using Scan = cub::BlockScan<int, Threads>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ std::int64_t emitted;
  __shared__ int tile_count;
  const std::int64_t nal = static_cast<std::int64_t>(blockIdx.x);
  if (nal >= nal_count) {
    return;
  }
  const std::int64_t begin = nal_offsets[nal];
  const std::int64_t size = nal_sizes[nal];
  if (threadIdx.x == 0) {
    emitted = 0;
  }
  __syncthreads();
  for (std::int64_t tile = 0; tile < size; tile += Threads) {
    const std::int64_t local = tile + threadIdx.x;
    int live = 0;
    if (local < size) {
      const bool prevention =
          local >= 3 && input[begin + local] == 0x03 &&
          input[begin + local - 1] == 0x00 &&
          input[begin + local - 2] == 0x00;
      live = prevention ? 0 : 1;
    }
    int prefix = 0;
    int aggregate = 0;
    Scan(scan).ExclusiveSum(live, prefix, aggregate);
    if (threadIdx.x == 0) {
      tile_count = aggregate;
    }
    __syncthreads();
    if (live != 0) {
      output[begin + emitted + prefix] = input[begin + local];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      emitted += tile_count;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output_sizes[nal] = emitted;
  }
}

void compact_avc_rbsp_out(
    const at::Tensor& input,
    const at::Tensor& nal_offsets,
    const at::Tensor& nal_sizes,
    const at::Tensor& output,
    const at::Tensor& output_sizes) {
  TORCH_CHECK(input.is_cuda(), "AVC access units must reside on CUDA");
  TORCH_CHECK(input.scalar_type() == at::kByte, "AVC bytes must be uint8");
  TORCH_CHECK(nal_offsets.is_cuda() && nal_offsets.scalar_type() == at::kLong,
              "AVC NAL offsets must be CUDA int64");
  TORCH_CHECK(nal_sizes.is_cuda() && nal_sizes.scalar_type() == at::kLong,
              "AVC NAL sizes must be CUDA int64");
  TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kByte,
              "AVC RBSP output must be CUDA uint8");
  TORCH_CHECK(output_sizes.is_cuda() && output_sizes.scalar_type() == at::kLong,
              "AVC RBSP sizes must be CUDA int64");
  TORCH_CHECK(input.is_contiguous() && nal_offsets.is_contiguous() &&
                  nal_sizes.is_contiguous() && output.is_contiguous() &&
                  output_sizes.is_contiguous(),
              "AVC RBSP operands must be contiguous");
  TORCH_CHECK(output.numel() >= input.numel(),
              "AVC RBSP arena must cover packed access-unit bytes");
  TORCH_CHECK(nal_offsets.numel() == nal_sizes.numel() &&
                  output_sizes.numel() >= nal_sizes.numel(),
              "AVC NAL relation widths disagree");
  const auto guard = c10::cuda::CUDAGuard(input.device());
  const std::int64_t count = nal_sizes.numel();
  if (count == 0) {
    return;
  }
  compact_avc_rbsp_kernel<kRbspThreads><<<
      static_cast<unsigned>(count),
      kRbspThreads,
      0,
      c10::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<std::uint8_t>(),
      nal_offsets.data_ptr<std::int64_t>(),
      nal_sizes.data_ptr<std::int64_t>(),
      count,
      output.data_ptr<std::uint8_t>(),
      output_sizes.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_cuda, library) {
  library.def(
      "compact_avc_rbsp_out(Tensor input, Tensor nal_offsets, "
      "Tensor nal_sizes, Tensor(a!) output, Tensor(b!) output_sizes) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_cuda, CUDA, library) {
  library.impl(
      "compact_avc_rbsp_out", &attn_demo::video::compact_avc_rbsp_out);
}
