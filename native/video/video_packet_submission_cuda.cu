#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdio>
#include <cstdint>
#include <exception>
#include <memory>
#include <sys/types.h>
#include <unistd.h>

namespace attn_demo::video {
namespace {

struct EncodedExtentReadPayload {
  at::Tensor descriptors;
  at::Tensor media_ids;
  at::Tensor file_offsets;
  at::Tensor sizes;
  at::Tensor output_offsets;
  at::Tensor output_bytes;
};

void read_encoded_extents(const EncodedExtentReadPayload& relation) {
  const auto count = relation.sizes.numel();
  const auto* descriptors = relation.descriptors.data_ptr<std::int64_t>();
  const auto* media_ids = relation.media_ids.data_ptr<std::int64_t>();
  const auto* file_offsets = relation.file_offsets.data_ptr<std::int64_t>();
  const auto* sizes = relation.sizes.data_ptr<std::int64_t>();
  const auto* output_offsets =
      relation.output_offsets.data_ptr<std::int64_t>();
  auto* output = relation.output_bytes.data_ptr<std::uint8_t>();
  const auto descriptor_count = relation.descriptors.numel();
  const auto output_capacity = relation.output_bytes.numel();
  at::parallel_for(0,count,1,[&](std::int64_t begin,std::int64_t end) {
    for (std::int64_t extent = begin; extent < end; ++extent) {
      const std::int64_t media = media_ids[extent];
      if (media < 0 || media >= descriptor_count) std::terminate();
      std::int64_t remaining = sizes[extent];
      std::int64_t source = file_offsets[extent];
      std::int64_t destination = output_offsets[extent];
      if (destination < 0 || destination + remaining > output_capacity) {
        std::terminate();
      }
      while (remaining > 0) {
        const ssize_t amount = ::pread(
            static_cast<int>(descriptors[media]),output + destination,
            static_cast<std::size_t>(remaining),static_cast<off_t>(source));
        if (amount <= 0) std::terminate();
        remaining -= amount;
        source += amount;
        destination += amount;
      }
    }
  });
}

void CUDART_CB execute_encoded_extent_reads(void* opaque) {
  std::unique_ptr<EncodedExtentReadPayload> payload(
      static_cast<EncodedExtentReadPayload*>(opaque));
  read_encoded_extents(*payload);
}

void enqueue_packet_descriptors_out(
    const at::Tensor& reference,
    const at::Tensor& descriptors,
    const at::Tensor& media_ids,
    const at::Tensor& file_offsets,
    const at::Tensor& sizes,
    const at::Tensor& output_offsets,
    const at::Tensor& output_bytes) {
  TORCH_CHECK(reference.is_cuda(),
              "encoded extent submission needs a CUDA stream reference");
  TORCH_CHECK(
      descriptors.device().is_cpu() && descriptors.scalar_type() == at::kLong &&
      media_ids.device().is_cpu() && media_ids.scalar_type() == at::kLong &&
      file_offsets.device().is_cpu() && file_offsets.scalar_type() == at::kLong &&
      sizes.device().is_cpu() && sizes.scalar_type() == at::kLong &&
      output_offsets.device().is_cpu() &&
          output_offsets.scalar_type() == at::kLong &&
      descriptors.is_contiguous() && media_ids.is_contiguous() &&
      file_offsets.is_contiguous() && sizes.is_contiguous() &&
      output_offsets.is_contiguous() &&
      media_ids.numel() == sizes.numel() &&
      file_offsets.numel() == sizes.numel() &&
      output_offsets.numel() == sizes.numel(),
      "encoded extent relation must be contiguous CPU int64 storage");
  TORCH_CHECK(
      output_bytes.device().is_cpu() && output_bytes.is_pinned() &&
          output_bytes.scalar_type() == at::kByte &&
          output_bytes.is_contiguous(),
      "asynchronous encoded extent output must be pinned uint8 storage");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  auto* payload = new EncodedExtentReadPayload{
      descriptors,media_ids,file_offsets,sizes,output_offsets,output_bytes};
  C10_CUDA_CHECK(cudaLaunchHostFunc(
      c10::cuda::getCurrentCUDAStream(),execute_encoded_extent_reads,payload));
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_bitstream, library) {
  library.def(
      "enqueue_packet_descriptors_out(Tensor reference, Tensor descriptors, "
      "Tensor packet_media_ids, Tensor packet_file_offsets, "
      "Tensor packet_sizes, Tensor output_offsets, "
      "Tensor(a!) output_bytes) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CUDA, library) {
  library.impl(
      "enqueue_packet_descriptors_out",
      &attn_demo::video::enqueue_packet_descriptors_out);
}
