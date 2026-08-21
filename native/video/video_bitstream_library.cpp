#include "matroska_index.h"
#include "avc_block_program.h"
#include "avc_parameter_sets.h"
#include "avc_slice_headers.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace attn_demo::video {
namespace {

torch::Tensor vector_i64(const std::vector<std::int64_t>& values) {
  torch::Tensor output = at::empty(
      {static_cast<std::int64_t>(values.size())},
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  if (!values.empty()) {
    std::memcpy(
        output.data_ptr<std::int64_t>(), values.data(), values.size() * sizeof(std::int64_t));
  }
  return output;
}

torch::Tensor vector_u8(const std::vector<std::uint8_t>& values) {
  torch::Tensor output = at::empty(
      {static_cast<std::int64_t>(values.size())},
      at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  if (!values.empty()) {
    std::memcpy(output.data_ptr<std::uint8_t>(), values.data(), values.size());
  }
  return output;
}

torch::Tensor vector_i32(const std::vector<std::int32_t>& values) {
  torch::Tensor output = at::empty(
      {static_cast<std::int64_t>(values.size())},
      at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  if (!values.empty()) {
    std::memcpy(
        output.data_ptr<std::int32_t>(),
        values.data(),
        values.size() * sizeof(std::int32_t));
  }
  return output;
}

template <std::size_t Width>
torch::Tensor matrix_i64(
    const std::vector<std::array<std::int64_t, Width>>& values) {
  torch::Tensor output = at::empty(
      {static_cast<std::int64_t>(values.size()), static_cast<std::int64_t>(Width)},
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  if (!values.empty()) {
    std::memcpy(
        output.data_ptr<std::int64_t>(),
        values.data(),
        values.size() * Width * sizeof(std::int64_t));
  }
  return output;
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
index_matroska(const std::string& path) {
  const MatroskaVideoIndex index = index_matroska_video(path);
  const std::vector<std::int64_t> header{
      static_cast<std::int64_t>(index.codec),
      index.width,
      index.height,
      index.track_number,
      index.timecode_scale,
      index.nal_length_size,
      static_cast<std::int64_t>(index.packet_offsets.size()),
      static_cast<std::int64_t>(index.codec_private.size()),
  };
  return {
      vector_i64(header),
      vector_u8(index.codec_private),
      vector_i64(index.packet_offsets),
      vector_i64(index.packet_sizes),
      vector_i64(index.packet_timecodes),
      vector_u8(index.packet_flags),
  };
}

std::tuple<torch::Tensor, torch::Tensor> parse_avc_parameter_sets(
    const torch::Tensor& codec_private) {
  TORCH_CHECK(codec_private.device().is_cpu(), "AVC configuration must reside on CPU");
  TORCH_CHECK(codec_private.scalar_type() == torch::kUInt8, "AVC configuration must be uint8");
  TORCH_CHECK(codec_private.is_contiguous(), "AVC configuration must be contiguous");
  const AvcParameterSetRelation relation = parse_avc_decoder_configuration(
      codec_private.data_ptr<std::uint8_t>(), codec_private.numel());
  return {
      matrix_i64(relation.sequence),
      matrix_i64(relation.picture),
  };
}

torch::Tensor parse_avc_slice_header_relation(
    const torch::Tensor& packet_bytes,
    const torch::Tensor& nal_offsets,
    const torch::Tensor& nal_sizes,
    const torch::Tensor& nal_packet_ids,
    const torch::Tensor& sequence_values,
    const torch::Tensor& picture_values) {
  TORCH_CHECK(packet_bytes.device().is_cpu(), "AVC packets must reside on CPU");
  TORCH_CHECK(packet_bytes.scalar_type() == torch::kUInt8, "AVC packets must be uint8");
  TORCH_CHECK(nal_offsets.scalar_type() == torch::kInt64, "NAL offsets must be int64");
  TORCH_CHECK(nal_sizes.scalar_type() == torch::kInt64, "NAL sizes must be int64");
  TORCH_CHECK(nal_packet_ids.scalar_type() == torch::kInt64, "NAL packet ids must be int64");
  TORCH_CHECK(sequence_values.size(1) == kAvcSequenceParameterWidth, "AVC SPS width disagrees");
  TORCH_CHECK(picture_values.size(1) == kAvcPictureParameterWidth, "AVC PPS width disagrees");
  std::vector<AvcSequenceValues> sequences(sequence_values.size(0));
  std::vector<AvcPictureValues> pictures(picture_values.size(0));
  if (!sequences.empty()) {
    std::memcpy(
        sequences.data(),
        sequence_values.data_ptr<std::int64_t>(),
        sequences.size() * kAvcSequenceParameterWidth * sizeof(std::int64_t));
  }
  if (!pictures.empty()) {
    std::memcpy(
        pictures.data(),
        picture_values.data_ptr<std::int64_t>(),
        pictures.size() * kAvcPictureParameterWidth * sizeof(std::int64_t));
  }
  const std::vector<AvcSliceValues> slices = parse_avc_slice_headers(
      packet_bytes.data_ptr<std::uint8_t>(),
      nal_offsets.data_ptr<std::int64_t>(),
      nal_sizes.data_ptr<std::int64_t>(),
      nal_packet_ids.data_ptr<std::int64_t>(),
      nal_offsets.numel(),
      sequences,
      pictures);
  return matrix_i64(slices);
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
decode_avc_intra_block_program_relation(
    const torch::Tensor& packet_bytes,
    const torch::Tensor& nal_offsets,
    const torch::Tensor& nal_sizes,
    const torch::Tensor& slice_values,
    const torch::Tensor& sequence_values,
    const torch::Tensor& picture_values) {
  TORCH_CHECK(packet_bytes.device().is_cpu(), "AVC packets must reside on CPU");
  TORCH_CHECK(packet_bytes.scalar_type() == torch::kUInt8, "AVC packets must be uint8");
  TORCH_CHECK(nal_offsets.scalar_type() == torch::kInt64, "NAL offsets must be int64");
  TORCH_CHECK(nal_sizes.scalar_type() == torch::kInt64, "NAL sizes must be int64");
  TORCH_CHECK(slice_values.scalar_type() == torch::kInt64, "AVC slices must be int64");
  TORCH_CHECK(sequence_values.scalar_type() == torch::kInt64, "AVC SPS must be int64");
  TORCH_CHECK(picture_values.scalar_type() == torch::kInt64, "AVC PPS must be int64");
  TORCH_CHECK(packet_bytes.is_contiguous(), "AVC packets must be contiguous");
  TORCH_CHECK(nal_offsets.is_contiguous(), "NAL offsets must be contiguous");
  TORCH_CHECK(nal_sizes.is_contiguous(), "NAL sizes must be contiguous");
  TORCH_CHECK(slice_values.size(1) == kAvcSliceHeaderWidth, "AVC slice width disagrees");
  TORCH_CHECK(sequence_values.size(1) == kAvcSequenceParameterWidth, "AVC SPS width disagrees");
  TORCH_CHECK(picture_values.size(1) == kAvcPictureParameterWidth, "AVC PPS width disagrees");
  std::vector<AvcSliceValues> slices(slice_values.size(0));
  std::vector<AvcSequenceValues> sequences(sequence_values.size(0));
  std::vector<AvcPictureValues> pictures(picture_values.size(0));
  if (!slices.empty()) {
    std::memcpy(
        slices.data(),
        slice_values.data_ptr<std::int64_t>(),
        slices.size() * kAvcSliceHeaderWidth * sizeof(std::int64_t));
  }
  if (!sequences.empty()) {
    std::memcpy(
        sequences.data(),
        sequence_values.data_ptr<std::int64_t>(),
        sequences.size() * kAvcSequenceParameterWidth * sizeof(std::int64_t));
  }
  if (!pictures.empty()) {
    std::memcpy(
        pictures.data(),
        picture_values.data_ptr<std::int64_t>(),
        pictures.size() * kAvcPictureParameterWidth * sizeof(std::int64_t));
  }
  const AvcBlockProgramRelation program = decode_avc_intra_block_program(
      packet_bytes.data_ptr<std::uint8_t>(),
      nal_offsets.data_ptr<std::int64_t>(),
      nal_sizes.data_ptr<std::int64_t>(),
      nal_offsets.numel(),
      slices,
      sequences,
      pictures);
  return {
      matrix_i64(program.macroblocks),
      matrix_i64(program.transform_blocks),
      vector_i64(program.transform_coefficient_offsets),
      vector_u8(program.coefficient_scan_positions),
      vector_i32(program.coefficient_values),
  };
}

void read_packet_bytes_out(
    const std::string& path,
    const torch::Tensor& packet_file_offsets,
    const torch::Tensor& packet_sizes,
    const torch::Tensor& output_offsets,
    const torch::Tensor& output_bytes) {
  TORCH_CHECK(packet_file_offsets.device().is_cpu(), "file offsets must reside on CPU");
  TORCH_CHECK(packet_sizes.device().is_cpu(), "packet sizes must reside on CPU");
  TORCH_CHECK(output_offsets.device().is_cpu(), "output offsets must reside on CPU");
  TORCH_CHECK(output_bytes.device().is_cpu(), "packet byte output must reside on CPU");
  TORCH_CHECK(packet_file_offsets.scalar_type() == torch::kInt64, "file offsets must be int64");
  TORCH_CHECK(packet_sizes.scalar_type() == torch::kInt64, "packet sizes must be int64");
  TORCH_CHECK(output_offsets.scalar_type() == torch::kInt64, "output offsets must be int64");
  TORCH_CHECK(output_bytes.scalar_type() == torch::kUInt8, "packet bytes must be uint8");
  TORCH_CHECK(packet_file_offsets.is_contiguous(), "file offsets must be contiguous");
  TORCH_CHECK(packet_sizes.is_contiguous(), "packet sizes must be contiguous");
  TORCH_CHECK(output_offsets.is_contiguous(), "output offsets must be contiguous");
  TORCH_CHECK(output_bytes.is_contiguous(), "packet bytes must be contiguous");
  const std::int64_t packet_count = packet_sizes.numel();
  TORCH_CHECK(packet_file_offsets.numel() == packet_count, "packet relation width disagrees");
  TORCH_CHECK(output_offsets.numel() == packet_count + 1, "output offsets need one terminal");
  const std::int64_t terminal = output_offsets.data_ptr<std::int64_t>()[packet_count];
  TORCH_CHECK(terminal <= output_bytes.numel(), "packet output capacity is too small");
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) {
    throw std::runtime_error("cannot open encoded packet input: " + path);
  }
  const std::int64_t* file_offsets = packet_file_offsets.data_ptr<std::int64_t>();
  const std::int64_t* sizes = packet_sizes.data_ptr<std::int64_t>();
  const std::int64_t* destinations = output_offsets.data_ptr<std::int64_t>();
  std::uint8_t* output = output_bytes.data_ptr<std::uint8_t>();
  at::parallel_for(0, packet_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t packet = begin; packet < end; ++packet) {
      std::int64_t remaining = sizes[packet];
      std::int64_t source = file_offsets[packet];
      std::int64_t destination = destinations[packet];
      while (remaining > 0) {
        const ssize_t read = ::pread(
            descriptor,
            output + destination,
            static_cast<std::size_t>(remaining),
            static_cast<off_t>(source));
        if (read <= 0) {
          throw std::runtime_error("encoded packet read did not reach its extent");
        }
        remaining -= read;
        source += read;
        destination += read;
      }
    }
  });
  ::close(descriptor);
}

void read_packet_descriptors_out(
    const torch::Tensor& descriptors,
    const torch::Tensor& packet_media_ids,
    const torch::Tensor& packet_file_offsets,
    const torch::Tensor& packet_sizes,
    const torch::Tensor& output_offsets,
    const torch::Tensor& output_bytes) {
  TORCH_CHECK(descriptors.device().is_cpu(), "file descriptors must reside on CPU");
  TORCH_CHECK(packet_media_ids.device().is_cpu(), "packet media ids must reside on CPU");
  TORCH_CHECK(packet_file_offsets.device().is_cpu(), "file offsets must reside on CPU");
  TORCH_CHECK(packet_sizes.device().is_cpu(), "packet sizes must reside on CPU");
  TORCH_CHECK(output_offsets.device().is_cpu(), "output offsets must reside on CPU");
  TORCH_CHECK(output_bytes.device().is_cpu(), "packet byte output must reside on CPU");
  TORCH_CHECK(descriptors.scalar_type() == torch::kInt64, "file descriptors must be int64");
  TORCH_CHECK(packet_media_ids.scalar_type() == torch::kInt64, "packet media ids must be int64");
  TORCH_CHECK(packet_file_offsets.scalar_type() == torch::kInt64, "file offsets must be int64");
  TORCH_CHECK(packet_sizes.scalar_type() == torch::kInt64, "packet sizes must be int64");
  TORCH_CHECK(output_offsets.scalar_type() == torch::kInt64, "output offsets must be int64");
  TORCH_CHECK(output_bytes.scalar_type() == torch::kUInt8, "packet bytes must be uint8");
  TORCH_CHECK(descriptors.is_contiguous(), "file descriptors must be contiguous");
  TORCH_CHECK(packet_media_ids.is_contiguous(), "packet media ids must be contiguous");
  TORCH_CHECK(packet_file_offsets.is_contiguous(), "file offsets must be contiguous");
  TORCH_CHECK(packet_sizes.is_contiguous(), "packet sizes must be contiguous");
  TORCH_CHECK(output_offsets.is_contiguous(), "output offsets must be contiguous");
  TORCH_CHECK(output_bytes.is_contiguous(), "packet bytes must be contiguous");
  const std::int64_t packet_count = packet_sizes.numel();
  TORCH_CHECK(packet_media_ids.numel() == packet_count,
              "packet media relation width disagrees");
  TORCH_CHECK(packet_file_offsets.numel() == packet_count,
              "packet file relation width disagrees");
  TORCH_CHECK(output_offsets.numel() == packet_count,
              "each encoded extent needs one output address");
  const auto* descriptor_values = descriptors.data_ptr<std::int64_t>();
  const auto descriptor_count = descriptors.numel();
  const auto* media_ids = packet_media_ids.data_ptr<std::int64_t>();
  const auto* file_offsets = packet_file_offsets.data_ptr<std::int64_t>();
  const auto* sizes = packet_sizes.data_ptr<std::int64_t>();
  const auto* destinations = output_offsets.data_ptr<std::int64_t>();
  auto* output = output_bytes.data_ptr<std::uint8_t>();
  at::parallel_for(0, packet_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t packet = begin; packet < end; ++packet) {
      const std::int64_t media = media_ids[packet];
      TORCH_CHECK(media >= 0 && media < descriptor_count,
                  "packet media id is outside the descriptor relation");
      const int descriptor = static_cast<int>(descriptor_values[media]);
      std::int64_t remaining = sizes[packet];
      std::int64_t source = file_offsets[packet];
      std::int64_t destination = destinations[packet];
      TORCH_CHECK(
          destination >= 0 && destination + remaining <= output_bytes.numel(),
          "encoded extent exceeds its borrowed output slot");
      while (remaining > 0) {
        const ssize_t read = ::pread(
            descriptor,
            output + destination,
            static_cast<std::size_t>(remaining),
            static_cast<off_t>(source));
        TORCH_CHECK(read > 0, "encoded packet read did not reach its extent");
        remaining -= read;
        source += read;
        destination += read;
      }
    }
  });
}

struct EncodedExtentReadPayload {
  torch::Tensor descriptors;
  torch::Tensor media_ids;
  torch::Tensor file_offsets;
  torch::Tensor sizes;
  torch::Tensor output_offsets;
  torch::Tensor output_bytes;
};

void CUDART_CB execute_encoded_extent_reads(void* opaque) {
  std::unique_ptr<EncodedExtentReadPayload> payload(
      static_cast<EncodedExtentReadPayload*>(opaque));
  try {
    read_packet_descriptors_out(
        payload->descriptors,
        payload->media_ids,
        payload->file_offsets,
        payload->sizes,
        payload->output_offsets,
        payload->output_bytes);
  } catch (const std::exception& error) {
    std::fprintf(stderr,"asynchronous encoded extent read failed: %s\n",
                 error.what());
    std::terminate();
  }
}

void enqueue_packet_descriptors_out(
    const torch::Tensor& reference,
    const torch::Tensor& descriptors,
    const torch::Tensor& packet_media_ids,
    const torch::Tensor& packet_file_offsets,
    const torch::Tensor& packet_sizes,
    const torch::Tensor& output_offsets,
    const torch::Tensor& output_bytes) {
  TORCH_CHECK(reference.is_cuda(),
              "encoded extent submission needs a CUDA stream reference");
  TORCH_CHECK(output_bytes.is_pinned(),
              "asynchronous encoded extent output must be pinned");
  const auto guard = c10::cuda::CUDAGuard(reference.device());
  auto* payload = new EncodedExtentReadPayload{
      descriptors,
      packet_media_ids,
      packet_file_offsets,
      packet_sizes,
      output_offsets,
      output_bytes};
  C10_CUDA_CHECK(cudaLaunchHostFunc(
      c10::cuda::getCurrentCUDAStream(),execute_encoded_extent_reads,payload));
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY(attn_demo_video_bitstream, library) {
  library.def(
      "index_matroska(str path) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  library.def("parse_avc_parameter_sets(Tensor codec_private) -> (Tensor, Tensor)");
  library.def(
      "parse_avc_slice_header_relation(Tensor packet_bytes, Tensor nal_offsets, Tensor nal_sizes, Tensor nal_packet_ids, Tensor sequence_values, Tensor picture_values) -> Tensor");
  library.def(
      "decode_avc_intra_block_program_relation(Tensor packet_bytes, Tensor nal_offsets, Tensor nal_sizes, Tensor slice_values, Tensor sequence_values, Tensor picture_values) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  library.def(
      "read_packet_bytes_out(str path, Tensor packet_file_offsets, Tensor packet_sizes, Tensor output_offsets, Tensor(a!) output_bytes) -> ()");
  library.def(
      "read_packet_descriptors_out(Tensor descriptors, Tensor packet_media_ids, Tensor packet_file_offsets, Tensor packet_sizes, Tensor output_offsets, Tensor(a!) output_bytes) -> ()");
  library.def(
      "enqueue_packet_descriptors_out(Tensor reference, Tensor descriptors, "
      "Tensor packet_media_ids, Tensor packet_file_offsets, "
      "Tensor packet_sizes, Tensor output_offsets, "
      "Tensor(a!) output_bytes) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CPU, library) {
  library.impl(
      "parse_avc_parameter_sets",
      attn_demo::video::parse_avc_parameter_sets);
  library.impl(
      "parse_avc_slice_header_relation",
      attn_demo::video::parse_avc_slice_header_relation);
  library.impl(
      "decode_avc_intra_block_program_relation",
      attn_demo::video::decode_avc_intra_block_program_relation);
  library.impl("read_packet_bytes_out", attn_demo::video::read_packet_bytes_out);
  library.impl(
      "read_packet_descriptors_out",
      attn_demo::video::read_packet_descriptors_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CUDA, library) {
  library.impl(
      "enqueue_packet_descriptors_out",
      attn_demo::video::enqueue_packet_descriptors_out);
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CompositeExplicitAutograd, library) {
  library.impl("index_matroska", attn_demo::video::index_matroska);
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CompositeExplicitAutograd, library) {
  library.impl("index_matroska", attn_demo::video::index_matroska);
}
