#include <ATen/Parallel.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>

namespace attn_demo::video {
namespace {

std::int64_t read_length(
    const std::uint8_t* bytes,
    std::int64_t offset,
    std::int64_t width) {
  std::int64_t length = 0;
  for (std::int64_t index = 0; index < width; ++index) {
    length = (length << 8) | bytes[offset + index];
  }
  return length;
}

void count_length_prefixed_nals_out(
    const torch::Tensor& packet_bytes,
    const torch::Tensor& packet_offsets,
    std::int64_t length_size,
    const torch::Tensor& nal_counts,
    const torch::Tensor& status) {
  TORCH_CHECK(packet_bytes.device().is_cpu(), "packet bytes must reside on CPU");
  TORCH_CHECK(packet_offsets.device().is_cpu(), "packet offsets must reside on CPU");
  TORCH_CHECK(nal_counts.device().is_cpu(), "NAL counts must reside on CPU");
  TORCH_CHECK(status.device().is_cpu(), "NAL status must reside on CPU");
  TORCH_CHECK(packet_bytes.scalar_type() == torch::kUInt8, "packet bytes must be uint8");
  TORCH_CHECK(packet_offsets.scalar_type() == torch::kInt64, "packet offsets must be int64");
  TORCH_CHECK(nal_counts.scalar_type() == torch::kInt64, "NAL counts must be int64");
  TORCH_CHECK(status.scalar_type() == torch::kInt32, "NAL status must be int32");
  TORCH_CHECK(length_size >= 1 && length_size <= 4, "NAL length width is invalid");
  const std::int64_t packet_count = packet_offsets.numel() - 1;
  TORCH_CHECK(nal_counts.numel() >= packet_count, "NAL count capacity is too small");
  const std::uint8_t* bytes = packet_bytes.data_ptr<std::uint8_t>();
  const std::int64_t* offsets = packet_offsets.data_ptr<std::int64_t>();
  std::int64_t* counts = nal_counts.data_ptr<std::int64_t>();
  std::int32_t* failure = status.data_ptr<std::int32_t>();
  failure[0] = 0;
  at::parallel_for(0, packet_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t packet = begin; packet < end; ++packet) {
      std::int64_t cursor = offsets[packet];
      const std::int64_t terminal = offsets[packet + 1];
      std::int64_t count = 0;
      while (cursor < terminal) {
        if (terminal - cursor < length_size) {
          __atomic_store_n(failure, 1, __ATOMIC_RELAXED);
          break;
        }
        const std::int64_t size = read_length(bytes, cursor, length_size);
        cursor += length_size;
        if (size <= 0 || size > terminal - cursor) {
          __atomic_store_n(failure, 1, __ATOMIC_RELAXED);
          break;
        }
        cursor += size;
        ++count;
      }
      counts[packet] = count;
    }
  });
}

void index_length_prefixed_nals_out(
    const torch::Tensor& packet_bytes,
    const torch::Tensor& packet_offsets,
    const torch::Tensor& packet_nal_offsets,
    std::int64_t length_size,
    std::int64_t codec,
    const torch::Tensor& nal_byte_offsets,
    const torch::Tensor& nal_byte_sizes,
    const torch::Tensor& nal_packet_ids,
    const torch::Tensor& nal_unit_types) {
  TORCH_CHECK(packet_bytes.device().is_cpu(), "packet bytes must reside on CPU");
  TORCH_CHECK(packet_offsets.device().is_cpu(), "packet offsets must reside on CPU");
  TORCH_CHECK(packet_nal_offsets.device().is_cpu(), "packet NAL offsets must reside on CPU");
  TORCH_CHECK(nal_byte_offsets.device().is_cpu(), "NAL outputs must reside on CPU");
  TORCH_CHECK(packet_bytes.scalar_type() == torch::kUInt8, "packet bytes must be uint8");
  TORCH_CHECK(packet_offsets.scalar_type() == torch::kInt64, "packet offsets must be int64");
  TORCH_CHECK(packet_nal_offsets.scalar_type() == torch::kInt64, "packet NAL offsets must be int64");
  TORCH_CHECK(nal_byte_offsets.scalar_type() == torch::kInt64, "NAL offsets must be int64");
  TORCH_CHECK(nal_byte_sizes.scalar_type() == torch::kInt64, "NAL sizes must be int64");
  TORCH_CHECK(nal_packet_ids.scalar_type() == torch::kInt64, "NAL packet ids must be int64");
  TORCH_CHECK(nal_unit_types.scalar_type() == torch::kUInt8, "NAL types must be uint8");
  TORCH_CHECK(codec == 1 || codec == 2, "NAL codec must be AVC or HEVC");
  const std::int64_t packet_count = packet_offsets.numel() - 1;
  const std::int64_t nal_count = packet_nal_offsets.data_ptr<std::int64_t>()[packet_count];
  TORCH_CHECK(nal_byte_offsets.numel() >= nal_count, "NAL output capacity is too small");
  const std::uint8_t* bytes = packet_bytes.data_ptr<std::uint8_t>();
  const std::int64_t* offsets = packet_offsets.data_ptr<std::int64_t>();
  const std::int64_t* nal_offsets = packet_nal_offsets.data_ptr<std::int64_t>();
  std::int64_t* output_offsets = nal_byte_offsets.data_ptr<std::int64_t>();
  std::int64_t* output_sizes = nal_byte_sizes.data_ptr<std::int64_t>();
  std::int64_t* output_packets = nal_packet_ids.data_ptr<std::int64_t>();
  std::uint8_t* output_types = nal_unit_types.data_ptr<std::uint8_t>();
  at::parallel_for(0, packet_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t packet = begin; packet < end; ++packet) {
      std::int64_t cursor = offsets[packet];
      const std::int64_t terminal = offsets[packet + 1];
      std::int64_t output = nal_offsets[packet];
      while (cursor < terminal) {
        const std::int64_t size = read_length(bytes, cursor, length_size);
        cursor += length_size;
        output_offsets[output] = cursor;
        output_sizes[output] = size;
        output_packets[output] = packet;
        output_types[output] = codec == 1
            ? static_cast<std::uint8_t>(bytes[cursor] & 0x1f)
            : static_cast<std::uint8_t>((bytes[cursor] >> 1) & 0x3f);
        cursor += size;
        ++output;
      }
    }
  });
}

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY_FRAGMENT(attn_demo_video_bitstream, library) {
  library.def(
      "count_length_prefixed_nals_out(Tensor packet_bytes, Tensor packet_offsets, int length_size, Tensor(a!) nal_counts, Tensor(b!) status) -> ()");
  library.def(
      "index_length_prefixed_nals_out(Tensor packet_bytes, Tensor packet_offsets, Tensor packet_nal_offsets, int length_size, int codec, Tensor(a!) nal_byte_offsets, Tensor(b!) nal_byte_sizes, Tensor(c!) nal_packet_ids, Tensor(d!) nal_unit_types) -> ()");
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CPU, library) {
  library.impl(
      "count_length_prefixed_nals_out",
      attn_demo::video::count_length_prefixed_nals_out);
  library.impl(
      "index_length_prefixed_nals_out",
      attn_demo::video::index_length_prefixed_nals_out);
}
