#include "matroska_index.h"
#include "avc_parameter_sets.h"

#include <ATen/ATen.h>
#include <torch/library.h>

#include <torch/types.h>

#include <cstdint>
#include <cstring>
#include <string>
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

}  // namespace
}  // namespace attn_demo::video

TORCH_LIBRARY(attn_demo_video_bitstream, library) {
  library.def(
      "index_matroska(str path) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  library.def("parse_avc_parameter_sets(Tensor codec_private) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CPU, library) {
  library.impl(
      "parse_avc_parameter_sets",
      attn_demo::video::parse_avc_parameter_sets);
}

TORCH_LIBRARY_IMPL(attn_demo_video_bitstream, CompositeExplicitAutograd, library) {
  library.impl("index_matroska", attn_demo::video::index_matroska);
}
