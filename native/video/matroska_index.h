#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace attn_demo::video {

enum class VideoCodec : std::int64_t {
  avc = 1,
  hevc = 2,
};

struct MatroskaVideoIndex {
  VideoCodec codec;
  std::int64_t width;
  std::int64_t height;
  std::int64_t track_number;
  std::int64_t timecode_scale;
  std::int64_t nal_length_size;
  std::vector<std::uint8_t> codec_private;
  std::vector<std::int64_t> packet_offsets;
  std::vector<std::int64_t> packet_sizes;
  std::vector<std::int64_t> packet_timecodes;
  std::vector<std::uint8_t> packet_flags;
};

MatroskaVideoIndex index_matroska_video(const std::string& path);

}  // namespace attn_demo::video
