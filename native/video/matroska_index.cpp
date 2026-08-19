#include "matroska_index.h"

#include "ebml.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace attn_demo::video {
namespace {

constexpr std::uint64_t kSegment = 0x18538067;
constexpr std::uint64_t kInfo = 0x1549A966;
constexpr std::uint64_t kTimecodeScale = 0x2AD7B1;
constexpr std::uint64_t kTracks = 0x1654AE6B;
constexpr std::uint64_t kTrackEntry = 0xAE;
constexpr std::uint64_t kTrackNumber = 0xD7;
constexpr std::uint64_t kTrackType = 0x83;
constexpr std::uint64_t kCodecId = 0x86;
constexpr std::uint64_t kCodecPrivate = 0x63A2;
constexpr std::uint64_t kVideo = 0xE0;
constexpr std::uint64_t kPixelWidth = 0xB0;
constexpr std::uint64_t kPixelHeight = 0xBA;
constexpr std::uint64_t kCluster = 0x1F43B675;
constexpr std::uint64_t kClusterTimecode = 0xE7;
constexpr std::uint64_t kSimpleBlock = 0xA3;
constexpr std::uint64_t kBlockGroup = 0xA0;
constexpr std::uint64_t kBlock = 0xA1;
constexpr std::uint64_t kReferenceBlock = 0xFB;

struct MappedFile {
  int descriptor;
  std::size_t size;
  const std::uint8_t* bytes;

  explicit MappedFile(const std::string& path) {
    descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
      throw std::runtime_error("cannot open Matroska input: " + path);
    }
    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || status.st_size <= 0) {
      ::close(descriptor);
      throw std::runtime_error("cannot stat Matroska input: " + path);
    }
    size = static_cast<std::size_t>(status.st_size);
    void* mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    if (mapping == MAP_FAILED) {
      ::close(descriptor);
      throw std::runtime_error("cannot mmap Matroska input: " + path);
    }
    bytes = static_cast<const std::uint8_t*>(mapping);
  }

  ~MappedFile() {
    ::munmap(const_cast<std::uint8_t*>(bytes), size);
    ::close(descriptor);
  }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
};

struct TrackDescription {
  std::int64_t number = -1;
  std::int64_t type = -1;
  std::int64_t width = 0;
  std::int64_t height = 0;
  std::string codec_id;
  std::vector<std::uint8_t> codec_private;
};

struct PacketDescription {
  std::int64_t track;
  std::int64_t offset;
  std::int64_t size;
  std::int64_t timecode;
  std::uint8_t flags;
};

void parse_video_settings(
    const std::uint8_t* bytes,
    std::size_t extent,
    const EbmlElement& video,
    TrackDescription* track) {
  std::size_t offset = video.payload;
  while (offset < video.terminal) {
    const EbmlElement child = read_ebml_element(bytes, extent, offset, video.terminal);
    if (child.id == kPixelWidth) {
      track->width = static_cast<std::int64_t>(
          read_unsigned_be(bytes + child.payload, child.size));
    } else if (child.id == kPixelHeight) {
      track->height = static_cast<std::int64_t>(
          read_unsigned_be(bytes + child.payload, child.size));
    }
    offset = child.terminal;
  }
}

TrackDescription parse_track(
    const std::uint8_t* bytes,
    std::size_t extent,
    const EbmlElement& entry) {
  TrackDescription track;
  std::size_t offset = entry.payload;
  while (offset < entry.terminal) {
    const EbmlElement child = read_ebml_element(bytes, extent, offset, entry.terminal);
    if (child.id == kTrackNumber) {
      track.number = static_cast<std::int64_t>(
          read_unsigned_be(bytes + child.payload, child.size));
    } else if (child.id == kTrackType) {
      track.type = static_cast<std::int64_t>(
          read_unsigned_be(bytes + child.payload, child.size));
    } else if (child.id == kCodecId) {
      track.codec_id.assign(
          reinterpret_cast<const char*>(bytes + child.payload), child.size);
    } else if (child.id == kCodecPrivate) {
      track.codec_private.assign(
          bytes + child.payload, bytes + child.terminal);
    } else if (child.id == kVideo) {
      parse_video_settings(bytes, extent, child, &track);
    }
    offset = child.terminal;
  }
  return track;
}

std::vector<std::size_t> parse_lace_sizes(
    const std::uint8_t* bytes,
    std::size_t extent,
    std::size_t* payload,
    std::size_t terminal,
    std::uint8_t flags) {
  const std::uint8_t lacing = static_cast<std::uint8_t>((flags >> 1) & 0x03);
  if (lacing == 0) {
    return {terminal - *payload};
  }
  if (*payload >= terminal) {
    throw std::runtime_error("Matroska lace count is missing");
  }
  const std::size_t frame_count = static_cast<std::size_t>(bytes[(*payload)++]) + 1;
  std::vector<std::size_t> sizes(frame_count, 0);
  if (lacing == 2) {
    const std::size_t remaining = terminal - *payload;
    if (remaining % frame_count != 0) {
      throw std::runtime_error("fixed Matroska lace is not divisible");
    }
    std::fill(sizes.begin(), sizes.end(), remaining / frame_count);
    return sizes;
  }
  std::size_t described = 0;
  if (lacing == 1) {
    for (std::size_t frame = 0; frame + 1 < frame_count; ++frame) {
      std::size_t size = 0;
      while (*payload < terminal) {
        const std::uint8_t part = bytes[(*payload)++];
        size += part;
        if (part != 255) {
          break;
        }
      }
      sizes[frame] = size;
      described += size;
    }
  } else {
    EbmlInteger first = read_ebml_size(bytes, extent, *payload);
    *payload += first.width;
    sizes[0] = static_cast<std::size_t>(first.value);
    described = sizes[0];
    for (std::size_t frame = 1; frame + 1 < frame_count; ++frame) {
      std::size_t width = 0;
      const std::int64_t delta = read_ebml_signed_lace(
          bytes, extent, *payload, &width);
      *payload += width;
      const std::int64_t next = static_cast<std::int64_t>(sizes[frame - 1]) + delta;
      if (next < 0) {
        throw std::runtime_error("negative Matroska EBML lace size");
      }
      sizes[frame] = static_cast<std::size_t>(next);
      described += sizes[frame];
    }
  }
  const std::size_t remaining = terminal - *payload;
  if (described > remaining) {
    throw std::runtime_error("Matroska lace sizes exceed block payload");
  }
  sizes.back() = remaining - described;
  return sizes;
}

void parse_block_payload(
    const std::uint8_t* bytes,
    std::size_t extent,
    const EbmlElement& block,
    std::int64_t cluster_timecode,
    bool simple,
    bool referenced,
    std::vector<PacketDescription>* packets) {
  std::size_t payload = block.payload;
  const EbmlInteger track = read_ebml_size(bytes, extent, payload);
  payload += track.width;
  if (payload + 3 > block.terminal) {
    throw std::runtime_error("Matroska block header is truncated");
  }
  const std::int16_t relative = static_cast<std::int16_t>(
      (static_cast<std::uint16_t>(bytes[payload]) << 8) |
      static_cast<std::uint16_t>(bytes[payload + 1]));
  payload += 2;
  const std::uint8_t flags = bytes[payload++];
  const std::vector<std::size_t> sizes = parse_lace_sizes(
      bytes, extent, &payload, block.terminal, flags);
  const bool keyframe = simple ? (flags & 0x80) != 0 : !referenced;
  for (std::size_t size : sizes) {
    packets->push_back(PacketDescription{
        static_cast<std::int64_t>(track.value),
        static_cast<std::int64_t>(payload),
        static_cast<std::int64_t>(size),
        cluster_timecode + relative,
        static_cast<std::uint8_t>((keyframe ? 1 : 0) | ((flags & 0x08) ? 2 : 0)),
    });
    payload += size;
  }
}

void parse_block_group(
    const std::uint8_t* bytes,
    std::size_t extent,
    const EbmlElement& group,
    std::int64_t cluster_timecode,
    std::vector<PacketDescription>* packets) {
  EbmlElement block{};
  bool has_block = false;
  bool referenced = false;
  std::size_t offset = group.payload;
  while (offset < group.terminal) {
    const EbmlElement child = read_ebml_element(bytes, extent, offset, group.terminal);
    if (child.id == kBlock) {
      block = child;
      has_block = true;
    } else if (child.id == kReferenceBlock) {
      referenced = true;
    }
    offset = child.terminal;
  }
  if (has_block) {
    parse_block_payload(
        bytes, extent, block, cluster_timecode, false, referenced, packets);
  }
}

void parse_cluster(
    const std::uint8_t* bytes,
    std::size_t extent,
    const EbmlElement& cluster,
    std::vector<PacketDescription>* packets) {
  std::int64_t timecode = 0;
  std::size_t offset = cluster.payload;
  while (offset < cluster.terminal) {
    const EbmlElement child = read_ebml_element(bytes, extent, offset, cluster.terminal);
    if (child.id == kClusterTimecode) {
      timecode = static_cast<std::int64_t>(
          read_unsigned_be(bytes + child.payload, child.size));
    } else if (child.id == kSimpleBlock) {
      parse_block_payload(bytes, extent, child, timecode, true, false, packets);
    } else if (child.id == kBlockGroup) {
      parse_block_group(bytes, extent, child, timecode, packets);
    }
    offset = child.terminal;
  }
}

VideoCodec codec_from_id(std::string_view codec_id) {
  if (codec_id == "V_MPEG4/ISO/AVC") {
    return VideoCodec::avc;
  }
  if (codec_id == "V_MPEGH/ISO/HEVC") {
    return VideoCodec::hevc;
  }
  throw std::runtime_error("unsupported Matroska video codec: " + std::string(codec_id));
}

std::int64_t nal_length_size(
    VideoCodec codec,
    const std::vector<std::uint8_t>& private_bytes) {
  const std::size_t offset = codec == VideoCodec::avc ? 4 : 21;
  if (private_bytes.size() <= offset) {
    throw std::runtime_error("truncated AVC/HEVC decoder configuration record");
  }
  return static_cast<std::int64_t>((private_bytes[offset] & 0x03) + 1);
}

}  // namespace

MatroskaVideoIndex index_matroska_video(const std::string& path) {
  const MappedFile file(path);
  std::vector<TrackDescription> tracks;
  std::vector<PacketDescription> packets;
  std::int64_t timecode_scale = 1'000'000;
  std::size_t offset = 0;
  EbmlElement segment{};
  bool found_segment = false;
  while (offset < file.size) {
    const EbmlElement element = read_ebml_element(
        file.bytes, file.size, offset, file.size);
    if (element.id == kSegment) {
      segment = element;
      found_segment = true;
      break;
    }
    offset = element.terminal;
  }
  if (!found_segment) {
    throw std::runtime_error("Matroska segment is missing");
  }
  offset = segment.payload;
  while (offset < segment.terminal) {
    const EbmlElement element = read_ebml_element(
        file.bytes, file.size, offset, segment.terminal);
    if (element.id == kInfo) {
      std::size_t child_offset = element.payload;
      while (child_offset < element.terminal) {
        const EbmlElement child = read_ebml_element(
            file.bytes, file.size, child_offset, element.terminal);
        if (child.id == kTimecodeScale) {
          timecode_scale = static_cast<std::int64_t>(read_unsigned_be(
              file.bytes + child.payload, child.size));
        }
        child_offset = child.terminal;
      }
    } else if (element.id == kTracks) {
      std::size_t child_offset = element.payload;
      while (child_offset < element.terminal) {
        const EbmlElement child = read_ebml_element(
            file.bytes, file.size, child_offset, element.terminal);
        if (child.id == kTrackEntry) {
          tracks.push_back(parse_track(file.bytes, file.size, child));
        }
        child_offset = child.terminal;
      }
    } else if (element.id == kCluster) {
      parse_cluster(file.bytes, file.size, element, &packets);
    }
    offset = element.terminal;
  }
  const auto track_iterator = std::find_if(
      tracks.begin(), tracks.end(), [](const TrackDescription& track) {
        return track.type == 1 &&
            (track.codec_id == "V_MPEG4/ISO/AVC" ||
             track.codec_id == "V_MPEGH/ISO/HEVC");
      });
  if (track_iterator == tracks.end()) {
    throw std::runtime_error("Matroska input has no supported video track");
  }
  const TrackDescription& track = *track_iterator;
  const VideoCodec codec = codec_from_id(track.codec_id);
  MatroskaVideoIndex output{
      codec,
      track.width,
      track.height,
      track.number,
      timecode_scale,
      nal_length_size(codec, track.codec_private),
      track.codec_private,
      {},
      {},
      {},
      {},
  };
  output.packet_offsets.reserve(packets.size());
  output.packet_sizes.reserve(packets.size());
  output.packet_timecodes.reserve(packets.size());
  output.packet_flags.reserve(packets.size());
  for (const PacketDescription& packet : packets) {
    if (packet.track != track.number) {
      continue;
    }
    output.packet_offsets.push_back(packet.offset);
    output.packet_sizes.push_back(packet.size);
    output.packet_timecodes.push_back(packet.timecode);
    output.packet_flags.push_back(packet.flags);
  }
  return output;
}

}  // namespace attn_demo::video
