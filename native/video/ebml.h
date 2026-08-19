#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace attn_demo::video {

struct EbmlInteger {
  std::uint64_t value;
  std::size_t width;
  bool unknown;
};

inline std::size_t ebml_integer_width(std::uint8_t first) {
  if (first == 0) {
    throw std::runtime_error("invalid zero EBML integer prefix");
  }
  std::size_t width = 1;
  std::uint8_t marker = 0x80;
  while ((first & marker) == 0) {
    marker >>= 1;
    ++width;
  }
  return width;
}

inline EbmlInteger read_ebml_size(
    const std::uint8_t* bytes,
    std::size_t extent,
    std::size_t offset) {
  if (offset >= extent) {
    throw std::runtime_error("EBML size extends past input");
  }
  const std::size_t width = ebml_integer_width(bytes[offset]);
  if (width > 8 || offset + width > extent) {
    throw std::runtime_error("invalid EBML size width");
  }
  const std::uint8_t marker = static_cast<std::uint8_t>(0x80u >> (width - 1));
  std::uint64_t value = bytes[offset] & static_cast<std::uint8_t>(marker - 1);
  for (std::size_t index = 1; index < width; ++index) {
    value = (value << 8) | bytes[offset + index];
  }
  const std::uint64_t unknown_value = width == 8
      ? (std::numeric_limits<std::uint64_t>::max() >> 8)
      : ((std::uint64_t{1} << (7 * width)) - 1);
  return EbmlInteger{value, width, value == unknown_value};
}

inline EbmlInteger read_ebml_id(
    const std::uint8_t* bytes,
    std::size_t extent,
    std::size_t offset) {
  if (offset >= extent) {
    throw std::runtime_error("EBML id extends past input");
  }
  const std::size_t width = ebml_integer_width(bytes[offset]);
  if (width > 4 || offset + width > extent) {
    throw std::runtime_error("invalid EBML id width");
  }
  std::uint64_t value = 0;
  for (std::size_t index = 0; index < width; ++index) {
    value = (value << 8) | bytes[offset + index];
  }
  return EbmlInteger{value, width, false};
}

inline std::int64_t read_ebml_signed_lace(
    const std::uint8_t* bytes,
    std::size_t extent,
    std::size_t offset,
    std::size_t* width) {
  const EbmlInteger encoded = read_ebml_size(bytes, extent, offset);
  *width = encoded.width;
  const unsigned bits = static_cast<unsigned>(7 * encoded.width);
  const std::int64_t bias = (std::int64_t{1} << (bits - 1)) - 1;
  return static_cast<std::int64_t>(encoded.value) - bias;
}

inline std::uint64_t read_unsigned_be(
    const std::uint8_t* bytes,
    std::size_t size) {
  if (size > 8) {
    throw std::runtime_error("EBML unsigned integer is wider than uint64");
  }
  std::uint64_t value = 0;
  for (std::size_t index = 0; index < size; ++index) {
    value = (value << 8) | bytes[index];
  }
  return value;
}

struct EbmlElement {
  std::uint64_t id;
  std::size_t payload;
  std::size_t size;
  std::size_t terminal;
};

inline EbmlElement read_ebml_element(
    const std::uint8_t* bytes,
    std::size_t extent,
    std::size_t offset,
    std::size_t parent_terminal) {
  const EbmlInteger id = read_ebml_id(bytes, extent, offset);
  const EbmlInteger size = read_ebml_size(bytes, extent, offset + id.width);
  const std::size_t payload = offset + id.width + size.width;
  const std::size_t terminal = size.unknown
      ? parent_terminal
      : payload + static_cast<std::size_t>(size.value);
  if (payload > parent_terminal || terminal > parent_terminal || terminal > extent) {
    throw std::runtime_error("EBML element exceeds its parent");
  }
  return EbmlElement{id.value, payload, terminal - payload, terminal};
}

}  // namespace attn_demo::video
