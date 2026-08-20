#pragma once

#include <cstdint>

namespace attn_demo::video {

inline constexpr std::int64_t kAvcSparseDemandEmptyKey = -1;

__device__ inline std::uint64_t avc_sparse_demand_hash(std::uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ull;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebull;
  return value ^ (value >> 31);
}

__device__ inline std::int64_t avc_sparse_demand_find(
    std::int64_t key,
    const std::int64_t* hash_keys,
    const std::int64_t* hash_rows,
    std::int64_t hash_capacity) {
  const std::uint64_t mask = static_cast<std::uint64_t>(hash_capacity - 1);
  std::uint64_t slot =
      avc_sparse_demand_hash(static_cast<std::uint64_t>(key)) & mask;
  for (std::int64_t probe = 0; probe < hash_capacity; ++probe) {
    const std::int64_t stored = hash_keys[slot];
    if (stored == key) return hash_rows[slot];
    if (stored == kAvcSparseDemandEmptyKey) return -1;
    slot = (slot + 1) & mask;
  }
  return -1;
}

}  // namespace attn_demo::video
