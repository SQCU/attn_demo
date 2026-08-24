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

__device__ inline std::int64_t avc_sparse_demand_insert(
    std::int64_t key,
    std::int64_t* hash_keys,
    std::int64_t* hash_rows,
    std::int64_t hash_capacity,
    std::int64_t* unique_keys,
    std::int64_t* unique_program_rows,
    std::int64_t* unique_count,
    std::int64_t unique_capacity,
    std::int64_t* inserted_count,
    std::int32_t* status,
    bool* inserted = nullptr) {
  if (inserted != nullptr) *inserted = false;
  const std::uint64_t mask = static_cast<std::uint64_t>(hash_capacity - 1);
  std::uint64_t slot =
      avc_sparse_demand_hash(static_cast<std::uint64_t>(key)) & mask;
  for (std::int64_t probe = 0; probe < hash_capacity; ++probe) {
    std::int64_t prior_key =
        *reinterpret_cast<volatile std::int64_t*>(hash_keys + slot);
    if (prior_key == kAvcSparseDemandEmptyKey) {
      const std::int64_t count = static_cast<std::int64_t>(atomicAdd(
          reinterpret_cast<unsigned long long*>(unique_count),0ull));
      if (count >= unique_capacity) {
        atomicExch(status,2);
        return -1;
      }
      const auto prior = atomicCAS(
          reinterpret_cast<unsigned long long*>(hash_keys + slot),
          static_cast<unsigned long long>(kAvcSparseDemandEmptyKey),
          static_cast<unsigned long long>(key));
      prior_key = static_cast<std::int64_t>(prior);
    }
    if (prior_key == kAvcSparseDemandEmptyKey) {
      const std::int64_t row = atomicAdd(
          reinterpret_cast<unsigned long long*>(unique_count),1ull);
      if (row >= unique_capacity) {
        atomicExch(status,2);
        hash_rows[slot] = -2;
        return -1;
      }
      unique_keys[row] = key;
      if (unique_program_rows != nullptr) unique_program_rows[row] = -1;
      if (inserted_count != nullptr) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(inserted_count),1ull);
      }
      if (inserted != nullptr) *inserted = true;
      __threadfence();
      hash_rows[slot] = row;
      return row;
    }
    if (prior_key == key) {
      std::int64_t row;
      do {
        row = *reinterpret_cast<volatile std::int64_t*>(hash_rows + slot);
      } while (row == -1);
      return row >= 0 ? row : -1;
    }
    slot = (slot + 1) & mask;
  }
  atomicExch(status,3);
  return -1;
}

}  // namespace attn_demo::video
