#pragma once

#include <cstdint>

namespace attn_demo::video {

// A sample task key is the compiled product of two independent orders:
// demand identity supplies parallel width; codec rank supplies the causal
// order within that demand.  The carrier is ordinary tensor data and remains
// sortable by one device radix operation.
constexpr int kAvcSampleScheduleRankBits = 48;
constexpr std::int64_t kAvcSampleScheduleDemandCapacity =
    std::int64_t{1} << (63 - kAvcSampleScheduleRankBits);
constexpr std::uint64_t kAvcSampleScheduleRankMask =
    (std::uint64_t{1} << kAvcSampleScheduleRankBits) - 1;

__host__ __device__ inline std::int64_t avc_sample_schedule_key(
    std::int64_t demand,
    std::int64_t rank) {
  return static_cast<std::int64_t>(
      (static_cast<std::uint64_t>(demand) <<
       kAvcSampleScheduleRankBits) |
      static_cast<std::uint64_t>(rank));
}

__host__ __device__ inline std::int64_t avc_sample_schedule_demand(
    std::int64_t key) {
  return static_cast<std::int64_t>(
      static_cast<std::uint64_t>(key) >> kAvcSampleScheduleRankBits);
}

__host__ __device__ inline std::int64_t avc_sample_schedule_rank(
    std::int64_t key) {
  return static_cast<std::int64_t>(
      static_cast<std::uint64_t>(key) & kAvcSampleScheduleRankMask);
}

}  // namespace attn_demo::video
