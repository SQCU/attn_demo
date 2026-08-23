#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace attn_demo::video {

// Physical storage for a compiled transition program.  Logical liveness is
// owned by the three device counters, never by the tensor extents.
struct DeviceTransitionQueue {
  std::int64_t* rows;
  unsigned long long* sequence;
  unsigned long long* head;
  unsigned long long* tail;
  unsigned long long* outstanding;
  std::int64_t capacity;
  std::uint8_t* complete;
  std::int32_t* status;
};

struct DeviceTransitionInitialCount {
  const std::int64_t* device_value;
  std::int64_t immediate_value;
  std::int64_t multiplier = 1;

  __device__ inline std::int64_t load() const {
    const std::int64_t value =
        device_value == nullptr ? immediate_value : *device_value;
    return value * multiplier;
  }
};

__device__ inline unsigned long long device_transition_load(
    const unsigned long long* value) {
  return atomicAdd(
      const_cast<unsigned long long*>(value),
      static_cast<unsigned long long>(0));
}

__device__ inline void device_transition_enqueue(
    DeviceTransitionQueue queue,
    std::int64_t row) {
  // The currently executing transition remains outstanding until after this
  // call.  Publish successor ownership before its slot so no consumer can
  // observe a false zero while another producer is between reservation and
  // publication.
  atomicAdd(queue.outstanding, 1ull);
  const unsigned long long position = atomicAdd(queue.tail, 1ull);
  const unsigned long long slot =
      position % static_cast<unsigned long long>(queue.capacity);
  while (device_transition_load(queue.sequence + slot) != position) {
    __nanosleep(64);
  }
  queue.rows[slot] = row;
  __threadfence();
  atomicExch(queue.sequence + slot, position + 1ull);
}

__device__ inline bool device_transition_dequeue(
    DeviceTransitionQueue queue,
    std::int64_t* row) {
  while (device_transition_load(queue.outstanding) != 0ull) {
    unsigned long long position = device_transition_load(queue.head);
    const unsigned long long terminal = device_transition_load(queue.tail);
    if (position >= terminal) {
      __nanosleep(64);
      continue;
    }
    if (atomicCAS(queue.head, position, position + 1ull) != position) {
      continue;
    }
    const unsigned long long slot =
        position % static_cast<unsigned long long>(queue.capacity);
    while (device_transition_load(queue.sequence + slot) != position + 1ull) {
      __nanosleep(64);
    }
    *row = queue.rows[slot];
    __threadfence();
    atomicExch(
        queue.sequence + slot,
        position + static_cast<unsigned long long>(queue.capacity));
    return true;
  }
  return false;
}

__device__ inline void device_transition_retire(
    DeviceTransitionQueue queue) {
  if (atomicAdd(queue.outstanding, ~0ull) == 1ull) {
    *queue.complete = 1;
  }
}

template <typename Program>
__global__ void initialize_device_transition_queue_kernel(
    Program program,
    DeviceTransitionQueue queue,
    DeviceTransitionInitialCount initial_count) {
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t requested_count = initial_count.load();
  const std::int64_t count = requested_count < queue.capacity
      ? requested_count
      : queue.capacity;
  for (std::int64_t slot = thread; slot < queue.capacity; slot += stride) {
    queue.sequence[slot] = static_cast<unsigned long long>(slot);
    if (slot < count) {
      queue.rows[slot] = program.initial_row(slot);
      queue.sequence[slot] = static_cast<unsigned long long>(slot + 1);
      program.initialize(slot);
    }
  }
  if (thread == 0) {
    program.initialize_control();
    *queue.head = 0;
    *queue.tail = static_cast<unsigned long long>(count);
    *queue.outstanding = static_cast<unsigned long long>(count);
    *queue.complete = count == 0 ? 1 : 0;
  }
}

template <typename Program>
__global__ void execute_device_transition_program_kernel(
    Program program,
    DeviceTransitionQueue queue) {
  if constexpr (Program::kCohortThreads == 1) {
    std::int64_t row = -1;
    while (device_transition_dequeue(queue, &row)) {
      while (program(row, queue)) {}
      device_transition_retire(queue);
    }
  } else if constexpr (Program::kCohortThreads == 32) {
    constexpr int kCohorts = Program::kThreads / Program::kCohortThreads;
    __shared__ std::int64_t cohort_rows[kCohorts];
    __shared__ std::uint8_t cohort_live[kCohorts];
    const int cohort = threadIdx.x / Program::kCohortThreads;
    const int lane = threadIdx.x % Program::kCohortThreads;
    while (true) {
      if (lane == 0) {
        cohort_live[cohort] =
            device_transition_dequeue(queue,cohort_rows + cohort) ? 1 : 0;
      }
      __syncwarp();
      if (cohort_live[cohort] == 0) return;
      program(cohort_rows[cohort],queue);
      __syncwarp();
      if (lane == 0) device_transition_retire(queue);
      __syncwarp();
    }
  } else {
    static_assert(Program::kCohortThreads == Program::kThreads);
    __shared__ std::int64_t cohort_row;
    __shared__ std::uint8_t cohort_live;
    while (true) {
      if (threadIdx.x == 0) {
        cohort_live = device_transition_dequeue(queue, &cohort_row) ? 1 : 0;
      }
      __syncthreads();
      if (cohort_live == 0) return;
      program(cohort_row, queue);
      __syncthreads();
      if (threadIdx.x == 0) device_transition_retire(queue);
      __syncthreads();
    }
  }
}

template <typename Program>
inline void launch_device_transition_program(
    Program program,
    DeviceTransitionQueue queue,
    DeviceTransitionInitialCount initial_count,
    int worker_blocks,
    cudaStream_t stream) {
  constexpr int kThreads = Program::kThreads;
  const int initialization_blocks = static_cast<int>(
      (queue.capacity + kThreads - 1) / kThreads);
  initialize_device_transition_queue_kernel<<<
      initialization_blocks, kThreads, 0, stream>>>(
          program, queue, initial_count);
  execute_device_transition_program_kernel<<<
      worker_blocks, kThreads, 0, stream>>>(program, queue);
}

template <typename Program>
inline int device_transition_compiled_worker_blocks(int device) {
  int blocks_per_multiprocessor = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_multiprocessor,
      execute_device_transition_program_kernel<Program>,
      Program::kThreads,0);
  cudaDeviceProp properties{};
  cudaGetDeviceProperties(&properties,device);
  return blocks_per_multiprocessor * properties.multiProcessorCount;
}

template <typename Program>
inline void launch_device_transition_program(
    Program program,
    DeviceTransitionQueue queue,
    const std::int64_t* initial_count,
    int worker_blocks,
    cudaStream_t stream) {
  launch_device_transition_program(
      program,queue,DeviceTransitionInitialCount{initial_count,0},
      worker_blocks,stream);
}

template <typename Program>
inline void launch_device_transition_program(
    Program program,
    DeviceTransitionQueue queue,
    std::int64_t initial_count,
    int worker_blocks,
    cudaStream_t stream) {
  launch_device_transition_program(
      program,queue,DeviceTransitionInitialCount{nullptr,initial_count},
      worker_blocks,stream);
}

}  // namespace attn_demo::video
