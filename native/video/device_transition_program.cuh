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

__device__ inline unsigned long long device_transition_load(
    const unsigned long long* value) {
  return atomicAdd(
      const_cast<unsigned long long*>(value),
      static_cast<unsigned long long>(0));
}

__device__ inline void device_transition_enqueue(
    DeviceTransitionQueue queue,
    std::int64_t row) {
  const unsigned long long position = atomicAdd(queue.tail, 1ull);
  const unsigned long long slot =
      position % static_cast<unsigned long long>(queue.capacity);
  // The currently executing transition remains outstanding until after this
  // call.  Publish successor ownership before its slot so no consumer can
  // observe a false zero while another producer is between reservation and
  // publication.
  atomicAdd(queue.outstanding, 1ull);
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
  if (atomicSub(queue.outstanding, 1ull) == 1ull) {
    *queue.complete = 1;
  }
}

template <typename Program>
__global__ void initialize_device_transition_queue_kernel(
    Program program,
    DeviceTransitionQueue queue,
    const std::int64_t* initial_count) {
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t count = *initial_count;
  for (std::int64_t slot = thread; slot < queue.capacity; slot += stride) {
    queue.sequence[slot] = static_cast<unsigned long long>(slot);
    if (slot < count) {
      queue.rows[slot] = slot;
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
  std::int64_t row = -1;
  while (device_transition_dequeue(queue, &row)) {
    program(row, queue);
    device_transition_retire(queue);
  }
}

template <typename Program>
inline void launch_device_transition_program(
    Program program,
    DeviceTransitionQueue queue,
    const std::int64_t* initial_count,
    cudaStream_t stream) {
  constexpr int kThreads = 256;
  constexpr int kWorkerBlocks = Program::kWorkerBlocks;
  const int initialization_blocks = static_cast<int>(
      (queue.capacity + kThreads - 1) / kThreads);
  initialize_device_transition_queue_kernel<<<
      initialization_blocks, kThreads, 0, stream>>>(
          program, queue, initial_count);
  execute_device_transition_program_kernel<<<
      kWorkerBlocks, kThreads, 0, stream>>>(program, queue);
}

}  // namespace attn_demo::video
