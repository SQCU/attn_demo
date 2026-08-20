#pragma once

#include <cstdint>

namespace attn_demo::video {

struct AvcIntraReferenceSamples {
  int top[16];
  int left[16];
  int corner;
  bool top_available;
  bool left_available;
  bool corner_available;
};

__device__ inline int avc_clip_sample(int value) {
  return value < 0 ? 0 : (value > 255 ? 255 : value);
}

__device__ inline int avc_floor_divide(int value, int divisor) {
  return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

__device__ inline int avc_half_average(int first, int second) {
  return (first + second + 1) >> 1;
}

__device__ inline int avc_quarter_filter(int first, int middle, int last) {
  return (first + 2 * middle + last + 2) >> 2;
}

__device__ inline int avc_directional_intra_sample(
    const AvcIntraReferenceSamples& reference,
    int mode,
    int size,
    int x,
    int y) {
  if (mode == 0) return reference.top[x];
  if (mode == 1) return reference.left[y];
  if (mode == 2) {
    int total = 0;
    if (reference.top_available) {
      for (int item = 0; item < size; ++item) total += reference.top[item];
    }
    if (reference.left_available) {
      for (int item = 0; item < size; ++item) total += reference.left[item];
    }
    if (reference.top_available && reference.left_available) {
      return (total + size) / (2 * size);
    }
    if (reference.top_available || reference.left_available) {
      return (total + size / 2) / size;
    }
    return 128;
  }
  if (mode == 3) {
    const int diagonal = x + y;
    return diagonal == 2 * size - 2
        ? (reference.top[2 * size - 2] +
           3 * reference.top[2 * size - 1] + 2) >> 2
        : avc_quarter_filter(
              reference.top[diagonal],reference.top[diagonal + 1],
              reference.top[diagonal + 2]);
  }
  if (mode == 4) {
    if (x > y) {
      const int distance = x - y;
      const int first = distance == 1
          ? reference.corner : reference.top[distance - 2];
      const int middle = distance == 1
          ? reference.top[0] : reference.top[distance - 1];
      return avc_quarter_filter(first,middle,reference.top[distance]);
    }
    if (x < y) {
      const int distance = y - x;
      const int first = distance == 1
          ? reference.corner : reference.left[distance - 2];
      const int middle = distance == 1
          ? reference.left[0] : reference.left[distance - 1];
      return avc_quarter_filter(first,middle,reference.left[distance]);
    }
    return avc_quarter_filter(
        reference.top[0],reference.corner,reference.left[0]);
  }
  if (mode == 5) {
    const int z = 2 * x - y;
    if (z >= 0 && (z & 1) == 0) {
      const int right = x - (y >> 1);
      const int left = right - 1;
      return avc_half_average(
          left < 0 ? reference.corner : reference.top[left],
          reference.top[right]);
    }
    if (z > 0) {
      const int right = x - (y >> 1);
      const int middle = right - 1;
      const int left = middle - 1;
      return avc_quarter_filter(
          left < 0 ? reference.corner : reference.top[left],
          middle < 0 ? reference.corner : reference.top[middle],
          reference.top[right]);
    }
    if (z == -1) {
      return avc_quarter_filter(
          reference.left[0],reference.corner,reference.top[0]);
    }
    const int distance = y - 2 * x;
    return avc_quarter_filter(
        reference.left[distance - 1],reference.left[distance - 2],
        distance == 2 ? reference.corner : reference.left[distance - 3]);
  }
  if (mode == 6) {
    const int z = 2 * y - x;
    if (z >= 0 && (z & 1) == 0) {
      const int bottom = y - (x >> 1);
      const int top = bottom - 1;
      return avc_half_average(
          top < 0 ? reference.corner : reference.left[top],
          reference.left[bottom]);
    }
    if (z > 0) {
      const int bottom = y - (x >> 1);
      const int middle = bottom - 1;
      const int top = middle - 1;
      return avc_quarter_filter(
          top < 0 ? reference.corner : reference.left[top],
          middle < 0 ? reference.corner : reference.left[middle],
          reference.left[bottom]);
    }
    if (z == -1) {
      return avc_quarter_filter(
          reference.left[0],reference.corner,reference.top[0]);
    }
    const int distance = x - 2 * y;
    return avc_quarter_filter(
        reference.top[distance - 1],reference.top[distance - 2],
        distance == 2 ? reference.corner : reference.top[distance - 3]);
  }
  if (mode == 7) {
    const int offset = y >> 1;
    return (y & 1) == 0
        ? avc_half_average(reference.top[x + offset],
                           reference.top[x + offset + 1])
        : avc_quarter_filter(reference.top[x + offset],
                             reference.top[x + offset + 1],
                             reference.top[x + offset + 2]);
  }
  const int z = x + 2 * y;
  if (z <= 2 * size - 4 && (z & 1) == 0) {
    const int offset = y + (x >> 1);
    return avc_half_average(reference.left[offset],reference.left[offset + 1]);
  }
  if (z <= 2 * size - 5) {
    const int offset = y + (x >> 1);
    return avc_quarter_filter(
        reference.left[offset],reference.left[offset + 1],
        reference.left[offset + 2]);
  }
  if (z == 2 * size - 3) {
    return (reference.left[size - 2] +
            3 * reference.left[size - 1] + 2) >> 2;
  }
  return reference.left[size - 1];
}

__device__ inline AvcIntraReferenceSamples avc_filter_intra8_references(
    const AvcIntraReferenceSamples& input) {
  AvcIntraReferenceSamples output = input;
  if (input.top_available) {
    output.top[0] = input.corner_available
        ? avc_quarter_filter(input.corner,input.top[0],input.top[1])
        : (3 * input.top[0] + input.top[1] + 2) >> 2;
    for (int item = 1; item < 15; ++item) {
      output.top[item] = avc_quarter_filter(
          input.top[item - 1],input.top[item],input.top[item + 1]);
    }
    output.top[15] = (input.top[14] + 3 * input.top[15] + 2) >> 2;
  }
  if (input.left_available) {
    output.left[0] = input.corner_available
        ? avc_quarter_filter(input.corner,input.left[0],input.left[1])
        : (3 * input.left[0] + input.left[1] + 2) >> 2;
    for (int item = 1; item < 7; ++item) {
      output.left[item] = avc_quarter_filter(
          input.left[item - 1],input.left[item],input.left[item + 1]);
    }
    output.left[7] = (input.left[6] + 3 * input.left[7] + 2) >> 2;
  }
  if (input.corner_available) {
    if (input.top_available && input.left_available) {
      output.corner = avc_quarter_filter(
          input.top[0],input.corner,input.left[0]);
    } else if (input.top_available) {
      output.corner = (3 * input.corner + input.top[0] + 2) >> 2;
    } else if (input.left_available) {
      output.corner = (3 * input.corner + input.left[0] + 2) >> 2;
    }
  }
  return output;
}

__device__ inline int avc_intra16_sample(
    const AvcIntraReferenceSamples& reference,
    int mode,
    int x,
    int y) {
  if (mode < 3) {
    return avc_directional_intra_sample(reference,mode,16,x,y);
  }
  int horizontal = 0;
  int vertical = 0;
  for (int item = 0; item < 8; ++item) {
    const int opposite = 6 - item;
    horizontal += (item + 1) * (
        reference.top[8 + item] -
        (opposite < 0 ? reference.corner : reference.top[opposite]));
    vertical += (item + 1) * (
        reference.left[8 + item] -
        (opposite < 0 ? reference.corner : reference.left[opposite]));
  }
  const int a = 16 * (reference.left[15] + reference.top[15]);
  const int b = (5 * horizontal + 32) >> 6;
  const int c = (5 * vertical + 32) >> 6;
  return avc_clip_sample((a + b * (x - 7) + c * (y - 7) + 16) >> 5);
}

__device__ inline int avc_intra_chroma_sample(
    const AvcIntraReferenceSamples& reference,
    int mode,
    int x,
    int y) {
  if (mode == 1) return reference.left[y];
  if (mode == 2) return reference.top[x];
  if (mode == 3) {
    int horizontal = 0;
    int vertical = 0;
    for (int item = 0; item < 4; ++item) {
      const int opposite = 2 - item;
      horizontal += (item + 1) * (
          reference.top[4 + item] -
          (opposite < 0 ? reference.corner : reference.top[opposite]));
      vertical += (item + 1) * (
          reference.left[4 + item] -
          (opposite < 0 ? reference.corner : reference.left[opposite]));
    }
    const int a = 16 * (reference.left[7] + reference.top[7]);
    const int b = (34 * horizontal + 32) >> 6;
    const int c = (34 * vertical + 32) >> 6;
    return avc_clip_sample((a + b * (x - 3) + c * (y - 3) + 16) >> 5);
  }
  const int block_x = x & ~3;
  const int block_y = y & ~3;
  int top_sum = 0;
  int left_sum = 0;
  for (int item = 0; item < 4; ++item) {
    top_sum += reference.top[block_x + item];
    left_sum += reference.left[block_y + item];
  }
  if ((block_x == 0 && block_y == 0) || (block_x != 0 && block_y != 0)) {
    if (reference.top_available && reference.left_available) {
      return (top_sum + left_sum + 4) >> 3;
    }
    if (reference.top_available) return (top_sum + 2) >> 2;
    if (reference.left_available) return (left_sum + 2) >> 2;
    return 128;
  }
  if (block_y == 0) {
    if (reference.top_available) return (top_sum + 2) >> 2;
    if (reference.left_available) return (left_sum + 2) >> 2;
    return 128;
  }
  if (reference.left_available) return (left_sum + 2) >> 2;
  if (reference.top_available) return (top_sum + 2) >> 2;
  return 128;
}

template <typename Fetch>
__device__ inline int avc_luma_half_horizontal(
    const Fetch& fetch,
    int x,
    int y) {
  const int value = fetch(x - 2,y) - 5 * fetch(x - 1,y) +
      20 * fetch(x,y) + 20 * fetch(x + 1,y) -
      5 * fetch(x + 2,y) + fetch(x + 3,y);
  return avc_clip_sample((value + 16) >> 5);
}

template <typename Fetch>
__device__ inline int avc_luma_half_vertical(
    const Fetch& fetch,
    int x,
    int y) {
  const int value = fetch(x,y - 2) - 5 * fetch(x,y - 1) +
      20 * fetch(x,y) + 20 * fetch(x,y + 1) -
      5 * fetch(x,y + 2) + fetch(x,y + 3);
  return avc_clip_sample((value + 16) >> 5);
}

template <typename Fetch>
__device__ inline int avc_luma_half_diagonal(
    const Fetch& fetch,
    int x,
    int y) {
  int vertical[6];
  for (int column = 0; column < 6; ++column) {
    const int location = x + column - 2;
    vertical[column] = fetch(location,y - 2) -
        5 * fetch(location,y - 1) + 20 * fetch(location,y) +
        20 * fetch(location,y + 1) - 5 * fetch(location,y + 2) +
        fetch(location,y + 3);
  }
  const int value = vertical[0] - 5 * vertical[1] +
      20 * vertical[2] + 20 * vertical[3] -
      5 * vertical[4] + vertical[5];
  return avc_clip_sample((value + 512) >> 10);
}

template <typename Fetch>
__device__ inline int avc_luma_interpolate(
    const Fetch& fetch,
    int x,
    int y,
    int fraction_x,
    int fraction_y) {
  const int integer = fetch(x,y);
  if (fraction_x == 0 && fraction_y == 0) return integer;
  if (fraction_y == 0) {
    const int horizontal = avc_luma_half_horizontal(fetch,x,y);
    if (fraction_x == 2) return horizontal;
    return avc_half_average(
        fraction_x == 1 ? integer : fetch(x + 1,y),horizontal);
  }
  if (fraction_x == 0) {
    const int vertical = avc_luma_half_vertical(fetch,x,y);
    if (fraction_y == 2) return vertical;
    return avc_half_average(
        fraction_y == 1 ? integer : fetch(x,y + 1),vertical);
  }
  const int diagonal = avc_luma_half_diagonal(fetch,x,y);
  if (fraction_x == 2) {
    const int horizontal = avc_luma_half_horizontal(fetch,x,y);
    const int horizontal_below = avc_luma_half_horizontal(fetch,x,y + 1);
    return avc_half_average(
        diagonal,fraction_y == 1 ? horizontal : horizontal_below);
  }
  if (fraction_y == 2) {
    const int vertical = avc_luma_half_vertical(fetch,x,y);
    const int vertical_right = avc_luma_half_vertical(fetch,x + 1,y);
    return avc_half_average(
        diagonal,fraction_x == 1 ? vertical : vertical_right);
  }
  if (fraction_x == 1 && fraction_y == 1) {
    return avc_half_average(
        avc_luma_half_horizontal(fetch,x,y),
        avc_luma_half_vertical(fetch,x,y));
  }
  if (fraction_x == 3 && fraction_y == 1) {
    return avc_half_average(
        avc_luma_half_horizontal(fetch,x,y),
        avc_luma_half_vertical(fetch,x + 1,y));
  }
  if (fraction_x == 1 && fraction_y == 3) {
    return avc_half_average(
        avc_luma_half_vertical(fetch,x,y),
        avc_luma_half_horizontal(fetch,x,y + 1));
  }
  return avc_half_average(
      avc_luma_half_vertical(fetch,x + 1,y),
      avc_luma_half_horizontal(fetch,x,y + 1));
}

template <typename Fetch>
__device__ inline int avc_chroma_interpolate(
    const Fetch& fetch,
    int x,
    int y,
    int fraction_x,
    int fraction_y) {
  return ((8 - fraction_x) * (8 - fraction_y) * fetch(x,y) +
          fraction_x * (8 - fraction_y) * fetch(x + 1,y) +
          (8 - fraction_x) * fraction_y * fetch(x,y + 1) +
          fraction_x * fraction_y * fetch(x + 1,y + 1) + 32) >> 6;
}

__device__ inline int avc_weight_prediction(
    int first,
    int second,
    bool use_first,
    bool use_second,
    int denominator,
    int first_weight,
    int second_weight,
    int first_offset,
    int second_offset) {
  if (use_first && !use_second) {
    const int rounded = denominator == 0
        ? first * first_weight
        : (first * first_weight + (1 << (denominator - 1))) >> denominator;
    return avc_clip_sample(rounded + first_offset);
  }
  if (!use_first && use_second) {
    const int rounded = denominator == 0
        ? second * second_weight
        : (second * second_weight + (1 << (denominator - 1))) >> denominator;
    return avc_clip_sample(rounded + second_offset);
  }
  return avc_clip_sample(
      ((first * first_weight + second * second_weight +
        (1 << denominator)) >> (denominator + 1)) +
      ((first_offset + second_offset + 1) >> 1));
}

__device__ inline void avc_implicit_biprediction_weights(
    int current_poc,
    int first_poc,
    int second_poc,
    bool first_long_term,
    bool second_long_term,
    int* first_weight,
    int* second_weight) {
  *first_weight = 32;
  *second_weight = 32;
  if (first_long_term || second_long_term) return;
  int temporal_distance = second_poc - first_poc;
  temporal_distance = temporal_distance < -128
      ? -128 : (temporal_distance > 127 ? 127 : temporal_distance);
  if (temporal_distance == 0) return;
  int temporal_position = current_poc - first_poc;
  temporal_position = temporal_position < -128
      ? -128 : (temporal_position > 127 ? 127 : temporal_position);
  const int reciprocal =
      (16384 + (temporal_distance < 0
          ? -temporal_distance : temporal_distance) / 2) /
      temporal_distance;
  int scale = (temporal_position * reciprocal + 32) >> 6;
  scale = scale < -1024 ? -1024 : (scale > 1023 ? 1023 : scale);
  if (scale < -64 || scale > 128) return;
  *second_weight = scale >> 2;
  *first_weight = 64 - *second_weight;
}

}  // namespace attn_demo::video
