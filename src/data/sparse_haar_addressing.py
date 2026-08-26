"""Device functionals for sparse Morton-brick coefficient addresses."""

import triton
import triton.language as tl


@triton.jit
def mix_sparse_coefficient_key(document, scale, ordinal):
    value = (
        document.to(tl.uint64) * 0x9E3779B185EBCA87
        ^ scale.to(tl.uint64) * 0xC2B2AE3D27D4EB4F
        ^ ordinal.to(tl.uint64)
    )
    value ^= value >> 30
    value *= 0xBF58476D1CE4E5B9
    value ^= value >> 27
    value *= 0x94D049BB133111EB
    return value ^ (value >> 31)


@triton.jit
def find_or_insert_sparse_coefficient_key(
    document_ids,
    scale_ids,
    ordinals,
    document,
    scale,
    ordinal,
    active,
    capacity,
):
    empty = tl.full(document.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    claimed = tl.full(document.shape, -0x8000000000000000, tl.int64)
    slot = (
        mix_sparse_coefficient_key(document, scale, ordinal)
        % capacity.to(tl.uint64)
    ).to(tl.int64)
    probes = tl.zeros(document.shape, tl.int64)
    matched = tl.zeros(document.shape, tl.int1)
    created = tl.zeros(document.shape, tl.int1)
    searching = active
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        pointer = document_ids + slot
        prior = tl.atomic_cas(
            tl.where(searching, pointer, document_ids),
            tl.where(searching, empty, tl.full(empty.shape, -1, tl.int64)),
            claimed,
        )
        new = searching & (prior == empty)
        tl.store(scale_ids + slot, scale, mask=new)
        tl.store(ordinals + slot, ordinal, mask=new)
        tl.atomic_xchg(pointer, document, mask=new)
        pending = searching & (prior == claimed)
        existing = searching & (prior == document)
        same = existing & (
            (tl.load(scale_ids + slot, mask=existing, other=-1) == scale)
            & (tl.load(ordinals + slot, mask=existing, other=-1) == ordinal)
        )
        accepted = new | same
        matched |= accepted
        created |= new
        collision = searching & ~accepted & ~pending
        probes += collision.to(tl.int64)
        slot = tl.where(collision, (slot + 1) % capacity, slot)
        searching = active & ~matched & (probes < capacity)
    return slot, matched, created


@triton.jit
def compact_rectangular_morton_coordinates(
    rank, height, width, bit_count
):
    """Map one compact rectangular Morton rank to its coordinate."""

    remaining = rank
    row = tl.zeros(rank.shape, tl.int64)
    column = tl.zeros(rank.shape, tl.int64)
    local_height = height
    local_width = width
    bit = bit_count - 1
    while bit >= 0:
        half = 1 << bit
        upper = tl.minimum(tl.maximum(local_height, 0), half)
        lower = tl.minimum(tl.maximum(local_height - half, 0), half)
        left = tl.minimum(tl.maximum(local_width, 0), half)
        right = tl.minimum(tl.maximum(local_width - half, 0), half)
        first_size = upper * left
        second_size = upper * right
        third_size = lower * left
        after_first = remaining >= first_size
        remaining -= tl.where(after_first, first_size, 0)
        after_second = after_first & (remaining >= second_size)
        remaining -= tl.where(after_second, second_size, 0)
        after_third = after_second & (remaining >= third_size)
        remaining -= tl.where(after_third, third_size, 0)
        child = (
            after_first.to(tl.int64)
            + after_second.to(tl.int64)
            + after_third.to(tl.int64)
        )
        down = child >= 2
        rightward = (child & 1) != 0
        row += down.to(tl.int64) * half
        column += rightward.to(tl.int64) * half
        local_height = tl.where(
            down, local_height - half, tl.minimum(local_height, half)
        )
        local_width = tl.where(
            rightward, local_width - half, tl.minimum(local_width, half)
        )
        bit -= 1
    return row, column


@triton.jit
def compact_rectangular_morton_rank(row, column, height, width, bit_count):
    """Invert one rectangular compact-Morton coordinate without traversal."""

    rank = tl.zeros(row.shape, tl.int64)
    local_row = row
    local_column = column
    local_height = height
    local_width = width
    bit = bit_count - 1
    while bit >= 0:
        half = 1 << bit
        upper = tl.minimum(tl.maximum(local_height, 0), half)
        lower = tl.minimum(tl.maximum(local_height - half, 0), half)
        left = tl.minimum(tl.maximum(local_width, 0), half)
        right = tl.minimum(tl.maximum(local_width - half, 0), half)
        down = local_row >= half
        rightward = local_column >= half
        child = down.to(tl.int64) * 2 + rightward.to(tl.int64)
        rank += tl.where(child >= 1, upper * left, 0)
        rank += tl.where(child >= 2, upper * right, 0)
        rank += tl.where(child >= 3, lower * left, 0)
        local_row = tl.where(down, local_row - half, local_row)
        local_column = tl.where(
            rightward, local_column - half, local_column
        )
        local_height = tl.where(down, lower, upper)
        local_width = tl.where(rightward, right, left)
        bit -= 1
    return rank


__all__ = [
    "compact_rectangular_morton_coordinates",
    "compact_rectangular_morton_rank",
    "find_or_insert_sparse_coefficient_key",
    "mix_sparse_coefficient_key",
]
