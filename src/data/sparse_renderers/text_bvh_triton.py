"""Level-parallel BVH construction over authored sparse glyph records."""

import triton
import triton.language as tl

HEADER_WIDTH = 15
GLYPH_WIDTH = 3
BVH_WIDTH = 4
DESCRIPTOR_WIDTH = 32
POLICY_INTEGER_WIDTH = 7
POLICY_FLOAT_WIDTH = 7
HEADER_WIDTH_TL = tl.constexpr(HEADER_WIDTH)
GLYPH_WIDTH_TL = tl.constexpr(GLYPH_WIDTH)
BVH_WIDTH_TL = tl.constexpr(BVH_WIDTH)
POLICY_INTEGER_WIDTH_TL = tl.constexpr(POLICY_INTEGER_WIDTH)
POLICY_FLOAT_WIDTH_TL = tl.constexpr(POLICY_FLOAT_WIDTH)


@triton.jit
def build_text_bvh_out(
    kind_ids,
    renderer_integers,
    output_integers,
    output_offsets,
    documents: tl.constexpr,
    text_kind: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce all independent nodes of each BVH level in parallel."""

    document = tl.program_id(0)
    document_live = document < documents
    active = document_live & (
        tl.load(kind_ids + document, mask=document_live, other=0) == text_kind
    )
    base = tl.load(output_offsets + document, mask=active, other=0)
    overflow = tl.load(
        output_integers + base + 11, mask=active, other=1
    )
    leaf_capacity = tl.load(
        output_integers + base + 5, mask=active, other=1
    )
    tree_offset = tl.load(
        output_integers + base + 6, mask=active, other=0
    )
    glyph_count = tl.load(
        output_integers + base + 2, mask=active, other=0
    )
    shift_x = tl.load(
        output_integers + base + 3, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    shift_y = tl.load(
        output_integers + base + 4, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    phase_boxes = renderer_integers + tl.load(renderer_integers + 8)
    active &= overflow == 0
    lane = tl.arange(0, BLOCK)
    expansion = tl.ceil(
        tl.maximum(tl.abs(shift_x), tl.abs(shift_y)) + 1.0
    ).to(tl.int64)
    leaf = lane
    filling_leaves = active & (leaf < leaf_capacity)
    while tl.sum(filling_leaves.to(tl.int32), axis=0) > 0:
        valid_glyph = filling_leaves & (leaf < glyph_count)
        glyph_record = base + HEADER_WIDTH_TL + leaf * GLYPH_WIDTH_TL
        phase_glyph = tl.load(
            output_integers + glyph_record, mask=valid_glyph, other=0
        )
        glyph_left = tl.load(
            output_integers + glyph_record + 1,
            mask=valid_glyph,
            other=0,
        )
        glyph_top = tl.load(
            output_integers + glyph_record + 2,
            mask=valid_glyph,
            other=0,
        )
        phase_box = phase_boxes + phase_glyph * 6
        glyph_width = tl.load(phase_box + 4, mask=valid_glyph, other=0)
        glyph_height = tl.load(phase_box + 5, mask=valid_glyph, other=0)
        node = base + tree_offset + (
            leaf_capacity + leaf
        ) * BVH_WIDTH_TL
        tl.store(
            output_integers + node,
            tl.where(valid_glyph, glyph_top - expansion, 1 << 30),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 1,
            tl.where(valid_glyph, glyph_left - expansion, 1 << 30),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 2,
            tl.where(
                valid_glyph,
                glyph_top + glyph_height + expansion,
                -(1 << 30),
            ),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 3,
            tl.where(
                valid_glyph,
                glyph_left + glyph_width + expansion,
                -(1 << 30),
            ),
            mask=filling_leaves,
        )
        leaf += BLOCK
        filling_leaves = active & (leaf < leaf_capacity)
    tl.debug_barrier()
    level_width = leaf_capacity // 2
    while level_width > 0:
        rank = lane
        reducing = active & (rank < level_width)
        while tl.sum(reducing.to(tl.int32), axis=0) > 0:
            parent = level_width + rank
            node = base + tree_offset + parent * BVH_WIDTH_TL
            left_child = base + tree_offset + parent * 2 * BVH_WIDTH_TL
            right_child = left_child + BVH_WIDTH_TL
            tl.store(
                output_integers + node,
                tl.minimum(
                    tl.load(
                        output_integers + left_child,
                        mask=reducing,
                        other=1 << 30,
                    ),
                    tl.load(
                        output_integers + right_child,
                        mask=reducing,
                        other=1 << 30,
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 1,
                tl.minimum(
                    tl.load(
                        output_integers + left_child + 1,
                        mask=reducing,
                        other=1 << 30,
                    ),
                    tl.load(
                        output_integers + right_child + 1,
                        mask=reducing,
                        other=1 << 30,
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 2,
                tl.maximum(
                    tl.load(
                        output_integers + left_child + 2,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                    tl.load(
                        output_integers + right_child + 2,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 3,
                tl.maximum(
                    tl.load(
                        output_integers + left_child + 3,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                    tl.load(
                        output_integers + right_child + 3,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                ),
                mask=reducing,
            )
            rank += BLOCK
            reducing = active & (rank < level_width)
        # Parents at the next level consume values written by every warp in
        # this CTA.  No inter-document or inter-CTA dependency exists.
        tl.debug_barrier()
        level_width //= 2

__all__ = ["build_text_bvh_out"]
