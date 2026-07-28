# serializer.py -- THE serialization of an image into a brick sequence, and back. One
# permutation, one module; every field type (dragon views, corpus pages, the dickbutt
# demonstration basis) imposes THIS walk instead of inlining its own.
#
# ============================================================================================
# THE PERMUTATION
# ============================================================================================
# Morton walk of the packed Mallat plane. A name is a RANK in that walk. The permutation is
# not a neutral coordinate convention -- composed with any mask family defined on index
# differences it decides what the mask MEANS, and this one is chosen for what it makes true:
#
#   * prefix [0, 4^k * c) is the COMPLETE pyramid through level k (c = coarse-band size).
#     Each shell is 3x the length of its entire prefix, so every token's whole coarser
#     context occupies the first quarter of its own address space. A budget truncation of
#     the sequence is a resolution truncation of the image.
#   * ancestry is arithmetic: the same-orientation parent of the coefficient at code t is
#     the coefficient at code t >> 2. The quadtree path IS the binary expansion of the name.
#   * sibling orientations of one location sit at exact strides {Q, 2Q}, Q = 4^(k-1) * c,
#     readable off the name's own high bits.
#   * a contiguous run of names inside a band is an aligned quadtree block of that band.
#
# Under sliding-window attention these give: full mixing plus whole-prefix visibility for
# every shell shorter than the window (a global coarse workspace from layer 1), forced
# same-scale local filtering deep inside fine shells (one set of weights, receptive field
# doubling in physical extent per level), and cross-scale entry through the shell-boundary
# tokens. The long-range links a window cannot form are position-arithmetic (t >> 2, +-Q),
# which is what a learned router / indexer is FOR.
#
# On a power-of-two square plane rank == code and all of the above is exact. On a ragged
# plane (the corpus samples aspect ratios and forbids convenient divisibility) the walk is
# the full-cube code order restricted to the cells that exist -- mortcoder's contract -- so
# the properties hold in code space and the ranks inherit the order.
#
# ============================================================================================
# THE BASIS IS NOT THE PERMUTATION
# ============================================================================================
# useful_serializer applies the permutation to CDF 9/7 coefficients (wavelets.py, the
# useful basis). dickbutt.serialize applies the SAME plane_walk to a basis with no
# principles and measured-terrible compaction. Both round-trip exactly. Basis quality and
# serialization are orthogonal by construction, which the dickbutt demo demonstrates.
#
# ============================================================================================
# BRICKS
# ============================================================================================
# A brick is `cells` CONSECUTIVE names x all channels, flattened channel-major to
# C * cells floats. Channel-blind: channels ride along as an axis, never interpreted, no
# premultiplication, any C. On a power-of-two square each brick is an aligned quadtree
# block of the plane; choose levels so the coarse band has <= cells coefficients and
# brick 0 CONTAINS the whole coarse image. A ragged plane's tail brick is zero-padded and
# the pad is dropped structurally on deserialization (the inverse walk never gathers it).

import torch

import mortcoder
import wavelets

_DEV_WALKS = {}


def plane_walk(h, w, device=None):
    """rank -> row-major flat index of the packed plane, and its inverse. Cached per
    (shape, device); a pure function of the shape."""
    key = (int(h), int(w), str(device))
    if key not in _DEV_WALKS:
        order, inverse = mortcoder.grid_order((int(h), int(w)))
        _DEV_WALKS[key] = (order.to(device), inverse.to(device))
    return _DEV_WALKS[key]


def useful_serializer(imgs, levels, cells=64):
    """[.., C, H, W] field -> [.., n_bricks, C * cells] named coefficient bricks."""
    C, H, W = (int(s) for s in imgs.shape[-3:])
    lead = imgs.shape[:-3]
    order, _ = plane_walk(H, W, imgs.device)
    plane = wavelets.to_mallat(wavelets.wavedec2(imgs, levels))
    seq = plane.reshape(*lead, C, H * W)[..., order]
    n = -(-(H * W) // cells)
    pad = n * cells - H * W
    if pad:
        seq = torch.cat([seq, seq.new_zeros(*lead, C, pad)], dim=-1)
    return seq.reshape(*lead, C, n, cells).movedim(-2, -3).reshape(*lead, n, C * cells)


def useful_deserializer(bricks, shape, levels):
    """[.., n_bricks, C * cells] named coefficient bricks + (C, H, W) -> [.., C, H, W]
    field. Exact inverse of useful_serializer up to the transform's own float roundtrip."""
    C, H, W = shape
    lead = bricks.shape[:-2]
    n = int(bricks.shape[-2])
    cells = int(bricks.shape[-1]) // C
    _, inverse = plane_walk(H, W, bricks.device)
    seq = bricks.reshape(*lead, n, C, cells).movedim(-3, -2).reshape(*lead, C, n * cells)
    plane = seq[..., inverse].reshape(*lead, C, H, W)
    return wavelets.waverec2(wavelets.from_mallat(plane, levels))
