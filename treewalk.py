#!/usr/bin/env python
# treewalk.py -- the k-tree over a Morton-ordered block grid, as intervals.
#
# A SEAM, not a model: it holds integer arithmetic over the tree's shape, so it may hold
# literals. The models below it receive nodes and never compute one.
#
# THE PROPERTY EVERYTHING RESTS ON. Morton order is depth-first k-tree traversal, so EVERY
# SUBTREE IS A CONTIGUOUS INTERVAL OF ORDINALS. Verified here at k=2,3,4 including ragged
# non-power-of-two grids, because if it fails the whole addressing scheme fails with it.
#
# That is what makes a coarse code cheap. A node at level L is the pair (lo, hi) over leaf
# ordinals; a code attached to it speaks for every leaf in [lo, hi) at once, and needs no
# addressing of its own beyond the pair. "This whole region is nothing" is one token, not an
# interval's worth of them.

import torch

import mortcoder


class Tree:
    """nodes of the k-tree over a block grid, coarse to fine.

    `lo`, `hi` are half-open intervals in LEAF ORDINAL space. `level` is 0 at the root and
    increases toward the leaves. `parent` indexes back into these same arrays."""

    def __init__(self, gshape):
        self.gshape = tuple(int(g) for g in gshape)
        self.k = len(self.gshape)
        _, inverse = mortcoder.grid_order(self.gshape)
        coords = mortcoder.grid_coords(self.gshape)

        depth = 0
        while (1 << depth) < max(self.gshape):
            depth += 1
        self.depth = depth

        lo, hi, lvl, par = [], [], [], []
        index_of = {}
        for level in range(depth + 1):
            span = 1 << (depth - level)                     # node side, in blocks
            groups = {}
            for i in range(coords.shape[0]):
                key = tuple(int(coords[i][d]) // span for d in range(self.k))
                groups.setdefault(key, []).append(int(inverse[i]))
            for key in sorted(groups, key=lambda kk: min(groups[kk])):
                o = sorted(groups[key])
                if o != list(range(o[0], o[0] + len(o))):
                    raise AssertionError(
                        f"subtree {key} at level {level} is not a contiguous ordinal "
                        f"interval; the Morton/DFS equivalence has been broken")
                index_of[(level, key)] = len(lo)
                lo.append(o[0])
                hi.append(o[-1] + 1)
                lvl.append(level)
                if level == 0:
                    par.append(-1)
                else:
                    up = tuple(c // 2 for c in key)
                    par.append(index_of[(level - 1, up)])

        self.lo = torch.tensor(lo, dtype=torch.int64)
        self.hi = torch.tensor(hi, dtype=torch.int64)
        self.level = torch.tensor(lvl, dtype=torch.int64)
        self.parent = torch.tensor(par, dtype=torch.int64)
        self.leaves = int(len(inverse))

    def __len__(self):
        return self.lo.numel()

    def covers(self):
        """[nodes, leaves] bool: which leaf ordinals each node speaks for.

        Dense in NODES, not in the field -- it is the tree's shape, shared by every document
        in a batch and built once per grid."""
        idx = torch.arange(self.leaves)[None, :]
        return (idx >= self.lo[:, None]) & (idx < self.hi[:, None])

    def descendant_of(self):
        """[nodes, nodes] bool: is column j an ancestor-or-self of row i?

        Used to turn a PRUNE at one node into the silencing of everything beneath it,
        without a loop over the tree at training time."""
        n = len(self)
        anc = torch.eye(n, dtype=torch.bool)
        for i in range(n):
            p = int(self.parent[i])
            while p >= 0:
                anc[i, p] = True
                p = int(self.parent[p])
        return anc


if __name__ == "__main__":
    for gshape in [(8, 8), (4, 4, 4), (6, 10), (3, 2, 5), (4, 4, 4, 4)]:
        t = Tree(gshape)
        ragged = any((g & (g - 1)) for g in gshape)
        print(f"  grid {str(gshape):14s} k={t.k} depth={t.depth}  "
              f"nodes={len(t):4d}  leaves={t.leaves:4d}"
              + ("   ragged" if ragged else ""))
