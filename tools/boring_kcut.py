"""The laziest procedurally boring k-cut solver for the free-cut-set problem.

Capacitated convex DAG partitioning, solved the way a typesetter breaks
paragraphs: (1) fix ONE topological order — this is where optimality is
surrendered, deliberately and completely; (2) observe that contiguous
intervals of a topological order are convex sets in the DAG (any path
between two interval members has all its positions between theirs), so
convexity costs nothing; (3) exact interval DP over cut positions where
the cost of cutting at position p is the total weight of edges crossing
p (difference array + prefix sum, O(E+N)) plus a per-cut overhead, and a
segment is feasible iff its footprint sum fits capacity and it contains
no mandatory-anchor violation. DP is O(N * max_segment_len). k is free:
it falls out of the cuts.

Inputs are abstract so the same boring solver partitions FX graphs,
counterfactual kernel snapshots (read/write bytes as weights), or pair
graphs. Anchors are nodes that must be singleton segments (the
grammar's forced boundaries); their cuts are mandatory, cost what they
cost, and the DP simply routes through them.
"""

from __future__ import annotations


def topo_order(node_ids, edges):
    """Kahn's algorithm. Ties broken by input order — lazily."""

    from collections import deque

    indegree = {n: 0 for n in node_ids}
    out = {n: [] for n in node_ids}
    for u, v, _w in edges:
        out[u].append(v)
        indegree[v] += 1
    queue = deque(n for n in node_ids if indegree[n] == 0)
    order = []
    while queue:
        n = queue.popleft()
        order.append(n)
        for m in out[n]:
            indegree[m] -= 1
            if indegree[m] == 0:
                queue.append(m)
    if len(order) != len(node_ids):
        return None  # cycle: caller's problem, named
    return order


def boring_kcut(nodes, edges, capacity, cut_overhead):
    """``nodes``: [(id, footprint, is_anchor)]; ``edges``: [(u, v, weight)].

    Returns {"segments": [[id...]], "cuts": [(position, crossing_cost)],
    "total_cut_cost": float, "order": [...]} or {"error": reason}.
    """

    node_ids = [n for n, _f, _a in nodes]
    footprint = {n: f for n, f, _a in nodes}
    anchor = {n: a for n, _f, a in nodes}
    order = topo_order(node_ids, edges)
    if order is None:
        return {"error": "cycle_in_dag"}
    position = {n: i for i, n in enumerate(order)}
    count = len(order)

    # crossing cost at position p (a cut between order[p] and order[p+1]):
    # every edge (u, v) contributes its weight to positions pos[u]..pos[v]-1.
    diff = [0.0] * (count + 1)
    for u, v, w in edges:
        lo, hi = position[u], position[v]
        if lo > hi:
            lo, hi = hi, lo
        diff[lo] += w
        diff[hi] -= w
    crossing = []
    running = 0.0
    for p in range(count):
        running += diff[p]
        crossing.append(running)

    INF = float("inf")
    best = [INF] * (count + 1)   # best[j]: cost of partitioning order[:j]
    prev = [-1] * (count + 1)
    best[0] = 0.0
    for j in range(1, count + 1):
        weight_sum = 0.0
        for i in range(j - 1, -1, -1):
            weight_sum += footprint[order[i]]
            if weight_sum > capacity:
                break
            # anchors are singleton segments: a segment [i, j) containing
            # an anchor is feasible only if it IS that anchor alone.
            if any(anchor[order[t]] for t in range(i, j)) and j - i != 1:
                continue
            cut_cost = 0.0 if j == count else crossing[j - 1] + cut_overhead
            candidate = best[i] + cut_cost
            if candidate < best[j]:
                best[j] = candidate
                prev[j] = i
    if best[count] == INF:
        return {"error": "infeasible: some node exceeds capacity alone"}

    boundaries = []
    j = count
    while j > 0:
        boundaries.append((prev[j], j))
        j = prev[j]
    boundaries.reverse()
    segments = [[order[t] for t in range(i, j)] for i, j in boundaries]
    cuts = [(j - 1, crossing[j - 1]) for _i, j in boundaries[:-1]]
    return {"segments": segments, "cuts": cuts,
            "total_cut_cost": round(best[count], 3), "order": order}
