"""MLX tensor parallelism over direct, scoped Thunderbolt links."""
from __future__ import annotations

from collections import Counter, defaultdict, deque

import mlx.core as mx
from mlx.nn.layers.distributed import sum_gradients

import _tensor_group


def reduction_plan(adjacency, rank, peers):
    """One shortest-path tree per reduction interval.

    Minimize current maximum depth-local cable load among parents at equal
    distance. Both ends derive the same stream order without a control socket.
    """
    usage = Counter()
    plan = []
    stages = 0
    for root in sorted(adjacency):
        pending = deque([root])
        depth = {root:0}
        while pending:
            node = pending.popleft()
            for other in sorted(adjacency[node]):
                if other not in depth:
                    depth[other] = depth[node]+1
                    pending.append(other)
        for node,d in sorted(depth.items()):
            if d:
                stages = max(stages,d)
                choices = (p for p in adjacency[node] if depth[p] == d-1)
                parent = min(choices,key=lambda p:(usage[d,node,p],usage[node,p],p))
                usage[d,node,parent] += 1
                usage[node,parent] += 1
                if node == rank:
                    plan.append([d,peers.index(parent),1,root])
                if parent == rank:
                    plan.append([d,peers.index(node),0,root])
    return [*plan,[stages,-1,0,0]]


class Fabric:
    def __init__(self, path, port, rank):
        adjacency = defaultdict(dict)
        for line in path.read_text().splitlines():
            i,j,local,remote = line.split()
            adjacency[int(i)][int(j)] = local,remote
        self.rank = rank
        self.size = len(adjacency)
        self.peers = sorted(adjacency[rank])
        local,remote = zip(*(adjacency[rank][p] for p in self.peers))
        plan = reduction_plan(adjacency,rank,self.peers)
        self.group = _tensor_group.open(rank,self.size,port,self.peers,local,remote,plan)
        self.fan_out = sum_gradients(self.group)

    def combine(self, x):
        # The collective's VJP is identity. Its dual, fan_out, sums adjoints.
        return mx.distributed.all_sum(mx.contiguous(x.astype(mx.float32)),group=self.group)

    def distribute(self, data, width):
        frame = memoryview(_tensor_group.distribute(self.group,data,width))
        return (frame[i*width:(i+1)*width] for i in range(self.size))

    def counters(self):
        calls,total,ns,workspace,*channels = _tensor_group.counters(self.group)
        return dict(calls=calls,reduced=total,ns=ns,scratch=workspace,
                    sent=channels[::2],received=channels[1::2],peers=self.peers)
