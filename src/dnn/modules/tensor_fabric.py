"""MLX tensor parallelism over direct, scoped Thunderbolt links."""
from __future__ import annotations

from collections import Counter, defaultdict, deque

import mlx.core as mx
from mlx.nn.layers.distributed import sum_gradients

import _tensor_group


def reduction_plan(adjacency, rank, peers, teams):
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
        needed = set(teams[root])
        for node,d in sorted(depth.items(),key=lambda v:(-v[1],v[0])):
            if d and node in needed:
                stages = max(stages,d)
                choices = (p for p in adjacency[node] if depth[p] == d-1)
                parent = min(choices,key=lambda p:(usage[d,node,p],usage[node,p],p))
                needed.add(parent)
                usage[d,node,parent] += 1
                usage[node,parent] += 1
                if node == rank:
                    plan.append([d,peers.index(parent),1,root])
                if parent == rank:
                    plan.append([d,peers.index(node),0,root])
    return [*plan,[stages,-1,0,0]]


class Fabric:
    def __init__(self, path, port, rank, nodes=None, columns=None):
        adjacency = defaultdict(dict)
        for line in path.read_text().splitlines():
            i,j,local,remote = line.split()
            adjacency[int(i)][int(j)] = local,remote
        if nodes is not None:
            idx = {v:i for i,v in enumerate(nodes)}
            adjacency = {idx[u]:{idx[v]:links for v,links in adjacency[u].items() if v in idx}
                         for u in nodes}
            rank = idx[rank]
        self.rank = rank
        self.size = len(adjacency)
        self.peers = sorted(adjacency[rank])
        local,remote = zip(*(adjacency[rank][p] for p in self.peers))
        if columns is None:
            columns = [tuple(sorted(adjacency))]
        teams = {n:team for team in columns for n in team}
        slots = [(1+teams[n].index(n))*(1 if rank in teams[n] else -1) for n in sorted(adjacency)]
        plan = reduction_plan(adjacency,rank,self.peers,teams)
        self.group = _tensor_group.open(rank,self.size,port,self.peers,local,remote,plan,slots)
        self.fan_out = sum_gradients(self.group)

    def combine(self, x):
        # The collective's VJP is identity. Its dual, fan_out, sums adjoints.
        return mx.distributed.all_sum(mx.contiguous(x.astype(mx.float32)),group=self.group)

    def scatter(self, x):
        return mx.distributed.sum_scatter(mx.contiguous(x.astype(mx.float32)),group=self.group)

    def gather(self, x):
        return mx.distributed.all_gather(mx.contiguous(x.astype(mx.float32)),group=self.group)

    def distribute(self, data, width):
        frame = memoryview(_tensor_group.distribute(self.group,data,width))
        return (frame[i*width:(i+1)*width] for i in range(self.size))

    def counters(self):
        calls,total,ns,workspace,*channels = _tensor_group.counters(self.group)
        return dict(calls=calls,reduced=total,ns=ns,scratch=workspace,
                    sent=channels[::2],received=channels[1::2],peers=self.peers)


class TensorGrid:
    """One 2D grid. Rows own token intervals. Columns own weight intervals."""
    def __init__(self, path, setup, rank):
        rows,port = setup["rows"],setup["port"]
        self.rank = rank
        self.sequence = next(i for i,row in enumerate(rows) if rank in row)
        self.sequences = len(rows)
        self.global_group = Fabric(path,port,rank)
        self.features = Fabric(path,port+1,rank,nodes=rows[self.sequence])
        self.replicas = Fabric(path,port+2,rank,columns=list(zip(*rows)))
        self.size = self.global_group.size

    def barrier(self):
        self.global_group.combine(mx.array([1.0])).item()

    def ranks(self, values):
        # Each rank contributes one small non-overlapping telemetry interval.
        local = mx.array(values,dtype=mx.float32).reshape(1,-1)
        owners = mx.arange(self.size)[:,None] == self.rank
        return self.global_group.combine(mx.where(owners,local,0)).tolist()

    def traffic(self):
        return dict(features=self.features.counters(),replicas=self.replicas.counters(),
                    control=self.global_group.counters())
