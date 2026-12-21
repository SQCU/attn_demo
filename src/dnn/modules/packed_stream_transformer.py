"""A single tensor-parallel causal decoder for heterogeneous ragged streams."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .stream_engram import ConditionalMemory, addresses, distribute, exact, matrix, project
from .microscaled_linear import MicroscaledLinear, swiglu_epilogue
from .packed_attention import attend


def partitioned(path):
    return any(s in path for s in (".attn.",".ff.gate",".ff.up",".ff.down",".ff.first",".ff.second",
                                   ".memory.rows",".memory.projection"))


class FeedForward(nn.Module):
    """Divide each shared and selected SwiGLU contraction over the same grid."""
    def __init__(self, cfg, arm, layer, fabric, seed):
        super().__init__()
        self.fabric = fabric
        h,s = cfg["hidden_dim"],arm.shared[layer]
        e,w = arm.experts[layer],cfg["expert_width"]
        self.k,self.e = cfg["top_k"],e
        shard = distribute(s,fabric.size)[fabric.rank]
        mx.random.seed(seed+65537*fabric.rank)
        modes = cfg["ffn_forward"],cfg["ffn_backward"]
        linear = {("nvfp4","mxfp8"):MicroscaledLinear}[modes]
        self.gate = linear(h,h,shard)
        self.up = linear(h,h,shard)
        self.down = linear(s,shard,h)
        if e:
            local = exact(w,fabric.size)
            self.first = matrix(h,(e,2*local,h))
            self.second = matrix(w,(e,h,local))
            mx.random.seed(seed+1)
            self.router = matrix(h,(e,h))

    def __call__(self, x, bias):
        if self.e:
            affinity = mx.sigmoid(x@self.router.T)
            indices = mx.stop_gradient(mx.argpartition(-(affinity+bias),self.k-1,axis=-1)[:,:self.k])
            selected = mx.take_along_axis(affinity,indices,axis=-1)
            weight = selected/selected.sum(axis=-1,keepdims=True)
            # Combine both reverse sums in a single collective. The replicated
            # router sees the total derivative w.r.t. each selected gate.
            inputs = self.fabric.fan_out(mx.concatenate([x,weight],axis=-1))
            x,weight = mx.split(inputs,[x.shape[-1]],axis=-1)
        else:
            x = self.fabric.fan_out(x)
        shared = self.local(x)
        if not self.e:
            return self.fabric.combine(shared),None
        flat = indices.flatten()
        order = mx.argsort(flat)
        sorted_ids = flat[order]
        inp = x[order//self.k][:,None,:].astype(mx.bfloat16)
        def grouped(y,w):
            return mx.gather_mm(y,w.astype(y.dtype).swapaxes(-1,-2),
                                rhs_indices=sorted_ids,sorted_indices=True)
        u,v = mx.split(grouped(inp,self.first),2,-1)
        y = grouped(nn.silu(u)*v,self.second)
        undo = mx.put_along_axis(mx.zeros_like(order),order,mx.arange(order.size,dtype=order.dtype),0)
        routed = y[undo].reshape(x.shape[0],self.k,-1)
        load = mx.zeros((self.e,)).at[flat].add(mx.ones((flat.size,)))
        return self.fabric.combine(shared+(routed*weight[...,None]).sum(axis=1)),load

    def local(self, x):
        x = x.astype(mx.bfloat16)
        return self.down(swiglu_epilogue(self.gate.product(x),self.up.product(x),self.up.scale))

    def covers(self, batches, bias):
        """Queue the first host reduction while Metal starts the next batch."""
        result = []
        for x in batches:
            update,load = self(x,bias)
            mx.async_eval(update)
            result.append((update,load))
        return result


class Attention(nn.Module):
    """Shard by attention head and run Metal causal attention within each span."""
    def __init__(self, cfg, fabric, seed):
        super().__init__()
        self.fabric = fabric
        self.heads = exact(cfg["heads"],fabric.size)
        self.width = cfg["head_dim"]
        self.window = cfg["window"]
        self.dtype = {"bfloat16":mx.bfloat16}[cfg["attention_precision"]]
        h,d = cfg["hidden_dim"],self.width
        mx.random.seed(seed+65537*fabric.rank)
        self.qkv = matrix(h,(3*self.heads*d,h))
        self.out = matrix(cfg["heads"]*d,(h,self.heads*d))
        self.query = nn.RMSNorm(d)
        self.key = nn.RMSNorm(d)

    def apply(self, q, k, v):
        window = self.window if k.shape[2]>self.window else -1
        return mx.fast.scaled_dot_product_attention(q,k,v,scale=self.width**-0.5,
                        mask="causal",window_size=window,force_fused=q.shape[2]>128)

    def __call__(self, x, stops, position, cache):
        t,d = x.shape[0],self.width
        inp = self.fabric.fan_out(x)
        q,k,v = project(inp,self.qkv).reshape(t,3,self.heads,d).transpose(1,2,0,3)
        qk = mx.stack([self.query(q),self.key(k)])
        offset = 0 if cache is None else cache.get("position",0)
        qk = mx.fast.rope(qk,d,traditional=False,base=10000.,scale=1.,offset=offset)
        keys = qk.astype(self.dtype)
        values = v[None].astype(self.dtype)
        if cache is not None:
            kv = mx.concatenate([keys[1:],values],axis=0)
            if "kv" in cache:
                kv = mx.concatenate([cache["kv"],kv],axis=2)
            cache["kv"] = kv[:,:,-(self.window-1):]
            cache["position"] = offset+t
            local = self.apply(keys[:1],kv[:1],kv[1:])
        elif any(b-a<=128 for a,b in zip([0,*stops],[*stops,t])):
            local = attend(mx.concatenate([keys,values],axis=0),position,stops,self.window)
        else:
            pack = mx.concatenate([keys,values],axis=0)
            # A common RoPE offset cancels exactly in the dot products.
            docs = mx.split(pack,stops,axis=2) if stops else [pack]
            parts = [self.apply(z[:1],z[1:2],z[2:]) for z in docs]
            local = mx.concatenate(parts,axis=2)
        partial = project(local[0].transpose(1,0,2).reshape(t,-1),self.out)
        return self.fabric.combine(partial)


class Block(nn.Module):
    def __init__(self, cfg, arm, layer, fabric, seed):
        super().__init__()
        self.norm = nn.RMSNorm(cfg["hidden_dim"])
        self.attn = Attention(cfg,fabric,seed)
        self.mlp_norm = nn.RMSNorm(cfg["hidden_dim"])
        self.ff = FeedForward(cfg,arm,layer,fabric,seed+2)
        if arm.slots and layer in cfg["engram_layers"]:
            self.memory = ConditionalMemory(cfg,arm,fabric,seed+4)
            self.bank = cfg["engram_layers"].index(layer)
        else:
            self.bank = -1

    def attend(self, x, stops, position, rows, cache=None):
        gate = None
        if self.bank >= 0:
            x,gate = self.memory(x,rows[self.bank],position,cache)
        x = x+self.attn(self.norm(x),stops,position,cache)
        return x,gate

    def __call__(self, x, stops, position, rows, bias, cache):
        x,gate = self.attend(x,stops,position,rows,cache)
        update,count = self.ff(self.mlp_norm(x),bias)
        return x+update,count,gate


class StreamGPT(nn.Module):
    """Token IDs and causal address operands enter here. Labels never do."""
    def __init__(self, cfg, arm, vocab, seed, fabric):
        super().__init__()
        self.fabric = fabric
        self.vocab = vocab
        self.arm = arm
        self.layers = tuple(cfg["engram_layers"])
        h = cfg["hidden_dim"]
        mx.random.seed(seed)
        self.token = nn.Embedding(vocab,h)
        self.token.weight = mx.random.normal((vocab,h))*0.02
        self.head = matrix(h,(vocab,h))
        self.final_norm = nn.RMSNorm(h)
        self.blocks = [Block(cfg,arm,i,fabric,seed+32*(i+1)) for i in range(cfg["layers"])]

    def embed(self, ids, position, binding, cache=None):
        previous = None if cache is None else cache.get("history")
        rows = addresses(ids,position,binding,self.vocab,self.arm,self.layers,self.fabric,previous)
        if cache is not None:
            cache["history"] = (ids if previous is None else mx.concatenate([previous,ids]))[-2:]
        return self.token(ids),rows

    def readout(self, x):
        return project(self.final_norm(x),self.head)

    def checkpoints(self, inputs, biases):
        """Bound the live forward tape to one residual per block and cover."""
        tape,addresses = [],[]
        for b in inputs:
            x,rows = self.embed(b.ids,b.position,b.binding)
            addresses.append(rows)
            tape.append([x])
        for block,bias in zip(self.blocks,biases,strict=True):
            residuals = []
            for history,b,rows in zip(tape,inputs,addresses):
                y,_ = block.attend(history[-1],b.stops,b.position,rows)
                mx.async_eval(y)
                residuals.append(y)
            updates = block.ff.covers(map(block.mlp_norm,residuals),bias)
            for history,x,(u,_) in zip(tape,residuals,updates):
                history.append(x+u)
            mx.eval([h[-1] for h in tape])
        return tape,addresses

    def __call__(self, ids, stops, position, binding, biases, cache=None, last=False):
        x,rows = self.embed(ids,position,binding,cache)
        loads,gates = [],[]
        for i,(block,bias) in enumerate(zip(self.blocks,biases,strict=True)):
            state = None if cache is None else cache.setdefault(str(i),{})
            x,count,gate = block(x,stops,position,rows,bias,state)
            if count is not None:
                loads.append(count)
            if gate is not None:
                gates.append(gate)
        x = x[-1:] if last else x
        return self.readout(x),loads,gates

    def inventory(self):
        sizes = {k:v.size for k,v in tree_flatten(self.trainable_parameters())
                 if self.fabric.rank == 0 or partitioned(k)}
        vocab = sum(n for k,n in sizes.items() if k in ("token.weight","head"))
        tables = sum(n for k,n in sizes.items() if k.endswith(".rows"))
        experts = sum(n for k,n in sizes.items() if k.endswith((".first",".second")))
        counts = (sum(sizes.values())-vocab,vocab,tables,experts)
        local = mx.array([divmod(n,65536) for n in counts],dtype=mx.float32)
        total,vocab,tables,experts = (int(a)*65536+int(b) for a,b in self.fabric.combine(local).tolist())
        return dict(total=total,vocabulary=vocab,tables=tables,experts=experts,
                    active=total-self.arm.inactive_experts-tables+self.arm.active_rows,
                    measured_inactive_rows=tables-self.arm.active_rows)
