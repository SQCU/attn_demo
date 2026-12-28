"""Simultaneous empirical roofs for the tensor grid, using its own MLX backend."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import resource
import subprocess
from statistics import median
import time

import mlx.core as mx

from codec.repository_paths import repository_revision
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import write_json_atomic
from src.dnn.modules.tensor_fabric import Fabric


def inventory():
    keys = ["hw.physicalcpu","hw.logicalcpu","hw.memsize","machdep.cpu.brand_string"]
    keys.extend(f"hw.perflevel{i}.{field}" for i in range(3) for field in ("name","physicalcpu"))
    lines = subprocess.check_output(["sysctl","-n",*keys],text=True).splitlines()
    links = subprocess.check_output(["system_profiler","SPThunderboltDataType"],text=True)
    return dict(sysctl=dict(zip(keys,lines,strict=True)),device=mx.device_info(),
                display=[line.strip() for line in subprocess.check_output(
                    ["system_profiler","SPDisplaysDataType"],text=True).splitlines()
                    if "Total Number of Cores:" in line or "Metal Support:" in line],
                speed=[line.split(":")[-1].strip() for line in links.splitlines() if "Speed:" in line])


def frontier(fabric):
    return float(fabric.combine(mx.array([fabric.rank+1.],dtype=mx.float32)).item())


def measure(fabric, spec, op, repeats, work, key):
    for _ in range(spec["warm"]):
        mx.eval(op())
    rows = []
    for _ in range(spec["samples"]):
        frontier(fabric)
        start = time.perf_counter_ns()
        for _ in range(repeats):
            y = op()
            mx.eval(y)
        dt = time.perf_counter_ns()-start
        frontier(fabric)
        rows.append(dt*1e-9/repeats)
    # Exchange only the small timing records. Each trial has one common
    # throughput, the sum of simultaneous work over the slowest rank time.
    timings = []
    for j in range(fabric.size):
        timings.append(fabric.combine(mx.array(rows)*int(j==fabric.rank)).tolist())
    span = list(map(max,zip(*timings,strict=True)))
    result = dict(work=work,iterations=repeats,seconds=rows,slowest=span,
                  per_rank_per_second=work/median(rows),
                  aggregate_per_second=work*fabric.size/median(span),
                  best_aggregate_per_second=work*fabric.size/min(span))
    if not fabric.rank:
        print(key,round(result["aggregate_per_second"]*1e-9,3),
              "G/s",round(median(span)*1e3,4),"ms",flush=True)
    return result


def execute(fabric, spec):
    data = {}
    mx.random.seed(1709+fabric.rank)
    for kind in (mx.float32, mx.float16, mx.bfloat16):
        for n in spec["product_sizes"]:
            key = "gpu_"+str(kind).split(".")[-1]+"_"+str(n)
            a,b = (mx.random.uniform(-0.25,0.25,(n,n),dtype=kind) for _ in range(2))
            mx.eval(a,b)
            work = 2*n**3
            data[key] = measure(fabric,spec,lambda a=a, b=b: mx.matmul(a, b, stream=mx.gpu),
                                math.ceil(spec["compute_work"]/work),work,key)
            del a,b
    # Weight and activation rounding are inside the timer. FLOP/s always
    # counts useful matrix products, including both elements of an FMA.
    products = [(n,n,n) for n in spec["quantized_sizes"]]
    products.extend((m,k,n) for k,n in spec["projection_widths"] for m in spec["group_rows"])
    for m,k,n in products:
        a = mx.random.uniform(-0.25,0.25,(m,k),dtype=mx.bfloat16)
        b = mx.random.uniform(-0.25,0.25,(n,k),dtype=mx.bfloat16)
        mx.eval(a,b)
        for mode in spec["formats"]:
            key = f"gemm_{mode}_{m}_{k}_{n}"
            work = 2*m*n*k
            def op(a=a, b=b, mode=mode):
                return a @ b.T if mode == "bfloat16" else mx.qqmm(a, b, mode=mode)

            data[key] = measure(fabric,spec,op,min(28,math.ceil(spec["compute_work"]/work)),work,key)
            del op
        del a,b
    n = spec["stream_elements"]
    x = mx.random.uniform(shape=(n,))
    y = mx.random.uniform(shape=(n,))
    mx.eval(x,y)
    data["gpu_stream"] = measure(fabric, spec, lambda x=x, y=y: mx.add(x, y, stream=mx.gpu),
                                 spec["stream_repeats"], 12*n, "gpu_stream")
    del x,y
    for size in spec["activation_bytes"]:
        key = "sum_"+str(size)
        x = mx.random.uniform(shape=(size//4,))
        mx.eval(x)
        data[key] = measure(fabric,spec,lambda x=x: fabric.combine(x),
                            max(2,min(128,math.ceil(spec["link_work"]/size))),size,key)
        data[key]["aggregate_sent_Bps"] = data[key]["aggregate_per_second"]*2*(fabric.size-1)/fabric.size
        del x
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("links",type=Path)
    parser.add_argument("rank",type=int)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    conf = load_configuration(args.config).values
    setup = conf["fabric"]
    mx.set_memory_limit(setup["memory_mib"]<<20)
    mx.set_cache_limit(setup["cache_mib"]<<20)
    host = inventory()
    fabric = Fabric(args.links,setup["port"],args.rank)
    print("rank",args.rank,"rank sum",frontier(fabric),flush=True)
    timings = execute(fabric,conf["calibration"])
    receipt = dict(config=conf,rank=args.rank,code=repository_revision(),
                   host=host,measurements=timings,counters=fabric.counters(),
                   process_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   active_peak=mx.get_peak_memory(),cache=mx.get_cache_memory())
    write_json_atomic(args.out/f"roof-{args.rank}.json",receipt)


if __name__ == "__main__":
    main()
