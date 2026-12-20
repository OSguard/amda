#!/usr/bin/env python3
"""Batched M10c multi-GPU verification & benchmark suite on 8x MI300X (/dev/kfd).

Launched via:
  torchrun --nproc_per_node=8 m10_8x_suite.py [--soak-only]

Benchmarks BOTH eager and CUDA-Graph-captured AllReduce across 4 KiB, 256 KiB,
128 MiB, and 256 MiB (targeting the M9 274.93 vs 294.87 GB/s 256 MiB gap).
"""
import argparse
import json
import os
import time
import torch
import torch.distributed as dist


def _sync_and_time(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def bench_allreduce(name: str, nbytes: int, dtype: torch.dtype, world: int, rank: int, iters: int, warmup: int = 10):
    elem_size = torch.tensor([], dtype=dtype).element_size()
    assert nbytes % elem_size == 0
    buf = torch.ones(nbytes // elem_size, device="cuda", dtype=dtype)

    # Eager timing
    dt_eager = _sync_and_time(lambda: dist.all_reduce(buf), warmup=warmup, iters=iters)
    eager_us = dt_eager * 1e6
    eager_busbw = (nbytes / 1e9) / dt_eager * (2.0 * (world - 1) / world)

    # CUDA Graph timing (captures single all_reduce replay without Python/launch overhead)
    graph_us = None
    graph_busbw = None
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                dist.all_reduce(buf)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        dist.barrier()

        dt_graph = _sync_and_time(g.replay, warmup=warmup, iters=iters)
        graph_us = dt_graph * 1e6
        graph_busbw = (nbytes / 1e9) / dt_graph * (2.0 * (world - 1) / world)
    except Exception as exc:
        if rank == 0:
            print(f"[WARN] {name} CUDAGraph capture skipped: {exc}")

    if rank == 0:
        g_str = f"graph={graph_us:.2f}us ({graph_busbw:.2f} GB/s)" if graph_us is not None else "graph=SKIP"
        print(f"[BENCH] {name}: eager={eager_us:.2f}us ({eager_busbw:.2f} GB/s) | {g_str}")

    return {
        "name": name,
        "bytes": nbytes,
        "dtype": str(dtype),
        "eager_us": eager_us,
        "eager_busbw_gbs": eager_busbw,
        "graph_us": graph_us,
        "graph_busbw_gbs": graph_busbw,
    }


def run_functional(rank: int, world: int):
    # 1. Cleanroom isolation check
    if rank == 0:
        maps = open("/proc/self/maps").read().splitlines()
        bad = [l for l in maps if "/opt/rocm" in l or "/site-packages/nvidia/" in l or "librccl" in l]
        assert not bad, f"Unexpected ROCm/NVIDIA/RCCL mapped: {bad[:5]}"
        print("[PASS] 8x torchrun BAD_MAPS=0")

    # 2. AllReduce, Broadcast, AllGather, ReduceScatter, P2P Send/Recv, Subgroup Split
    expected_sum = float(sum(range(1, world + 1)))

    t = torch.full((1024,), float(rank + 1), device="cuda", dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    assert torch.allclose(t, torch.full_like(t, expected_sum)), f"rank {rank} AllReduce mismatch"

    tb = torch.full((1024,), 77.5 if rank == 0 else -1.0, device="cuda", dtype=torch.bfloat16)
    dist.broadcast(tb, src=0)
    torch.cuda.synchronize()
    assert torch.allclose(tb, torch.full_like(tb, 77.5)), f"rank {rank} Broadcast mismatch"

    ag_in = torch.full((512,), float(rank + 10), device="cuda", dtype=torch.float16)
    ag_out = [torch.empty_like(ag_in) for _ in range(world)]
    dist.all_gather(ag_out, ag_in)
    torch.cuda.synchronize()
    for r in range(world):
        assert torch.allclose(ag_out[r], torch.full_like(ag_in, float(r + 10))), f"AllGather mismatch r={r}"

    rs_in = [torch.full((512,), float(rank + 1), device="cuda", dtype=torch.float16) for _ in range(world)]
    rs_out = torch.empty((512,), device="cuda", dtype=torch.float16)
    dist.reduce_scatter(rs_out, rs_in, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    assert torch.allclose(rs_out, torch.full_like(rs_out, expected_sum)), "ReduceScatter mismatch"

    send_t = torch.full((256,), float(rank + 100), device="cuda", dtype=torch.float32)
    recv_t = torch.empty_like(send_t)
    dst_r = (rank + 1) % world
    src_r = (rank + world - 1) % world
    reqs = dist.batch_isend_irecv([
        dist.P2POp(dist.isend, send_t, dst_r),
        dist.P2POp(dist.irecv, recv_t, src_r),
    ])
    for req in reqs:
        req.wait()
    torch.cuda.synchronize()
    assert torch.allclose(recv_t, torch.full_like(recv_t, float(src_r + 100))), "P2P mismatch"

    color = rank // 4
    pg = dist.new_group(ranks=list(range(color * 4, (color + 1) * 4)))
    sub_t = torch.full((64,), float(rank + 1), device="cuda", dtype=torch.float32)
    dist.all_reduce(sub_t, group=pg)
    torch.cuda.synchronize()
    exp_sub = float(sum(range(color * 4 + 1, (color + 1) * 4 + 1)))
    assert torch.allclose(sub_t, torch.full_like(sub_t, exp_sub)), "Split group mismatch"
    dist.destroy_process_group(pg)

    if rank == 0:
        print("[PASS] 8x torchrun functional correctness (AllReduce/Broadcast/AllGather/ReduceScatter/P2P/Split)")


def run_soak(rank: int, world: int, rounds: int):
    small = torch.empty(2048, device="cuda", dtype=torch.float16)
    big = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.float16)  # 128 MiB
    for rnd in range(rounds):
        val = float((rnd % 7) + 1)
        small.fill_(val)
        dist.all_reduce(small)
        torch.cuda.synchronize()
        exp = val * world
        assert torch.allclose(small, torch.full_like(small, exp)), f"soak small mismatch rnd={rnd} rank={rank}"
        if rnd % 5 == 0:
            big.fill_(1.0)
            dist.all_reduce(big)
            torch.cuda.synchronize()
            assert big[0].item() == float(world) and big[-1].item() == float(world), (
                f"soak big mismatch rnd={rnd} rank={rank}"
            )
    dist.barrier()
    if rank == 0:
        print(f"[PASS] {rounds}-round 8x multi-process soak completed cleanly")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soak-only", action="store_true")
    parser.add_argument("--out", default="/root/m10_8x_logs/nccl_8x_bench.json")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 8, f"Expected 8 ranks, got {world}"

    soak_rounds = int(os.environ.get("AMDA_SOAK_ROUNDS", "25"))
    if args.soak_only:
        run_soak(rank, world, soak_rounds)
        dist.destroy_process_group()
        return

    run_functional(rank, world)

    results = [
        bench_allreduce("4KiB_f16", 4 * 1024, torch.float16, world, rank, iters=200, warmup=20),
        bench_allreduce("4KiB_f32", 4 * 1024, torch.float32, world, rank, iters=200, warmup=20),
        bench_allreduce("256KiB_f16", 256 * 1024, torch.float16, world, rank, iters=100, warmup=10),
        bench_allreduce("128MiB_f16", 128 * 1024 * 1024, torch.float16, world, rank, iters=20, warmup=5),
        bench_allreduce("128MiB_f32", 128 * 1024 * 1024, torch.float32, world, rank, iters=20, warmup=5),
        bench_allreduce("256MiB_f32", 256 * 1024 * 1024, torch.float32, world, rank, iters=15, warmup=5),
    ]

    if rank == 0:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({"world_size": world, "results": results}, fh, indent=2)
        by_name = {r["name"]: r for r in results}
        r4k = by_name["4KiB_f16"]
        r128 = by_name["128MiB_f32"]
        lat_check = r4k["graph_us"] if r4k["graph_us"] is not None else r4k["eager_us"]
        bw_check = max(r128["eager_busbw_gbs"], r128["graph_busbw_gbs"] or 0.0)
        print(f"GATE_4KIB_US={lat_check:.2f} (target <= 25.0, graph={r4k['graph_us'] is not None})")
        print(f"GATE_128MIB_BUSBW_GBS={bw_check:.2f} (target >= 265.0)")
        if os.environ.get("AMDA_STRICT_GATES", "0") == "1":
            assert lat_check <= 25.0, f"4 KiB AllReduce {lat_check:.2f}us > 25us gate"
            assert bw_check >= 265.0, f"128 MiB busbw {bw_check:.2f} GB/s < 265 GB/s gate"

    run_soak(rank, world, soak_rounds)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
