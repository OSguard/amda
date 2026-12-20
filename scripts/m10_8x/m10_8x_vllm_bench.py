#!/usr/bin/env python3
"""Head-to-head vLLM V1 TP=8 benchmark harness for AMDA vs Stock ROCm 10.2.

Measures:
  - Engine cold-init wall time (including compile + KV cache + CUDA graph capture)
  - Cleanroom /proc/self/maps check (when --backend amda)
  - Greedy parity output (exact string for AMDA vs ROCm diffing)
  - Batch-size sweep (default 1, 4, 8, 32, 128): latency (ms/tok) and output tok/s
  - Writes structured JSON summary for side-by-side comparison.
"""
import argparse
import json
import os
import statistics
import time


def check_cleanroom_maps():
    maps = open("/proc/self/maps").read().splitlines()
    bad = [l for l in maps if "/opt/rocm" in l or "/site-packages/nvidia/" in l or "librccl" in l]
    assert not bad, f"BAD_MAPS={len(bad)}: {bad[:5]}"
    return 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["amda", "rocm"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.add_argument("--disable-custom-all-reduce", action="store_true")
    p.add_argument("--batch-sizes", default="1,4,8,32,128")
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    import vllm
    from vllm import LLM, SamplingParams

    bad_maps = check_cleanroom_maps() if args.backend == "amda" else None
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]

    t_init0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
        enforce_eager=False,
    )
    init_s = time.perf_counter() - t_init0

    # 1. Greedy parity check
    greedy_prompt = "Explain how AMD CDNA3 matrix instructions work in two short sentences."
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=48)
    t_g0 = time.perf_counter()
    greedy_out = llm.generate([greedy_prompt], greedy_sp, use_tqdm=False)[0].outputs[0].text
    greedy_s = time.perf_counter() - t_g0

    # Warmup batch
    base_prompt = " ".join(["benchmark"] * max(1, args.prompt_len))
    sp = SamplingParams(temperature=0.0, max_tokens=args.output_len, ignore_eos=True)
    llm.generate([base_prompt], sp, use_tqdm=False)

    # 2. Batch-size throughput & ITL estimate sweep
    # Note: offline LLM.generate gives end-to-end batch time; for true per-token
    # median/p99 ITL under Poisson arrivals, also run `vllm bench serve`.
    sweep = []
    for bs in batch_sizes:
        prompts = [base_prompt] * bs
        times_s = []
        total_out_toks = 0
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            dt = time.perf_counter() - t0
            times_s.append(dt)
            total_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        med_s = statistics.median(times_s)
        sorted_t = sorted(times_s)
        max_s = sorted_t[-1]
        out_tps = total_out_toks / med_s if med_s > 0 else 0.0
        # Approximate per-output-token step latency (ms/tok) across batch
        approx_itl_ms = (med_s * 1e3) / max(1, args.output_len)
        row = {
            "batch_size": bs,
            "median_s": round(med_s, 4),
            "max_s": round(max_s, 4),
            "out_tokens": total_out_toks,
            "out_tok_per_s": round(out_tps, 2),
            "approx_step_ms_per_tok": round(approx_itl_ms, 3),
        }
        sweep.append(row)
        print(f"[SWEEP] bs={bs:3d} med={med_s:.3f}s out_tok/s={out_tps:.1f} approx_ms/tok={approx_itl_ms:.2f}")

    if args.backend == "amda":
        bad_maps = check_cleanroom_maps()

    summary = {
        "backend": args.backend,
        "vllm_version": vllm.__version__,
        "model": args.model,
        "dtype": args.dtype,
        "tp": args.tp,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "prompt_len_words": args.prompt_len,
        "output_len_tokens": args.output_len,
        "init_s": round(init_s, 2),
        "greedy_s": round(greedy_s, 2),
        "greedy_text": greedy_out,
        "bad_maps": bad_maps,
        "sweep": sweep,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[DONE] backend={args.backend} init={init_s:.2f}s greedy={greedy_s:.2f}s bad_maps={bad_maps} out={args.out}")
    print(f"[GREEDY] {greedy_out!r}")


if __name__ == "__main__":
    main()
