"""Capturable (static-metadata) grouped Q8 GEMM vs grouped wrapper.

Writes results/q8-grouped-capturable/bench.csv. Run from the package dir:
    python benchmarks/bench_q8_grouped_capturable.py
"""

from __future__ import annotations

import csv
import pathlib

import torch

from kernels.q8_grouped_gemm import (
    q8_grouped_expert_gemm,
    q8_grouped_expert_gemm_capturable,
)

E, IN, OUT = 128, 2304, 2304
ITERS = 100


def bench(fn, iters=ITERS):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000.0  # us


def main():
    g = torch.Generator(device="cpu").manual_seed(0)
    scales = (
        torch.rand(E, OUT, IN // 32, generator=g) * 0.001 + 0.0003
    ).to(device="cuda", dtype=torch.float16)
    quants = torch.randint(
        -127, 128, (E, OUT, IN // 32, 32), generator=g
    ).to(device="cuda", dtype=torch.int8)
    rows = []
    for T in (1, 128, 512, 2048):
        x = torch.randn((T, IN), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, E, (T, 8), device="cuda")
        t_grouped = bench(
            lambda: q8_grouped_expert_gemm(x, ids, scales, quants)
        )
        t_cap = bench(
            lambda: q8_grouped_expert_gemm_capturable(
                x, ids, scales, quants
            )
        )
        row = {
            "tokens": T,
            "grouped_us": round(t_grouped, 2),
            "capturable_us": round(t_cap, 2),
            "capturable_vs_grouped": round(t_grouped / t_cap, 3),
        }
        rows.append(row)
        print(row)

    out_dir = pathlib.Path("results/q8-grouped-capturable")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
