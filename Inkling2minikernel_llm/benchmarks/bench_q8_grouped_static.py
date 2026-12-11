"""Static vs grouped Q8 expert GEMM at decode and prefill shapes.

Writes results/q8-grouped-static/bench.csv. Run from the package dir:
    python benchmarks/bench_q8_grouped_static.py
"""

from __future__ import annotations

import csv
import pathlib
import time

import torch

from kernels.q8_grouped_gemm import q8_grouped_expert_gemm
from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static

E = 128
ITERS = 200


def bench(fn, iters=ITERS):
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # us


def main():
    generator = torch.Generator(device="cpu").manual_seed(0)
    rows = []
    for in_dim, out_dim, label in (
        (2304, 2304, "gate_up"),
        (1152, 2304, "down"),
    ):
        scales = (
            torch.rand(E, out_dim, in_dim // 32, generator=generator)
            * 0.001
            + 0.0003
        ).to(device="cuda", dtype=torch.float16)
        quants = torch.randint(
            -127,
            128,
            (E, out_dim, in_dim // 32, 32),
            generator=generator,
        ).to(device="cuda", dtype=torch.int8)
        for tokens in (1, 128):
            x = torch.randn(
                (tokens, in_dim), device="cuda", dtype=torch.bfloat16
            )
            ids = torch.randint(0, E, (tokens, 8), device="cuda")
            t_grouped = bench(
                lambda: q8_grouped_expert_gemm(x, ids, scales, quants)
            )
            t_static = bench(
                lambda: q8_grouped_expert_gemm_static(
                    x, ids, scales, quants
                )
            )
            # Wall-clock per call (includes host launch path) at decode.
            def wall(fn, iters=50):
                fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) / iters * 1e6

            w_grouped = wall(
                lambda: q8_grouped_expert_gemm(x, ids, scales, quants)
            )
            w_static = wall(
                lambda: q8_grouped_expert_gemm_static(
                    x, ids, scales, quants
                )
            )
            row = {
                "matrix": label,
                "tokens": tokens,
                "in_dim": in_dim,
                "out_dim": out_dim,
                "grouped_us": round(t_grouped, 2),
                "static_us": round(t_static, 2),
                "grouped_wall_us": round(w_grouped, 2),
                "static_wall_us": round(w_static, 2),
                "static_vs_grouped_gpu": round(
                    t_grouped / max(t_static, 1e-9), 3
                ),
            }
            rows.append(row)
            print(row)

    out_dir = pathlib.Path("results/q8-grouped-static")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
