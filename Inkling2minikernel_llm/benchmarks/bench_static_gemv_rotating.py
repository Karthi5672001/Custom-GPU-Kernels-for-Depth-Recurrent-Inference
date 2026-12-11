"""Static Q8 GEMV under rotating experts (cold-streaming decode shape).

Rotating expert ids force DRAM streaming (like real decode across
48 visits) instead of the L2-warm fixed-id loop.  Writes
results/static-gemv-rotating/bench.csv. Run from the package dir:
    python benchmarks/bench_static_gemv_rotating.py
"""

from __future__ import annotations

import csv
import pathlib

import torch

from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static

ITERS = 100


def bench_rotating(fn, iters=ITERS):
    ids_list = [
        torch.tensor(
            [[(i * 8 + j) % 128 for j in range(8)]], device="cuda"
        )
        for i in range(iters)
    ]
    for ids in ids_list[:5]:
        fn(ids)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for ids in ids_list:
        fn(ids)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000


def main():
    rows = []
    for IN, OUT, label in ((2304, 2304, "gate_up"), (1152, 2304, "down")):
        E = 128
        g = torch.Generator(device="cpu").manual_seed(0)
        scales = (
            torch.rand(E, OUT, IN // 32, generator=g) * 0.001 + 0.0003
        ).to(device="cuda", dtype=torch.float16)
        quants = torch.randint(
            -127, 128, (E, OUT, IN // 32, 32), generator=g
        ).to(device="cuda", dtype=torch.int8)
        x = torch.randn((1, IN), device="cuda", dtype=torch.bfloat16)
        t = bench_rotating(
            lambda ids: q8_grouped_expert_gemm_static(
                x, ids, scales, quants
            )
        )
        row = {"matrix": label, "in_dim": IN, "out_dim": OUT, "us": round(t, 2)}
        rows.append(row)
        print(row)

    out_dir = pathlib.Path("results/static-gemv-rotating")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
