"""Prefill (flash-style) vs decode attention kernel at prefill shapes.

Writes results/prefill-attention/bench.csv. Run from the package dir:
    python benchmarks/bench_prefill_attention.py
"""

from __future__ import annotations

import csv
import pathlib

import torch

from kernels.decode_attention import decode_attention
from kernels.prefill_attention import prefill_attention

H, KV, D, R, EXTENT = 12, 4, 192, 128, 1024
ITERS = 20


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
    return s.elapsed_time(e) / iters


def main():
    rows = []
    for T in (128, 512, 2048):
        q = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(KV, T, D, device="cuda", dtype=torch.bfloat16)
        values = torch.randn(KV, T, D, device="cuda", dtype=torch.bfloat16)
        rel = torch.randn(T, H, R, device="cuda", dtype=torch.bfloat16)
        table = torch.randn(EXTENT, R, device="cuda", dtype=torch.bfloat16)
        sink = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(T, device="cuda")
        for sliding, window in ((False, 1024), (True, 1024)):
            t_dec = bench(
                lambda: decode_attention(
                    q, keys, values, rel, table, sink, pos, pos,
                    sliding=sliding, window=window, rounding="bf16",
                )
            )
            t_pre = bench(
                lambda: prefill_attention(
                    q, keys, values, rel, table, sink, pos, pos,
                    sliding=sliding, window=window, rounding="bf16",
                )
            )
            row = {
                "tokens": T,
                "sliding": sliding,
                "window": window,
                "decode_ms": round(t_dec, 4),
                "prefill_ms": round(t_pre, 4),
                "prefill_vs_decode": round(t_dec / t_pre, 3),
            }
            rows.append(row)
            print(row)

    out_dir = pathlib.Path("results/prefill-attention")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
