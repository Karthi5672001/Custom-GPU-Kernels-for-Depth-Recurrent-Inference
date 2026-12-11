"""Fused cross+gate mixed kernel vs executor's current gated sequence.

Executor gated stage today: cross_pass_read (messages) +
grouped_three_gate_qkv (down + up/mix kernels).  With adoption:
cross_pass_read (still needed for messages/MOE) +
fused_cross_gate_mixed (one kernel).  This bench compares the gate
stage alone (grouped vs fused) and the totals including cross read.

Writes results/fused-gate-mixed/bench.csv. Run from the package dir:
    python benchmarks/bench_fused_gate_mixed.py
"""

from __future__ import annotations

import csv
import pathlib

import torch

from kernels.cross_gate_down_fusion import fused_cross_gate_mixed
from kernels.cross_pass_read import cross_pass_read
from kernels.message_gate import grouped_three_gate_qkv
from loop.contract import CONTRACT

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
ITERS = 200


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
    rows = []
    for T in (1, 128, 512):
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        b2 = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        b3 = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        queries = torch.randn((4, D), generator=g).cuda().to(torch.bfloat16)
        down = (
            torch.randn((3, R, 2 * D), generator=g) / (2 * D) ** 0.5
        ).cuda().to(torch.bfloat16).contiguous()
        forget = (
            torch.randn((3, D, R), generator=g) / R**0.5
        ).cuda().to(torch.bfloat16).contiguous()
        gain = (
            torch.randn((3, D, R), generator=g) / R**0.5
        ).cuda().to(torch.bfloat16).contiguous()
        messages = cross_pass_read(b2, b3, queries)[:, :3].contiguous()

        def grouped():
            return grouped_three_gate_qkv(
                x, messages, down, forget, gain
            )

        def fused():
            return fused_cross_gate_mixed(
                x, b2, b3, queries, down, forget, gain
            )

        def total_current():
            msgs = cross_pass_read(b2, b3, queries)
            return grouped_three_gate_qkv(
                x, msgs[:, :3].contiguous(), down, forget, gain
            )

        def total_fused():
            msgs = cross_pass_read(b2, b3, queries)
            return fused_cross_gate_mixed(
                x, b2, b3, queries, down, forget, gain
            ), msgs

        t_grouped = bench(grouped)
        t_fused = bench(fused)
        t_tot_cur = bench(total_current)
        t_tot_fused = bench(total_fused)
        row = {
            "tokens": T,
            "grouped_gate_us": round(t_grouped, 2),
            "fused_mixed_us": round(t_fused, 2),
            "gate_speedup": round(t_grouped / t_fused, 3),
            "total_current_us": round(t_tot_cur, 2),
            "total_fused_us": round(t_tot_fused, 2),
            "total_speedup": round(t_tot_cur / t_tot_fused, 3),
        }
        rows.append(row)
        print(row)

    out_dir = pathlib.Path("results/fused-gate-mixed")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
