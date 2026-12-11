"""Cross+down fusion: unsplit vs stream/rank-split vs unfused sequence.

Writes results/cross-gate-down-split/bench.csv. Run from the package dir:
    python benchmarks/bench_cross_gate_down_split.py
"""

from __future__ import annotations

import csv
import pathlib

import torch

from kernels.cross_gate_down_fusion import (
    fused_cross_gate_down,
    fused_cross_gate_down_split,
)
from kernels.cross_pass_read import cross_pass_read
from kernels.message_gate_down import grouped_message_gate_down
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
    for T in (1, 128, 512, 2048):
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        b2 = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        b3 = torch.randn((T, D), generator=g).cuda().to(torch.bfloat16)
        queries = torch.randn((4, D), generator=g).cuda().to(torch.bfloat16)
        down = (
            torch.randn((3, R, 2 * D), generator=g) / (2 * D) ** 0.5
        ).cuda().to(torch.bfloat16).contiguous()

        def unfused():
            msgs = cross_pass_read(b2, b3, queries)
            return grouped_message_gate_down(
                x, msgs[:, :3].contiguous(), down
            )

        t_unfused = bench(unfused)
        t_unsplit = bench(
            lambda: fused_cross_gate_down(x, b2, b3, queries, down)
        )
        row = {
            "tokens": T,
            "unfused_us": round(t_unfused, 2),
            "unsplit_us": round(t_unsplit, 2),
        }
        for rb in (1, 2, 4):
            t = bench(
                lambda rb=rb: fused_cross_gate_down_split(
                    x, b2, b3, queries, down, rank_blocks=rb
                )
            )
            row[f"split_rb{rb}_us"] = round(t, 2)
            row[f"split_rb{rb}_vs_unsplit"] = round(t_unsplit / t, 3)
        rows.append(row)
        print(row)

    out_dir = pathlib.Path("results/cross-gate-down-split")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
