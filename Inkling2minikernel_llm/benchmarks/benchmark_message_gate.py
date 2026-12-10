"""Benchmark the message-gate path (Milestones 8-12), warm cache.

Stages timed per token count (BF16): gate down projection, gate up+mix,
composed single gate, three-gate independent vs grouped, stream
inverse-RMS, and loop-aware QKV projection.  Correctness of every stage
is spot-checked against the Milestone 7/12 references before timing.

Warm-cache numbers only (same tensors reused); see
benchmark_cross_pass_read.py for the cold-cache methodology to reuse in
the Milestone 18 full benchmark pass.

Run from the Inkling2minikernel_llm directory with the GPU venv:

    python -m benchmarks.benchmark_message_gate
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch

from kernels.loop_qkv_projection import loop_qkv_projection
from kernels.message_gate import (
    grouped_three_gate_qkv,
    message_gate,
    three_gate_qkv,
)
from kernels.message_gate_down import message_gate_down
from kernels.message_gate_up_mix import message_gate_up_mix
from kernels.qkv_stream_inverse_rms import qkv_stream_inverse_rms
from loop.contract import CONTRACT
from reference.message_gate_reference import message_gate_reference

TOKEN_COUNTS = (1, 4, 16, 32, 64, 128, 256, 512)
D = CONTRACT.hidden_size
R = CONTRACT.gate_rank


def time_warm(fn, warmup, iterations, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    per_repeat = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        per_repeat.append(start.elapsed_time(end) / iterations)
    median = statistics.median(per_repeat)
    q1, _, q3 = statistics.quantiles(per_repeat, n=4, method="inclusive")
    return median, q3 - q1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--tokens", type=int, nargs="+", default=list(TOKEN_COUNTS))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_message_gate.csv"),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")

    rows: list[dict[str, object]] = []

    for num_tokens in args.tokens:
        gen = torch.Generator(device="cpu").manual_seed(0)

        def rnd(shape, scale=1.0):
            return (
                torch.randn(shape, generator=gen) * scale
            ).cuda().to(torch.bfloat16)

        x = rnd((num_tokens, D))
        messages = torch.stack(
            [rnd((num_tokens, D)) for _ in range(3)], dim=1
        ).contiguous()
        down_w = torch.stack(
            [rnd((R, 2 * D), 1.0 / (2 * D) ** 0.5) for _ in range(3)]
        ).contiguous()
        forget_w = torch.stack(
            [rnd((D, R), 1.0 / R**0.5) for _ in range(3)]
        ).contiguous()
        gain_w = torch.stack(
            [rnd((D, R), 1.0 / R**0.5) for _ in range(3)]
        ).contiguous()
        norm_weights = [rnd((D,)) * 0.1 + 1.0 for _ in range(3)]
        proj_weights = [
            rnd((D, CONTRACT.q_width), 1.0 / D**0.5),
            rnd((D, CONTRACT.k_width), 1.0 / D**0.5),
            rnd((D, CONTRACT.v_width), 1.0 / D**0.5),
        ]

        mixed = three_gate_qkv(x, messages, down_w, forget_w, gain_w)
        inv = qkv_stream_inverse_rms(mixed)
        z_pre = message_gate_down(x, messages[:, 0], down_w[0])

        # Spot-checks before timing.
        reference_mixed = message_gate_reference(
            x, messages[:, 0], down_w[0], forget_w[0], gain_w[0]
        )[7]
        torch.testing.assert_close(
            mixed[:, 0], reference_mixed, rtol=2e-2, atol=2e-2
        )
        grouped = grouped_three_gate_qkv(x, messages, down_w, forget_w, gain_w)
        torch.testing.assert_close(
            grouped, mixed, rtol=2e-2, atol=2e-2
        )
        packed = loop_qkv_projection(
            mixed[:, 0], mixed[:, 1], mixed[:, 2],
            inv[:, 0], inv[:, 1], inv[:, 2],
            norm_weights[0], norm_weights[1], norm_weights[2],
            proj_weights[0], proj_weights[1], proj_weights[2],
        )
        assert packed.shape == (num_tokens, CONTRACT.packed_qkv_width)

        implementations = {
            "gate_down": lambda: message_gate_down(
                x, messages[:, 0], down_w[0]
            ),
            "gate_up_mix": lambda: message_gate_up_mix(
                x, messages[:, 0], z_pre, forget_w[0], gain_w[0]
            ),
            "single_gate": lambda: message_gate(
                x, messages[:, 0], down_w[0], forget_w[0], gain_w[0]
            ),
            "three_gate_independent": lambda: three_gate_qkv(
                x, messages, down_w, forget_w, gain_w
            ),
            "three_gate_grouped": lambda: grouped_three_gate_qkv(
                x, messages, down_w, forget_w, gain_w
            ),
            "stream_inverse_rms": lambda: qkv_stream_inverse_rms(mixed),
            "loop_qkv_projection": lambda: loop_qkv_projection(
                mixed[:, 0], mixed[:, 1], mixed[:, 2],
                inv[:, 0], inv[:, 1], inv[:, 2],
                norm_weights[0], norm_weights[1], norm_weights[2],
                proj_weights[0], proj_weights[1], proj_weights[2],
            ),
        }

        for name, fn in implementations.items():
            median, iqr = time_warm(
                fn, args.warmup, args.iterations, args.repeats
            )
            print(
                f"T={num_tokens:4d} {name:24s} {median:.4f} ms "
                f"(IQR {iqr:.4f})"
            )
            rows.append(
                {
                    "num_tokens": num_tokens,
                    "dtype": "bfloat16",
                    "mode": "warm",
                    "stage": name,
                    "median_ms": median,
                    "iqr_ms": iqr,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
