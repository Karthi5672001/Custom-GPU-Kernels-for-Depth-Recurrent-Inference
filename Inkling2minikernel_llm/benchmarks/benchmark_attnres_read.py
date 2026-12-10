"""Benchmark the Triton AttnRes read against the PyTorch reference.

Settings follow the development plan: warm-up 100, iterations 1000,
repeats 9, median latency with IQR.  The Triton path runs in production
mode (mixed state only, no debug outputs); the eager baseline is the full
PyTorch reference, which also materialises normalised sources.

Run with the GPU venv from the Inkling2minikernel_llm directory:

    python -m benchmarks.benchmark_attnres_read
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch

from kernels.attnres_read import attnres_read
from loop.contract import CONTRACT
from reference.attnres_read_reference import (
    attnres_read_reference,
)

TOKEN_COUNTS = (1, 4, 16, 32, 64, 128, 256, 512)
SOURCE_COUNTS = (2, 3, 4, 5)
HIDDEN_SIZE = CONTRACT.hidden_size


def time_repeated(fn, warmup: int, iterations: int, repeats: int) -> tuple[float, float]:
    """Return (median, IQR) of per-iteration latency in ms over repeats."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    per_repeat_ms: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        per_repeat_ms.append(start.elapsed_time(end) / iterations)

    median = statistics.median(per_repeat_ms)
    q1, _, q3 = statistics.quantiles(
        per_repeat_ms, n=4, method="inclusive"
    )
    return median, q3 - q1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warmup", type=int, default=100, help="Warm-up iterations."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Measured iterations per repeat.",
    )
    parser.add_argument(
        "--repeats", type=int, default=9, help="Independent timing repeats."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_attnres_read.csv"),
        help="CSV output path.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")

    rows: list[dict[str, object]] = []

    for num_tokens in TOKEN_COUNTS:
        for num_sources in SOURCE_COUNTS:
            generator = torch.Generator(device="cpu").manual_seed(0)
            states = torch.randn(
                (num_tokens, num_sources, HIDDEN_SIZE),
                generator=generator,
            ).cuda().to(torch.bfloat16)
            query = torch.randn(
                (HIDDEN_SIZE,), generator=generator
            ).cuda().to(torch.bfloat16)

            # Correctness spot-check before timing this shape.
            mixed = attnres_read(states, query)
            _, _, _, ref_mixed = attnres_read_reference(states, query)
            torch.testing.assert_close(
                mixed, ref_mixed, rtol=2e-2, atol=2e-2
            )

            triton_ms, triton_iqr = time_repeated(
                lambda: attnres_read(states, query),
                args.warmup,
                args.iterations,
                args.repeats,
            )
            eager_ms, eager_iqr = time_repeated(
                lambda: attnres_read_reference(states, query),
                args.warmup,
                args.iterations,
                args.repeats,
            )

            speedup = eager_ms / triton_ms
            print(
                f"T={num_tokens:4d} S={num_sources}  "
                f"triton {triton_ms:.4f} ms (IQR {triton_iqr:.4f})  "
                f"eager {eager_ms:.4f} ms (IQR {eager_iqr:.4f})  "
                f"speedup {speedup:.2f}x"
            )
            rows.append(
                {
                    "num_tokens": num_tokens,
                    "num_sources": num_sources,
                    "dtype": "bfloat16",
                    "triton_ms": triton_ms,
                    "triton_iqr_ms": triton_iqr,
                    "eager_ms": eager_ms,
                    "eager_iqr_ms": eager_iqr,
                    "speedup": speedup,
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
