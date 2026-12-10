"""Benchmark the fused four-way Triton cross-pass reader.

Compares, per token count (BF16 by default):

1. Triton kernel (production mode, messages only)
2. Fused PyTorch reference (materialises normalised sources)
3. Four independent PyTorch readers (one AttnRes reference call per
   stream, renormalising the sources each time)
4. torch.compile of the fused reference, when supported

Modes:

* warm: back-to-back iterations on the same tensors (L2-resident after
  warm-up).  Warm-up 100, iterations 1000, repeats 9, median/IQR.
* cold: a 256 MiB buffer is streamed through the cache between timed
  calls to thrash L2 (RTX 5090 L2 is 96 MiB), so each timed call reads
  its inputs from DRAM.  Bandwidth claims must use the cold numbers.

For the Triton kernel the compiled metadata (registers/thread, spills,
shared memory) and a theoretical register-limited occupancy are recorded.
These come from Triton ``CompiledKernel`` metadata, not Nsight Compute.

Run from the Inkling2minikernel_llm directory with the GPU venv:

    python -m benchmarks.benchmark_cross_pass_read
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch

from kernels.cross_pass_read import _cross_pass_read_kernel, cross_pass_read
from loop.contract import CONTRACT
from reference.attnres_read_reference import attnres_read_reference
from reference.cross_pass_read_reference import cross_pass_read_reference

TOKEN_COUNTS = (1, 4, 16, 32, 64, 128, 256, 512)
HIDDEN_SIZE = CONTRACT.hidden_size
COLD_BUFFER_BYTES = 256 * 1024 * 1024


def time_warm(fn, warmup, iterations, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    per_repeat_ms = []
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
    q1, _, q3 = statistics.quantiles(per_repeat_ms, n=4, method="inclusive")
    return median, q3 - q1


def time_cold(fn, buffer, iterations, repeats):
    samples_ms = []
    for _ in range(repeats):
        for _ in range(iterations):
            buffer.fill_(1)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples_ms.append(start.elapsed_time(end))

    median = statistics.median(samples_ms)
    q1, _, q3 = statistics.quantiles(samples_ms, n=4, method="inclusive")
    return median, q3 - q1


def independent_readers(sources, queries):
    messages = [
        attnres_read_reference(sources, queries[stream])[3]
        for stream in range(queries.shape[0])
    ]
    return torch.stack(messages, dim=1)


def kernel_profile(b2, b3, queries):
    """Launch once directly and report compiled-kernel metadata."""
    num_tokens = b2.shape[0]
    messages = torch.empty(
        (num_tokens, 4, HIDDEN_SIZE), device=b2.device, dtype=b2.dtype
    )
    scores = torch.empty(
        (num_tokens, 4, 2), device=b2.device, dtype=torch.float32
    )
    weights = torch.empty_like(scores)
    compiled = _cross_pass_read_kernel[(num_tokens,)](
        b2,
        b3,
        queries,
        messages,
        scores,
        weights,
        b2.stride(0),
        b3.stride(0),
        queries.stride(0),
        messages.stride(0),
        messages.stride(1),
        scores.stride(0),
        scores.stride(1),
        HIDDEN_SIZE=HIDDEN_SIZE,
        NUM_STREAMS=4,
        BLOCK_STREAMS=4,
        BLOCK_CHUNK=1024,
        SCORE_SCALE=1.0 / (HIDDEN_SIZE ** 0.5),
        EPSILON=1e-6,
        RETURN_DEBUG=True,
        num_warps=8,
    )
    torch.cuda.synchronize()

    threads_per_block = 8 * 32
    regs_per_block = compiled.n_regs * threads_per_block
    # Theoretical, register-limited occupancy assuming 65536 registers
    # and 1536 threads per SM (not a measured Nsight figure).
    blocks_by_regs = 65536 // max(regs_per_block, 1)
    blocks_by_threads = 1536 // threads_per_block
    blocks_per_sm = min(blocks_by_regs, blocks_by_threads)
    occupancy = blocks_per_sm * threads_per_block / 1536.0

    return {
        "n_regs": compiled.n_regs,
        "n_spills": compiled.n_spills,
        "shared_bytes": compiled.metadata.shared,
        "theoretical_occupancy": occupancy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cold-iterations", type=int, default=100)
    parser.add_argument("--cold-repeats", type=int, default=5)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=list(TOKEN_COUNTS),
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Do not attempt the torch.compile comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_cross_pass_read.csv"),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")

    compiled_ref = None
    compile_status = "skipped"
    if not args.skip_compile:
        try:
            candidate = torch.compile(cross_pass_read_reference)
            probe_b2 = torch.randn(
                (2, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16
            )
            probe_b3 = torch.randn_like(probe_b2)
            probe_q = torch.randn(
                (4, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16
            )
            probe_out = candidate(probe_b2, probe_b3, probe_q)
            probe_ref = cross_pass_read_reference(probe_b2, probe_b3, probe_q)
            torch.testing.assert_close(
                probe_out[3], probe_ref[3], rtol=2e-2, atol=2e-2
            )
            compiled_ref = candidate
            compile_status = "available"
        except Exception as exc:  # noqa: BLE001 - report and continue
            compile_status = f"unavailable ({type(exc).__name__})"
    print(f"torch.compile fused reference: {compile_status}")

    cold_buffer = torch.empty(
        COLD_BUFFER_BYTES, device="cuda", dtype=torch.uint8
    )

    rows: list[dict[str, object]] = []

    for num_tokens in args.tokens:
        generator = torch.Generator(device="cpu").manual_seed(0)
        b2 = torch.randn(
            (num_tokens, HIDDEN_SIZE), generator=generator
        ).cuda().to(torch.bfloat16)
        b3 = torch.randn(
            (num_tokens, HIDDEN_SIZE), generator=generator
        ).cuda().to(torch.bfloat16)
        queries = torch.randn(
            (4, HIDDEN_SIZE), generator=generator
        ).cuda().to(torch.bfloat16)
        sources = torch.stack((b2, b3), dim=1)

        profile = kernel_profile(b2, b3, queries)
        print(
            f"T={num_tokens:4d} kernel regs={profile['n_regs']} "
            f"spills={profile['n_spills']} "
            f"shared={profile['shared_bytes']}B "
            f"theoretical occupancy={profile['theoretical_occupancy']:.3f}"
        )

        implementations = {
            "triton": lambda: cross_pass_read(b2, b3, queries),
            "eager_fused": lambda: cross_pass_read_reference(
                b2, b3, queries
            )[3],
            "eager_independent_x4": lambda: independent_readers(
                sources, queries
            ),
        }
        if compiled_ref is not None:
            implementations["compile_fused"] = lambda: compiled_ref(
                b2, b3, queries
            )[3]

        # Correctness spot-check every implementation at this shape.
        reference_messages = cross_pass_read_reference(b2, b3, queries)[3]
        for name, fn in implementations.items():
            torch.testing.assert_close(
                fn(), reference_messages, rtol=2e-2, atol=2e-2
            )

        for mode in ("warm", "cold"):
            medians: dict[str, float] = {}
            for name, fn in implementations.items():
                if mode == "warm":
                    median, iqr = time_warm(
                        fn, args.warmup, args.iterations, args.repeats
                    )
                else:
                    median, iqr = time_cold(
                        fn,
                        cold_buffer,
                        args.cold_iterations,
                        args.cold_repeats,
                    )
                medians[name] = median
                print(
                    f"T={num_tokens:4d} {mode:4s} {name:20s} "
                    f"{median:.4f} ms (IQR {iqr:.4f})"
                )
                rows.append(
                    {
                        "num_tokens": num_tokens,
                        "dtype": "bfloat16",
                        "mode": mode,
                        "implementation": name,
                        "median_ms": median,
                        "iqr_ms": iqr,
                        "speedup_vs_eager_fused": "",
                        "n_regs": profile["n_regs"]
                        if name == "triton"
                        else "",
                        "n_spills": profile["n_spills"]
                        if name == "triton"
                        else "",
                        "shared_bytes": profile["shared_bytes"]
                        if name == "triton"
                        else "",
                        "theoretical_occupancy": (
                            profile["theoretical_occupancy"]
                            if name == "triton"
                            else ""
                        ),
                    }
                )

            eager_median = medians["eager_fused"]
            for row in rows:
                if (
                    row["num_tokens"] == num_tokens
                    and row["mode"] == mode
                ):
                    row["speedup_vs_eager_fused"] = (
                        eager_median / float(row["median_ms"])
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
