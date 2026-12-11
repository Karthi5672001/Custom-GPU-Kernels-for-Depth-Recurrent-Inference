"""Benchmark Q8_0 expert GEMV vs dequantized BF16 matmul (env-gated).

Requires the real GGUF (INKLING_GGUF_PATH or --gguf).  Times one expert
gate_up matrix (2304x2304) at T=1 (decode) and T=128 (small batch):
kernel reads Q8 blocks directly; baseline dequantizes once to BF16 and
uses torch matmul per call.

    python -m benchmarks.benchmark_q8_gemv --gguf <path>
"""

from __future__ import annotations

import argparse
import statistics

import torch

from kernels.q8_gemv import q8_gemv
from reference.gguf_loader import GGUFLoader


def time_warm(fn, warmup=20, iterations=200, repeats=5):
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
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--expert", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    loader = GGUFLoader(args.gguf)
    name = f"blk.{args.layer}.ffn_gate_up_exps.weight"
    scales, quants = loader.q8_matrix(name, args.expert, args.expert + 1)
    scales = scales.reshape(2304, 72).cuda()
    quants = quants.reshape(2304, 72, 32).cuda()
    dequant_bf16 = loader.tensor_outer_slice(
        name, args.expert, args.expert + 1
    )[0].cuda().to(torch.bfloat16).contiguous()
    print(f"expert {args.expert} scales {tuple(scales.shape)} "
          f"quants {tuple(quants.shape)}")

    for tokens in (1, 8, 128):
        x = torch.randn((tokens, 2304), device="cuda", dtype=torch.bfloat16)
        kernel_out = q8_gemv(x, scales, quants)
        ref_out = (dequant_bf16.float() @ x.float().T).T
        err = (kernel_out - ref_out).abs().max().item()
        k_ms, k_iqr = time_warm(lambda: q8_gemv(x, scales, quants))
        b_ms, b_iqr = time_warm(lambda: x @ dequant_bf16.T)
        print(
            f"T={tokens:4d} q8_gemv {k_ms:.4f} ms (IQR {k_iqr:.4f})  "
            f"bf16_matmul {b_ms:.4f} ms (IQR {b_iqr:.4f})  "
            f"err {err:.5f}  speedup {b_ms / k_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
