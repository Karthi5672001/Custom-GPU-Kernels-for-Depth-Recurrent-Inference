"""CUTLASS GEMM status benchmark (RTX 5090, sm_120).

Findings encoded here (see docs/loop_development_status.md):
- CUTLASS 3.x SM120 warp-specialized collectives only support
  F8F6F4 (FP8/FP6/FP4) MMA -- plain BF16 instantiation static-asserts
  ("SM120 TmaWarpSpecialized builder currently only supports F8F6F4
  MMA"). The FP8 collective compiles but the kernels produced fault
  with misaligned shared-memory accesses under compute-sanitizer in
  the configurations tried (128x128x128 tile, FP32 and BF16
  epilogues); FP8 is also outside this project's BF16 scope.
- The legacy ``cutlass::gemm::device::Gemm`` BF16 kernel builds and
  is correct on sm_120, but its per-call host overhead (~0.18 ms)
  makes it 4-10x slower than torch/cuBLAS at our shapes.

This script builds the legacy BF16 kernel via torch's load_inline
(requires CUTLASS checkout + MSVC env + ninja; see status doc) and
benchmarks it against torch. Run under vcvars64 with the GPU venv:
    python benchmarks/bench_cutlass_gemm.py
Writes results/cutlass-gemm/bench.csv.
"""

from __future__ import annotations

import csv
import os
import pathlib

import torch
from torch.utils.cpp_extension import load_inline

CUTLASS_DIR = os.environ.get(
    "CUTLASS_DIR",
    r"C:\Users\Karthi\AppData\Local\Temp\opencode\cutlass",
)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/util/host_tensor.h>

torch::Tensor bf16_gemm(torch::Tensor A, torch::Tensor B) {
    const int64_t M = A.size(0);
    const int64_t K = A.size(1);
    const int64_t N = B.size(1);
    auto C = torch::empty({M, N}, A.options().dtype(torch::kFloat32));
    using Gemm = cutlass::gemm::device::Gemm<
        cutlass::bfloat16_t, cutlass::layout::RowMajor,
        cutlass::bfloat16_t, cutlass::layout::RowMajor,
        float, cutlass::layout::RowMajor,
        float>;
    Gemm gemm;
    typename Gemm::Arguments args(
        {static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)},
        {(cutlass::bfloat16_t*)A.data_ptr(), static_cast<int>(A.stride(0))},
        {(cutlass::bfloat16_t*)B.data_ptr(), static_cast<int>(B.stride(0))},
        {(float*)C.data_ptr(), static_cast<int>(C.stride(0))},
        {(float*)C.data_ptr(), static_cast<int>(C.stride(0))},
        {1.0f, 0.0f});
    cutlass::Status status = gemm(args);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS GEMM failed");
    }
    return C;
}
"""

CPP_SRC = "torch::Tensor bf16_gemm(torch::Tensor A, torch::Tensor B);"


def build():
    return load_inline(
        name="cutlass_legacy_bf16_bench",
        cpp_sources=[CPP_SRC],
        cuda_sources=[CUDA_SRC],
        functions=["bf16_gemm"],
        extra_include_paths=[
            CUTLASS_DIR + r"\include",
            CUTLASS_DIR + r"\tools\util\include",
        ],
        extra_cuda_cflags=[
            "-arch=sm_120",
            "-O3",
            "--expt-relaxed-constexpr",
            "-Xcompiler",
            "/Zc:preprocessor",
        ],
        verbose=False,
    )


def bench(fn, iters=100):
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
    mod = build()
    rows = []
    for T in (1, 128, 512, 2048):
        A = torch.randn((T, 2304), device="cuda", dtype=torch.bfloat16)
        B = (
            torch.randn((2304, 3072), device="cuda", dtype=torch.bfloat16)
            / 48.0
        )
        out = mod.bf16_gemm(A, B)
        ref = A.float() @ B.float()
        err = (out - ref).abs().max().item()
        tc = bench(lambda: mod.bf16_gemm(A, B))
        tt = bench(lambda: A @ B)
        row = {
            "tokens": T,
            "k": 2304,
            "n": 3072,
            "max_err": round(err, 6),
            "cutlass_legacy_ms": round(tc, 4),
            "torch_ms": round(tt, 4),
            "speedup": round(tt / tc, 3),
        }
        rows.append(row)
        print(row)

    out_dir = pathlib.Path("results/cutlass-gemm")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
