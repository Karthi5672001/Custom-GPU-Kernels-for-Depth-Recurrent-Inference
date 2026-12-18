"""Optional hand-written CUDA warp-per-row Q8 GEMV.

Builds ``q8_gemv_warp.cu`` (next to this file) via torch's
``load_inline`` on first use; the build is cached in
``TORCH_EXTENSIONS_DIR``.  Any failure to build (no MSVC / nvcc /
ninja in the serving environment) disables it and callers fall back
to the Triton kernel -- the serving path never breaks, it just runs
at Triton speed.  ``INK2_CUDA_GEMV=0`` forces it off.

Measured (cold rotating experts, RTX 5090): down-shape 24.0 us vs
35.4 us Triton (941 vs 637 GB/s); gate-shape par.  Opt-in only
(``INK2_CUDA_GEMV=1``): its reduction order differs from the Triton
kernels, and although per call it is exact to one BF16 ulp, that
amplifies across the 48-visit schedule to ~28 logits end-to-end --
beyond the project's BF16 tolerance convention -- so it is not the
default even under the relaxed anchor.  The router must stay FP32
(its weights are FP32; BF16 rounding there changes expert
selection, measured 28-logit divergence).
"""

from __future__ import annotations

import functools
import os
import sys

import torch

_CPP_DECL = (
    "torch::Tensor q8_gemv_warp(torch::Tensor x, torch::Tensor scales, "
    "torch::Tensor quants, torch::Tensor ids, int64_t stride_x_row, "
    "c10::optional<torch::Tensor> row_weights, bool round_bf16);"
    "torch::Tensor bf16_gemv_warp(torch::Tensor x, torch::Tensor w, "
    "int64_t stride_x_row);"
    "torch::Tensor bf16_gemv_gated(torch::Tensor ctx, torch::Tensor gate, "
    "torch::Tensor w);"
)
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q8_gemv_warp.cu")


@functools.lru_cache(maxsize=1)
def _module():
    # Opt-in.  Even with the oracle tests relaxed to BF16 tolerance,
    # this path diverges further end-to-end (one bf16-ulp per visit at
    # the rounding points amplifies across 48 visits to ~28 logits,
    # beyond the atol 6.0 convention), so it cannot be the default.
    if os.environ.get("INK2_CUDA_GEMV", "0") != "1":
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with open(_SRC, encoding="utf-8") as fh:
            src = fh.read()
        flags = ["-O3"]
        if sys.platform == "win32":
            flags += ["-Xcompiler", "/Zc:preprocessor"]
        return load_inline(
            name="q8_gemv_warp",
            cpp_sources=_CPP_DECL,
            cuda_sources=src,
            functions=["q8_gemv_warp", "bf16_gemv_warp", "bf16_gemv_gated"],
            extra_cuda_cflags=flags,
            verbose=False,
        )
    except Exception as ex:  # toolchain absent or build error: fall back
        print(
            f"q8_gemv_warp unavailable ({type(ex).__name__}: {ex}); "
            "using the Triton decode GEMM",
            flush=True,
        )
        return None


def cuda_gemv_available() -> bool:
    return _module() is not None


def q8_gemv_cuda(
    x: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
    ids: torch.Tensor,
    stride_x_row: int = 0,
    row_weights: torch.Tensor | None = None,
    round_bf16: bool = False,
) -> torch.Tensor | None:
    """Warp-per-row Q8 GEMV; ``None`` when the extension is unavailable.

    ``x``: FP32 ``[rows, in]`` (rows indexed by slot via ``ids``,
    ``stride_x_row`` selects the row -- 0 shares one row);
    ``ids``: int64 ``[slots]``; returns FP32 ``[slots, out]``.
    ``row_weights`` applies the MoE down epilogue (BF16 round iff
    ``round_bf16``, then multiply) -- deterministic, no atomics.
    """
    mod = _module()
    if mod is None:
        return None
    if ids.dtype != torch.int64:
        ids = ids.to(torch.int64)
    return mod.q8_gemv_warp(
        x, scales, quants, ids, int(stride_x_row), row_weights, bool(round_bf16)
    )


def bf16_gemv_cuda(
    x: torch.Tensor,
    w: torch.Tensor,
    stride_x_row: int = 0,
) -> torch.Tensor | None:
    """Warp-per-row BF16 GEMV; ``None`` when unavailable.

    ``x``: FP32 ``[rows, in]``; ``w``: BF16 ``[out, in]``; returns
    FP32 ``[rows, out]``.  Reduction order differs from cuBLAS, so
    callers gated by the oracle-exact anchor must stay opt-in.
    """
    mod = _module()
    if mod is None:
        return None
    return mod.bf16_gemv_warp(x, w, int(stride_x_row))


def bf16_gemv_gated(
    ctx: torch.Tensor,
    gate: torch.Tensor,
    w_t: torch.Tensor,
) -> torch.Tensor | None:
    """``bf16(ctx * sigmoid(gate)) @ w_t.T`` in one warp; None if unavailable.

    ``w_t``: BF16 ``[out, in]`` (transposed output projection).  The
    in-kernel BF16 round is the model's gate rounding point, so this
    replaces the gated-scale kernel + matmul with one launch.
    """
    mod = _module()
    if mod is None:
        return None
    return mod.bf16_gemv_gated(ctx, gate, w_t)


__all__ = [
    "cuda_gemv_available",
    "bf16_gemv_cuda",
    "bf16_gemv_gated",
    "q8_gemv_cuda",
]
