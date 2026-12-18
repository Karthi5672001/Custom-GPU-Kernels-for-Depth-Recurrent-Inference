"""Loader for the M1 fused stream-norm + QKV projection + postprocess.

Builds ``qkv_m1.cu`` on first use (cached in TORCH_EXTENSIONS_DIR);
falls back to the Triton fused kernel when the toolchain is absent
(``INK2_QKV_M1=0`` forces the fallback).
"""

from __future__ import annotations

import functools
import os
import sys

import torch

_CPP_DECL = (
    "void qkv_m1(torch::Tensor mixed, torch::Tensor inv_rms, "
    "torch::Tensor norm_w, torch::Tensor wq, torch::Tensor wk, "
    "torch::Tensor wv, torch::Tensor partials, torch::Tensor q_out, "
    "torch::Tensor k_out, torch::Tensor v_out, "
    "c10::optional<torch::Tensor> v_rms_weight, int64_t k_splits, "
    "double clip_threshold, double epsilon);"
)
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qkv_m1.cu")
_SPLITS = 8


@functools.lru_cache(maxsize=1)
def _module():
    # Opt-in.  The kernel itself measures 2.7x the Triton chain at T=1
    # (30.7 vs 83.0 us), but its reduction order differs from the dot,
    # and ulp-level differences amplify across 48 visits to ~27 logits
    # end-to-end -- beyond the BF16 tolerance contract -- so it cannot
    # be the default.
    if os.environ.get("INK2_QKV_M1", "0") != "1":
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with open(_SRC, encoding="utf-8") as fh:
            src = fh.read()
        flags = ["-O3"]
        if sys.platform == "win32":
            flags += ["-Xcompiler", "/Zc:preprocessor"]
        return load_inline(
            name="qkv_m1_ext",
            cpp_sources=_CPP_DECL,
            cuda_sources=src,
            functions=["qkv_m1"],
            extra_cuda_cflags=flags,
            verbose=False,
        )
    except Exception as ex:  # toolchain absent or build error: fall back
        print(
            f"qkv_m1 unavailable ({type(ex).__name__}: {ex}); using the "
            "Triton fused kernel",
            flush=True,
        )
        return None


_PARTIALS: dict = {}
# Source tensors whose data_ptr keys the caches; holding references
# prevents address reuse from producing stale cache hits.
_KEEP: list = []


def qkv_m1_cuda(
    mixed_qkv: torch.Tensor,        # [1, 3, in] bf16
    inverse_rms: torch.Tensor,      # [1, 3] fp32
    norm_weights: tuple,           # 3 x [in]
    weight_q: torch.Tensor,        # [in, 3072] (mathematical layout)
    weight_k: torch.Tensor,        # [in, 1024]
    weight_v: torch.Tensor,        # [in, 1024]
    v_rms_weight: torch.Tensor | None,
    clip_threshold: float,
    epsilon: float,
):
    """Returns (q [24,128], k [8,128], v [8,128]) bf16 or None.

    Transposed/stacked weights and the partials buffer are cached by
    tensor identity -- the executor's params are fixed per layer, so
    this is a one-time cost per (layer, weight set).
    """
    mod = _module()
    if mod is None or mixed_qkv.shape[0] != 1:
        return None

    def cached(key, build):
        entry = _PARTIALS.get(key)
        if entry is None:
            entry = build()
            _PARTIALS[key] = entry
        return entry

    wq_t, wk_t, wv_t = cached(
        ("w", weight_q.data_ptr(), weight_k.data_ptr(), weight_v.data_ptr()),
        lambda: (
            _KEEP.extend([weight_q, weight_k, weight_v])
            or (
                weight_q.T.contiguous(),
                weight_k.T.contiguous(),
                weight_v.T.contiguous(),
            )
        ),
    )
    norm_w = cached(
        ("n", norm_weights[0].data_ptr(), norm_weights[2].data_ptr()),
        lambda: (
            _KEEP.extend(list(norm_weights))
            or torch.stack(list(norm_weights)).float().contiguous()
        ),
    )
    partials = cached(
        ("p", mixed_qkv.shape[2]),
        lambda: torch.empty(
            (_SPLITS, 40, 128), device=mixed_qkv.device, dtype=torch.float32
        ),
    )
    q_out = torch.empty((24, 128), device=mixed_qkv.device, dtype=torch.bfloat16)
    k_out = torch.empty((8, 128), device=mixed_qkv.device, dtype=torch.bfloat16)
    v_out = torch.empty((8, 128), device=mixed_qkv.device, dtype=torch.bfloat16)
    vw = (
        v_rms_weight.float().contiguous()
        if v_rms_weight is not None
        else None
    )
    mod.qkv_m1(
        mixed_qkv[0].float().contiguous(),
        inverse_rms[0].float().contiguous(),
        norm_w,
        wq_t,
        wk_t,
        wv_t,
        partials,
        q_out,
        k_out,
        v_out,
        vw,
        _SPLITS,
        float(clip_threshold),
        float(epsilon),
    )
    return q_out, k_out, v_out


__all__ = ["qkv_m1_cuda"]
