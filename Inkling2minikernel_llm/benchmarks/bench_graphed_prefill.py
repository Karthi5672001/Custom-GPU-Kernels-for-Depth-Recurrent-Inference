"""Graphed batched prefill vs eager port prefill (512 tokens, BF16).

Writes results/graphed-prefill/bench.csv. Run from the package dir:
    python benchmarks/bench_graphed_prefill.py
"""

from __future__ import annotations

import csv
import gc
import pathlib
import time

import torch

from loop.loop_executor import (
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.static_batched_adapter import (
    GraphedBatchedPrefill,
    StaticBatchedAdapter,
)

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)
GGUF_PATH = r"K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"
NUM_TOKENS = 512


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return (time.time() - t0), out


def main():
    loader = GGUFLoader(GGUF_PATH)
    torch.manual_seed(0)
    tokens = torch.randint(0, 100000, (NUM_TOKENS,)).tolist()

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono.prefill(tokens)  # warmup: JIT + on-demand layer loads
    mono.reset()
    t_eager, expected = timed(lambda: mono.prefill(tokens))
    print(f"eager port prefill: {t_eager:.2f}s ({NUM_TOKENS/t_eager:.1f} tok/s)")
    del mono
    gc.collect()
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(port, max_len=1024, max_chunk=512)
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=512)
    t_graph, logits = timed(lambda: graphed.prefill(tokens))
    print(f"graphed prefill: {t_graph:.2f}s ({NUM_TOKENS/t_graph:.1f} tok/s)")

    agree = (logits.argmax(dim=-1) == expected.argmax(dim=-1)).float().mean().item()
    maxdiff = (logits - expected).abs().max().item()
    print(f"argmax agreement: {agree:.3f}  max logit diff: {maxdiff:.3f}")

    rows = [
        {
            "tokens": NUM_TOKENS,
            "eager_s": round(t_eager, 3),
            "eager_tok_per_s": round(NUM_TOKENS / t_eager, 1),
            "graphed_s": round(t_graph, 3),
            "graphed_tok_per_s": round(NUM_TOKENS / t_graph, 1),
            "speedup": round(t_eager / t_graph, 3),
            "argmax_agree": round(agree, 4),
            "max_logit_diff": round(maxdiff, 3),
        }
    ]
    out_dir = pathlib.Path("results/graphed-prefill")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
