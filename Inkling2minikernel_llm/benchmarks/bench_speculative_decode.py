"""Speculative (n-gram draft) vs sequential greedy decode, same path.

Both use GraphedBatchedPrefill forwards (size-1 chunks sequentially vs
verified draft chunks).  History is warmed with 128 sequential tokens
so n-gram drafts have material to match.  Writes
results/speculative-decode/bench.csv. Run from the package dir:
    python benchmarks/bench_speculative_decode.py
"""

from __future__ import annotations

import csv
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
from reference.speculative_decode import NGramSpeculativeDecoder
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
GGUF_PATH = r"K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q4_K_M.gguf"
WARM_TOKENS = 128
MEASURE_TOKENS = 64


def sequential(graphed, prompt, num_new):
    logits = graphed.prefill(prompt)
    history = list(prompt)
    last = logits[-1]
    out = []
    for _ in range(num_new):
        tok = int(last.argmax())
        out.append(tok)
        last = graphed._forward_chunk([tok], len(history))[0]
        history.append(tok)
    return out


def main():
    loader = GGUFLoader(GGUF_PATH)
    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port,
        max_len=1024,
        max_chunk=8,
        q4k_experts=(loader.tensor_type_id(
            "blk.0.ffn_gate_up_exps.weight"
        ) == 12),
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=8)
    spec = NGramSpeculativeDecoder(graphed, adapter, max_draft=4)

    prompt = [9707, 1879]
    warm = sequential(graphed, prompt, WARM_TOKENS)
    full_prompt = prompt + warm
    print(f"warm history: {len(full_prompt)} tokens")

    torch.cuda.synchronize()
    t0 = time.time()
    seq_out = sequential(graphed, full_prompt, MEASURE_TOKENS)
    torch.cuda.synchronize()
    t_seq = time.time() - t0

    torch.cuda.synchronize()
    t0 = time.time()
    spec_out = spec.generate(full_prompt, MEASURE_TOKENS)
    torch.cuda.synchronize()
    t_spec = time.time() - t0

    agree = sum(1 for a, b in zip(seq_out, spec_out) if a == b)
    stats = spec.stats
    print(f"sequential: {t_seq:.2f}s ({MEASURE_TOKENS/t_seq:.1f} tok/s)")
    print(f"speculative: {t_spec:.2f}s ({MEASURE_TOKENS/t_spec:.1f} tok/s) stats={stats}")
    print(f"token agreement: {agree}/{MEASURE_TOKENS}")

    rows = [
        {
            "warm_tokens": WARM_TOKENS,
            "measure_tokens": MEASURE_TOKENS,
            "sequential_s": round(t_seq, 3),
            "sequential_tok_per_s": round(MEASURE_TOKENS / t_seq, 1),
            "speculative_s": round(t_spec, 3),
            "speculative_tok_per_s": round(MEASURE_TOKENS / t_spec, 1),
            "speedup": round(t_seq / t_spec, 3),
            "rounds": stats["rounds"],
            "draft_proposed": stats["draft_proposed"],
            "draft_accepted": stats["draft_accepted"],
            "token_agree": agree,
        }
    ]
    out_dir = pathlib.Path("results/speculative-decode")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
