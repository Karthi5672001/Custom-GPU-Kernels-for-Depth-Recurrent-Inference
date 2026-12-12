"""Graphed batched prefill vs eager port prefill (512 tokens, BF16).

Two-process bench (eager phase, then re-exec for the graphed phase)
to avoid allocator fragmentation from the loader's CPU tensor cache.
Writes results/graphed-prefill/bench.csv. Run from the package dir:
    python benchmarks/bench_graphed_prefill.py
"""

from __future__ import annotations

import csv
import gc
import json
import os
import pathlib
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GGUF_PATH = r"K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"
NUM_TOKENS = 512
STATE_PATH = pathlib.Path("results/graphed-prefill/eager_state.json")


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return (time.time() - t0), out


def eager_phase(loader, tokens):
    from reference.model_reference import InklingModelReference

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono.prefill(tokens)  # warmup: JIT + on-demand layer loads
    mono.reset()
    t_eager, expected = timed(lambda: mono.prefill(tokens))
    print(f"eager port prefill: {t_eager:.2f}s ({NUM_TOKENS/t_eager:.1f} tok/s)")
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps(
            {
                "t_eager": t_eager,
                "argmax": expected.argmax(dim=-1).tolist(),
                "last_logits": expected[-1].tolist(),
            }
        )
    )
    print("restarting for graphed phase...")
    sys.stdout.flush()
    os.execv(
        sys.executable,
        [sys.executable, os.path.abspath(__file__), "--phase", "graphed"],
    )


def graphed_phase(loader, tokens):
    from loop.loop_executor import (
        LoopExecutor,
        LoopFeatureFlags,
        build_all_layer_params,
    )
    from reference.model_reference import InklingModelReference
    from reference.static_batched_adapter import (
        GraphedBatchedPrefill,
        StaticBatchedAdapter,
    )

    kernel_flags = LoopFeatureFlags(
        use_custom_attnres_read=True,
        use_custom_cross_pass_read=True,
        use_custom_message_gate=True,
        use_custom_loop_qkv=True,
        use_packed_qkv_postprocess=True,
    )
    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(port, max_len=640, max_chunk=256)
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, kernel_flags
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=256)
    t_graph, logits = timed(lambda: graphed.prefill(tokens))
    print(f"graphed prefill: {t_graph:.2f}s ({NUM_TOKENS/t_graph:.1f} tok/s)")

    state = json.loads(STATE_PATH.read_text())
    t_eager = state["t_eager"]
    expected_argmax = torch.tensor(state["argmax"], device="cuda")
    agree = (
        (logits.argmax(dim=-1) == expected_argmax).float().mean().item()
    )
    last_diff = (logits[-1] - torch.tensor(state["last_logits"], device="cuda")).abs().max().item()
    print(f"argmax agreement: {agree:.3f}  last-row max logit diff: {last_diff:.3f}")

    rows = [
        {
            "tokens": NUM_TOKENS,
            "eager_s": round(t_eager, 3),
            "eager_tok_per_s": round(NUM_TOKENS / t_eager, 1),
            "graphed_s": round(t_graph, 3),
            "graphed_tok_per_s": round(NUM_TOKENS / t_graph, 1),
            "speedup": round(t_eager / t_graph, 3),
            "argmax_agree": round(agree, 4),
            "last_row_max_logit_diff": round(last_diff, 3),
        }
    ]
    out_dir = pathlib.Path("results/graphed-prefill")
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


def main():
    from reference.gguf_loader import GGUFLoader

    loader = GGUFLoader(GGUF_PATH)
    torch.manual_seed(0)
    tokens = torch.randint(0, 100000, (NUM_TOKENS,)).tolist()
    if "--phase" in sys.argv and sys.argv[sys.argv.index("--phase") + 1] == "graphed":
        graphed_phase(loader, tokens)
    else:
        eager_phase(loader, tokens)


if __name__ == "__main__":
    main()
