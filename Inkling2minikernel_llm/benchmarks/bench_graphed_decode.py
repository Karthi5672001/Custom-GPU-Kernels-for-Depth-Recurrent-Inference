"""Graphed assembled decode benchmark (real weights, BF16, RTX 5090).

Times greedy tokens through GraphedAssembledDecoder (graph replay +
eager embedding slice + eager final logits per token) at two static
KV lengths.  Reference points measured previously: monolithic port
~202 ms/token eager, executor+adapter eager ~150 ms/token,
llama.cpp CPU engine ~111 ms/token (9 tok/s).

Writes results/graphed-decode/bench.csv. Run from the package dir:
    python benchmarks/bench_graphed_decode.py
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
from reference.static_decode_adapter import (
    GraphedAssembledDecoder,
    StaticDecodeAdapter,
)

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)
GGUF_PATH = r"K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"


def main():
    loader = GGUFLoader(GGUF_PATH)
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    rows = []
    configs = [
        ("single4096", 4096, (4096,)),
        ("bucketed", 4096, (256, 1024, 4096)),
    ]
    for label, max_len, buckets in configs:
        port = InklingModelReference(
            loader, device="cuda", rounding="bf16",
            preload_all_experts=True,
        )
        adapter = StaticDecodeAdapter(port, max_len=max_len)
        executor = LoopExecutor(
            params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
        )
        v0 = port.embedding_row_normed(9707).unsqueeze(0).to(torch.bfloat16)
        decoder = GraphedAssembledDecoder(
            executor, adapter, port, v0, buckets=buckets
        )

        token = 9707
        seq = [token]
        times = []
        for step in range(300):
            torch.cuda.synchronize()
            t0 = time.time()
            logits = decoder.decode_token(token)
            torch.cuda.synchronize()
            times.append((time.time() - t0) * 1000)
            token = int(logits.argmax())
            seq.append(token)
        # Report tokens 260-300 (long-context regime for every config).
        tail = sorted(times[260:])
        med = tail[len(tail) // 2]
        row = {
            "config": label,
            "max_len": max_len,
            "buckets": "/".join(str(b) for b in buckets),
            "median_ms_per_token_tok260_300": round(med, 2),
            "tok_per_s": round(1000.0 / med, 2),
            "greedy_seq_head": " ".join(str(s) for s in seq[:10]),
        }
        rows.append(row)
        print(row)
        del decoder, executor, adapter, port
        gc.collect()
        torch.cuda.empty_cache()

    out_dir = pathlib.Path("results/graphed-decode")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
