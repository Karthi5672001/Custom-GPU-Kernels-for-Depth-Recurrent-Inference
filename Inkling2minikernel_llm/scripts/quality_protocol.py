"""Teacher-forced NLL / top-1 for one engine configuration.

Greedy agreement is a weak quality signal (a single near-tie flips a
token); this measures the full next-token distribution on a fixed token
sequence: prefill a prefix, then feed the continuation tokens
teacher-forced and score the logits each step.

Usage::

    python scripts/quality_protocol.py --gguf <path> [--tokens 64]

Run it twice (same checkpoint) to compare configurations, e.g. with and
without the opt-in CUDA kernels (INK2_CUDA_GEMV / INK2_QKV_M1).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.serve_openai import Engine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default=os.environ.get("INKLING_GGUF_PATH"))
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--prefix", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if not args.gguf:
        parser.error("set INKLING_GGUF_PATH or pass --gguf")

    engine = Engine(args.gguf, max_len=args.max_len)
    text = (
        PROJECT_ROOT / "docs" / "loop_development_status.md"
    ).read_text(encoding="utf-8", errors="replace")
    ids = engine.tokenizer.encode(text)[: args.prefix + args.tokens]
    prefix_ids = ids[: args.prefix]
    targets = ids[args.prefix : args.prefix + args.tokens]

    with torch.no_grad():
        logits = engine.graphed_prefill.prefill(prefix_ids, last_only=True)
        engine.decoder.sync_to_adapter()
        nll = 0.0
        hits = 0
        for i, target in enumerate(targets):
            row = logits.reshape(-1)
            log_probs = torch.log_softmax(row.float(), dim=-1)
            nll -= float(log_probs[target])
            hits += int(row.argmax()) == target
            if i + 1 < len(targets):
                logits = engine.decoder.decode_token(target)

    print(
        f"NLL {nll / len(targets):.4f}  top1 {hits}/{len(targets)}  "
        f"(prefix {len(prefix_ids)} tokens)"
    )


if __name__ == "__main__":
    main()
