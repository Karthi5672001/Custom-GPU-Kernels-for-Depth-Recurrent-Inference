"""Greedy token trace from the fp32 reference port on any GGUF checkpoint.

Usage::

    python scripts/reference_greedy.py --gguf <path> --prompt "..." \
        --max-new-tokens 16

Prints the prompt token ids, the greedy continuation ids and its text, so
the trace can be compared token-for-token against llama.cpp.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reference.gguf_loader import GGUFLoader  # noqa: E402
from reference.model_reference import InklingModelReference  # noqa: E402
from reference.tokenizer import GGUFTokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--rounding", default="fp32", choices=("fp32", "bf16")
    )
    args = parser.parse_args()

    loader = GGUFLoader(args.gguf)
    tokenizer = GGUFTokenizer.from_loader(loader)
    model = InklingModelReference(
        loader, device=args.device, rounding=args.rounding
    )

    prompt_ids = tokenizer.encode(args.prompt)
    print(f"prompt ids ({len(prompt_ids)}): {prompt_ids}")

    t0 = time.time()
    logits = model.prefill(prompt_ids, last_only=True)
    generated: list[int] = []
    for _ in range(args.max_new_tokens):
        nxt = int(torch.argmax(logits))
        generated.append(nxt)
        if nxt == tokenizer.eos_token_id:
            break
        logits = model.decode_token(nxt)
    elapsed = time.time() - t0

    print(f"generated ids ({len(generated)}): {generated}")
    print(f"generated text: {tokenizer.decode(generated)!r}")
    print(f"elapsed {elapsed:.2f}s")


if __name__ == "__main__":
    main()
