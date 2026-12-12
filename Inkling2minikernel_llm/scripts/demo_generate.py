"""Text-in/text-out demo: graphed prefill + graphed decode.

Usage (from the Inkling2minikernel_llm directory, GPU venv):
    python scripts/demo_generate.py --prompt "The capital of France is" --max-new-tokens 32
    python scripts/demo_generate.py --prompt "Hello" --temperature 0.8 --top-k 40 --seed 0

Requires INKLING_GGUF_PATH (or --gguf) pointing at the Q8_0 checkpoint.
Greedy by default; --temperature 0 selects argmax sampling.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loop.loop_executor import (
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.sampling import SamplerConfig, sample_token
from reference.speculative_decode import NGramSpeculativeDecoder
from reference.static_batched_adapter import (
    GraphedBatchedPrefill,
    StaticBatchedAdapter,
)
from reference.static_decode_adapter import GraphedAssembledDecoder
from reference.tokenizer import GGUFTokenizer

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speculative", action="store_true",
                        help="use n-gram speculative decoding (greedy only)")
    parser.add_argument("--gguf", default=os.environ.get("INKLING_GGUF_PATH"))
    parser.add_argument("--max-len", type=int, default=1024)
    args = parser.parse_args()
    if not args.gguf:
        parser.error("set INKLING_GGUF_PATH or pass --gguf")
    sampler_config = SamplerConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
    )
    sampler_config.validate()
    if args.speculative and not sampler_config.is_greedy:
        parser.error(
            "--speculative supports greedy decoding only "
            "(temperature=0, top-k=0, top-p=1, min-p=0, penalty=1)"
        )

    loader = GGUFLoader(args.gguf)
    tokenizer = GGUFTokenizer.from_loader(loader)
    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=args.max_len, max_chunk=512
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )

    prompt_ids = tokenizer.encode(args.prompt)
    graphed_prefill = GraphedBatchedPrefill(
        executor, adapter, port, chunk_size=512
    )
    # Build decode/speculative graphs BEFORE prefill: capture warmups
    # pollute adapter buffers, and prefill() resets cleanly afterwards.
    decoder = None
    spec = None
    if args.speculative:
        spec = NGramSpeculativeDecoder(graphed_prefill, adapter, max_draft=4)
    else:
        v0 = port.embedding_row_normed(
            prompt_ids[-1] if prompt_ids else 9707
        ).unsqueeze(0).to(torch.bfloat16)
        decoder = GraphedAssembledDecoder(
            executor, adapter, port, v0, buckets=(args.max_len,)
        )
    t0 = time.time()
    prefill_logits = graphed_prefill.prefill(prompt_ids)
    torch.cuda.synchronize()
    prefill_s = time.time() - t0

    generator = torch.Generator(
        device=port._device
    ).manual_seed(args.seed)

    def sample(logits: torch.Tensor, history: list[int]) -> int:
        return sample_token(logits, history, sampler_config, generator)

    generated: list[int] = []
    t0 = time.time()
    if args.speculative:
        generated = _speculate_from_here(
            spec, graphed_prefill, adapter, prompt_ids,
            prefill_logits[-1], args.max_new_tokens,
        )
    else:
        decoder.sync_to_adapter()
        tok = sample(prefill_logits[-1], prompt_ids)
        while len(generated) < args.max_new_tokens and tok != tokenizer.eos_token_id:
            generated.append(tok)
            if len(generated) >= args.max_new_tokens:
                break
            logits = decoder.decode_token(tok)
            tok = sample(logits, prompt_ids + generated)
    torch.cuda.synchronize()
    decode_s = time.time() - t0

    text = tokenizer.decode(generated)
    print(f"prompt ({len(prompt_ids)} tok): {args.prompt!r}")
    print(f"completion ({len(generated)} tok): {text!r}")
    print(
        f"prefill {prefill_s:.2f}s | decode {decode_s:.2f}s "
        f"({len(generated)/max(decode_s, 1e-9):.1f} tok/s)"
    )


def _speculate_from_here(spec, graphed, adapter, prompt_ids, last_logits, num_new):
    """Speculative continuation from an already-prefilled adapter."""
    history = list(prompt_ids)
    pending = int(last_logits.argmax())
    generated = []
    while len(generated) < num_new:
        from reference.speculative_decode import _propose

        draft = _propose(history + [pending], spec._max_draft - 1, spec._ngram)
        chunk = [pending] + draft
        start = adapter.position
        snap = spec._snapshot()
        vlogits = graphed._forward_chunk(chunk, start)
        cur = vlogits[0]
        accepted = 0
        for i, tok in enumerate(draft):
            if int(cur.argmax()) != tok:
                break
            accepted += 1
            cur = vlogits[i + 1]
        if accepted < len(draft):
            spec._restore(snap)
            graphed._forward_chunk(chunk[: 1 + accepted], start)
        consumed = chunk[: 1 + accepted]
        history += consumed
        generated += consumed
        pending = int(cur.argmax())
    return generated[:num_new]


if __name__ == "__main__":
    main()
