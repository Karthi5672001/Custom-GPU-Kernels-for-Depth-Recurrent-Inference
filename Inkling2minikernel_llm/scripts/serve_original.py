"""OpenAI-compatible server over the ORIGINAL eager monolithic port.

Same endpoints and engine protocol as ``serve_openai.py`` (which
serves the graphed/fused engine), but generation uses the unmodified
``InklingModelReference`` prefill/decode path — for A/B comparison in
OpenCode (two providers, two ports) or via curl.  Run only ONE of the
two servers at a time: both preload expert weights and together they
exceed VRAM.

Usage (from the Inkling2minikernel_llm directory, GPU venv):
    python scripts/serve_original.py --port 1235 --max-len 100000
"""

from __future__ import annotations

import argparse
import codecs
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.sampling import sample_token
from reference.tokenizer import GGUFTokenizer
from scripts.serve_openai import serve


class OriginalEngine:
    """Eager monolithic-port engine with the server's generate protocol."""

    def __init__(self, gguf_path: str, max_len: int = 100000):
        loader = GGUFLoader(gguf_path)
        self.tokenizer = GGUFTokenizer.from_loader(loader)
        self.port = InklingModelReference(
            loader, device="cuda", rounding="bf16"
        )
        self.max_len = max_len
        self.lock = threading.Lock()

    def generate(self, prompt_ids, max_tokens, config, seed, stop_strings):
        if len(prompt_ids) + max_tokens > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds max_len {self.max_len} "
                "(reduce max_tokens or restart server with larger --max-len)"
            )
        port = self.port
        port.reset()
        logits = port.prefill(prompt_ids)
        last = logits[-1]
        history = list(prompt_ids)
        gen = torch.Generator(device=last.device).manual_seed(seed)
        utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        finish = "length"
        text_so_far = ""
        emitted = 0
        for _ in range(max_tokens):
            tok = sample_token(last, history, config, gen)
            if tok == self.tokenizer.eos_token_id:
                finish = "stop"
                break
            history.append(tok)
            text_so_far += utf8.decode(self.tokenizer.token_bytes(tok))
            stop_at = None
            for s in stop_strings:
                if s and s in text_so_far:
                    idx = text_so_far.index(s)
                    stop_at = idx if stop_at is None else min(stop_at, idx)
            if stop_at is not None:
                yield tok, text_so_far[emitted:stop_at]
                finish = "stop"
                break
            yield tok, text_so_far[emitted:]
            emitted = len(text_so_far)
            last = port.decode_token(tok)
        yield None, finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument("--gguf", default=os.environ.get("INKLING_GGUF_PATH"))
    parser.add_argument("--max-len", type=int, default=100000)
    args = parser.parse_args()
    if not args.gguf:
        parser.error("set INKLING_GGUF_PATH or pass --gguf")
    print("loading original engine...", flush=True)
    engine = OriginalEngine(args.gguf, max_len=args.max_len)
    print("engine ready", flush=True)
    server = serve(engine, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
