"""OpenAI-compatible local server over the graphed engine.

Endpoints: GET /health, GET /v1/models, POST /v1/completions,
POST /v1/chat/completions (both support stream=true SSE).  Single
engine instance; requests are serialized (one sequence at a time).
Chat prompts are concatenated raw (``role: content`` lines) because
the checkpoint ships no chat template -- point LM Studio (or any
client) at completions if you template client-side.

Usage (from the Inkling2minikernel_llm directory, GPU venv):
    set INKLING_GGUF_PATH=...gguf   (PowerShell: $env:INKLING_GGUF_PATH="...")
    python scripts/serve_openai.py --port 1234
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
from reference.batched_scheduler import BatchedScheduler
from reference.static_batched_adapter import (
    GraphedBatchedPrefill,
    StaticBatchedAdapter,
)
from reference.speculative_decode import NGramSpeculativeDecoder
from reference.static_decode_adapter import GraphedAssembledDecoder
from reference.tokenizer import GGUFTokenizer

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)
MODEL_ID = "inkling-2-mini"


class _Batcher:
    """Runs a BatchedScheduler on a background thread.

    Handler threads submit requests and wait for tokens; the thread steps
    the scheduler (one CUDA-graph replay per batch size) and publishes
    tokens under one condition variable, so concurrent requests share each
    decode step instead of serializing on a GPU lock.
    """

    def __init__(self, scheduler):
        self._scheduler = scheduler
        self._cond = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, prompt_ids, max_tokens):
        with self._cond:
            request = self._scheduler.submit(prompt_ids, max_tokens)
            self._cond.notify_all()
        return request

    def cancel(self, request):
        with self._cond:
            self._scheduler.cancel(request)
            self._cond.notify_all()

    def wait_token(self, request, index):
        """Token ``index`` of ``request``, or None once it is exhausted."""
        with self._cond:
            while len(request.generated) <= index and not request.finished:
                self._cond.wait()
            if len(request.generated) > index:
                return request.generated[index]
            return None

    def shutdown(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _loop(self):
        while True:
            with self._cond:
                if self._stop:
                    return
                if not self._scheduler.has_work():
                    self._cond.wait(timeout=0.05)
                    continue
                self._scheduler.step()
                self._cond.notify_all()


class Engine:
    """Single-sequence graphed prefill+decode engine."""

    def __init__(
        self,
        gguf_path: str,
        max_len: int = 2048,
        kv_q8_full: bool = False,
        speculative_ngram: int = 0,
        prefix_cache: bool = False,
        num_sequences: int = 1,
    ):
        loader = GGUFLoader(gguf_path)
        self.tokenizer = GGUFTokenizer.from_loader(loader)
        self.port = InklingModelReference(
            loader, device="cuda", rounding="bf16",
            preload_all_experts=True,
        )
        params = build_all_layer_params(
            loader, dtype=torch.bfloat16, device="cuda"
        )
        self.num_sequences = int(num_sequences)
        self.adapter = StaticBatchedAdapter(
            port=self.port,
            max_len=max_len,
            max_chunk=512,
            layer_params=params,
            kv_q8_full=kv_q8_full,
            q4k_experts=(
                loader.tensor_type_id("blk.0.ffn_gate_up_exps.weight") == 12
            ),
            num_sequences=self.num_sequences,
        )
        executor = LoopExecutor(
            params,
            self.adapter.attention_fn,
            self.adapter.moe_fn,
            KERNEL_FLAGS,
        )
        self.batcher = None
        self.graphed_prefill = None
        self.decoder = None
        if self.num_sequences > 1:
            # Continuous batching: a background thread owns the GPU and
            # requests share each decode step (see _Batcher).
            scheduler = BatchedScheduler(
                executor, self.adapter, self.port
            )
            scheduler.set_eos_token(self.tokenizer.eos_token_id)
            scheduler.capture_graphs()
            self.batcher = _Batcher(scheduler)
        else:
            self.graphed_prefill = GraphedBatchedPrefill(
                executor, self.adapter, self.port, chunk_size=512
            )
            v0 = torch.zeros(
                (1, self.port.layout.hidden),
                device="cuda",
                dtype=torch.bfloat16,
            )
            self.decoder = GraphedAssembledDecoder(
                executor, self.adapter, self.port, v0, buckets=(max_len,)
            )
        # N-gram speculative decoding (non-streaming requests only;
        # see generate).  max_draft=0 (default) disables it.
        self._speculative = None
        if not 0 <= speculative_ngram <= 32:
            raise ValueError("speculative_ngram must be in [0, 32]")
        if speculative_ngram > 0:
            if self.num_sequences > 1:
                raise ValueError(
                    "speculative decoding is not available in batched mode"
                )
            self._speculative = NGramSpeculativeDecoder(
                self.graphed_prefill,
                self.adapter,
                max_draft=speculative_ngram,
            )
        self.max_len = max_len
        # In-place single-entry prefix cache: tokens resident in the
        # adapter buffers after the last sequential request, plus the
        # logits predicting the token after them.  A new prompt that
        # extends this exact sequence resumes from it (KV/conv state
        # at the boundary is only valid at the full resident length);
        # anything else takes the cold path.  Off unless requested.
        self._prefix_cache = prefix_cache
        self._cache_tokens: list[int] | None = None
        self._cache_last_logits = None
        self.last_prefix_matched = 0
        self.lock = threading.Lock()

    def request_context(self):
        """Lock for single-request mode; nothing in batched mode.

        With batching the background batcher owns the GPU and handlers only
        publish/consume tokens, so holding a lock across ``generate`` would
        serialize requests and defeat the batching.
        """
        if self.batcher is not None:
            return contextlib.nullcontext()
        return self.lock

    def _generate_batched(
        self, prompt_ids, max_tokens, config, seed, stop_strings
    ):
        """Batched-mode generation: shares decode steps with other requests."""
        if config is not None and not config.is_greedy:
            raise ValueError("batched mode supports greedy sampling only")
        if len(prompt_ids) + max_tokens > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds max_len {self.max_len}"
            )
        request = self.batcher.submit(prompt_ids, max_tokens)
        decoder_utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text_so_far = ""
        emitted = 0
        finish = "length"
        index = 0
        while True:
            token = self.batcher.wait_token(request, index)
            if token is None:
                break
            index += 1
            if token == self.tokenizer.eos_token_id:
                finish = "stop"
                break
            text_so_far += decoder_utf8.decode(self.tokenizer.token_bytes(token))
            stop_at = None
            for s in stop_strings:
                if s and s in text_so_far:
                    idx = text_so_far.index(s)
                    stop_at = idx if stop_at is None else min(stop_at, idx)
            if stop_at is not None:
                yield token, text_so_far[emitted:stop_at]
                self.batcher.cancel(request)
                finish = "stop"
                break
            yield token, text_so_far[emitted:]
            emitted = len(text_so_far)
        yield None, finish

    def _generate_speculative(self, prompt_ids, max_tokens, config,
                              seed, stop_strings):
        """Yield sequential-style deltas from a speculative token list.

        EOS/stop-string semantics mirror the sequential path; the
        token list is truncated at the first EOS.
        """
        toks = self._speculative.generate(
            prompt_ids, max_tokens, config, seed=seed
        )
        decoder_utf8 = codecs.getincrementaldecoder("utf-8")(
            errors="replace"
        )
        finish = "length"
        text_so_far = ""
        emitted = 0
        for tok in toks:
            if tok == self.tokenizer.eos_token_id:
                finish = "stop"
                break
            text_so_far += decoder_utf8.decode(
                self.tokenizer.token_bytes(tok)
            )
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
        yield None, finish

    def generate(self, prompt_ids, max_tokens, config: SamplerConfig,
                 seed: int = 0, stop_strings=(), streaming: bool = False):
        """Yield (token_id, text_delta) per generated token.

        Caller must hold self.lock.  Ends with finish_reason via
        StopIteration value substitute: yields (None, finish_reason)
        as a final sentinel tuple.
        """
        if len(prompt_ids) + max_tokens > self.max_len:
            raise ValueError(
                f"prompt+max_tokens exceeds max_len {self.max_len} (reduce max_tokens or restart server with larger --max-len)"
            )
        if self.batcher is not None:
            yield from self._generate_batched(
                prompt_ids, max_tokens, config, seed, stop_strings
            )
            return
        # Take (and clear) the prefix cache up front: any failure or
        # non-sequential path below leaves it empty, so a later
        # request can never resume from a half-advanced state.
        cached_tokens = self._cache_tokens if self._prefix_cache else None
        cached_logits = self._cache_last_logits
        self._cache_tokens = None
        self._cache_last_logits = None
        self.last_prefix_matched = 0
        if self._speculative is not None and not streaming:
            # Speculative generation completes before tokens are
            # yielded, so it would destroy streaming TTFT; restrict
            # it to non-streaming requests.
            yield from self._generate_speculative(
                prompt_ids, max_tokens, config, seed, stop_strings
            )
            return
        # Resume only when the prompt extends the entire resident
        # sequence (conv history is only valid at that boundary).
        matched = 0
        if cached_tokens and len(prompt_ids) >= len(cached_tokens) \
                and list(prompt_ids[:len(cached_tokens)]) == list(cached_tokens):
            matched = len(cached_tokens)
        self.last_prefix_matched = matched
        resident = list(prompt_ids[:matched])
        last = None
        if matched == len(prompt_ids) and matched > 0:
            last = cached_logits
        elif matched > 0:
            last, reached = self.graphed_prefill.prefill_suffix_graphed(
                prompt_ids, matched
            )
            if reached < len(prompt_ids):
                self.decoder.sync_to_adapter()
                for tok in prompt_ids[reached:]:
                    last = self.decoder.decode_token(int(tok))
            resident = list(prompt_ids)
        else:
            logits = self.graphed_prefill.prefill(prompt_ids, last_only=True)
            last = logits[-1]
            resident = list(prompt_ids)
        self.decoder.sync_to_adapter()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        history = list(prompt_ids)
        decoder_utf8 = codecs.getincrementaldecoder("utf-8")(
            errors="replace"
        )
        finish = "length"
        generated = 0
        text_so_far = ""
        emitted = 0
        while generated < max_tokens:
            tok = sample_token(last, history, config, generator)
            if tok == self.tokenizer.eos_token_id:
                finish = "stop"
                break
            generated += 1
            history.append(tok)
            text_so_far += decoder_utf8.decode(
                self.tokenizer.token_bytes(tok)
            )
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
            last = self.decoder.decode_token(tok)
            resident.append(tok)
        # `last` now predicts the token after the last fed token on
        # every exit path (max_tokens, EOS sampled but not fed,
        # stop-string break before feeding): stash for prefix reuse.
        if self._prefix_cache:
            self._cache_tokens = resident
            self._cache_last_logits = last.detach().clone()
        yield None, finish


class Handler(BaseHTTPRequestHandler):
    engine: Engine = None  # set by serve()

    def log_message(self, *args):  # quiet
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message, status=400):
        self._send_json(
            {"error": {"message": message, "type": "invalid_request_error"}},
            status=status,
        )

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "model": MODEL_ID})
        elif self.path == "/v1/models":
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "owned_by": "local",
                        }
                    ],
                }
            )
        else:
            self._send_error_json("not found", status=404)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def _prompt_to_ids(self, prompt) -> list[int]:
        if isinstance(prompt, str):
            return self.engine.tokenizer.encode(prompt)
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], list):
                # Batched prompts unsupported (single sequence engine).
                raise ValueError("batched prompts are not supported")
            return [int(t) for t in prompt]
        raise ValueError("prompt must be a string or token id list")

    def _config_from(self, body) -> SamplerConfig:
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        cfg = SamplerConfig(
            temperature=float(body.get("temperature", 0.0)),
            top_k=int(body.get("top_k", 0)),
            top_p=float(body.get("top_p", 1.0)),
            min_p=float(body.get("min_p", 0.0)),
            repetition_penalty=float(
                body.get("repetition_penalty", 1.0)
            ),
        )
        cfg.validate()
        return cfg, [str(s) for s in stop]

    def do_POST(self):
        engine = self.engine
        is_chat = self.path == "/v1/chat/completions"
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._send_error_json("not found", status=404)
            return
        try:
            body = self._read_body()
            if is_chat:
                def _content_text(content) -> str:
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        return "".join(
                            str(part.get("text", ""))
                            for part in content
                            if isinstance(part, dict)
                        )
                    return ""

                prompt_text = "".join(
                    f"{m.get('role', 'user')}: "
                    f"{_content_text(m.get('content', ''))}\n"
                    for m in body.get("messages", [])
                )
                prompt_ids = engine.tokenizer.encode(prompt_text)
            else:
                prompt_ids = self._prompt_to_ids(body.get("prompt", ""))
            max_tokens = int(body.get("max_tokens", 16))
            if not prompt_ids:
                raise ValueError(
                    "prompt/messages must encode to at least one token"
                )
            config, stop_strings = self._config_from(body)
            seed = int(body.get("seed", 0))
            if len(prompt_ids) + max_tokens > engine.max_len:
                raise ValueError(
                    f"prompt+max_tokens exceeds max_len {engine.max_len} (reduce max_tokens or restart server with larger --max-len)"
                )
        except Exception as ex:
            self._send_error_json(str(ex))
            return

        req_id = "chatcmpl-" + uuid.uuid4().hex[:12]
        created = int(time.time())
        stream = bool(body.get("stream", False))
        include_usage = bool(
            (body.get("stream_options") or {}).get("include_usage", False)
        )
        with engine.request_context():
            responded = False
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    responded = True
                    finish = "length"
                    completion_tokens = 0
                    for tok, payload in engine.generate(
                        prompt_ids, max_tokens, config, seed, stop_strings,
                        streaming=True,
                    ):
                        if tok is None:
                            finish = payload
                            break
                        completion_tokens += 1
                        if is_chat:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created, "model": MODEL_ID,
                                "choices": [{
                                    "index": 0, "finish_reason": None,
                                    "delta": {"content": payload},
                                }],
                            }
                        else:
                            chunk = {
                                "id": req_id, "object": "text_completion",
                                "created": created, "model": MODEL_ID,
                                "choices": [{
                                    "index": 0, "text": payload,
                                    "finish_reason": None,
                                }],
                            }
                        self.wfile.write(
                            f"data: {json.dumps(chunk)}\n\n".encode()
                        )
                        self.wfile.flush()
                    if is_chat:
                        final = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created, "model": MODEL_ID,
                            "choices": [{
                                "index": 0, "finish_reason": finish,
                                "delta": {},
                            }],
                        }
                    else:
                        final = {
                            "id": req_id, "object": "text_completion",
                            "created": created, "model": MODEL_ID,
                            "choices": [{
                                "index": 0, "text": "",
                                "finish_reason": finish,
                            }],
                        }
                    self.wfile.write(
                        f"data: {json.dumps(final)}\n\n".encode()
                    )
                    if include_usage:
                        usage_chunk = {
                            "id": req_id,
                            "object": (
                                "chat.completion.chunk"
                                if is_chat
                                else "text_completion"
                            ),
                            "created": created, "model": MODEL_ID,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": completion_tokens,
                                "total_tokens": (
                                    len(prompt_ids) + completion_tokens
                                ),
                            },
                        }
                        self.wfile.write(
                            f"data: {json.dumps(usage_chunk)}\n\n".encode()
                        )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    print(
                        f"{req_id} prompt_tokens={len(prompt_ids)} "
                        f"completion_tokens={completion_tokens} "
                        f"cached_prefix={engine.last_prefix_matched} "
                        f"finish={finish}",
                        flush=True,
                    )
                    return

                texts = []
                completion_tokens = 0
                finish = "length"
                for tok, payload in engine.generate(
                    prompt_ids, max_tokens, config, seed, stop_strings
                ):
                    if tok is None:
                        finish = payload
                        break
                    completion_tokens += 1
                    texts.append(payload)
                text = "".join(texts)
                usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": completion_tokens,
                    "total_tokens": len(prompt_ids) + completion_tokens,
                }
                if is_chat:
                    response = {
                        "id": req_id, "object": "chat.completion",
                        "created": created, "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant", "content": text,
                            },
                            "finish_reason": finish,
                        }],
                        "usage": usage,
                    }
                else:
                    response = {
                        "id": req_id, "object": "text_completion",
                        "created": created, "model": MODEL_ID,
                        "choices": [{
                            "index": 0, "text": text,
                            "finish_reason": finish,
                        }],
                        "usage": usage,
                    }
                print(
                    f"{req_id} prompt_tokens={len(prompt_ids)} "
                    f"completion_tokens={completion_tokens} "
                    f"cached_prefix={engine.last_prefix_matched} "
                    f"finish={finish}",
                    flush=True,
                )
                responded = True
                self._send_json(response)
            except Exception as ex:
                traceback.print_exc()
                if stream and responded:
                    try:
                        err = {
                            "error": {
                                "message": str(ex), "type": "server_error",
                            }
                        }
                        self.wfile.write(
                            f"data: {json.dumps(err)}\n\n".encode()
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                elif not responded:
                    self._send_error_json(str(ex), status=500)



def serve(engine: Engine, host: str, port: int) -> ThreadingHTTPServer:
    Handler.engine = engine
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"serving {MODEL_ID} on http://{host}:{port} (Ctrl-C to stop)")
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--gguf", default=os.environ.get("INKLING_GGUF_PATH"))
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument(
        "--kv-q8-full",
        action="store_true",
        help="store full-attention KV in Q8_0 (fits ~200k context; "
        "small quantization error vs bf16 KV)",
    )
    parser.add_argument(
        "--speculative-ngram",
        type=int,
        default=0,
        help="max draft tokens for n-gram speculative decoding on "
        "non-streaming requests (0 = off). Measured 1.54x on "
        "short-context summarization with draft 8, but a large LOSS "
        "at 8k context (102 s vs 4 s for 128 tokens): verification "
        "chunk replays at depth cost more than low-acceptance drafts "
        "save. Streaming requests bypass it.",
    )
    parser.add_argument(
        "--prefix-cache",
        action="store_true",
        help="reuse resident KV/conv state when a prompt extends the "
        "previous request's full token sequence (single-entry cache)",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=1,
        help="continuous-batching slots (1 = single-request mode). "
        "Above 1, requests share each decode step via the batched "
        "scheduler (greedy only; speculative and prefix-cache paths "
        "are bypassed).",
    )
    args = parser.parse_args()
    if not args.gguf:
        parser.error("set INKLING_GGUF_PATH or pass --gguf")
    print("loading engine (preload_all_experts, ~30s)...", flush=True)
    engine = Engine(
        args.gguf,
        max_len=args.max_len,
        kv_q8_full=args.kv_q8_full,
        speculative_ngram=args.speculative_ngram,
        prefix_cache=args.prefix_cache,
        num_sequences=args.num_sequences,
    )
    print("engine ready", flush=True)
    server = serve(engine, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()

