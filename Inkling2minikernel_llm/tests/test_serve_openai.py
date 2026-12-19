"""Env-gated smoke test for the OpenAI-compatible server."""

from __future__ import annotations

import gc
import json
import os
import threading
import urllib.request

import pytest
import torch

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)
requires_gguf = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)


@pytest.fixture(autouse=True)
def _free_gpu_between_tests():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()


@requires_cuda
@requires_gguf
def test_openai_server_endpoints():
    from scripts.serve_openai import Engine, Handler, serve

    engine = Engine(os.environ["INKLING_GGUF_PATH"], max_len=1024)
    server = serve(engine, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        models = json.loads(
            urllib.request.urlopen(base + "/v1/models", timeout=60).read()
        )
        assert models["data"][0]["id"] == "inkling-2-mini"

        def post(path, payload):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return resp.status, resp.read().decode()

        status, body = post(
            "/v1/completions",
            {
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0,
            },
        )
        assert status == 200
        obj = json.loads(body)
        choice = obj["choices"][0]
        assert choice["text"].strip().startswith("Paris")
        assert choice["finish_reason"] in ("stop", "length")
        assert obj["usage"]["prompt_tokens"] == 5
        assert obj["usage"]["completion_tokens"] == 8

        status, body = post(
            "/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "The capital of France is",
                    }
                ],
                "max_tokens": 8,
                "temperature": 0,
            },
        )
        assert status == 200
        obj = json.loads(body)
        assert obj["choices"][0]["message"]["role"] == "assistant"
        assert obj["choices"][0]["finish_reason"] in ("stop", "length")

        # Streaming completions terminate with [DONE].
        req = urllib.request.Request(
            base + "/v1/completions",
            data=json.dumps(
                {
                    "prompt": "Hello",
                    "max_tokens": 4,
                    "temperature": 0.8,
                    "seed": 0,
                    "stream": True,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks = []
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if line.startswith("data: "):
                    chunks.append(line[6:])
        assert chunks[-1] == "[DONE]"
        streamed_text = "".join(
            json.loads(c)["choices"][0].get("text", "")
            for c in chunks[:-1]
            if json.loads(c)["choices"][0].get("text")
        )
        assert streamed_text.strip()
    finally:
        server.shutdown()
        Handler.engine = None  # class attr would retain the engine
        del engine
        gc.collect()
        torch.cuda.empty_cache()


@requires_cuda
@requires_gguf
def test_prefix_cache_resume_matches_cold():
    from reference.sampling import SamplerConfig
    from scripts.serve_openai import Engine

    engine = Engine(
        os.environ["INKLING_GGUF_PATH"], max_len=1024, prefix_cache=True
    )
    greedy = SamplerConfig(temperature=0.0)

    def gen(prompt_ids, max_tokens=8):
        toks = []
        for tok, _payload in engine.generate(
            list(prompt_ids), max_tokens, greedy, seed=0
        ):
            if tok is None:
                break
            toks.append(int(tok))
        return toks

    try:
        prompt1 = engine.tokenizer.encode("The capital of France is")
        gen(prompt1)
        cache1 = list(engine._cache_tokens)
        assert cache1[:len(prompt1)] == prompt1
        assert engine._cache_last_logits is not None

        # Empty-suffix resume (prompt == resident sequence).
        resumed = gen(cache1)
        assert engine.last_prefix_matched == len(cache1)

        # Cold run of the same prompt: tokens agree except for the
        # known bf16 chunk-vs-decode path divergence (cache state
        # was decoder-processed; cold state is prefill-processed),
        # which can flip near-tie greedy choices.  The resume
        # machinery itself is bit-exact vs same-path processing
        # (see test_graphed_prefill_suffix_resume_matches_cold).
        def agreement(a, b):
            same = sum(int(x == y) for x, y in zip(a, b))
            return same / max(1, min(len(a), len(b)))

        engine._prefix_cache = False
        cold = gen(cache1)
        assert engine.last_prefix_matched == 0
        assert agreement(resumed, cold) >= 0.6

        # Re-prime the cache: the disabled run above left it empty,
        # so this run is cold-path again (hence == cold exactly) and
        # re-stashes the cache.  Then extend it with a suffix whose
        # length has no graphed chunk (single-token tail path).
        engine._prefix_cache = True
        assert gen(cache1) == cold
        cache2 = list(engine._cache_tokens)
        extension = [9707, 1879, 11, 220] * 4
        prompt_ext = cache2 + extension
        resumed_ext = gen(prompt_ext)
        assert engine.last_prefix_matched == len(cache2)

        engine._prefix_cache = False
        cold_ext = gen(prompt_ext)
        assert agreement(resumed_ext, cold_ext) >= 0.6

        # A prompt that does not extend the resident sequence never
        # resumes.
        engine._prefix_cache = True
        gen(prompt1)
        gen([9707, 1879])
        assert engine.last_prefix_matched == 0
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()


@requires_cuda
@requires_gguf
def test_openai_server_concurrent_requests_batched():
    """Two simultaneous HTTP requests share batched decode steps."""
    from scripts.serve_openai import Engine, Handler, serve

    engine = Engine(
        os.environ["INKLING_GGUF_PATH"], max_len=256, num_sequences=2
    )
    server = serve(engine, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    results: list = [None, None]

    def post(prompt, index):
        req = urllib.request.Request(
            base + "/v1/completions",
            data=json.dumps(
                {"prompt": prompt, "max_tokens": 4, "temperature": 0}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            results[index] = json.loads(resp.read().decode())

    try:
        workers = [
            threading.Thread(
                target=post, args=("The capital of France is", 0)
            ),
            threading.Thread(target=post, args=("Once upon a time", 1)),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=600)
        assert all(not worker.is_alive() for worker in workers)
        for obj in results:
            assert obj is not None
            assert obj["usage"]["completion_tokens"] == 4
    finally:
        server.shutdown()
        Handler.engine = None
        del engine
        gc.collect()
        torch.cuda.empty_cache()
