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
    from scripts.serve_openai import Engine, serve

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
        del engine
        gc.collect()
        torch.cuda.empty_cache()
