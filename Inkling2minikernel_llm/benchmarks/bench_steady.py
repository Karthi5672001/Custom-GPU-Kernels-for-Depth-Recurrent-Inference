"""Fixed-protocol steady-state benchmarks (in-process, no HTTP).

Sections:
  engine   - graphed prefill (512 / 8192 tokens, steady) and greedy
             decode ms/token through serve_openai.Engine internals.
             Requires INKLING_GGUF_PATH; skip with --skip-engine.
  attn     - decode_attention / prefill_attention kernels on synthetic
             KV at increasing depths (full attention), bf16 and Q8.

Writes results/steady-bench/bench.csv.  Run from the package dir:
    python benchmarks/bench_steady.py [--skip-engine] [--max-len N]
        [--kv-q8-full]

Judge changes by these steady numbers, not by server-derived splits
(first-request graph builds/JIT pollute server-side derivations).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import pathlib
import statistics
import sys
import time

import torch

PKG = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))

from kernels.decode_attention import decode_attention  # noqa: E402
from kernels.kv_q8 import quantize_kv  # noqa: E402
from kernels.prefill_attention import prefill_attention  # noqa: E402

ROWS: list[dict] = []


def _time_median(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def bench_engine(max_len: int, kv_q8: bool) -> None:
    spec = importlib.util.spec_from_file_location(
        "serve_openai", PKG / "scripts" / "serve_openai.py"
    )
    serve_openai = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_openai)
    gguf = os.environ["INKLING_GGUF_PATH"]
    eng = serve_openai.Engine(gguf, max_len=max_len, kv_q8_full=kv_q8)
    print(f"engine ready (max_len={max_len} kv_q8={kv_q8})", flush=True)

    doc = (PKG / "docs" / "loop_development_status.md").read_text(
        encoding="utf-8", errors="replace"
    )
    cut = doc[:14000]
    cut = cut[: cut.rfind("\n")]
    prompt = (
        cut
        + "\n\nBased on the document above, write a detailed summary"
        " of the project status:\n"
    )
    ids_all = (eng.tokenizer.encode(prompt) * 2)[:8192]
    ids512 = ids_all[:512]

    with eng.lock:
        # Steady prefill: warmup builds chunk graphs + caches.
        eng.graphed_prefill.prefill(ids512, last_only=True)
        ms512 = _time_median(
            lambda: eng.graphed_prefill.prefill(ids512, last_only=True), 5
        )
        ROWS.append({
            "bench": "engine_prefill_512", "detail": f"maxlen={max_len} q8={kv_q8}",
            "ms": round(ms512, 2), "tok_per_s": round(512 / (ms512 / 1000), 1),
        })
        print(f"prefill512 steady: {ms512:.1f} ms ({512/(ms512/1000):.0f} tok/s)", flush=True)

        eng.graphed_prefill.prefill(ids_all, last_only=True)
        ms8192 = _time_median(
            lambda: eng.graphed_prefill.prefill(ids_all, last_only=True), 3
        )
        ROWS.append({
            "bench": "engine_prefill_8192", "detail": f"maxlen={max_len} q8={kv_q8}",
            "ms": round(ms8192, 1), "tok_per_s": round(8192 / (ms8192 / 1000), 1),
        })
        print(f"prefill8192 steady: {ms8192:.1f} ms ({8192/(ms8192/1000):.0f} tok/s)", flush=True)

        # Steady greedy decode (argmax loop, decoder graph).
        eng.graphed_prefill.prefill(ids512, last_only=True)
        eng.decoder.sync_to_adapter()
        last = eng.graphed_prefill.prefill(ids512, last_only=True)[-1]
        eng.decoder.sync_to_adapter()
        for _ in range(8):
            last = eng.decoder.decode_token(int(last.argmax()))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(64):
            last = eng.decoder.decode_token(int(last.argmax()))
        torch.cuda.synchronize()
        ms_tok = (time.perf_counter() - t0) / 64 * 1000
        ROWS.append({
            "bench": "engine_decode", "detail": f"maxlen={max_len} q8={kv_q8} depth~512",
            "ms": round(ms_tok, 2), "tok_per_s": round(1000 / ms_tok, 1),
        })
        print(f"decode steady: {ms_tok:.2f} ms/token ({1000/ms_tok:.1f} tok/s)", flush=True)
    print(f"allocated {torch.cuda.memory_allocated()/1e9:.2f} GB "
          f"reserved {torch.cuda.memory_reserved()/1e9:.2f} GB", flush=True)
    del eng
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def bench_attention() -> None:
    g = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=g).cuda().to(torch.bfloat16)

    # Decode attention (1 query token) vs depth, bf16 and Q8.
    q1 = rand(1, 24, 128)
    rel1 = rand(1, 24, 16) * 0.1
    table = rand(1024, 16) * 0.1
    sink1 = rand(1, 24)
    for seq in (512, 4096, 16384, 65536, 200000):
        keys = rand(8, seq, 128)
        values = rand(8, seq, 128)
        qpos = torch.tensor([seq - 1], device="cuda")
        kpos = torch.arange(seq, device="cuda")
        iters = 50 if seq <= 4096 else (20 if seq <= 16384 else 10)
        ms = _time_median(
            lambda: decode_attention(
                q1, keys, values, rel1, table, sink1, qpos, kpos,
                sliding=False, rounding="bf16",
            ),
            iters,
        )
        ROWS.append({
            "bench": "attn_decode_bf16", "detail": f"seq={seq} full",
            "ms": round(ms, 3), "tok_per_s": "",
        })
        print(f"decode_attn bf16 seq={seq}: {ms:.3f} ms/call", flush=True)
        if seq >= 16384:
            kq = torch.zeros_like(keys, dtype=torch.int8)
            vq = torch.zeros_like(values, dtype=torch.int8)
            ks = torch.zeros(8, seq, 4, device="cuda", dtype=torch.float32)
            vs = torch.zeros_like(ks)
            pos = torch.arange(seq, device="cuda")
            quantize_kv(keys, pos, kq, ks)
            quantize_kv(values, pos, vq, vs)
            msq = _time_median(
                lambda: decode_attention(
                    q1, kq, vq, rel1, table, sink1, qpos, kpos,
                    sliding=False, rounding="bf16",
                    key_scales=ks, value_scales=vs,
                ),
                iters,
            )
            ROWS.append({
                "bench": "attn_decode_q8", "detail": f"seq={seq} full",
                "ms": round(msq, 3), "tok_per_s": "",
            })
            print(f"decode_attn q8   seq={seq}: {msq:.3f} ms/call", flush=True)
            del kq, vq, ks, vs
        del keys, values
        torch.cuda.empty_cache()

    # Prefill attention (512 query tokens) vs depth, bf16.
    q512 = rand(512, 24, 128)
    rel512 = rand(512, 24, 16) * 0.1
    sink512 = rand(512, 24)
    for seq in (512, 4096, 16384, 65536):
        keys = rand(8, seq, 128)
        values = rand(8, seq, 128)
        qpos = torch.arange(seq - 512, seq, device="cuda")
        kpos = torch.arange(seq, device="cuda")
        iters = 20 if seq <= 4096 else 5
        ms = _time_median(
            lambda: prefill_attention(
                q512, keys, values, rel512, table, sink512, qpos, kpos,
                sliding=False, rounding="bf16",
            ),
            iters,
        )
        ROWS.append({
            "bench": "attn_prefill_bf16", "detail": f"seq={seq} T=512 full",
            "ms": round(ms, 3), "tok_per_s": "",
        })
        print(f"prefill_attn bf16 seq={seq}: {ms:.3f} ms/call", flush=True)
        del keys, values
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-engine", action="store_true")
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--kv-q8-full", action="store_true")
    args = parser.parse_args()
    if not args.skip_engine:
        bench_engine(args.max_len, args.kv_q8_full)
    bench_attention()
    out_dir = PKG / "results" / "steady-bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bench", "detail", "ms", "tok_per_s"])
        w.writeheader()
        w.writerows(ROWS)
    print("wrote", out_dir / "bench.csv")


if __name__ == "__main__":
    main()
