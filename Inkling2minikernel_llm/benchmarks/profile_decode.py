"""Profile decode step + prefill chunk (torch profiler -> H:\\profiles).

Captures CUDA kernel time breakdown for one graphed decode replay
(averaged over steps) and one graphed prefill chunk replay, exports
chrome traces, and prints/saves top-kernel tables.  Outputs go to
$PROFILE_OUT (default H:\\profiles) with a timestamp prefix; full
traces stay there (large), summaries are printed.

Run with INKLING_GGUF_PATH set, GPU venv, foreground shell.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from datetime import datetime

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.serve_openai import Engine


def time_median(fn, iters=20):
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


def summarize(prof, tag, out_dir, top=25):
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=top)
    print(table, flush=True)
    txt = os.path.join(out_dir, f"{tag}_summary.txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write(table + "\n")
    trace = os.path.join(out_dir, f"{tag}_trace.json")
    prof.export_chrome_trace(trace)
    print(f"wrote {txt} and {trace}", flush=True)


def main() -> None:
    path = os.environ.get("INKLING_GGUF_PATH")
    if not path:
        raise SystemExit("set INKLING_GGUF_PATH to the Q8_0 GGUF")
    out_dir = os.environ.get("PROFILE_OUT", r"H:\profiles")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    engine = Engine(path, max_len=8192)
    ids = ([9707, 1879, 11, 220] * 200)[:512]
    last = engine.graphed_prefill.prefill(ids, last_only=True)[-1]
    engine.decoder.sync_to_adapter()
    for _ in range(8):  # warmup decode graphs/paths
        last = engine.decoder.decode_token(int(last.argmax()))
    torch.cuda.synchronize()

    # --- decode step timing (host loop like serving) ---
    def decode_loop():
        nonlocal last
        last = engine.decoder.decode_token(int(last.argmax()))

    ms_tok = time_median(decode_loop, iters=32)
    print(f"decode step (host loop): {ms_tok:.2f} ms/token", flush=True)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(32):
            decode_loop()
        torch.cuda.synchronize()
    print("=== decode step top kernels (32 steps) ===", flush=True)
    summarize(prof, f"{stamp}_decode", out_dir)

    # --- prefill chunk timing + profile ---
    ms_chunk = time_median(
        lambda: engine.graphed_prefill._forward_chunk(ids, 512, compute_head=False),
        iters=10,
    )
    print(f"prefill chunk512 replay (no head): {ms_chunk:.2f} ms", flush=True)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(3):
            engine.graphed_prefill._forward_chunk(ids, 512 + i * 512, compute_head=False)
        torch.cuda.synchronize()
    print("=== prefill chunk top kernels (3 chunks) ===", flush=True)
    summarize(prof, f"{stamp}_prefill", out_dir)

    print(f"profiles stored under {out_dir} (prefix {stamp}_)")


if __name__ == "__main__":
    main()
