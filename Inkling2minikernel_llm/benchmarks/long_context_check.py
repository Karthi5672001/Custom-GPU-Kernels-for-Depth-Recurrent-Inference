"""Long-context validation at depth (WU-8).

Memory findings that shape this script (measured on the RTX 5090
dev box, ~2.7 GB desktop-resident):

- Graphed Engine (preload-all experts 26 GB + Q8 KV + graph pools)
  at max_len=200000 reserves 33.2 GB > ~31.5 GB available: WDDM
  pages expert weights to system RAM and chunk replay collapses
  from ~0.09 s to ~10 s (grouped GEMM at PCIe speed, GPU 100% util
  at ~130 W). The allocator fits; the machine does not.
- Eager batched path (no CUDA graphs) with preload-all fits up to
  ~100k depth cleanly (28.7 GB, ~0.49 s per 512-token chunk).
  At 190k-200k depth (~30.5 GB) it pages moderately (~5 s per
  512-token chunk); validation there is slow but completes.

So: preload-all port, per-depth adapters sized to the depth under
test, eager 512-token chunks (streamed records), Q8 KV. Checks:

- needle-in-haystack retrieval at 32k / 100k / ~190k tokens
  (unique secret code planted mid-filler; greedy continuation
  must reproduce it),
- fill to ~200k, then 32 single-token decode steps at full depth,
- allocated/reserved VRAM + nvidia-smi at each stage.

Writes results/long-context/long_context.csv and prints a table.
Run with INKLING_GGUF_PATH set, using the GPU venv, in the
foreground (backgrounded/job-object processes are CPU-throttled
and skew timings).
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loop.loop_executor import LoopExecutor, LoopFeatureFlags, build_all_layer_params
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference, _block_mix
from reference.static_batched_adapter import StaticBatchedAdapter
from reference.tokenizer import GGUFTokenizer

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "long-context",
)
CHUNK = 512


def smi() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        )
        return out.stdout.strip()
    except Exception as ex:  # pragma: no cover - diagnostic only
        return f"nvidia-smi unavailable: {ex}"


def mem_gb() -> tuple[float, float]:
    return (
        torch.cuda.memory_allocated() / 1e9,
        torch.cuda.memory_reserved() / 1e9,
    )


class EagerEngine:
    """Eager batched prefill + single-token decode (no CUDA graphs)."""

    def __init__(self, port, params, max_len):
        self.port = port
        self.adapter = StaticBatchedAdapter(
            port, max_len=max_len, max_chunk=CHUNK,
            layer_params=params, kv_q8_full=True,
        )
        self.executor = LoopExecutor(
            params, self.adapter.attention_fn, self.adapter.moe_fn,
            KERNEL_FLAGS,
        )

    def close(self):
        del self.adapter, self.executor
        gc.collect()
        torch.cuda.empty_cache()

    def _chunk_logits(self, toks, start, last_only):
        port, adapter = self.port, self.adapter
        adapter.set_chunk_position(start, len(toks))
        v0 = port.embedding_rows_normed(toks).to(torch.bfloat16)
        # Stream records (keep only the last): retaining all 48
        # visits' tensors per chunk balloons the allocator pool
        # enough to tip the 190k/200k configurations into paging.
        last_record = []

        def _keep_last(record):
            last_record[:] = [record]

        prev = self.executor._on_visit
        self.executor._on_visit = _keep_last
        try:
            _records, bank = self.executor.run_full_schedule(
                v0, use_static_bank=True, retain_records=False
            )
        finally:
            self.executor._on_visit = prev
        final_hidden = (
            last_record[0].moe.current_sources[:, -1].float()
            + adapter.last_ffn_out
        )
        stack = [bank.v0, *[b for b in bank.completed_blocks[:3]]]
        final_mix = port._block_mix_batched(
            stack, final_hidden,
            port._weight("output_res_query.weight").reshape(1, -1),
            port.layout.norm_eps,
        )[:, 0]
        if last_only:
            final_mix = final_mix[-1:]
        return port._logits_from_final_batched(final_mix)

    def prefill(self, token_ids, last_only=True):
        token_ids = [int(t) for t in token_ids]
        self.adapter.reset_sequence()
        last = None
        for start in range(0, len(token_ids), CHUNK):
            chunk = token_ids[start:start + CHUNK]
            is_last = start + len(chunk) == len(token_ids)
            last = self._chunk_logits(chunk, start, last_only and is_last)
        return last

    def decode_one(self, token_id, position):
        port, adapter = self.port, self.adapter
        adapter.set_position(position)
        v0 = port.embedding_row_normed(int(token_id)).unsqueeze(0).to(
            torch.bfloat16
        )
        records, bank = self.executor.run_full_schedule(
            v0, use_static_bank=True, retain_records=True
        )
        final_hidden = (
            records[-1].moe.current_sources[0, -1].float()
            + adapter.last_ffn_out
        )
        stack = [bank.v0[0], *[b[0] for b in bank.completed_blocks[:3]]]
        final_mix = _block_mix(
            stack, final_hidden,
            port._weight("output_res_query.weight").reshape(1, -1),
            port.layout.norm_eps,
        )[0]
        return port._logits_from_final(final_mix)

    def greedy(self, prompt_ids, max_tokens=8):
        logits = self.prefill(prompt_ids, last_only=True)[-1]
        toks = []
        pos = len(prompt_ids)
        for _ in range(max_tokens):
            tok = int(logits.argmax())
            toks.append(tok)
            logits = self.decode_one(tok, pos)
            pos += 1
        return toks


def main() -> None:
    path = os.environ.get("INKLING_GGUF_PATH")
    if not path:
        raise SystemExit("set INKLING_GGUF_PATH to the Q8_0 GGUF")
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "long_context.csv")

    def append_row(row):
        exists = os.path.exists(csv_path)
        with open(csv_path, "a", encoding="utf-8") as fh:
            if not exists:
                fh.write("check,detail,seconds,allocated_gb,reserved_gb,nvidia_smi,result\n")
            fh.write(",".join(f'"{c}"' for c in row) + "\n")
            fh.flush()

    loader = GGUFLoader(path)
    tokenizer = GGUFTokenizer.from_loader(loader)
    t0 = time.perf_counter()
    port = InklingModelReference(
        loader, device="cuda", rounding="bf16",
        preload_all_experts=True,
    )
    params = build_all_layer_params(loader, dtype=torch.bfloat16, device="cuda")
    init_s = time.perf_counter() - t0
    alloc, reserv = mem_gb()
    print(f"port+preload-all {init_s:.1f}s allocated {alloc:.2f} GB "
          f"reserved {reserv:.2f} GB  nvidia-smi: {smi()}", flush=True)
    append_row(["init", "preload-all eager chunk512", f"{init_s:.1f}",
                f"{alloc:.2f}", f"{reserv:.2f}", smi(), ""])

    pattern = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog near the river bank. "
    )
    needle = tokenizer.encode("The secret code is 7391. ")
    question = tokenizer.encode(
        "Question: what is the secret code? Answer: the secret code is"
    )

    def filler(n):
        reps = (n + len(pattern) - 1) // len(pattern)
        return (pattern * reps)[:n]

    def decode_text(toks):
        return b"".join(tokenizer.token_bytes(t) for t in toks).decode(
            "utf-8", errors="replace"
        )

    _needles = os.environ.get("WU8_NEEDLES", "32768,100000,190000")
    for depth in (int(x) for x in _needles.split(",") if x.strip()):
        engine = EagerEngine(port, params, max_len=depth)
        alloc, reserv = mem_gb()
        body_len = depth - len(question)
        pos = body_len // 2
        prompt = filler(pos) + needle + filler(body_len - pos - len(needle)) + question
        assert len(prompt) == depth, (len(prompt), depth)
        t0 = time.perf_counter()
        toks = engine.greedy(prompt, max_tokens=8)
        dt = time.perf_counter() - t0
        text = decode_text(toks)
        ok = "7391" in text
        alloc2, reserv2 = mem_gb()
        print(f"needle depth={depth}: {'PASS' if ok else 'FAIL'} ({dt:.1f}s) "
              f"gen={text!r} alloc {alloc:.2f}->{alloc2:.2f} GB", flush=True)
        append_row([f"needle_{depth}", f"pos={pos} alloc_pre={alloc:.2f}",
                    f"{dt:.1f}", f"{alloc2:.2f}", f"{reserv2:.2f}", smi(),
                    f"{'PASS' if ok else 'FAIL'} gen={text!r}"])
        engine.close()

    if os.environ.get("WU8_FILL", "1") != "1":
        print(f"wrote {csv_path} (fill stage skipped)")
        return

    # Fill to ~200k and time decode at full depth (eager path).
    engine = EagerEngine(port, params, max_len=200000)
    fill_tokens = filler(199900)
    t0 = time.perf_counter()
    last = engine.prefill(fill_tokens, last_only=True)[-1]
    prefill_s = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pos = len(fill_tokens)
    for _ in range(32):
        last = engine.decode_one(int(last.argmax()), pos)
        pos += 1
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t0
    alloc, reserv = mem_gb()
    ms_tok = decode_s / 32 * 1000
    print(f"fill 199900: prefill {prefill_s:.1f}s "
          f"({199900/prefill_s:.0f} tok/s); decode@200k eager "
          f"{ms_tok:.1f} ms/token; allocated {alloc:.2f} GB "
          f"reserved {reserv:.2f} GB  nvidia-smi: {smi()}", flush=True)
    append_row(["fill_199900_decode32", "depth~200k eager chunk512",
                f"{prefill_s:.1f}", f"{alloc:.2f}", f"{reserv:.2f}",
                smi(), f"decode {ms_tok:.1f} ms/tok (eager path)"])
    engine.close()
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
