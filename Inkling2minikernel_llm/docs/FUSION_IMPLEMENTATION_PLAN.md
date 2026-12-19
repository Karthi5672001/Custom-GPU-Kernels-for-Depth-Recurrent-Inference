# Fusion implementation plan (2026-12-19)

Objective: **5 kernel fusions with measured non-negative lift** at 100k
context, with a documented aggregate gain over llama.cpp's 95.3 tok/s.

## Evidence base

Measured 100k decode profile (eager 48-visit schedule, 5 steps, CUDA
total 85.2 ms = 17.0 ms/step; graph replay 11.9 ms/token):

| Kernel | ms/step |
|---|---:|
| `_decode_attn_split_kernel` | 3.96 |
| `aten::mm` (dense projections) | 1.74 |
| `_decode_attention_kernel` (sliding) | 1.66 |
| `_q4k_static_wide_kernel` (gate_up) | 1.35 |
| `_message_gate_down_kernel` | 1.04 |
| nvjet projections | 0.90 + 0.64 |
| `_fused_qkv_postprocess_split_kernel` | 0.85 |
| `aten::copy_` / `to` / `_to_copy` | 0.79 + 0.78 |
| `_fused_cross_gate_mixed_kernel` | 0.66 |
| `_q50_static_kernel` / `_q8_static_wide_kernel` | 0.60 / 0.41 |
| `cat` + `stack` | 0.83 |
| `mv`/`addmv_` | 0.41 |
| `topk` | 0.40 |
| elementwise tail | ~2.5 |

Already banked this session:
- Split-count heuristic (attention): 4096 keys/split, 1.4-1.8x per call at
  20k/50k/100k (100k: 0.412 -> 0.289 ms), 19 attention tests pass. This is
  a launch-config win, not a fusion.
- F4a fused MOE gate (down + up/mix in one launch): implemented in
  `kernels/message_gate_fused.py`, unmeasured.

## Decision rule (every fusion)

Keep only if ALL hold:
1. Correctness: unit test vs the reference (exact or documented tolerance)
   AND the graphed decode oracle suite passes.
2. Speed: profiled 100k CUDA total improves (baseline 85.2 ms / 5 steps)
   or the specific kernel's profiled time improves, with the end-to-end
   100k median not worse.
3. No memory regression past the WDDM cliff (~31.5 GB usable).

Otherwise revert. Negative results are recorded in the commit message.

## Work units (in order)

### W1. F4a - MOE gate down+up+mixture in one kernel  [implemented, unmeasured]
- Files: `kernels/message_gate_fused.py`, `kernels/message_gate.py`,
  `tests/test_message_gate.py`.
- Target: `_message_gate_down_kernel` 1.04 ms + `_message_gate_up_mix`
  0.28 ms -> one kernel.
- Gate: `test_message_gate*.py`, oracle, 100k CUDA total.
- Risk: the two-step rank sum differs in reduction order (tolerance class).

### W2. F2 - KV append + Q8 quantize fused into one write kernel
- Files: `kernels/kv_q8.py`, `reference/static_decode_adapter.py`
  (`_kv_write`/`_kv_views`).
- Target: `aten::index_copy_` 0.20 ms + the quantize kernel inside the
  0.78 ms `to`/`copy_` tail.
- Approach: one kernel that reads the fresh K/V row, computes the block
  scale, stores int8 + scale at the slot (the write already is one CTA per
  head-block; quantization rides along, as vLLM/SGLang do).
- Gate: KV-Q8 tests, oracle with `--kv-q8-full`, 100k CUDA total.

### W3. F1 - split-KV combine fusion
- Files: `kernels/decode_attention.py`.
- Target: `_decode_attn_split_kernel` 3.96 ms + combine.
- Approach A (safe): keep the combine kernel but write partials in fp16
  (half the merge traffic) - measure.
- Approach B (true fusion): last-CTA reduction with a release/acquire
  counter; deterministic fixed-order merge. Higher risk in graphs.
- Note: PDL is not exposed by Triton 3.9, so the CUTLASS-style PDL path is
  out unless we move the kernel to CUDA.
- Gate: attention tests, oracle, 100k CUDA total.

### W4. F5 - per-visit QKV chain: rel/gate into the postprocess kernel
- Files: `kernels/qkv_fused_postprocess.py`, `loop/loop_executor.py`,
  `reference/static_decode_adapter.py`.
- Target: `_fused_qkv_postprocess_split_kernel` 0.85 ms + the adapter's
  `_proj_r` of rel/gate inside the 1.74 ms `aten::mm` family.
- Approach: extend the vector set to rel (24x16) and gate (24x128) with
  their own epilogues (rel: learned scale + relative clip + tau + round;
  gate: plain store), then delete those segments from the adapter's
  stacked projection.
- Gate: `test_qkv_fused_postprocess.py`, oracle, 100k CUDA total.

### W5. F3 - MoE pipeline fusion (the literature-backed big one)
- Files: a new `kernels/moe_decode_fused.py` (warp-per-row, weight-major),
  `reference/static_decode_adapter.py`.
- Target: gate_up 1.35 + down 1.01 + activation + router + slot reduce.
- Approach: adopt the Cursor warp-decode structure (gate+up+activation in
  one launch; down + top-k weighted reduce in one launch), with the
  project's fences on the rounding points. Literature: MonoMoE 1.54x,
  warp decode 2.84x/1.94x at batch 1, AITER 1.3-1.6x.
- Gate: MoE unit tests, oracle, 100k CUDA total. This is the largest unit
  (multi-day).

### W6. Fill-in fusions if fewer than 5 win
- Router matvec + sigmoid + bias + weight normalization (keep torch.topk).
- Attention gate + output projection (fp32-fenced Triton GEMV).
- Short-conv history as a ring index (removes `_short_conv_hist_kernel`
  0.21 ms entirely - an algorithmic removal, not a fusion).
- `cat`/`stack` elimination in the executor's packed-QKV path.

## Aggregate projection

Each winning fusion is expected to take 0.1-1.2 ms off an 11.9 ms step.
Closing the 1.13x gap to llama.cpp needs ~1.2 ms; 5 wins of even the low end
of that range (0.1+0.2+0.3+0.3+0.5) reach it. If fewer than 5 measure
non-negative, W6 provides the remaining candidates, and the negative
results narrow what is worth trying next.

## Measurement protocol

- Profiled CUDA total at 100k: `profile_100k_decode.py` (5 eager steps;
  baseline 85.176 ms). Stable relative metric.
- End-to-end: 100k prefill + 3 x 32-step decode windows, median.
- Wall-clock decode alone is noisy (+/-1 ms) - never the primary gate.
- One engine on the GPU at a time; CUDA extensions via the vcvars batch
  environment (`C:\Users\Karthi\AppData\Local\Temp\opencode\bench_q4_optin.bat`
  pattern).
