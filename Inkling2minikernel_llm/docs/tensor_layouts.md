# Tensor Layouts

All tensor layouts are explicit. No kernel may silently reinterpret a
layout. The token axis is always first for per-token tensors.

## State bank

| Tensor | Shape | Dtype | Notes |
|---|---|---|---|
| `v0` | `[T, 2304]` | input dtype | normalised token embedding, read-only |
| `B1`–`B4` | `[T, 2304]` | input dtype | completed block **sums**, not means |
| `active_Bk` | `[T, 2304]` | input dtype | running sum for the current block |
| `previous_b2` | `[T, 2304]` | input dtype | frozen previous-pass B2 sum |
| `previous_b3` | `[T, 2304]` | input dtype | frozen previous-pass B3 sum |

The reference state bank clones at snapshots. The frozen previous-pass bank
never aliases the active or completed current-pass sums.

## Current-depth AttnRes read

| Tensor | Shape | Dtype | Notes |
|---|---|---|---|
| `visible_states` | `[T, S, 2304]` | FP32/BF16/FP16 | source order preserved |
| `reader_query` | `[2304]` | same as states | one query shared by all tokens |
| `normalised_states` | `[T, S, 2304]` | input dtype | debug/reference output |
| `scores` | `[T, S]` | FP32 | before softmax |
| `weights` | `[T, S]` | FP32 | softmax over source axis |
| `mixed_state` | `[T, 2304]` | input dtype | weighted sum |

Production kernels must not materialise `normalised_states`; the reference
returns it for stage-by-stage validation. Reductions and softmax are FP32.

Entrance source counts (real-model semantics): B1 1(no mix at layer 0)/2,
B2 2/3, B3 3/4, B4 4/5 — first layer of a block reads completed blocks
only; the accumulating partial joins from the second layer (and for the
MoE read after the first layer's attention update).

## Cross-pass read

| Tensor | Shape | Dtype | Notes |
|---|---|---|---|
| `previous_b2` | `[T, 2304]` | input dtype | frozen |
| `previous_b3` | `[T, 2304]` | input dtype | frozen |
| `queries` | `[4, 2304]` | input dtype | order via `CrossPassStream`: Q=0, K=1, V=2, MOE=3 |
| `normalised_sources` | `[T, 2, 2304]` | input dtype | source 0 = B2, source 1 = B3 |
| `scores` | `[T, 4, 2]` | FP32 | two sources per stream |
| `weights` | `[T, 4, 2]` | FP32 | two-element softmax per stream |
| `messages` | `[T, 4, 2304]` | input dtype | stream-specific messages |

## Message gate

| Tensor | Shape | Dtype | Notes |
|---|---|---|---|
| `x` | `[T, 2304]` | input dtype | current mix |
| `m` | `[T, 2304]` | input dtype | stream-specific message |
| `P` | `[64, 4608]` | input dtype | no bias |
| `F` | `[2304, 64]` | input dtype | no bias |
| `G` | `[2304, 64]` | input dtype | no bias |
| `x_norm` | `[T, 2304]` | input dtype | parameter-free RMSNorm |
| `m_norm` | `[T, 2304]` | input dtype | parameter-free RMSNorm |
| `z` | `[T, 64]` | input dtype/FP32 | down projection |
| `forget_raw` | `[T, 2304]` | FP32 | `Fz` before tanh |
| `gain_raw` | `[T, 2304]` | FP32 | `Gz` before tanh |
| `kappa` | `[T, 2304]` | FP32 | `1 - tanh(forget_raw)` |
| `gamma` | `[T, 2304]` | FP32 | `tanh(gain_raw)` |
| `mixed` | `[T, 2304]` | input dtype | `kappa * x + gamma * m` |

Production mode should not materialise `kappa` and `gamma`.

## Loop-aware QKV projection

| Tensor | Shape | Notes |
|---|---|---|
| `mixed_q` | `[T, 2304]` | stream-specific |
| `mixed_k` | `[T, 2304]` | stream-specific |
| `mixed_v` | `[T, 2304]` | stream-specific |
| `inverse_rms_q/k/v` | `[T]` | FP32 |
| `norm_weight_q/k/v` | `[2304]` | learned |
| `W_Q` | `[2304, 3072]` | mathematical GEMM layout |
| `W_K` | `[2304, 1024]` | mathematical GEMM layout |
| `W_V` | `[2304, 1024]` | mathematical GEMM layout |
| `packed_qkv` | `[T, 5120]` | `[Q | K | V]` |

The existing validated `qkv_postprocess.py` consumes `packed_qkv` and returns
Q `[T, 24, 128]`, K `[T, 8, 128]`, V `[T, 8, 128]`.
