"""Benchmarks for the Milestone 20 fusion experiments vs vanilla GPU.

Comparisons (all BF16, RTX 5090, warm unless noted):
- chunked vs original AttnRes/cross-pass kernels (eager + CUDA Graph);
- grouped Q8 expert GEMM vs torch._grouped_mm on dequantized BF16
  weights (requires --gguf);
- fused QKV+postprocess vs loop-QKV + plain postprocess;
- decode attention kernel vs eager torch attention math.

    python -m benchmarks.benchmark_fusion_kernels --gguf <path>
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

import torch

from kernels.attnres_read import attnres_read, attnres_read_chunked
from kernels.cross_pass_read import cross_pass_read, cross_pass_read_chunked
from kernels.decode_attention import decode_attention
from kernels.q8_grouped_gemm import q8_grouped_expert_gemm
from kernels.qkv_fused_postprocess import fused_qkv_projection_postprocess
from kernels.loop_qkv_projection import loop_qkv_projection
from kernels.qkv_stream_inverse_rms import qkv_stream_inverse_rms
from loop.contract import CONTRACT
from reference.gguf_loader import GGUFLoader

D = CONTRACT.hidden_size


def time_warm(fn, warmup=100, iterations=1000, repeats=9):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    per_repeat = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        per_repeat.append(start.elapsed_time(end) / iterations)
    median = statistics.median(per_repeat)
    q1, _, q3 = statistics.quantiles(per_repeat, n=4, method="inclusive")
    return median, q3 - q1


def time_graph(fn, warmup=20, iterations=200, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    per_repeat = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        per_repeat.append(start.elapsed_time(end) / iterations)
    median = statistics.median(per_repeat)
    q1, _, q3 = statistics.quantiles(per_repeat, n=4, method="inclusive")
    return median, q3 - q1


def plain_postprocess(packed, v_weight, threshold=22.627416610717773):
    num_tokens = packed.shape[0]

    def clip(t):
        norms = torch.sqrt((t.float() ** 2).sum(dim=-1, keepdim=True))
        scale = torch.clamp(threshold / norms.clamp_min(1e-6), max=1.0)
        return (t.float() * scale).to(packed.dtype)

    q = clip(packed[:, :3072].view(num_tokens, 24, 128))
    k = clip(packed[:, 3072:4096].view(num_tokens, 8, 128))
    v = packed[:, 4096:].view(num_tokens, 8, 128).float()
    v = v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
    if v_weight is not None:
        v = v * v_weight.float()
    return q, k, v.to(packed.dtype)


def eager_attention(q, keys, values, rel, table, sink, qpos, kpos, sliding):
    num_tokens, heads, dim = q.shape
    kv_heads = keys.shape[0]
    group = heads // kv_heads
    keys_exp = keys.float().repeat_interleave(group, dim=0)
    values_exp = values.float().repeat_interleave(group, dim=0)
    scores = torch.einsum("thd,hsd->ths", q.float(), keys_exp) / math.sqrt(dim)
    distances = qpos[:, None] - kpos[None, :]
    idx = distances.clamp(0, table.shape[0] - 1)
    bias = torch.einsum("thd,tsd->ths", rel.float(), table.float()[idx])
    bias = torch.where(
        distances.unsqueeze(1) < table.shape[0], bias, torch.zeros_like(bias)
    )
    scores = scores + bias
    valid = distances >= 0
    if sliding:
        valid = valid & (distances < 1024)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    peak = torch.maximum(scores.amax(dim=-1), sink.float())
    exp_scores = torch.where(
        valid.unsqueeze(1),
        torch.exp(scores - peak.unsqueeze(-1)),
        torch.zeros_like(scores),
    )
    probs = exp_scores / (
        exp_scores.sum(dim=-1, keepdim=True)
        + torch.exp(sink.float() - peak).unsqueeze(-1)
    )
    return torch.einsum("ths,hsd->thd", probs, values_exp).to(q.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_fusion_kernels.csv"),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows: list[dict[str, object]] = []

    def record(section, tokens, mode, impl, median, iqr, extra=""):
        print(
            f"{section:16s} T={tokens:4d} {mode:6s} {impl:26s} "
            f"{median:.4f} ms (IQR {iqr:.4f}) {extra}"
        )
        rows.append(
            {
                "section": section,
                "num_tokens": tokens,
                "mode": mode,
                "implementation": impl,
                "median_ms": median,
                "iqr_ms": iqr,
                "extra": extra,
            }
        )

    # --- Chunked reads vs originals (eager + graph). ---
    for num_tokens in (1, 128):
        gen = torch.Generator().manual_seed(num_tokens)
        states = torch.randn(
            (num_tokens, 5, D), generator=gen
        ).cuda().to(torch.bfloat16)
        query = torch.randn(
            (D,), generator=gen
        ).cuda().to(torch.bfloat16)
        b2 = torch.randn((num_tokens, D), generator=gen).cuda().to(
            torch.bfloat16
        )
        b3 = torch.randn_like(b2)
        queries = torch.randn(
            (4, D), generator=gen
        ).cuda().to(torch.bfloat16)

        for impl, fn in (
            ("attnres_original", lambda: attnres_read(states, query)),
            (
                "attnres_chunked",
                lambda: attnres_read_chunked(states, query, chunk_size=512),
            ),
            ("cross_original", lambda: cross_pass_read(b2, b3, queries)),
            (
                "cross_chunked",
                lambda: cross_pass_read_chunked(
                    b2, b3, queries, chunk_size=512
                ),
            ),
        ):
            median, iqr = time_warm(fn)
            record("chunked_reads", num_tokens, "warm", impl, median, iqr)
            median, iqr = time_graph(fn)
            record("chunked_reads", num_tokens, "graph", impl, median, iqr)

    # --- Grouped Q8 expert GEMM vs torch._grouped_mm (BF16 resident). ---
    if args.gguf:
        loader = GGUFLoader(args.gguf)
        scales, quants = loader.q8_matrix(
            "blk.6.ffn_gate_up_exps.weight", 0, 128
        )
        scales = scales.reshape(128, 2304, 72).cuda()
        quants = quants.reshape(128, 2304, 72, 32).cuda()
        bf16_weights = (
            quants.float() * scales.float().unsqueeze(-1)
        ).reshape(128, 2304, 2304)
        grouped_b = bf16_weights.transpose(1, 2).to(torch.bfloat16).contiguous()

        for num_tokens in (1, 8, 128):
            gen = torch.Generator().manual_seed(num_tokens)
            x = torch.randn(
                (num_tokens, D), generator=gen
            ).cuda().to(torch.bfloat16)
            expert_ids = torch.randint(
                0, 128, (num_tokens, 8), generator=gen
            ).cuda()

            def grouped_mm():
                flat = expert_ids.reshape(-1)
                order = torch.argsort(flat, stable=True)
                counts = torch.bincount(
                    flat[order], minlength=128
                )
                offsets = torch.zeros(
                    129, device="cuda", dtype=torch.int32
                )
                torch.cumsum(counts.int(), 0, out=offsets)
                sorted_x = x[order // 8]
                return torch._grouped_mm(sorted_x, grouped_b, offs=offsets)

            k_ms, k_iqr = time_warm(
                lambda: q8_grouped_expert_gemm(x, expert_ids, scales, quants)
            )
            b_ms, b_iqr = time_warm(grouped_mm)
            record(
                "grouped_expert",
                num_tokens,
                "warm",
                "q8_grouped",
                k_ms,
                k_iqr,
                extra=f"speedup_vs_grouped_mm={b_ms/k_ms:.2f}x",
            )
            record(
                "grouped_expert",
                num_tokens,
                "warm",
                "torch_grouped_mm_bf16",
                b_ms,
                b_iqr,
            )
    else:
        print("grouped_expert section skipped (no --gguf)")

    # --- Fused QKV+postprocess vs unfused. ---
    for num_tokens in (1, 128, 512):
        gen = torch.Generator().manual_seed(num_tokens + 50)
        streams = torch.randn(
            (num_tokens, 3, D), generator=gen
        ).cuda().to(torch.bfloat16)
        inv = qkv_stream_inverse_rms(streams)
        norm_weights = [
            (torch.randn((D,), generator=gen) * 0.1 + 1).cuda().to(
                torch.bfloat16
            )
            for _ in range(3)
        ]
        proj_weights = [
            (torch.randn((D, w), generator=gen) / D**0.5)
            .cuda()
            .to(torch.bfloat16)
            for w in (3072, 1024, 1024)
        ]
        v_weight = (
            torch.randn((128,), generator=gen) * 0.1 + 1
        ).cuda().to(torch.bfloat16)

        def unfused():
            packed = loop_qkv_projection(
                streams[:, 0],
                streams[:, 1],
                streams[:, 2],
                inv[:, 0],
                inv[:, 1],
                inv[:, 2],
                norm_weights[0],
                norm_weights[1],
                norm_weights[2],
                proj_weights[0],
                proj_weights[1],
                proj_weights[2],
            )
            return plain_postprocess(packed, v_weight)

        def fused():
            return fused_qkv_projection_postprocess(
                streams,
                inv,
                norm_weights[0],
                norm_weights[1],
                norm_weights[2],
                proj_weights[0],
                proj_weights[1],
                proj_weights[2],
                v_weight,
            )

        f_ms, f_iqr = time_warm(fused)
        u_ms, u_iqr = time_warm(unfused)
        record(
            "fused_qkv_postprocess",
            num_tokens,
            "warm",
            "fused",
            f_ms,
            f_iqr,
            extra=f"speedup_vs_unfused={u_ms/f_ms:.2f}x",
        )
        record(
            "fused_qkv_postprocess",
            num_tokens,
            "warm",
            "unfused",
            u_ms,
            u_iqr,
        )

    # --- Decode attention vs eager torch math. ---
    for num_tokens, seq_len in ((1, 512), (1, 4096), (128, 128)):
        gen = torch.Generator().manual_seed(num_tokens * 31 + seq_len)
        q = (
            torch.randn((num_tokens, 24, 128), generator=gen)
            .cuda()
            .to(torch.bfloat16)
        )
        keys = (
            torch.randn((8, seq_len, 128), generator=gen)
            .cuda()
            .to(torch.bfloat16)
        )
        values = torch.randn_like(keys)
        rel = (
            torch.randn((num_tokens, 24, 16), generator=gen) * 0.1
        ).cuda().to(torch.bfloat16)
        table = (
            torch.randn((1024, 16), generator=gen) * 0.1
        ).cuda().to(torch.bfloat16)
        sink = torch.randn(
            (num_tokens, 24), generator=gen
        ).cuda().to(torch.bfloat16)
        qpos = torch.arange(seq_len - num_tokens, seq_len, device="cuda")
        kpos = torch.arange(seq_len, device="cuda")

        def eager():
            return eager_attention(
                q, keys, values, rel, table, sink, qpos, kpos, True
            )

        k_ms, k_iqr = time_warm(
            lambda: decode_attention(
                q, keys, values, rel, table, sink, qpos, kpos, sliding=True
            ),
            iterations=200,
        )
        e_ms, e_iqr = time_warm(eager, iterations=200)
        record(
            "decode_attention",
            num_tokens,
            "warm",
            "fused_kernel",
            k_ms,
            k_iqr,
            extra=f"S={seq_len} speedup_vs_eager={e_ms/k_ms:.2f}x",
        )
        record(
            "decode_attention",
            num_tokens,
            "warm",
            "eager_torch",
            e_ms,
            e_iqr,
            extra=f"S={seq_len}",
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
