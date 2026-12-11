"""Milestone 18 benchmarks: executor, CUDA Graphs, fusion, cold cache.

Sections (all BF16, RTX 5090):

1. One core visit (layer 6 pass 2 attention+MoE input construction),
   kernel mode vs reference mode, warm.
2. Full 48-visit executor schedule, kernel vs reference mode.
3. CUDA Graph replay vs eager forward for one visit (Milestone 19).
4. Fusion A/B: fused cross+down vs unfused cross + grouped down
   (Milestone 20), warm and cold.
5. Cold-cache gate_down / loop_qkv stages (256 MiB thrash buffer).
6. Kernel-launch counts and peak VRAM for one full schedule.

Run from the Inkling2minikernel_llm directory with the GPU venv:

    python -m benchmarks.benchmark_loop_executor
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch
from torch.profiler import profile, ProfilerActivity

from kernels.cross_gate_down_fusion import fused_cross_gate_down
from kernels.cross_pass_read import cross_pass_read
from kernels.loop_qkv_projection import loop_qkv_projection
from kernels.message_gate_down import grouped_message_gate_down, message_gate_down
from loop.contract import CONTRACT
from loop.graph_capture import (
    AttentionInputGraph,
    FullScheduleGraph,
    attention_input_forward,
)
from loop.loop_executor import (
    LayerParams,
    LoopExecutor,
    LoopFeatureFlags,
    build_attention_inputs,
    build_moe_inputs,
)
from loop.state_bank import FrozenPassMessages, LoopStateBank

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
COLD_BUFFER_BYTES = 256 * 1024 * 1024
KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)
REFERENCE_FLAGS = LoopFeatureFlags()


def _rand(shape, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * 1.0
    ).cuda().to(torch.bfloat16) * scale if scale != 1.0 else (
        torch.randn(shape, generator=generator, dtype=torch.float32)
        .cuda()
        .to(torch.bfloat16)
    )


def _make_params(seed, core=True):
    gates = None
    if core:
        gates = {}
        for idx, name in enumerate(("Q", "K", "V", "MOE")):
            gates[name] = (
                _rand((R, 2 * D), seed + 10 + idx, 1.0 / (2 * D) ** 0.5),
                _rand((D, R), seed + 20 + idx, 1.0 / R**0.5),
                _rand((D, R), seed + 30 + idx, 1.0 / R**0.5),
            )
    return LayerParams(
        attn_reader_query=_rand((D,), seed + 1),
        moe_reader_query=_rand((D,), seed + 2),
        shared_norm_weight=_rand((D,), seed + 3, 0.1) + 1.0,
        qkv_weights=(
            _rand((D, CONTRACT.q_width), seed + 4, 1.0 / D**0.5),
            _rand((D, CONTRACT.k_width), seed + 5, 1.0 / D**0.5),
            _rand((D, CONTRACT.v_width), seed + 6, 1.0 / D**0.5),
        ),
        stream_norm_weights=tuple(
            _rand((D,), seed + 7 + s, 0.1) + 1.0 for s in range(3)
        ),
        post_attention_norm_weight=_rand((D,), seed + 11, 0.1) + 1.0,
        v_rms_weight=_rand((128,), seed + 12, 0.1) + 1.0,
        qk_clip_threshold=100.0,
        cross_pass_queries=_rand((4, D), seed + 13) if core else None,
        gate_weights=gates,
    )


def _stub_attention(visit, inputs):
    return torch.full_like(inputs.current_mix, float(visit.layer_idx + 1))


def _stub_moe(visit, inputs):
    return torch.full_like(inputs.moe_input, -0.5 * float(visit.layer_idx + 1))


def time_warm(fn, warmup, iterations, repeats):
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


def time_cold(fn, buffer, iterations, repeats):
    samples = []
    for _ in range(repeats):
        for _ in range(iterations):
            buffer.fill_(1)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
    median = statistics.median(samples)
    q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return median, q3 - q1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cold-iterations", type=int, default=100)
    parser.add_argument("--cold-repeats", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_loop_executor.csv"),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")

    rows: list[dict[str, object]] = []

    def record(section, tokens, mode, impl, median, iqr, extra=""):
        print(
            f"{section:12s} T={tokens:4d} {mode:4s} {impl:28s} "
            f"{median:.4f} ms (IQR {iqr:.4f}) {extra}"
        )
        rows.append(
            {
                "section": section,
                "num_tokens": tokens,
                "dtype": "bfloat16",
                "mode": mode,
                "implementation": impl,
                "median_ms": median,
                "iqr_ms": iqr,
                "extra": extra,
            }
        )

    core_params = _make_params(seed=100, core=True)
    noncore_params = _make_params(seed=200, core=False)
    params_by_layer = {
        layer: (core_params if 6 <= layer < 18 else noncore_params)
        for layer in range(24)
    }
    cold_buffer = torch.empty(
        COLD_BUFFER_BYTES, device="cuda", dtype=torch.uint8
    )

    # ---- 1. One visit (layer 6 pass 2): attention + MoE inputs. ----
    for num_tokens in (1, 4, 16, 128, 512):
        v0 = _rand((num_tokens, D), seed=1)
        b1 = _rand((num_tokens, D), seed=2)
        previous = FrozenPassMessages(
            _rand((num_tokens, D), seed=3),
            _rand((num_tokens, D), seed=4),
        )
        attention_update = _rand((num_tokens, D), seed=5)

        def one_visit(flags):
            bank = LoopStateBank.start_core_pass(
                v0, b1, pass_idx=1, previous=previous
            )
            attn = build_attention_inputs(
                bank, 6, 1, core_params, flags
            )
            bank.update_active_sum(attention_update, layer_idx=6)
            moe = build_moe_inputs(
                bank, 6, 1, core_params, attn, flags
            )
            return attn.packed_qkv, moe.moe_input

        kernel_out = one_visit(KERNEL_FLAGS)
        reference_out = one_visit(REFERENCE_FLAGS)
        torch.testing.assert_close(
            kernel_out[0], reference_out[0], rtol=2e-2, atol=2e-2
        )

        for impl, flags in (
            ("kernel_mode", KERNEL_FLAGS),
            ("reference_mode", REFERENCE_FLAGS),
        ):
            median, iqr = time_warm(
                lambda flags=flags: one_visit(flags),
                args.warmup,
                args.iterations,
                args.repeats,
            )
            record("one_visit", num_tokens, "warm", impl, median, iqr)

    # ---- 2. Full 48-visit schedule. ----
    for num_tokens in (1, 128):
        v0 = _rand((num_tokens, D), seed=42)

        def full_run(flags):
            executor = LoopExecutor(
                params_by_layer, _stub_attention, _stub_moe, flags
            )
            return executor.run_full_schedule(v0)

        for impl, flags in (
            ("kernel_mode", KERNEL_FLAGS),
            ("reference_mode", REFERENCE_FLAGS),
        ):
            # Full-schedule timing uses fewer iterations (48 visits each).
            median, iqr = time_warm(
                lambda flags=flags: full_run(flags),
                warmup=3,
                iterations=10,
                repeats=5,
            )
            record(
                "full_schedule",
                num_tokens,
                "warm",
                impl,
                median,
                iqr,
                extra="(per 48-visit run)",
            )

        # Launch counts + peak VRAM for one kernel-mode run.
        torch.cuda.reset_peak_memory_stats()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            full_run(KERNEL_FLAGS)
            torch.cuda.synchronize()
        try:
            kernel_events = [
                event
                for event in prof.events()
                if getattr(event, "device_type", None) is not None
                and str(event.device_type).endswith("CUDA")
            ]
            launch_count = len(kernel_events)
        except Exception:
            launch_count = -1
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(
            f"full_schedule T={num_tokens}: kernel launches={launch_count} "
            f"peak VRAM={peak_mb:.1f} MiB"
        )
        rows.append(
            {
                "section": "full_schedule_profile",
                "num_tokens": num_tokens,
                "dtype": "bfloat16",
                "mode": "profile",
                "implementation": "kernel_mode",
                "median_ms": "",
                "iqr_ms": "",
                "extra": f"launches={launch_count} peak_vram_mib={peak_mb:.1f}",
            }
        )

    # ---- 2b. Streaming vs retained peak VRAM (full schedule). ----
    for num_tokens in (128,):
        v0_vram = _rand((num_tokens, D), seed=55)
        sync_executor = LoopExecutor(
            params_by_layer, _stub_attention, _stub_moe, KERNEL_FLAGS
        )

        torch.cuda.reset_peak_memory_stats()
        sync_executor.run_full_schedule(
            v0_vram, use_static_bank=True, retain_records=True
        )
        torch.cuda.synchronize()
        retained_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)

        visit_count = 0

        def counting_callback(record):
            nonlocal visit_count
            visit_count += 1

        streaming_executor = LoopExecutor(
            params_by_layer,
            _stub_attention,
            _stub_moe,
            KERNEL_FLAGS,
            on_visit=counting_callback,
        )
        torch.cuda.reset_peak_memory_stats()
        streaming_executor.run_full_schedule(
            v0_vram, use_static_bank=True, retain_records=False
        )
        torch.cuda.synchronize()
        streaming_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(
            f"streaming_vram T={num_tokens}: retained peak "
            f"{retained_peak:.1f} MiB vs streaming peak "
            f"{streaming_peak:.1f} MiB (visits seen by callback: "
            f"{visit_count})"
        )
        rows.append(
            {
                "section": "streaming_vram",
                "num_tokens": num_tokens,
                "dtype": "bfloat16",
                "mode": "profile",
                "implementation": "retained_records",
                "median_ms": "",
                "iqr_ms": "",
                "extra": f"peak_vram_mib={retained_peak:.1f}",
            }
        )
        rows.append(
            {
                "section": "streaming_vram",
                "num_tokens": num_tokens,
                "dtype": "bfloat16",
                "mode": "profile",
                "implementation": "streaming",
                "median_ms": "",
                "iqr_ms": "",
                "extra": f"peak_vram_mib={streaming_peak:.1f} visits={visit_count}",
            }
        )

    # ---- 3. CUDA Graph replay vs eager forward (one visit). ----
    for num_tokens in (1, 128):
        sources = _rand((num_tokens, 3, D), seed=61)
        prev_b2 = _rand((num_tokens, D), seed=62)
        prev_b3 = _rand((num_tokens, D), seed=63)
        graph = AttentionInputGraph(
            sources, prev_b2, prev_b3, core_params
        )
        eager_out = attention_input_forward(
            sources, prev_b2, prev_b3, core_params
        )
        replay_out = graph.replay(sources, prev_b2, prev_b3)
        torch.testing.assert_close(
            replay_out["packed_qkv"],
            eager_out["packed_qkv"],
            rtol=2e-2,
            atol=2e-2,
        )

        median, iqr = time_warm(
            lambda: attention_input_forward(
                sources, prev_b2, prev_b3, core_params
            ),
            args.warmup,
            args.iterations,
            args.repeats,
        )
        record("graph", num_tokens, "warm", "eager_forward", median, iqr)
        median, iqr = time_warm(
            lambda: graph.replay(sources, prev_b2, prev_b3),
            args.warmup,
            args.iterations,
            args.repeats,
        )
        record("graph", num_tokens, "warm", "cuda_graph_replay", median, iqr)

    # ---- 3b. Full-schedule graph replay vs eager full schedule. ----
    for num_tokens in (1, 128):
        v0_graph = _rand((num_tokens, D), seed=300)
        executor = LoopExecutor(
            params_by_layer, _stub_attention, _stub_moe, KERNEL_FLAGS
        )
        graph = FullScheduleGraph(executor, v0_graph)
        eager_records, _ = executor.run_full_schedule(
            v0_graph, use_static_bank=True
        )
        replay_records, _ = graph.replay(v0_graph)
        torch.testing.assert_close(
            replay_records[-1].attention.packed_qkv,
            eager_records[-1].attention.packed_qkv,
            rtol=2e-2,
            atol=2e-2,
        )

        median, iqr = time_warm(
            lambda: executor.run_full_schedule(
                v0_graph, use_static_bank=True
            ),
            warmup=3,
            iterations=10,
            repeats=5,
        )
        record(
            "full_graph",
            num_tokens,
            "warm",
            "eager_full_schedule",
            median,
            iqr,
            extra="(per 48-visit run)",
        )
        median, iqr = time_warm(
            lambda: graph.replay(v0_graph),
            warmup=3,
            iterations=10,
            repeats=5,
        )
        record(
            "full_graph",
            num_tokens,
            "warm",
            "cuda_graph_replay",
            median,
            iqr,
            extra="(per 48-visit run)",
        )

    # ---- 4/5. Fusion A/B (warm+cold) and cold gate stages. ----
    for num_tokens in (1, 4, 16, 128, 512):
        x = _rand((num_tokens, D), seed=71)
        b2 = _rand((num_tokens, D), seed=72)
        b3 = _rand((num_tokens, D), seed=73)
        queries = _rand((4, D), seed=74)
        down_weights = torch.stack(
            [
                _rand((R, 2 * D), seed=80 + s, scale=1.0 / (2 * D) ** 0.5)
                for s in range(3)
            ]
        ).contiguous()
        messages_qkv = cross_pass_read(b2, b3, queries)[:, :3].contiguous()
        inv = torch.rsqrt(
            (messages_qkv.float() ** 2).mean(dim=-1) + 1e-6
        )
        norm_weights = [
            _rand((D,), seed=90 + s, scale=0.1) + 1.0 for s in range(3)
        ]
        proj_weights = [
            _rand((D, CONTRACT.q_width), seed=95, scale=1.0 / D**0.5),
            _rand((D, CONTRACT.k_width), seed=96, scale=1.0 / D**0.5),
            _rand((D, CONTRACT.v_width), seed=97, scale=1.0 / D**0.5),
        ]
        mixed = torch.stack(
            [
                _rand((num_tokens, D), seed=120 + s)
                for s in range(3)
            ],
            dim=1,
        ).contiguous()

        def unfused():
            msgs = cross_pass_read(b2, b3, queries)
            return grouped_message_gate_down(
                x, msgs[:, :3].contiguous(), down_weights
            )

        def fused():
            return fused_cross_gate_down(
                x, b2, b3, queries, down_weights
            )

        torch.testing.assert_close(
            fused(), unfused(), rtol=2e-2, atol=2e-2
        )

        for impl, fn in (("unfused", unfused), ("fused", fused)):
            median, iqr = time_warm(
                fn, args.warmup, args.iterations, args.repeats
            )
            record("fusion_ab", num_tokens, "warm", impl, median, iqr)

        if num_tokens in (1, 128):
            for impl, fn in (("unfused", unfused), ("fused", fused)):
                median, iqr = time_cold(
                    fn,
                    cold_buffer,
                    args.cold_iterations,
                    args.cold_repeats,
                )
                record("fusion_ab", num_tokens, "cold", impl, median, iqr)

            cold_impls = {
                "gate_down": lambda: message_gate_down(
                    x, mixed[:, 0], down_weights[0]
                ),
                "loop_qkv": lambda: loop_qkv_projection(
                    mixed[:, 0], mixed[:, 1], mixed[:, 2],
                    inv[:, 0].contiguous(),
                    inv[:, 1].contiguous(),
                    inv[:, 2].contiguous(),
                    norm_weights[0], norm_weights[1], norm_weights[2],
                    proj_weights[0], proj_weights[1], proj_weights[2],
                ),
            }
            for impl, fn in cold_impls.items():
                median, iqr = time_cold(
                    fn,
                    cold_buffer,
                    args.cold_iterations,
                    args.cold_repeats,
                )
                record("cold_stage", num_tokens, "cold", impl, median, iqr)

    # Analytic traffic note for the cross-pass stage at T=512 (BF16):
    # unfused reads B2/B3 twice (stats+mix) and writes messages once;
    # fused reads B2/B3 in passes A/B/C. Printed for bandwidth reasoning.
    t = 512
    elem = 2
    unfused_bytes = t * D * elem * (2 * 2 + 4)
    fused_bytes = t * D * elem * (3 + 2 + 3 * 2 + 2)
    print(
        f"analytic stage traffic T=512: unfused ~{unfused_bytes/1e6:.1f} MB, "
        f"fused ~{fused_bytes/1e6:.1f} MB (excluding P/query reads)"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
