# Recurrent Depth GPU Kernels

Custom GPU kernels for **Inkling 2 Mini**'s three-pass looped core
(layers 6–17), culminating in a working, graphed inference engine
validated against the real Q8_0 checkpoint.

**Start here:** [`Inkling2minikernel_llm/README.md`](Inkling2minikernel_llm/README.md)
— full description, headline performance, run instructions, and layout.
Canonical development record: `Inkling2minikernel_llm/docs/loop_development_status.md`.
Session resume plan: [`NEXT_SESSION_PLAN.md`](NEXT_SESSION_PLAN.md).

Headline numbers (RTX 5090, BF16, real weights): graphed decode
**22.1 ms/token** (~45 tok/s; original port was 7.7 s/token), graphed
prefill **145 tok/s** in-session, vs llama.cpp CPU at 111 ms/token
decode / 45 tok/s prefill. Tests: 524 passed (GPU) / 228 passed (CPU).

The repo-root `fused_kernel/` package holds the preserved, validated
baseline kernels (inverse-RMS, QKV projection/postprocess,
attention projection) that the loop-aware work builds on.
