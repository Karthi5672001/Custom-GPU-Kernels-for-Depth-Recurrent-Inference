"""Triton kernels for the Inkling 2 Mini loop path.

Each kernel here is validated against an independent PyTorch reference in
``reference`` before integration.  Currently implemented:

* ``attnres_read`` (Milestone 4): current-depth AttnRes read.
* ``cross_pass_read`` (Milestone 6): fused four-way cross-pass reader.
* ``message_gate_down`` / ``message_gate_up_mix`` (Milestones 8-9),
  ``message_gate`` (Milestone 10): rank-64 message gates.
* ``qkv_stream_inverse_rms`` (Milestone 11) and ``loop_qkv_projection``
  (Milestone 12): post-gate statistics and loop-aware QKV projection.
* ``q8_gemv`` / ``q8_grouped_gemm``: Q8_0 expert GEMV and grouped GEMM.
* ``qkv_fused_postprocess``: fused projection + clip/RMS epilogue.
* ``decode_attention``: single-token attention with rel bias + sink.
* ``rounding_fence``: exact inline-PTX rounding points for fusions.
"""
