"""Bit-exactness tests for the rounding fences.

The fences exist so a fused kernel can reproduce a reference chain's exact
rounding.  These tests check them at and around the rounding boundaries,
where ties-to-even and double-rounding traps live.
"""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from kernels.rounding_fence import fenced_bf16_round, fenced_mul

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="rounding fences are PTX/CUDA-only"
)

DEV = "cuda"


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32)


def _assert_bit_equal(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.shape == ref.shape
    assert out.dtype == torch.float32
    bad = _bits(out) != _bits(ref)
    if bad.any():
        idx = bad.nonzero()[:8].flatten()
        raise AssertionError(
            f"{int(bad.sum())} mismatches, first: "
            f"{[(float(out.reshape(-1)[i]), float(ref.reshape(-1)[i])) for i in idx]}"
        )


def _bf16_boundary_values() -> torch.Tensor:
    """Every bf16 rounding midpoint (and +/-1 fp32 ulp), both signs.

    ``b0`` and ``b1`` are adjacent bf16 values; ``mid`` is their exact fp32
    midpoint, where ties-to-even decides the round.  The neighbours one fp32
    ulp either side catch off-by-one in either direction.
    """
    pats = torch.arange(0, 0x7F7F, dtype=torch.int32)
    b0 = (pats << 16).view(torch.float32)
    b1 = ((pats + 1) << 16).view(torch.float32)
    mid = b0 + (b1 - b0) * 0.5  # exact in fp32; avoids overflow near max
    mbits = mid.view(torch.int32)
    vals = torch.stack(
        [
            (mbits - 1).view(torch.float32),
            mid,
            (mbits + 1).view(torch.float32),
            b0,
            b1,
        ],
        dim=-1,
    ).reshape(-1)
    return torch.cat([vals, -vals])


def _random_f32(n: int) -> torch.Tensor:
    """Random finite fp32 bit patterns (all exponents, subnormals included)."""
    g = torch.Generator().manual_seed(1234)
    bits = torch.randint(0, 0x7F800000, (n,), dtype=torch.int32, generator=g)
    x = bits.view(torch.float32)
    sign = torch.randint(0, 2, (n,), dtype=torch.int8, generator=g)
    return x * torch.where(sign.bool(), -1.0, 1.0)


def test_bf16_round_matches_torch_on_random_bits():
    x = _random_f32(1 << 20).to(DEV)
    ref = x.to(torch.bfloat16).to(torch.float32)
    _assert_bit_equal(fenced_bf16_round(x), ref)


def test_bf16_round_matches_torch_on_specials():
    x = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), 1.0, -1.0, 2.0**-133],
        dtype=torch.float32,
        device=DEV,
    )
    ref = x.to(torch.bfloat16).to(torch.float32)
    _assert_bit_equal(fenced_bf16_round(x), ref)


def test_bf16_round_adversarial_boundaries():
    x = _bf16_boundary_values().to(DEV)
    ref = x.to(torch.bfloat16).to(torch.float32)
    _assert_bit_equal(fenced_bf16_round(x), ref)


def test_fenced_mul_matches_torch():
    a = _random_f32(1 << 20).to(DEV)
    b = _random_f32(1 << 20).to(DEV)
    _assert_bit_equal(fenced_mul(a, b), a * b)


@triton.jit
def _mul_add_kernel(a_ptr, b_ptr, c_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    c = tl.load(c_ptr + offs, mask=mask, other=0.0)
    m = tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offs, m + c, mask=mask)


def test_fenced_mul_blocks_fma_contraction():
    """``fenced_mul(a, b) + c`` must be two roundings, not one FMA.

    With ``c = -round(a*b)`` the two-rounding chain is exactly zero, while a
    contracted FMA would keep the exact product's residual and be non-zero.
    """
    n = 1 << 20
    a = _random_f32(n).to(DEV)
    b = _random_f32(n).to(DEV)
    p = a * b
    c = -p
    out = torch.empty_like(a)
    block = 1024
    _mul_add_kernel[(triton.cdiv(n, block),)](a, b, c, out, n, BLOCK=block)
    ref = p + c
    _assert_bit_equal(out, ref)
    # The trap is sensitive: an FMA would disagree on most of these inputs.
    fma = torch.addcmul(c, a, b)  # c + a*b, contracted on CUDA
    assert (fma != ref).float().mean().item() > 0.5


def test_residual_delta_matches_torch_chain():
    from kernels.rounding_fence import fenced_residual_delta

    x = _random_f32(1 << 20).to(DEV)
    r = _random_f32(1 << 20).to(DEV)
    ref = (r + x.to(torch.bfloat16).float()).to(torch.bfloat16).float() - r
    _assert_bit_equal(fenced_residual_delta(x, r), ref)


def test_residual_delta_adversarial_boundaries():
    from kernels.rounding_fence import fenced_residual_delta

    x = _bf16_boundary_values().to(DEV)
    g = torch.Generator().manual_seed(7)
    r = (
        torch.randn(x.shape, generator=g)
        * torch.exp2(torch.randint(-20, 20, x.shape, generator=g).float())
    ).to(DEV)
    ref = (r + x.to(torch.bfloat16).float()).to(torch.bfloat16).float() - r
    _assert_bit_equal(fenced_residual_delta(x, r), ref)


def test_residual_delta_consumer_recovers_after_bf16_round():
    """``round(residual + delta)`` recovers the reference's rounded sum.

    The raw fp32 add ``residual + delta`` is not guaranteed to recover it
    exactly (measured ~0.4% 1-ulp misses), but the consumer's next bf16
    rounding point absorbs that: the recovered value is bf16, so a 1-ulp
    fp32 perturbation cannot cross to another bf16 value.  The only residual
    difference is the sign of zero (+0.0 vs -0.0), which compares equal.
    """
    from kernels.rounding_fence import fenced_residual_delta

    x = _random_f32(1 << 20).to(DEV)
    r = _random_f32(1 << 20).to(DEV)
    delta = fenced_residual_delta(x, r)
    ref = (r + x.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    recovered = (r + delta).to(torch.bfloat16).float()
    assert torch.equal(recovered, ref)
    # The bit-exact statement holds up to the sign of zero.
    nonzero = ref != 0
    _assert_bit_equal(recovered[nonzero], ref[nonzero])
