import time

import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

constexpr int BLOCK_OUT_C = 64;
constexpr int BLOCK_THREADS = 256;

template <typename T>
__global__ void q8_static_gemv_kernel(
    const T* __restrict__ x,
    const int64_t* __restrict__ ids,
    const c10::Half* __restrict__ scales,
    const int8_t* __restrict__ quants,
    float* __restrict__ out,
    int stride_x,
    int stride_id,
    int stride_scale_e,
    int stride_quant_e,
    int stride_quant_o,
    int stride_out_t,
    int stride_out_s,
    int out_dim,
    int num_blocks,
    int num_slots) {
    const int slot_flat = blockIdx.x;
    const int pid_o = blockIdx.y;
    const int token = slot_flat / num_slots;
    const int slot = slot_flat % num_slots;
    const int expert = (int)ids[token * stride_id + slot];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float acc[BLOCK_OUT_C];
    __shared__ float xs[32];
    __shared__ float sc[BLOCK_OUT_C];
    if (tid < BLOCK_OUT_C) acc[tid] = 0.0f;

    const int8_t* qbase = quants + (int64_t)expert * stride_quant_e;
    const c10::Half* sbase = scales + (int64_t)expert * stride_scale_e;
    const T* xbase = x + (int64_t)token * stride_x;

    for (int b = 0; b < num_blocks; ++b) {
        if (tid < 32) xs[tid] = (float)xbase[b * 32 + tid];
        if (tid < BLOCK_OUT_C) {
            const int r = pid_o * BLOCK_OUT_C + tid;
            sc[tid] = (r < out_dim) ? (float)sbase[r * num_blocks + b] : 0.0f;
        }
        __syncthreads();
        const int r0 = pid_o * BLOCK_OUT_C + warp * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = r0 + i;
            float prod = 0.0f;
            if (r < out_dim) {
                const int8_t qv = qbase[(int64_t)r * stride_quant_o + b * 32 + lane];
                prod = (float)qv * sc[warp * 8 + i] * xs[lane];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                prod += __shfl_down_sync(0xffffffffu, prod, off);
            }
            if (lane == 0 && r < out_dim) acc[warp * 8 + i] += prod;
        }
        __syncthreads();
    }

    if (tid < BLOCK_OUT_C) {
        const int r = pid_o * BLOCK_OUT_C + tid;
        if (r < out_dim) {
            out[(int64_t)token * stride_out_t + slot * stride_out_s + r] = acc[tid];
        }
    }
}

torch::Tensor q8_static_gemv_cuda(
    torch::Tensor x, torch::Tensor ids, torch::Tensor scales,
    torch::Tensor quants) {
    TORCH_CHECK(x.is_cuda() && ids.is_cuda() && scales.is_cuda() && quants.is_cuda());
    const int64_t T = x.size(0);
    const int64_t S = ids.size(1);
    const int64_t E = scales.size(0);
    const int64_t NOUT = scales.size(1);
    const int64_t NB = scales.size(2);
    auto out = torch::empty({T, S, NOUT}, x.options().dtype(torch::kFloat32));
    if (T == 0 || S == 0) return out;
    dim3 grid((unsigned)(T * S), (unsigned)((NOUT + BLOCK_OUT_C - 1) / BLOCK_OUT_C));
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t* ids_ptr = (const int64_t*)ids.data_ptr();
    const c10::Half* scales_ptr = (const c10::Half*)scales.data_ptr();
    const int8_t* quants_ptr = (const int8_t*)quants.data_ptr();
    float* out_ptr = (float*)out.data_ptr();
    const int sx = (int)x.stride(0), si = (int)ids.stride(0);
    const int sse = (int)scales.stride(0), sqe = (int)quants.stride(0);
    const int sqo = (int)quants.stride(1), sot = (int)out.stride(0);
    const int sos = (int)out.stride(1);
    if (x.scalar_type() == at::kFloat) {
        q8_static_gemv_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
            (const float*)x.data_ptr(), ids_ptr, scales_ptr, quants_ptr,
            out_ptr, sx, si, sse, sqe, sqo, sot, sos, (int)NOUT, (int)NB, (int)S);
    } else if (x.scalar_type() == at::kHalf) {
        q8_static_gemv_kernel<c10::Half><<<grid, BLOCK_THREADS, 0, stream>>>(
            (const c10::Half*)x.data_ptr(), ids_ptr, scales_ptr, quants_ptr,
            out_ptr, sx, si, sse, sqe, sqo, sot, sos, (int)NOUT, (int)NB, (int)S);
    } else if (x.scalar_type() == at::kBFloat16) {
        q8_static_gemv_kernel<c10::BFloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
            (const c10::BFloat16*)x.data_ptr(), ids_ptr, scales_ptr, quants_ptr,
            out_ptr, sx, si, sse, sqe, sqo, sot, sos, (int)NOUT, (int)NB, (int)S);
    } else {
        TORCH_CHECK(false, "unsupported x dtype");
    }
    return out;
}
"""

cpp_src = "torch::Tensor q8_static_gemv_cuda(torch::Tensor x, torch::Tensor ids, torch::Tensor scales, torch::Tensor quants);"

mod = load_inline(
    name="cuda_gemv_pilot_v2",
    cpp_sources=[cpp_src],
    cuda_sources=[cuda_src],
    functions=["q8_static_gemv_cuda"],
    extra_cflags=["/Zc:preprocessor"],
    extra_cuda_cflags=[
        "-arch=sm_120a",
        "-O3",
        "--use_fast_math",
        "-Xcompiler",
        "/Zc:preprocessor",
    ],
    verbose=False,
)

from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static


def bench(fn, iters=200):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000


def wall(fn, iters=200):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


for (IN, OUT, label) in ((2304, 2304, "gate_up"), (1152, 2304, "down")):
    for T in (1, 128):
        E = 128
        g = torch.Generator(device="cpu").manual_seed(0)
        scales = (torch.rand(E, OUT, IN // 32, generator=g) * 0.001 + 0.0003).to(
            device="cuda", dtype=torch.float16
        )
        quants = torch.randint(
            -127, 128, (E, OUT, IN // 32, 32), generator=g
        ).to(device="cuda", dtype=torch.int8)
        x = torch.randn((T, IN), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, E, (T, 8), device="cuda")
        ref = q8_grouped_expert_gemm_static(x, ids, scales, quants)
        got = mod.q8_static_gemv_cuda(x, ids, scales, quants)
        err = (got - ref).abs().max().item()
        t_tri = bench(lambda: q8_grouped_expert_gemm_static(x, ids, scales, quants))
        t_cuda = bench(lambda: mod.q8_static_gemv_cuda(x, ids, scales, quants))
        w_tri = wall(lambda: q8_grouped_expert_gemm_static(x, ids, scales, quants))
        w_cuda = wall(lambda: mod.q8_static_gemv_cuda(x, ids, scales, quants))
        print(
            f"{label} T={T}: err {err:.2e} | event triton {t_tri:.1f}us cuda {t_cuda:.1f}us "
            f"({t_tri/t_cuda:.2f}x) | wall triton {w_tri:.1f}us cuda {w_cuda:.1f}us "
            f"({w_tri/w_cuda:.2f}x)"
        )

# Graph replay comparison at T=1 gate_up.
IN, OUT, E, T = 2304, 2304, 128, 1
g = torch.Generator(device="cpu").manual_seed(0)
scales = (torch.rand(E, OUT, IN // 32, generator=g) * 0.001 + 0.0003).to(
    device="cuda", dtype=torch.float16
)
quants = torch.randint(-127, 128, (E, OUT, IN // 32, 32), generator=g).to(
    device="cuda", dtype=torch.int8
)
x = torch.randn((T, IN), device="cuda", dtype=torch.bfloat16)
ids = torch.randint(0, E, (T, 8), device="cuda")


def graph_time(fn, iters=200):
    fn()
    torch.cuda.synchronize()
    out_ref = fn()
    static_out = torch.empty_like(out_ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(fn())
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


gt = graph_time(lambda: q8_grouped_expert_gemm_static(x, ids, scales, quants))
gc = graph_time(lambda: mod.q8_static_gemv_cuda(x, ids, scales, quants))
print(f"graph replay gate_up T=1: triton {gt:.1f}us cuda {gc:.1f}us ({gt/gc:.2f}x)")
print("pilot done")

