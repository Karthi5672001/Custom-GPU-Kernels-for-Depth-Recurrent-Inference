// Warp-per-row Q8_0 GEMV prototype (Inkling expert blocks).
// Each warp owns one output row, streams its Q8 blocks with 16-byte
// (int4) loads, keeps 4 independent FP32 accumulators, and reduces
// via shuffles.  x is staged in shared memory once per CTA.
// quants: [E, out, blocks, 32] int8; scales: [E, out, blocks] fp16.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

__global__ void q8_gemv_warp_kernel(
    const float* __restrict__ x,          // [in_dim]
    const __half* __restrict__ scales,    // [E, out, blocks]
    const int8_t* __restrict__ quants,    // [E, out, blocks, 32]
    const int64_t* __restrict__ ids,      // [slots]
    float* __restrict__ out,              // [slots, out_dim]
    int in_dim,
    int out_dim,
    int blocks_per_row,
    int64_t stride_scale_expert,
    int64_t stride_quant_expert,
    int64_t stride_quant_out,
    int64_t stride_x_row,
    const float* __restrict__ row_weights,
    int weighted,
    int round_bf16)
{
    extern __shared__ float xs[];
    const int slot = blockIdx.y;
    const int64_t expert = ids[slot];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * rows_per_cta + warp;

    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        xs[i] = x[slot * stride_x_row + i];
    }
    __syncthreads();
    if (row >= out_dim) {
        return;
    }

    const int8_t* qrow =
        quants + expert * stride_quant_expert + row * stride_quant_out;
    const __half* srow =
        scales + expert * stride_scale_expert + row * blocks_per_row;

    const int total = blocks_per_row * 32;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    // Lane l takes 16-byte chunks l, l+32, l+64, ...; four in flight.
    for (int base = lane * 16; base < total; base += 32 * 16 * 4) {
        const int o0 = base;
        const int o1 = base + 32 * 16;
        const int o2 = base + 2 * 32 * 16;
        const int o3 = base + 3 * 32 * 16;
        int4 c0 = make_int4(0, 0, 0, 0);
        int4 c1 = make_int4(0, 0, 0, 0);
        int4 c2 = make_int4(0, 0, 0, 0);
        int4 c3 = make_int4(0, 0, 0, 0);
        if (o0 < total) c0 = *reinterpret_cast<const int4*>(qrow + o0);
        if (o1 < total) c1 = *reinterpret_cast<const int4*>(qrow + o1);
        if (o2 < total) c2 = *reinterpret_cast<const int4*>(qrow + o2);
        if (o3 < total) c3 = *reinterpret_cast<const int4*>(qrow + o3);
#define DOT16(int4val, off, acc)                                            \
    {                                                                      \
        const float s = __half2float(srow[(off) >> 5]);                     \
        const int elems[4] = {(int4val).x, (int4val).y, (int4val).z,        \
                             (int4val).w};                                 \
        float part = 0.f;                                                  \
        _Pragma("unroll") for (int e4 = 0; e4 < 4; ++e4) {                  \
            _Pragma("unroll") for (int b = 0; b < 4; ++b) {                 \
                const int v = (elems[e4] >> (8 * b));                       \
                part += float((int8_t)v) * xs[(off) + e4 * 4 + b];          \
            }                                                              \
        }                                                                  \
        (acc) += s * part;                                                  \
    }
        if (o0 < total) DOT16(c0, o0, a0);
        if (o1 < total) DOT16(c1, o1, a1);
        if (o2 < total) DOT16(c2, o2, a2);
        if (o3 < total) DOT16(c3, o3, a3);
#undef DOT16
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        // MoE down epilogue: BF16 round (matching the caller's
        // per-slot _round) then routing weight -- deterministic.
        if (weighted) {
            if (round_bf16) {
                __nv_bfloat16 rounded = __float2bfloat16(acc);
                acc = __bfloat162float(rounded);
            }
            acc *= row_weights[slot];
        }
        out[slot * out_dim + row] = acc;
    }
}

torch::Tensor q8_gemv_warp(
    torch::Tensor x,
    torch::Tensor scales,
    torch::Tensor quants,
    torch::Tensor ids,
    int64_t stride_x_row,
    c10::optional<torch::Tensor> row_weights,
    bool round_bf16)
{
    const int in_dim = x.size(-1);
    const int slots = ids.size(0);
    const int64_t experts = scales.size(0);
    const int out_dim = scales.size(1);
    const int blocks = scales.size(2);
    (void)experts;
    auto out = torch::empty(
        {slots, out_dim}, x.options().dtype(torch::kFloat32));

    const int warps_per_cta = 8;
    dim3 grid((out_dim + warps_per_cta - 1) / warps_per_cta, slots);
    const size_t smem = in_dim * sizeof(float);
    const float* w_ptr = nullptr;
    int weighted = 0;
    if (row_weights.has_value()) {
        w_ptr = row_weights->data_ptr<float>();
        weighted = 1;
    }
    q8_gemv_warp_kernel<<<grid, 32 * warps_per_cta, smem>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        quants.data_ptr<int8_t>(),
        ids.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        in_dim,
        out_dim,
        blocks,
        scales.stride(0),
        quants.stride(0),
        quants.stride(1),
        stride_x_row,
        w_ptr,
        weighted,
        round_bf16 ? 1 : 0);
    return out;
}

// ---------------------------------------------------------------------
// BF16 warp-per-row GEMV (projection/router shapes).
// ---------------------------------------------------------------------

__global__ void bf16_gemv_warp_kernel(
    const float* __restrict__ x,             // [rows_x, in] fp32
    const __nv_bfloat16* __restrict__ w,     // [out, in] row-major
    float* __restrict__ out,                 // [slots, out]
    int in_dim,
    int out_dim,
    int64_t stride_x_row)
{
    extern __shared__ float xs[];
    const int slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * rows_per_cta + warp;

    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        xs[i] = x[slot * stride_x_row + i];
    }
    __syncthreads();
    if (row >= out_dim) {
        return;
    }

    const __nv_bfloat16* wrow = w + (int64_t)row * in_dim;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    // 16-byte loads = 8 bf16 values; four chunks in flight.
    for (int base = lane * 8; base < in_dim; base += 32 * 8 * 4) {
        const int o0 = base;
        const int o1 = base + 32 * 8;
        const int o2 = base + 2 * 32 * 8;
        const int o3 = base + 3 * 32 * 8;
        if (o0 + 7 < in_dim) {
            const int4 v = *reinterpret_cast<const int4*>(wrow + o0);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a0 += __bfloat162float(p[e].x) * xs[o0 + 2 * e]
                    + __bfloat162float(p[e].y) * xs[o0 + 2 * e + 1];
            }
        }
        if (o1 + 7 < in_dim) {
            const int4 v = *reinterpret_cast<const int4*>(wrow + o1);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a1 += __bfloat162float(p[e].x) * xs[o1 + 2 * e]
                    + __bfloat162float(p[e].y) * xs[o1 + 2 * e + 1];
            }
        }
        if (o2 + 7 < in_dim) {
            const int4 v = *reinterpret_cast<const int4*>(wrow + o2);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a2 += __bfloat162float(p[e].x) * xs[o2 + 2 * e]
                    + __bfloat162float(p[e].y) * xs[o2 + 2 * e + 1];
            }
        }
        if (o3 + 7 < in_dim) {
            const int4 v = *reinterpret_cast<const int4*>(wrow + o3);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a3 += __bfloat162float(p[e].x) * xs[o3 + 2 * e]
                    + __bfloat162float(p[e].y) * xs[o3 + 2 * e + 1];
            }
        }
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[slot * out_dim + row] = acc;
    }
}

// Gated variant: xs[i] = bf16(ctx[i] * sigmoid(gate[i])) -- the
// attention-gate rounding point -- then the same warp-per-row GEMV.
// sigmoid matches torch (expf + round-to-nearest division).
__global__ void bf16_gemv_gated_kernel(
    const float* __restrict__ ctx,           // [in] fp32
    const float* __restrict__ gate,          // [in] fp32
    const __nv_bfloat16* __restrict__ w,     // [out, in]
    float* __restrict__ out,                 // [1, out]
    int in_dim,
    int out_dim)
{
    extern __shared__ float xs[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * rows_per_cta + warp;

    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        const float sig = __fdiv_rn(1.f, 1.f + expf(-gate[i]));
        xs[i] = __bfloat162float(__float2bfloat16(ctx[i] * sig));
    }
    __syncthreads();
    if (row >= out_dim) {
        return;
    }

    const __nv_bfloat16* wrow = w + (int64_t)row * in_dim;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int base = lane * 8; base < in_dim; base += 32 * 8 * 4) {
        const int o0 = base;
        const int o1 = base + 32 * 8;
        const int o2 = base + 2 * 32 * 8;
        const int o3 = base + 3 * 32 * 8;
#define DOT8(off, acc)                                                      \
    if ((off) + 7 < in_dim) {                                               \
        const int4 v = *reinterpret_cast<const int4*>(wrow + (off));        \
        const __nv_bfloat162* p =                                          \
            reinterpret_cast<const __nv_bfloat162*>(&v);                    \
        _Pragma("unroll") for (int e = 0; e < 4; ++e) {                     \
            acc += __bfloat162float(p[e].x) * xs[(off) + 2 * e]            \
                 + __bfloat162float(p[e].y) * xs[(off) + 2 * e + 1];        \
        }                                                                  \
    }
        DOT8(o0, a0);
        DOT8(o1, a1);
        DOT8(o2, a2);
        DOT8(o3, a3);
#undef DOT8
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[row] = acc;
    }
}

torch::Tensor bf16_gemv_gated(
    torch::Tensor ctx,
    torch::Tensor gate,
    torch::Tensor w)
{
    const int in_dim = ctx.numel();
    const int out_dim = w.size(0);
    auto out = torch::empty(
        {1, out_dim}, ctx.options().dtype(torch::kFloat32));
    const int warps_per_cta = 8;
    dim3 grid((out_dim + warps_per_cta - 1) / warps_per_cta);
    const size_t smem = in_dim * sizeof(float);
    bf16_gemv_gated_kernel<<<grid, 32 * warps_per_cta, smem>>>(
        ctx.data_ptr<float>(),
        gate.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(
            w.data_ptr<at::BFloat16>()),
        out.data_ptr<float>(),
        in_dim,
        out_dim);
    return out;
}

torch::Tensor bf16_gemv_warp(
    torch::Tensor x,
    torch::Tensor w,
    int64_t stride_x_row)
{
    const int in_dim = x.size(-1);
    const int slots = x.size(0);
    const int out_dim = w.size(0);
    auto out = torch::empty(
        {slots, out_dim}, x.options().dtype(torch::kFloat32));
    const int warps_per_cta = 8;
    dim3 grid((out_dim + warps_per_cta - 1) / warps_per_cta, slots);
    const size_t smem = in_dim * sizeof(float);
    bf16_gemv_warp_kernel<<<grid, 32 * warps_per_cta, smem>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(
            w.data_ptr<at::BFloat16>()),
        out.data_ptr<float>(),
        in_dim,
        out_dim,
        stride_x_row);
    return out;
}
