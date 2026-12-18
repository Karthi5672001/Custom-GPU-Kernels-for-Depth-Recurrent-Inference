// M1: stream-norm + QKV projection + clip/V-RMS postprocess.
// Main kernel: grid (vectors=40, K_SPLITS).  Each program computes a
// K-slice of one head-vector's 128 outputs (warp-per-16-rows, 16
// independent accumulators per lane, 16-byte bf16 loads) with the
// stream norm applied while staging x into shared memory.  Partials
// [SPLITS, 40, 128] are merged and post-processed (L2 clip for q/k,
// RMS norm + weight for v) by a small epilogue kernel.
// Weights are [out, in] row-major bf16 (the transposed stacks).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#define WARPS 8
#define ROWS_PER_WARP 16
#define HEAD_DIM 128
#define NUM_VECTORS 40
#define NUM_Q 24
#define NUM_KV 8

__global__ void qkv_m1_main_kernel(
    const float* __restrict__ mixed,        // [3, in_dim] bf16-valued fp32
    const float* __restrict__ inv_rms,      // [3]
    const float* __restrict__ norm_w,       // [3, in_dim]
    const __nv_bfloat16* __restrict__ wq,   // [24*128, in_dim]
    const __nv_bfloat16* __restrict__ wk,   // [8*128, in_dim]
    const __nv_bfloat16* __restrict__ wv,   // [8*128, in_dim]
    float* __restrict__ partials,           // [SPLITS, NUM_VECTORS, HEAD_DIM]
    int in_dim,
    int k_splits)
{
    extern __shared__ float xs[];  // this split's normed x slice
    const int vec = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int stream = vec < NUM_Q ? 0 : (vec < NUM_Q + NUM_KV ? 1 : 2);
    const int head = vec < NUM_Q
        ? vec
        : (vec < NUM_Q + NUM_KV ? vec - NUM_Q : vec - NUM_Q - NUM_KV);
    const __nv_bfloat16* w = stream == 0 ? wq : (stream == 1 ? wk : wv);

    const int slice = (in_dim + k_splits - 1) / k_splits;
    const int k0 = split * slice;
    const int k1 = min(k0 + slice, in_dim);
    const int len = k1 - k0;

    // Stage the normed slice: bf16((x * norm_w) * inv_rms), fp32-held --
    // the fused Triton kernel rounds normalised x to the weight dtype
    // before the dot; skipping the round measured 27-logit divergence.
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        const float val = (mixed[stream * in_dim + k0 + i] * norm_w[stream * in_dim + k0 + i])
                        * inv_rms[stream];
        xs[i] = __bfloat162float(__float2bfloat16(val));
    }
    __syncthreads();

    const int row0 = head * HEAD_DIM + warp * ROWS_PER_WARP;
    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.f;

    // Lane l reads 8 bf16 (16 B) per row per pass.
    for (int base = lane * 8; base < len; base += 32 * 8) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (base + 7 < len) {
                const int4 v = *reinterpret_cast<const int4*>(
                    w + (int64_t)(row0 + r) * in_dim + k0 + base);
                const __nv_bfloat162* p =
                    reinterpret_cast<const __nv_bfloat162*>(&v);
                float part = 0.f;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    part += __bfloat162float(p[e].x) * xs[base + 2 * e]
                          + __bfloat162float(p[e].y) * xs[base + 2 * e + 1];
                }
                acc[r] += part;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            partials[(split * NUM_VECTORS + vec) * HEAD_DIM + row0 + r
                     - head * HEAD_DIM] = v;
        }
    }
}

__global__ void qkv_m1_epilogue_kernel(
    const float* __restrict__ partials,     // [SPLITS, NUM_VECTORS, HEAD_DIM]
    const float* __restrict__ v_rms_weight, // [HEAD_DIM] or null
    __nv_bfloat16* __restrict__ q_out,      // [NUM_Q, HEAD_DIM]
    __nv_bfloat16* __restrict__ k_out,      // [NUM_KV, HEAD_DIM]
    __nv_bfloat16* __restrict__ v_out,      // [NUM_KV, HEAD_DIM]
    int k_splits,
    float clip_threshold,
    float epsilon,
    int use_v_weight)
{
    const int vec = blockIdx.x;
    const int d = threadIdx.x;
    float acc = 0.f;
    for (int s = 0; s < k_splits; ++s) {
        acc += partials[(s * NUM_VECTORS + vec) * HEAD_DIM + d];
    }
    __shared__ float red[HEAD_DIM];
    red[d] = acc;
    __syncthreads();
    if (vec < NUM_Q + NUM_KV) {
        float sq = 0.f;
        for (int i = 0; i < HEAD_DIM; ++i) sq += red[i] * red[i];
        const float scale = fminf(1.f, clip_threshold / fmaxf(sqrtf(sq), epsilon));
        const __nv_bfloat16 val = __float2bfloat16(acc * scale);
        if (vec < NUM_Q) q_out[vec * HEAD_DIM + d] = val;
        else k_out[(vec - NUM_Q) * HEAD_DIM + d] = val;
    } else {
        float sq = 0.f;
        for (int i = 0; i < HEAD_DIM; ++i) sq += red[i] * red[i];
        float res = acc * rsqrtf(sq / HEAD_DIM + epsilon);
        if (use_v_weight) res *= v_rms_weight[d];
        v_out[(vec - NUM_Q - NUM_KV) * HEAD_DIM + d] = __float2bfloat16(res);
    }
}

void qkv_m1(
    torch::Tensor mixed,        // [3, in_dim] fp32
    torch::Tensor inv_rms,      // [3] fp32
    torch::Tensor norm_w,       // [3, in_dim] fp32
    torch::Tensor wq,           // [3072, in_dim] bf16
    torch::Tensor wk,           // [1024, in_dim] bf16
    torch::Tensor wv,           // [1024, in_dim] bf16
    torch::Tensor partials,     // [SPLITS, 40, 128] fp32 (preallocated)
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    c10::optional<torch::Tensor> v_rms_weight,
    int64_t k_splits,
    double clip_threshold,
    double epsilon)
{
    const int in_dim = mixed.size(1);
    dim3 grid(NUM_VECTORS, (int)k_splits);
    const size_t smem = ((in_dim + k_splits - 1) / k_splits) * sizeof(float);
    qkv_m1_main_kernel<<<grid, 32 * WARPS, smem>>>(
        mixed.data_ptr<float>(),
        inv_rms.data_ptr<float>(),
        norm_w.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(wq.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(wk.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(wv.data_ptr<at::BFloat16>()),
        partials.data_ptr<float>(),
        in_dim,
        (int)k_splits);
    const int use_v_weight = v_rms_weight.has_value() ? 1 : 0;
    const float* vw = use_v_weight
        ? v_rms_weight->data_ptr<float>() : nullptr;
    qkv_m1_epilogue_kernel<<<NUM_VECTORS, HEAD_DIM>>>(
        partials.data_ptr<float>(),
        vw,
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>()),
        (int)k_splits,
        (float)clip_threshold,
        (float)epsilon,
        use_v_weight);
}
