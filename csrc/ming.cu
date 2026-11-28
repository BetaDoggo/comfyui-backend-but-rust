// Ming-Image: the grouped router and the routed experts of its Ling text encoder (float32 activations, int8 ConvRot
// weights), and the patches and sandwich norms of its Z-Image style DiT (bf16).
#include "common.cuh"

namespace {

// ---------------------------------------------------------------------------------------------
// BailingGate of a row: scores = sigmoid(x W^T). Of `ng` groups of experts the `tg` with the largest sums of their two
// best scores + bias stay, and the top `topk` of those are chosen, weighted by their scores normalized to sum 1, times
// `scale`. W f32 [E, K], E <= 256.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) group_router_kernel(const float* x, int64_t ldx, const float* W, const float* bias, int E, int K, int ng,
                                                           int tg, int topk, float scale, int* idx, float* wts) {
    extern __shared__ float xs[];
    __shared__ float scores[256];
    const int64_t r = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = x[r * ldx + k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = warp; e < E; e += 8) {
        const float* w = W + (int64_t)e * K;
        float acc = 0.f;
        for (int k = lane; k < K; k += 32) acc += w[k] * xs[k];
        acc = warp_sum(acc);
        if (lane == 0) scores[e] = 1.f / (1.f + expf(-acc));
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const int per = E / ng;
    float sums[16];
    for (int g = 0; g < ng; ++g) {
        float a = -INFINITY, b = -INFINITY;
        for (int e = g * per; e < (g + 1) * per; ++e) {
            const float v = scores[e] + bias[e];
            if (v > a) {
                b = a;
                a = v;
            } else if (v > b) {
                b = v;
            }
        }
        sums[g] = a + b;
    }
    uint32_t on = 0;
    for (int j = 0; j < tg; ++j) {
        int best = -1;
        for (int g = 0; g < ng; ++g) {
            if (!((on >> g) & 1) && (best < 0 || sums[g] > sums[best])) best = g;
        }
        on |= 1u << best;
    }
    int chosen[16];
    float sum = 0.f;
    for (int j = 0; j < topk; ++j) {
        int best = -1;
        float bv = -INFINITY;
        for (int e = 0; e < E; ++e) {
            if (!((on >> (e / per)) & 1)) continue;
            bool used = false;
            for (int i = 0; i < j; ++i) used |= chosen[i] == e;
            const float v = scores[e] + bias[e];
            if (!used && (best < 0 || v > bv)) {
                bv = v;
                best = e;
            }
        }
        chosen[j] = best;
        sum += scores[best];
    }
    for (int j = 0; j < topk; ++j) {
        idx[r * topk + j] = chosen[j];
        wts[r * topk + j] = scores[chosen[j]] / (sum + 1e-20f) * scale;
    }
}

// ---------------------------------------------------------------------------------------------
// Up to R rows through one expert's int8 weights: out[orow, n] = scale[n] * sum_k W[n, k] x[xrow, k], for each of the
// job's assignments. A warp owns an output column and reads its weight row once. K a multiple of 512, x rows 16-byte
// aligned.
// ---------------------------------------------------------------------------------------------
struct ExpertJob {
    const int8_t* q;
    const float* sc;
    int first;  // of the assignments
    int pad;
};

template <int R>
__global__ void __launch_bounds__(256) expert_kernel(const ExpertJob* __restrict__ jobs, const int* __restrict__ xrow, const int* __restrict__ orow,
                                                     const float* __restrict__ x, int64_t ldx, float* out, int64_t ldo, int N, int K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const ExpertJob j = jobs[blockIdx.y];
    const int8_t* w = j.q + (int64_t)n * K;
    const float* xr[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        xr[r] = x + (int64_t)xrow[j.first + r] * ldx;
        acc[r] = 0.f;
    }
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(w + k));
        const uint32_t words[4] = {u.x, u.y, u.z, u.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) wf[i] = (float)(int8_t)(words[i >> 2] >> ((i & 3) * 8));
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 a = *reinterpret_cast<const float4*>(xr[r] + k + q * 4);
                acc[r] += wf[q * 4] * a.x + wf[q * 4 + 1] * a.y + wf[q * 4 + 2] * a.z + wf[q * 4 + 3] * a.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) out[(int64_t)orow[j.first + r] * ldo + n] = v * j.sc[n];
    }
}

// ---------------------------------------------------------------------------------------------
// x += gate * rms_norm(y, w), each of the three rounded to bf16 as torch does it; a null gate adds the norm alone.
// K a multiple of 4, w f32, gate bf16.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) norm_add_kernel(bf16* x, int64_t ldx, const bf16* y, int64_t ldy, const float* w, const bf16* gate, float eps,
                                                       int K) {
    __shared__ float red[33];
    const int64_t m = blockIdx.x;
    const bf16* yr = y + m * ldy;
    float ss = 0.f;
    for (int c = threadIdx.x * 4; c < K; c += blockDim.x * 4) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(yr + c);
        const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
        ss += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    }
    const float rstd = rsqrtf(block_sum(ss, red) / (float)K + eps);
    for (int c = threadIdx.x * 4; c < K; c += blockDim.x * 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = rnd<bf16>(__bfloat162float(yr[c + i]) * rstd * w[c + i]);
            if (gate) v = rnd<bf16>(__bfloat162float(gate[c + i]) * v);
            bf16* o = x + m * ldx + c + i;
            *o = __float2bfloat16_rn(__bfloat162float(*o) + v);
        }
    }
}

// f32 [C, H, W] to bf16 tokens [(H/p)*(W/p), p*p*C] in (ph, pw, c) order
__global__ void patchify_kernel(const float* lat, bf16* tok, int C, int H, int W, int p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)C * H * W) return;
    const int c = (int)(i / ((int64_t)H * W));
    const int y = (int)((i / W) % H), xx = (int)(i % W);
    const int64_t t = (int64_t)(y / p) * (W / p) + xx / p;
    tok[t * (C * p * p) + ((y % p) * p + xx % p) * C + c] = __float2bfloat16_rn(lat[i]);
}

}  // namespace

GPU_API int gpu_ming_router(const float* x, int64_t ldx, const float* W, const float* bias, int rows, int E, int K, int ng, int tg, int topk,
                            float scale, int* idx, float* wts, void* stream) {
    if (E > 256 || ng > 16 || E % ng || tg > ng || topk > 16) return -1;
    if (rows == 0) return 0;
    group_router_kernel<<<rows, 256, (size_t)K * sizeof(float), (cudaStream_t)stream>>>(x, ldx, W, bias, E, K, ng, tg, topk, scale, idx, wts);
    KCHECK();
    return 0;
}

// `njobs` jobs of `rows` assignments each
GPU_API int gpu_ming_experts(const void* jobs, int njobs, int rows, const int* xrow, const int* orow, const float* x, int64_t ldx, float* out,
                             int64_t ldo, int N, int K, void* stream) {
    if (K % 512 || ldx % 4 || rows < 1 || rows > 8 || sizeof(ExpertJob) != 24) return -1;
    if (njobs == 0) return 0;
    const dim3 grid((N + 7) / 8, njobs);
    const ExpertJob* j = (const ExpertJob*)jobs;
    cudaStream_t s = (cudaStream_t)stream;
    switch (rows) {
#define CASE(R) case R: expert_kernel<R><<<grid, 256, 0, s>>>(j, xrow, orow, x, ldx, out, ldo, N, K); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
    KCHECK();
    return 0;
}

GPU_API int gpu_ming_norm_add(void* x, int64_t ldx, const void* y, int64_t ldy, const float* w, const void* gate, float eps, int rows, int K,
                              void* stream) {
    if (K % 4 || ldy % 2) return -1;
    norm_add_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((bf16*)x, ldx, (const bf16*)y, ldy, w, (const bf16*)gate, eps, K);
    KCHECK();
    return 0;
}

GPU_API int gpu_ming_patchify(const float* lat, void* tok, int C, int H, int W, int p, void* stream) {
    const int64_t n = (int64_t)C * H * W;
    patchify_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(lat, (bf16*)tok, C, H, W, p);
    KCHECK();
    return 0;
}
