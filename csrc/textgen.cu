// Text generation: one row at a time through int8 ConvRot weights.
#include <cooperative_groups.h>
#include "common.cuh"

namespace {

// ---------------------------------------------------------------------------------------------
// out[n] (+)= s[n] * sum_k q[n, k] x[k] for one row x, already rotated (x @ ((q*s) H)^T == (x H) @ (q*s)^T): a warp per
// output, so each weight byte is read once. q and x 16-byte aligned.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) gemv_i8_kernel(const int8_t* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
                                                      float* out, int N, int K, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const int8_t* w = q + (int64_t)n * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(w + k));
        const float4* xp = reinterpret_cast<const float4*>(x + k);
        const unsigned c[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = __ldg(xp + i);
            acc += (float)(int8_t)c[i] * a.x + (float)(int8_t)(c[i] >> 8) * a.y + (float)(int8_t)(c[i] >> 16) * a.z +
                   (float)(int8_t)(c[i] >> 24) * a.w;
        }
    }
    acc = warp_sum(acc) * s[n];
    if (lane == 0) out[n] = accumulate ? out[n] + acc : acc;
}

// ---------------------------------------------------------------------------------------------
// One token through every layer, the final norm and the output head, in a single launch: every block stays for the whole
// token and the phases meet at grid barriers, because a layer's dozen short kernels cost more in launches and drains than
// in work. Each phase reads the row the last one wrote, rotates it into shared memory (every block its own copy), and
// multiplies its share of the rows of the next weights.
// ---------------------------------------------------------------------------------------------
namespace cg = cooperative_groups;

struct TgLayer {
    const int8_t* wqkv; const float* sqkv;
    const int8_t* wo; const float* so;
    const int8_t* wgu; const float* sgu;
    const int8_t* wd; const float* sd;
    const float* ln1; const float* ln2; const float* qn; const float* kn;
    float* keys; float* values;  // [tokens, HK * HD]
};

struct TgToken {
    const TgLayer* layers;
    const float* norm; const int8_t* head; const float* shead;
    const float* rope;  // this token's row
    float* x;           // [d], the token's embedding
    float* qkv; float* attn; float* gu; float* logits;
    int nlayers, d, ff, vocab, pos;
    float eps;
};

constexpr int kHQ = 32, kHK = 8, kHD = 128, kTgThreads = 1024, kTgWarps = kTgThreads / 32;
constexpr int kRotPadded = 288;
constexpr int kPart = kTgWarps * kRotPadded;  // scratch: the rotation's, a pass's partial sums, the attention's values per warp
constexpr int kDepth = 2;  // reads in flight

// Where element k of a rotated row is kept: weights are read 16 to a lane, so a lane's 16 values lie 32 apart and the
// warp's reads of one of them are side by side, on different banks.
__device__ __forceinline__ int tg_at(int k) { return (k & ~511) + ((k & 15) << 5) + ((k >> 4) & 31); }

enum { TG_PLAIN, TG_RMS, TG_SWIGLU };

__device__ __forceinline__ float tg_silu(float x) { return x / (1.f + expf(-x)); }

// The row at x, normalized or gated, then ConvRot-rotated, into xr (tg_at). wb holds kPart floats.
template <int PRO>
__device__ __forceinline__ void tg_rotate(const float* x, int up, const float* w, float eps, int K, float* xr, float* wb, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ngroups = K / 256;
    float ss = 0.f;
    float v[2][8];
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
        const int g = warp + gi * kTgWarps;
        if (g >= ngroups) break;
        const int c = (g << 8) + lane * 8;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = *reinterpret_cast<const float4*>(x + c + 4 * h);
            float* o = v[gi] + 4 * h;
            if (PRO == TG_SWIGLU) {
                const float4 u = *reinterpret_cast<const float4*>(x + up + c + 4 * h);
                o[0] = tg_silu(a.x) * u.x; o[1] = tg_silu(a.y) * u.y; o[2] = tg_silu(a.z) * u.z; o[3] = tg_silu(a.w) * u.w;
            } else {
                o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
                if (PRO == TG_RMS) ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            }
        }
    }
    float rstd = 1.f;
    if (PRO == TG_RMS) rstd = rsqrtf(block_sum(ss, red) / (float)K + eps);
    float* b = wb + warp * kRotPadded;
    auto at = [](int i) { return i + (i >> 3); };
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
        const int g = warp + gi * kTgWarps;
        if (g >= ngroups) break;
        const int c = (g << 8) + lane * 8;
        if (PRO == TG_RMS) {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] = v[gi][j] * rstd * w[c + j];
        }
#pragma unroll
        for (int bb = 0; bb < 2; ++bb) {
            const float* y = v[gi] + 4 * bb;
#pragma unroll
            for (int d = 0; d < 4; ++d) b[lane * 9 + 4 * bb + d] = 0.5f * h4_row(d, y[0], y[1], y[2], y[3]);
        }
        __syncwarp();
#pragma unroll
        for (int stage = 1; stage < 4; ++stage) {
            const int s = 1 << (2 * stage);
#pragma unroll
            for (int bb = 0; bb < 2; ++bb) {
                const int r = lane * 2 + bb;
                const int i0 = (r / s) * (s << 2) + (r % s);
                const int a0 = at(i0), a1 = at(i0 + s), a2 = at(i0 + 2 * s), a3 = at(i0 + 3 * s);
                const float x0 = b[a0], x1 = b[a1], x2 = b[a2], x3 = b[a3];
                b[a0] = 0.5f * h4_row(0, x0, x1, x2, x3);
                b[a1] = 0.5f * h4_row(1, x0, x1, x2, x3);
                b[a2] = 0.5f * h4_row(2, x0, x1, x2, x3);
                b[a3] = 0.5f * h4_row(3, x0, x1, x2, x3);
            }
            __syncwarp();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) xr[tg_at(c + j)] = b[lane * 9 + j];
        __syncwarp();
    }
    __syncthreads();
}

__device__ __forceinline__ float tg_dot16(uint4 u, const float* xr) {
    const unsigned c[4] = {u.x, u.y, u.z, u.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc += (float)(int8_t)(c[i >> 2] >> (8 * (i & 3))) * xr[i << 5];
    return acc;
}

// out[n] (+)= s[n] * sum_k q[n, k] xr[k], this block's share of the rows. K a multiple of 512: a unit of work is 512 weights
// of a row, and a pass's units are dealt out to the warps.
__device__ __forceinline__ void tg_gemv(const int8_t* __restrict__ q, const float* __restrict__ s, const float* xr, float* part, float* out, int N, int K,
                                        bool add) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lo = (int)((int64_t)N * blockIdx.x / gridDim.x), hi = (int)((int64_t)N * (blockIdx.x + 1) / gridDim.x);
    const int C = K >> 9, pass = kPart / C;
    for (int r0 = lo; r0 < hi; r0 += pass) {
        const int rows = min(pass, hi - r0), units = rows * C;
        const int8_t* w = q + (int64_t)r0 * K;
        for (int u = warp; u < units; u += kDepth * kTgWarps) {
            uint4 a[kDepth];
#pragma unroll
            for (int i = 0; i < kDepth; ++i) {
                const int v = u + i * kTgWarps;
                a[i] = make_uint4(0, 0, 0, 0);
                if (v < units) a[i] = __ldg(reinterpret_cast<const uint4*>(w + ((int64_t)v << 9) + lane * 16));
            }
#pragma unroll
            for (int i = 0; i < kDepth; ++i) {
                const int v = u + i * kTgWarps;
                if (v >= units) break;
                const float sum = warp_sum(tg_dot16(a[i], xr + ((v % C) << 9) + lane));
                if (lane == 0) part[v] = sum;
            }
        }
        __syncthreads();
        for (int r = threadIdx.x; r < rows; r += kTgThreads) {
            float acc = 0.f;
            for (int c = 0; c < C; ++c) acc += part[r * C + c];
            acc *= s[r0 + r];
            out[r0 + r] = add ? out[r0 + r] + acc : acc;
        }
        __syncthreads();
    }
}

// The head's 128 values at x, RMS-normalized with w and turned by rope (rope_mode 2 of gpu_qk_norm_rope), into out; one warp.
__device__ __forceinline__ void tg_norm_rope(const float* x, const float* w, float eps, const float* rope, float* out) {
    const int i = 2 * (threadIdx.x & 31);
    const float2 a = *reinterpret_cast<const float2*>(x + i), b = *reinterpret_cast<const float2*>(x + 64 + i);
    const float ss = warp_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
    const float rstd = rsqrtf(ss / (float)kHD + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float u = (j ? a.y : a.x) * rstd * w[i + j], v = (j ? b.y : b.x) * rstd * w[64 + i + j];
        const float c = rope[2 * (i + j)], s = rope[2 * (i + j) + 1];
        out[i + j] = u * c - v * s;
        out[64 + i + j] = v * c + u * s;
    }
}

__device__ __forceinline__ void tg_attention(const TgToken& t, const TgLayer& l, float* p, float* part, float* qs, float* ks, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e = threadIdx.x;
    const int n = t.pos + 1;
    const float scale = 1.f / sqrtf((float)kHD);
    for (int h = blockIdx.x; h < kHQ; h += gridDim.x) {
        const int kh = h / (kHQ / kHK);
        const float* vnow = t.qkv + kHQ * kHD + kHK * kHD + kh * kHD;
        if (warp == 0) tg_norm_rope(t.qkv + h * kHD, l.qn, t.eps, t.rope, qs);
        if (warp == 1) tg_norm_rope(t.qkv + kHQ * kHD + kh * kHD, l.kn, t.eps, t.rope, ks);
        __syncthreads();
        if (h % (kHQ / kHK) == 0 && e < kHD) {
            const int64_t at = (int64_t)t.pos * (kHK * kHD) + kh * kHD + e;
            l.keys[at] = ks[e];
            l.values[at] = vnow[e];
        }
        // this token's key and value come from where they were made: the cache's copy may not be visible yet
        for (int j = warp; j < n; j += kTgWarps) {
            const float4 q = *reinterpret_cast<const float4*>(qs + lane * 4);
            const float4 k = j == t.pos ? *reinterpret_cast<const float4*>(ks + lane * 4)
                                        : *reinterpret_cast<const float4*>(l.keys + (int64_t)j * (kHK * kHD) + kh * kHD + lane * 4);
            const float s = warp_sum(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w) * scale;
            if (lane == 0) p[j] = s;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int j = e; j < n; j += kTgThreads) mx = fmaxf(mx, p[j]);
        mx = block_max(mx, red);
        float sum = 0.f;
        for (int j = e; j < n; j += kTgThreads) {
            const float x = expf(p[j] - mx);
            p[j] = x;
            sum += x;
        }
        sum = block_sum(sum, red);
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = warp; j < n; j += kTgWarps) {
            const float4 v = *reinterpret_cast<const float4*>((j == t.pos ? vnow : l.values + (int64_t)j * (kHK * kHD) + kh * kHD) + lane * 4);
            const float w = p[j];
            a[0] += w * v.x; a[1] += w * v.y; a[2] += w * v.z; a[3] += w * v.w;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) part[warp * kHD + lane * 4 + i] = a[i];
        __syncthreads();
        if (e < kHD) {
            float acc = 0.f;
            for (int w = 0; w < kTgWarps; ++w) acc += part[w * kHD + e];
            t.attn[h * kHD + e] = acc / sum;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTgThreads) tg_token_kernel(TgToken t) {
    extern __shared__ __align__(16) float sm[];
    __shared__ __align__(16) float qs[kHD], ks[kHD];
    __shared__ float red[33];
    float* part = sm;
    float* xr = part + kPart;
    cg::grid_group grid = cg::this_grid();
    const int qkv_w = (kHQ + 2 * kHK) * kHD;
    for (int i = 0; i < t.nlayers; ++i) {
        const TgLayer l = t.layers[i];
        tg_rotate<TG_RMS>(t.x, 0, l.ln1, t.eps, t.d, xr, part, red);
        tg_gemv(l.wqkv, l.sqkv, xr, part, t.qkv, qkv_w, t.d, false);
        grid.sync();
        tg_attention(t, l, xr, part, qs, ks, red);
        grid.sync();
        tg_rotate<TG_PLAIN>(t.attn, 0, nullptr, 0.f, kHQ * kHD, xr, part, red);
        tg_gemv(l.wo, l.so, xr, part, t.x, t.d, kHQ * kHD, true);
        grid.sync();
        tg_rotate<TG_RMS>(t.x, 0, l.ln2, t.eps, t.d, xr, part, red);
        tg_gemv(l.wgu, l.sgu, xr, part, t.gu, 2 * t.ff, t.d, false);
        grid.sync();
        tg_rotate<TG_SWIGLU>(t.gu, t.ff, nullptr, 0.f, t.ff, xr, part, red);
        tg_gemv(l.wd, l.sd, xr, part, t.x, t.d, t.ff, true);
        grid.sync();
    }
    tg_rotate<TG_RMS>(t.x, 0, t.norm, t.eps, t.d, xr, part, red);
    tg_gemv(t.head, t.shead, xr, part, t.logits, t.vocab, t.d, false);
}

}  // namespace

GPU_API int gpu_tg_gemv_i8(const int8_t* q, const float* s, const float* x, float* out, int N, int K, int accumulate, void* stream) {
    if (K % 16) return -1;
    gemv_i8_kernel<<<(N + 7) / 8, 256, 0, (cudaStream_t)stream>>>(q, s, x, out, N, K, accumulate);
    KCHECK();
    return 0;
}

// Whether the device runs gpu_tg_token.
GPU_API int gpu_tg_can_token(int d, int ff) {
    int ok = 0, dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ok, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess) return 0;
    return ok && d % 512 == 0 && ff % 512 == 0 && d <= 16384 && ff >= 8192 && ff <= 16384;
}

GPU_API int gpu_tg_token(const void* token, void* stream) {
    TgToken t = *(const TgToken*)token;
    if (t.d % 512 || t.ff % 512 || t.d > 16384 || t.ff > 16384 || t.ff < 8192 || t.pos >= 8192) return -1;
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const size_t smem = (kPart + t.ff) * sizeof(float);
    cudaFuncSetAttribute(tg_token_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    void* args[] = {&t};
    const cudaError_t e = cudaLaunchCooperativeKernel((void*)tg_token_kernel, dim3(sms), dim3(kTgThreads), args, smem, (cudaStream_t)stream);
    if (e != cudaSuccess) return (int)e;
    KCHECK();
    return 0;
}
