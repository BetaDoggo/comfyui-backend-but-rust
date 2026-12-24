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

// The row at x, normalized or gated, then ConvRot-rotated, into xr (tg_at), and what normalizing multiplied it by. wb holds
// kPart floats.
template <int PRO>
__device__ __forceinline__ float tg_rotate(const float* x, int up, const float* w, float eps, int K, float* xr, float* wb, float* red) {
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
    return rstd;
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

// The head's 256 values at x, RMS-normalized with w, the first 64 of them turned by rope (gpu_partial_rope), into out; one
// warp.
__device__ __forceinline__ void tg35_norm_rope(const float* x, const float* w, float eps, const float* rope, float* out) {
    const int lane = threadIdx.x & 31;
    float v[8], o[8];
    float ss = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 a = *reinterpret_cast<const float4*>(x + lane * 8 + 4 * h);
        v[4 * h] = a.x; v[4 * h + 1] = a.y; v[4 * h + 2] = a.z; v[4 * h + 3] = a.w;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float rstd = rsqrtf(warp_sum(ss) / 256.f + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = v[j] * rstd * w[lane * 8 + j];
    if (lane < 8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane * 8 + j, other = i ^ 32;
            const float y = x[other] * rstd * w[other], c = rope[2 * (i & 31)], s = rope[2 * (i & 31) + 1];
            o[j] = i < 32 ? o[j] * c - y * s : o[j] * c + y * s;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) out[lane * 8 + j] = o[j];
}

// What the two models' attention layers differ in: Qwen3.5's turns a part of each head, and has a gate after each head's query.
struct Tg3 {
    enum { HQ = kHQ, HK = kHK, HD = kHD, Q = kHD, GATE = 0 };
    static __device__ __forceinline__ void rope(const float* x, const float* w, float eps, const float* r, float* out) { tg_norm_rope(x, w, eps, r, out); }
};
struct Tg35 {
    enum { HQ = 16, HK = 4, HD = 256, Q = 2 * HD, GATE = 1 };
    static __device__ __forceinline__ void rope(const float* x, const float* w, float eps, const float* r, float* out) { tg35_norm_rope(x, w, eps, r, out); }
};

// T::HD / 128 vectors of four to a lane
template <class T>
__device__ __forceinline__ float tg_dot_row(const float* a, const float* b) {
    const int lane = threadIdx.x & 31;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < T::HD / 128; ++i) {
        const float4 x = *reinterpret_cast<const float4*>(a + lane * 4 + i * 128), y = *reinterpret_cast<const float4*>(b + lane * 4 + i * 128);
        acc += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    return warp_sum(acc);
}

template <class T, class Token, class Layer>
__device__ __forceinline__ void tg_attention(const Token& t, const Layer& l, float* p, float* part, float* qs, float* ks, float* red) {
    constexpr int HQ = T::HQ, HK = T::HK, HD = T::HD, V = HD / 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e = threadIdx.x;
    const int n = t.pos + 1;
    const float scale = 1.f / sqrtf((float)HD);
    for (int h = blockIdx.x; h < HQ; h += gridDim.x) {
        const int kh = h / (HQ / HK);
        const float* q = t.qkv + h * T::Q;
        const float* know = t.qkv + HQ * T::Q + kh * HD;
        const float* vnow = know + HK * HD;
        if (warp == 0) T::rope(q, l.qn, t.eps, t.rope, qs);
        if (warp == 1) T::rope(know, l.kn, t.eps, t.rope, ks);
        __syncthreads();
        if (h % (HQ / HK) == 0 && e < HD) {
            const int64_t at = (int64_t)t.pos * (HK * HD) + kh * HD + e;
            l.keys[at] = ks[e];
            l.values[at] = vnow[e];
        }
        // this token's key and value come from where they were made: the cache's copy may not be visible yet
        for (int j = warp; j < n; j += kTgWarps) {
            const float s = tg_dot_row<T>(qs, j == t.pos ? ks : l.keys + (int64_t)j * (HK * HD) + kh * HD) * scale;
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
        float a[4 * V] = {};
        for (int j = warp; j < n; j += kTgWarps) {
            const float* row = j == t.pos ? vnow : l.values + (int64_t)j * (HK * HD) + kh * HD;
            const float w = p[j];
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const float4 v = *reinterpret_cast<const float4*>(row + lane * 4 + i * 128);
                a[4 * i] += w * v.x; a[4 * i + 1] += w * v.y; a[4 * i + 2] += w * v.z; a[4 * i + 3] += w * v.w;
            }
        }
#pragma unroll
        for (int i = 0; i < 4 * V; ++i) part[warp * HD + lane * 4 + (i >> 2) * 128 + (i & 3)] = a[i];
        __syncthreads();
        if (e < HD) {
            float acc = 0.f;
            for (int w = 0; w < kTgWarps; ++w) acc += part[w * HD + e];
            acc /= sum;
            if (T::GATE) acc *= sigmoid_f(q[HD + e]);
            t.attn[h * HD + e] = acc;
        }
        __syncthreads();
    }
}

// Units of 512 weights sent to L2 before each grid sync: the next projection's first, which then load while the grid
// waits and the inputs rotate (measured best of 256 to 4096 on the 8B: 13.3 to 13.0 ms a token).
constexpr int kTgAhead = 1024;

// The first `units` units of 512 weights of this block's share of tg_gemv's rows (N rows of K), sent to L2 ahead of a grid
// sync, while no weights stream.
__device__ __forceinline__ void tg_prefetch(const int8_t* q, int K, int N, int units) {
    const int lo = (int)((int64_t)N * blockIdx.x / gridDim.x), hi = (int)((int64_t)N * (blockIdx.x + 1) / gridDim.x);
    const int64_t bytes = min((int64_t)units << 9, (int64_t)(hi - lo) * K);
    const int8_t* p = q + (int64_t)lo * K;
    for (int64_t b = (int64_t)threadIdx.x << 7; b < bytes; b += kTgThreads << 7) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + b));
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
        tg_prefetch(l.wo, kHQ * kHD, t.d, kTgAhead);
        grid.sync();
        tg_attention<Tg3>(t, l, xr, part, qs, ks, red);
        grid.sync();
        tg_rotate<TG_PLAIN>(t.attn, 0, nullptr, 0.f, kHQ * kHD, xr, part, red);
        tg_gemv(l.wo, l.so, xr, part, t.x, t.d, kHQ * kHD, true);
        tg_prefetch(l.wgu, t.d, 2 * t.ff, kTgAhead);
        grid.sync();
        tg_rotate<TG_RMS>(t.x, 0, l.ln2, t.eps, t.d, xr, part, red);
        tg_gemv(l.wgu, l.sgu, xr, part, t.gu, 2 * t.ff, t.d, false);
        tg_prefetch(l.wd, t.ff, t.d, kTgAhead);
        grid.sync();
        tg_rotate<TG_SWIGLU>(t.gu, t.ff, nullptr, 0.f, t.ff, xr, part, red);
        tg_gemv(l.wd, l.sd, xr, part, t.x, t.d, t.ff, true);
        if (i + 1 < t.nlayers) tg_prefetch(t.layers[i + 1].wqkv, t.d, qkv_w, kTgAhead);
        else tg_prefetch(t.head, t.d, t.vocab, kTgAhead);
        grid.sync();
    }
    tg_rotate<TG_RMS>(t.x, 0, t.norm, t.eps, t.d, xr, part, red);
    tg_gemv(t.head, t.shead, xr, part, t.logits, t.vocab, t.d, false);
}

// ---------------------------------------------------------------------------------------------
// R tokens at once, at positions pos .. pos + R - 1, through one read of the weights: a reply's new token and up to three
// drafted after it, for speculative decoding. Every row is worked as tg_token_kernel works its one, in the same order, so
// each row's scores are the ones the one-row kernel would give it. The rows, rotated, are kept side by side in shared
// memory (k-major, R values each); a projection over more than kRowsChunk inputs (the MLP's down projection) is worked in
// chunks, its sums carried in kRowsAcc from one chunk to the next in the one-row kernel's order.
// ---------------------------------------------------------------------------------------------
constexpr int kRowsPart = 8192, kRowsChunk = 4096, kRowsAcc = 352;

// The RMS factor of each row, as tg_rotate reaches it: the same values summed by the same threads in the same order.
template <int R>
__device__ __forceinline__ void tgr_rstd(const float* x, int64_t ld, int K, float eps, float (&rstd)[R], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ngroups = K / 256;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float ss = 0.f;
#pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            const int g = warp + gi * kTgWarps;
            if (g >= ngroups) break;
            const int c = (g << 8) + lane * 8;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(x + (int64_t)r * ld + c + 4 * h);
                ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            }
        }
        rstd[r] = rsqrtf(block_sum(ss, red) / (float)K + eps);
    }
}

// Inputs k0 .. k0 + kc of each row, normalized or gated as tg_rotate does, rotated into xr (chunk-relative tg_at, R values
// each). `slots` warps work, each with kRotPadded floats of `scratch`.
template <int PRO, int R>
__device__ __forceinline__ void tgr_rotate(const float* x, int64_t ld, int up, const float* w, const float (&rstd)[R], int k0, int kc, float* xr,
                                           float* scratch, int slots) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto at = [](int i) { return i + (i >> 3); };
    if (warp < slots) {
        float* b = scratch + warp * kRotPadded;
        for (int p = warp; p < (kc >> 8) * R; p += slots) {
            const int r = p % R, c = k0 + ((p / R) << 8) + lane * 8;
            const float* row = x + (int64_t)r * ld;
            float v[8];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(row + c + 4 * h);
                float* o = v + 4 * h;
                if (PRO == TG_SWIGLU) {
                    const float4 u = *reinterpret_cast<const float4*>(row + up + c + 4 * h);
                    o[0] = tg_silu(a.x) * u.x; o[1] = tg_silu(a.y) * u.y; o[2] = tg_silu(a.z) * u.z; o[3] = tg_silu(a.w) * u.w;
                } else {
                    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
                }
            }
            if (PRO == TG_RMS) {
                float rs = rstd[0];
#pragma unroll
                for (int i = 1; i < R; ++i) rs = r == i ? rstd[i] : rs;
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = v[j] * rs * w[c + j];
            }
#pragma unroll
            for (int bb = 0; bb < 2; ++bb) {
                const float* y = v + 4 * bb;
#pragma unroll
                for (int d = 0; d < 4; ++d) b[lane * 9 + 4 * bb + d] = 0.5f * h4_row(d, y[0], y[1], y[2], y[3]);
            }
            __syncwarp();
#pragma unroll
            for (int stage = 1; stage < 4; ++stage) {
                const int s = 1 << (2 * stage);
#pragma unroll
                for (int bb = 0; bb < 2; ++bb) {
                    const int rr = lane * 2 + bb;
                    const int i0 = (rr / s) * (s << 2) + (rr % s);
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
            for (int j = 0; j < 8; ++j) xr[(int64_t)tg_at(c - k0 + j) * R + r] = b[lane * 9 + j];
            __syncwarp();
        }
    }
    __syncthreads();
}

// tg_dot16 for R rows: xb holds element 0 of the lane's 16, R values side by side, the others 32 elements apart.
template <int R>
__device__ __forceinline__ void tgr_dot16(uint4 u, const float* xb, float (&acc)[R]) {
    const unsigned c[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float wv = (float)(int8_t)(c[i >> 2] >> (8 * (i & 3)));
        const float* p = xb + (i << 5) * R;
        float xv[R];
        if (R == 4) {
            const float4 f = *reinterpret_cast<const float4*>(p);
            xv[0] = f.x; xv[1 % R] = f.y; xv[2 % R] = f.z; xv[3 % R] = f.w;
        } else if (R == 2) {
            const float2 f = *reinterpret_cast<const float2*>(p);
            xv[0] = f.x; xv[1 % R] = f.y;
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) xv[r] = p[r];
        }
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += wv * xv[r];
    }
}

// Warp sums of N values (a power of two up to 32) at once, by halves: at each step a lane keeps half of what it holds and
// sends the other half to its partner, so 8 values take 9 shuffles, not 40. Each sum is reached by the same pairs in the same
// order as warp_sum's, and ends in the lanes l with (l / (32 / N)) % N == i for value i; returns that value's sum to them.
template <int N>
__device__ __forceinline__ float warp_sum_n(float (&v)[N]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16, m = N; m > 1; o >>= 1, m >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int j = 0; j < m / 2; ++j) {
            const float keep = up ? v[j + m / 2] : v[j], send = up ? v[j] : v[j + m / 2];
            v[j] = keep + __shfl_xor_sync(0xffffffff, send, o);
        }
    }
    float s = v[0];
#pragma unroll
    for (int o = 16 / N; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    return s;
}

// block_max (MAX) or block_sum of R values at once, each reached as that function reaches it, warp r finishing row r;
// red holds R * 33 floats.
template <int R, bool MAX>
__device__ __forceinline__ void tgr_block_reduce(float (&v)[R], float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = kTgThreads >> 5;
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = MAX ? warp_max(v[r]) : warp_sum(v[r]);
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; ++r) red[r * 32 + wid] = v[r];
    __syncthreads();
    if (wid < R) {
        float t = lane < nw ? red[wid * 32 + lane] : (MAX ? -INFINITY : 0.f);
        t = MAX ? warp_max(t) : warp_sum(t);
        if (lane == 0) red[R * 32 + wid] = t;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = red[R * 32 + r];
}

// Units a warp works at once where they share their columns, while the next ones load.
constexpr int kRowsDepth = 2;
// Units of 512 weights sent to L2 ahead of a rotation.
constexpr int kRowsPrefetch = 128;

// The first `units` units of 512 weights this block's share of a projection (N outputs over K inputs) reads, sent to L2
// ahead of a grid sync, while no weights stream.
__device__ __forceinline__ void tgr_prefetch(const int8_t* q, int K, int N, int units) {
    const int lo = (int)((int64_t)N * blockIdx.x / gridDim.x), hi = (int)((int64_t)N * (blockIdx.x + 1) / gridDim.x);
    const int C = min(K, kRowsChunk) >> 9;
    units = min(units, (hi - lo) * C);
    for (int v = threadIdx.x >> 2; v < units; v += kTgThreads >> 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q + (int64_t)(lo + v / C) * K + ((v % C) << 9) + (threadIdx.x & 3) * 128));
}

// tg_gemv for R rows of inputs at x (row stride ld): out[r][n] (+)= s[n] * sum_k q[n, k] xr_r[k], rotating the inputs first
// (in chunks where K is longer than kRowsChunk). Outputs have row stride ldo.
template <int PRO, int R>
__device__ __forceinline__ void tgr_gemv(const int8_t* __restrict__ q, const float* __restrict__ s, const float* x, int64_t ld, int up, const float* w,
                                         const float (&rstd)[R], int K, float* xr, float* part, float* acc, float* out, int64_t ldo, int N, bool add) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lo = (int)((int64_t)N * blockIdx.x / gridDim.x), hi = (int)((int64_t)N * (blockIdx.x + 1) / gridDim.x);
    const bool chunked = K > kRowsChunk;
    const int nch = (K + kRowsChunk - 1) / kRowsChunk;
    const int cmax = min(K, kRowsChunk) >> 9;
    int pass = kRowsPart / (cmax * R);
    if (chunked) pass = min(pass, kRowsAcc / R);
    const int slots = min(kTgWarps, kRowsPart / kRotPadded);
    if (!chunked) {
        const int units = min(hi - lo, pass) * cmax;
        for (int v = threadIdx.x >> 2; v < min(units, kRowsPrefetch); v += kTgThreads >> 2)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(q + (int64_t)(lo + v / cmax) * K + ((v % cmax) << 9) + (threadIdx.x & 3) * 128));
        tgr_rotate<PRO, R>(x, ld, up, w, rstd, 0, K, xr, part, slots);
    }
    for (int r0 = lo; r0 < hi; r0 += pass) {
        const int rows = min(pass, hi - r0);
        if (chunked)
            for (int i = threadIdx.x; i < rows * R; i += kTgThreads) acc[i] = 0.f;
        for (int ch = 0; ch < nch; ++ch) {
            const int k0 = ch * kRowsChunk, kc = min(kRowsChunk, K - k0), C = kc >> 9, units = rows * C;
            const int8_t* wq = q + (int64_t)r0 * K + k0;
            if (chunked) {
                // the chunk's first weights on their way to L2 while its inputs rotate
                for (int v = threadIdx.x >> 2; v < min(units, kRowsPrefetch); v += kTgThreads >> 2)
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(wq + (int64_t)(v / C) * K + ((v % C) << 9) + (threadIdx.x & 3) * 128));
                __syncthreads();
                tgr_rotate<PRO, R>(x, ld, up, w, rstd, k0, kc, xr, part, slots);
            }
            // a warp's units then lie kTgWarps apart, in the same columns when those come back every kTgWarps: one read of
            // the inputs serves them all
            const bool same = kTgWarps % C == 0;
            auto load = [&](int v) {
                return v < units ? __ldg(reinterpret_cast<const uint4*>(wq + (int64_t)(v / C) * K + ((v % C) << 9) + lane * 16)) : make_uint4(0, 0, 0, 0);
            };
            if (same) {
                // the warp's units, kRowsDepth at a time, the next ones loading while these are worked; unit warp + n kTgWarps
                // is n steps of `step` bytes on from the warp's first
                const int8_t* w0 = wq + (int64_t)(warp / C) * K + ((warp % C) << 9) + lane * 16;
                const int64_t step = (int64_t)(kTgWarps / C) * K;
                const int mine = units > warp ? (units - warp + kTgWarps - 1) / kTgWarps : 0;
                auto ld = [&](int n) {
                    return n < mine ? __ldg(reinterpret_cast<const uint4*>(w0 + n * step)) : make_uint4(0, 0, 0, 0);
                };
                uint4 a[kRowsDepth], next[kRowsDepth];
#pragma unroll
                for (int i = 0; i < kRowsDepth; ++i) a[i] = ld(i);
                const float* xb = xr + (int64_t)(((warp % C) << 9) + lane) * R;
                for (int n0 = 0, u = warp; n0 < mine; n0 += kRowsDepth, u += kRowsDepth * kTgWarps) {
#pragma unroll
                    for (int i = 0; i < kRowsDepth; ++i) next[i] = ld(n0 + kRowsDepth + i);
                    // the bytes, offset by 128, into the low byte of 2^23: exact floats with a permute and a subtract
                    unsigned b[kRowsDepth][4];
#pragma unroll
                    for (int i = 0; i < kRowsDepth; ++i) {
                        b[i][0] = a[i].x ^ 0x80808080u; b[i][1] = a[i].y ^ 0x80808080u;
                        b[i][2] = a[i].z ^ 0x80808080u; b[i][3] = a[i].w ^ 0x80808080u;
                    }
                    float d[4 * kRowsDepth] = {};
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const float* p = xb + (k << 5) * R;
                        float xv[R];
                        if (R == 4) {
                            const float4 f = *reinterpret_cast<const float4*>(p);
                            xv[0] = f.x; xv[1 % R] = f.y; xv[2 % R] = f.z; xv[3 % R] = f.w;
                        } else if (R == 2) {
                            const float2 f = *reinterpret_cast<const float2*>(p);
                            xv[0] = f.x; xv[1 % R] = f.y;
                        } else {
#pragma unroll
                            for (int r = 0; r < R; ++r) xv[r] = p[r];
                        }
#pragma unroll
                        for (int i = 0; i < kRowsDepth; ++i) {
                            const float wv = __int_as_float(__byte_perm(b[i][k >> 2], 0x4B000000u, 0x7650 | (k & 3))) - 8388736.f;
#pragma unroll
                            for (int r = 0; r < R; ++r) d[i * 4 + r] += wv * xv[r];
                        }
                    }
                    constexpr int spread = 32 / (4 * kRowsDepth);
                    const float sum = warp_sum_n<4 * kRowsDepth>(d);
                    const int at = lane / spread, i = at >> 2, r = at & 3, v = u + i * kTgWarps;
                    if (lane % spread == 0 && r < R && v < units) part[v * R + r] = sum;
#pragma unroll
                    for (int i = 0; i < kRowsDepth; ++i) a[i] = next[i];
                }
            } else {
                for (int u = warp; u < units; u += kDepth * kTgWarps) {
                    uint4 a[kDepth];
#pragma unroll
                    for (int i = 0; i < kDepth; ++i) a[i] = load(u + i * kTgWarps);
#pragma unroll
                    for (int i = 0; i < kDepth; ++i) {
                        const int v = u + i * kTgWarps;
                        if (v >= units) break;
                        float d[R];
                        tgr_dot16<R>(a[i], xr + (int64_t)(((v % C) << 9) + lane) * R, d);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float sum = warp_sum(d[r]);
                            if (lane == 0) part[v * R + r] = sum;
                        }
                    }
                }
            }
            __syncthreads();
            if (chunked) {
                for (int i = threadIdx.x; i < rows * R; i += kTgThreads) {
                    const int row = i / R, r = i % R;
                    float t = acc[i];
                    for (int c = 0; c < C; ++c) t += part[(row * C + c) * R + r];
                    acc[i] = t;
                }
            }
        }
        for (int i = threadIdx.x; i < rows * R; i += kTgThreads) {
            const int row = i / R, r = i % R;
            float t;
            if (chunked) {
                t = acc[i];
            } else {
                t = 0.f;
                for (int c = 0; c < cmax; ++c) t += part[(row * cmax + c) * R + r];
            }
            t *= s[r0 + row];
            float* o = out + (int64_t)r * ldo + r0 + row;
            *o = add ? *o + t : t;
        }
        __syncthreads();
    }
}

template <int R>
__global__ void __launch_bounds__(kTgThreads) tg_rows_kernel(TgToken t) {
    extern __shared__ __align__(16) float sm[];
    __shared__ __align__(16) float qs[kHD];
    __shared__ float red[33];
    float* part = sm;
    float* xr = part + kRowsPart;
    float* acc = xr + kRowsChunk * R;
    cg::grid_group grid = cg::this_grid();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e = threadIdx.x;
    const int qkv_w = (kHQ + 2 * kHK) * kHD, KV = kHK * kHD, A = kHQ * kHD;
    const float scale = 1.f / sqrtf((float)kHD);
    float rstd[R];
    for (int i = 0; i < t.nlayers; ++i) {
        const TgLayer l = t.layers[i];
        tgr_rstd<R>(t.x, t.d, t.d, t.eps, rstd, red);
        tgr_gemv<TG_RMS, R>(l.wqkv, l.sqkv, t.x, t.d, 0, l.ln1, rstd, t.d, xr, part, acc, t.qkv, qkv_w, qkv_w, false);
        tgr_prefetch(l.wo, A, t.d, kTgAhead);
        grid.sync();
        // every row's key and value into the cache, which the rows after it read
        for (int it = blockIdx.x; it < kHK * R; it += gridDim.x) {
            const int kh = it % kHK, r = it / kHK;
            const float* know = t.qkv + (int64_t)r * qkv_w + kHQ * kHD + kh * kHD;
            const int64_t at = (int64_t)(t.pos + r) * KV + kh * kHD;
            if (warp == 0) tg_norm_rope(know, l.kn, t.eps, t.rope + r * kHD, l.keys + at);
            if (e >= 32 && e < 32 + kHD) l.values[at + e - 32] = know[KV + e - 32];
        }
        grid.sync();
        // a head's rows together, while their scores fit beside each other: each key and value is read once for all of
        // them, and each row's sums run as below
        if (t.pos + R <= kRowsChunk) {
            for (int h = blockIdx.x; h < kHQ; h += gridDim.x) {
                const int kh = h / (kHQ / kHK), nmax = t.pos + R;
                float* q = part;
                if (warp < R) tg_norm_rope(t.qkv + (int64_t)warp * qkv_w + h * kHD, l.qn, t.eps, t.rope + warp * kHD, q + warp * kHD);
                __syncthreads();
                for (int j = warp; j < nmax; j += kTgWarps) {
                    const float* key = l.keys + (int64_t)j * KV + kh * kHD;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        // a guard, not a break: with a break out of this unrolled loop, rows came out wrong
                        const float sc = tg_dot_row<Tg3>(q + r * kHD, key) * scale;
                        if (lane == 0 && j <= t.pos + r) xr[r * kRowsChunk + j] = sc;
                    }
                }
                __syncthreads();
                // the rows' softmaxes, their block reductions together (in acc, after the sums)
                float mx[R], sum[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float* p = xr + r * kRowsChunk;
                    mx[r] = -INFINITY;
                    for (int j = e; j < t.pos + r + 1; j += kTgThreads) mx[r] = fmaxf(mx[r], p[j]);
                }
                tgr_block_reduce<R, true>(mx, acc + 8);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float* p = xr + r * kRowsChunk;
                    sum[r] = 0.f;
                    for (int j = e; j < t.pos + r + 1; j += kTgThreads) {
                        const float x = expf(p[j] - mx[r]);
                        p[j] = x;
                        sum[r] += x;
                    }
                }
                tgr_block_reduce<R, false>(sum, acc + 8);
                if (e == 0)
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = sum[r];
                float a[R][4] = {};
                for (int j = warp; j < nmax; j += kTgWarps) {
                    const float4 v = *reinterpret_cast<const float4*>(l.values + (int64_t)j * KV + kh * kHD + lane * 4);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (j > t.pos + r) continue;
                        const float wj = xr[r * kRowsChunk + j];
                        a[r][0] += wj * v.x; a[r][1] += wj * v.y; a[r][2] += wj * v.z; a[r][3] += wj * v.w;
                    }
                }
                // two rows' partial sums at a time fill `part`
#pragma unroll
                for (int r0 = 0; r0 < R; r0 += 2) {
#pragma unroll
                    for (int r = r0; r < R && r < r0 + 2; ++r)
#pragma unroll
                        for (int k = 0; k < 4; ++k) part[(r - r0) * kTgWarps * kHD + warp * kHD + lane * 4 + k] = a[r][k];
                    __syncthreads();
                    const int r = r0 + e / kHD, c = e % kHD;
                    if (e < 2 * kHD && r < R) {
                        float o = 0.f;
                        for (int w = 0; w < kTgWarps; ++w) o += part[(e / kHD) * kTgWarps * kHD + w * kHD + c];
                        t.attn[(int64_t)r * A + h * kHD + c] = o / acc[r];
                    }
                    __syncthreads();
                }
            }
        } else
        for (int it = blockIdx.x; it < kHQ * R; it += gridDim.x) {
            const int h = it % kHQ, r = it / kHQ, kh = h / (kHQ / kHK), n = t.pos + r + 1;
            float* p = xr;
            if (warp == 0) tg_norm_rope(t.qkv + (int64_t)r * qkv_w + h * kHD, l.qn, t.eps, t.rope + r * kHD, qs);
            __syncthreads();
            for (int j = warp; j < n; j += kTgWarps) {
                const float sc = tg_dot_row<Tg3>(qs, l.keys + (int64_t)j * KV + kh * kHD) * scale;
                if (lane == 0) p[j] = sc;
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
            float a[4] = {};
            for (int j = warp; j < n; j += kTgWarps) {
                const float4 v = *reinterpret_cast<const float4*>(l.values + (int64_t)j * KV + kh * kHD + lane * 4);
                const float wj = p[j];
                a[0] += wj * v.x; a[1] += wj * v.y; a[2] += wj * v.z; a[3] += wj * v.w;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) part[warp * kHD + lane * 4 + k] = a[k];
            __syncthreads();
            if (e < kHD) {
                float o = 0.f;
                for (int w = 0; w < kTgWarps; ++w) o += part[w * kHD + e];
                t.attn[(int64_t)r * A + h * kHD + e] = o / sum;
            }
            __syncthreads();
        }
        grid.sync();
        tgr_gemv<TG_PLAIN, R>(l.wo, l.so, t.attn, A, 0, nullptr, rstd, A, xr, part, acc, t.x, t.d, t.d, true);
        tgr_prefetch(l.wgu, t.d, 2 * t.ff, kTgAhead);
        grid.sync();
        tgr_rstd<R>(t.x, t.d, t.d, t.eps, rstd, red);
        tgr_gemv<TG_RMS, R>(l.wgu, l.sgu, t.x, t.d, 0, l.ln2, rstd, t.d, xr, part, acc, t.gu, 2 * t.ff, 2 * t.ff, false);
        tgr_prefetch(l.wd, t.ff, t.d, kTgAhead);
        grid.sync();
        tgr_gemv<TG_SWIGLU, R>(l.wd, l.sd, t.gu, 2 * t.ff, t.ff, nullptr, rstd, t.ff, xr, part, acc, t.x, t.d, t.d, true);
        if (i + 1 < t.nlayers) tgr_prefetch(t.layers[i + 1].wqkv, t.d, qkv_w, kTgAhead);
        else tgr_prefetch(t.head, t.d, t.vocab, kTgAhead);
        grid.sync();
    }
    tgr_rstd<R>(t.x, t.d, t.d, t.eps, rstd, red);
    tgr_gemv<TG_RMS, R>(t.head, t.shead, t.x, t.d, 0, t.norm, rstd, t.d, xr, part, acc, t.logits, t.vocab, t.vocab, false);
}

// ---------------------------------------------------------------------------------------------
// The same for Qwen3.5, whose layers are GatedDeltaNet linear attention (a 1D convolution over the last four tokens, then a
// recurrent state per head instead of cached keys and values) three times out of four.
// ---------------------------------------------------------------------------------------------
constexpr int kDHV = 32, kDHK = 16, kDD = 128;  // the delta rule's value heads, key heads and head width
constexpr int kDQK = 2 * kDHK * kDD, kDC = kDQK + kDHV * kDD, kDV = kDHV * kDD;  // q and k | all of q, k and v | v

struct Tg35Layer {
    const int8_t* w1; const float* s1;  // linear: qkv [kDC]; attention: each head's query and gate [2 * HQ * HD]
    const int8_t* w2; const float* s2;  // linear: z [kDV]; attention: k and v [2 * HK * HD]
    const int8_t* wo; const float* so;
    const int8_t* wgu; const float* sgu;
    const int8_t* wd; const float* sd;
    const float* ln1; const float* ln2;
    // attention only
    const float* qn; const float* kn;
    float* keys; float* values;
    // linear only
    const bf16* wa; const bf16* wb; const bf16* conv;
    const float* dt; const float* alog; const float* dn;
    float* hist;   // [3][kDC], the rows before this one
    float* state;  // [kDHV][kDD][kDD]
};

struct Tg35Token {
    const Tg35Layer* layers;
    const float* norm; const int8_t* head; const float* shead;
    const float* rope;
    float* x;
    float* qkv;   // [kDC], and the attention's [2 * HQ * HD + 2 * HK * HD]
    float* z;     // [kDV]
    float* gates; // [2 * kDHV]
    float* attn;  // [kDV]
    float* gu; float* logits;
    int nlayers, d, ff, vocab, pos;
    float eps;
};

// gates[r] = wa (then wb) [r, k] . (x normalized), this block's share of the rows
__device__ __forceinline__ void tg35_gates(const Tg35Token& t, const Tg35Layer& l, float rstd, float* red) {
    for (int r = blockIdx.x; r < 2 * kDHV; r += gridDim.x) {
        const bf16* w = (r < kDHV ? l.wa : l.wb) + (int64_t)(r % kDHV) * t.d;
        float acc = 0.f;
        for (int k = threadIdx.x * 4; k < t.d; k += 4 * kTgThreads) {
            const float4 x = *reinterpret_cast<const float4*>(t.x + k), n = *reinterpret_cast<const float4*>(l.ln1 + k);
            const uint2 u = *reinterpret_cast<const uint2*>(w + k);
            acc += x.x * rstd * n.x * __uint_as_float(u.x << 16) + x.y * rstd * n.y * __uint_as_float(u.x & 0xffff0000u) +
                   x.z * rstd * n.z * __uint_as_float(u.y << 16) + x.w * rstd * n.w * __uint_as_float(u.y & 0xffff0000u);
        }
        acc = block_sum(acc, red);
        if (threadIdx.x == 0) t.gates[r] = acc;
        __syncthreads();
    }
}

// silu of the convolution's channel c at this token
__device__ __forceinline__ float tg35_conv(const Tg35Token& t, const Tg35Layer& l, int c) {
    const bf16* w = l.conv + (int64_t)c * 4;
    return tg_silu(__bfloat162float(w[0]) * l.hist[c] + __bfloat162float(w[1]) * l.hist[kDC + c] + __bfloat162float(w[2]) * l.hist[2 * kDC + c] +
                   __bfloat162float(w[3]) * t.qkv[c]);
}

// The delta rule's step (delta_rule_kernel) for this block's heads, with its norm and gate, into t.attn.
__device__ __forceinline__ void tg35_delta(const Tg35Token& t, const Tg35Layer& l, float* tmp, float* part, float* qs, float* ks, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e = threadIdx.x;
    float* vs = tmp;
    float* dl = tmp + kDD;
    for (int h = blockIdx.x; h < kDHV; h += gridDim.x) {
        const int hk = h / (kDHV / kDHK);
        float q = 0.f, k = 0.f;
        if (e < kDD) {
            q = tg35_conv(t, l, hk * kDD + e);
            k = tg35_conv(t, l, (kDHK + hk) * kDD + e);
            vs[e] = tg35_conv(t, l, kDQK + h * kDD + e);
        }
        const float qn = fmaxf(sqrtf(block_sum(q * q, red)), 1e-12f);
        const float kn = fmaxf(sqrtf(block_sum(k * k, red)), 1e-12f);
        if (e < kDD) {
            qs[e] = q / qn * (1.f / sqrtf((float)kDD));
            ks[e] = k / kn;
        }
        __syncthreads();
        const float aa = t.gates[h] + l.dt[h];
        const float g = expf(-expf(l.alog[h]) * (aa > 20.f ? aa : log1pf(expf(aa))));
        const float beta = sigmoid_f(t.gates[kDHV + h]);
        // a thread holds four columns of four rows of the state
        float* state = l.state + (int64_t)h * kDD * kDD + warp * 4 * kDD + lane * 4;
        float s[4][4], acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 v = *reinterpret_cast<const float4*>(state + r * kDD);
            s[r][0] = v.x * g; s[r][1] = v.y * g; s[r][2] = v.z * g; s[r][3] = v.w * g;
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = fmaf(ks[warp * 4 + r], s[r][c], acc[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp * kDD + lane * 4 + c] = acc[c];
        __syncthreads();
        if (e < kDD) {
            float sum = 0.f;
            for (int w = 0; w < kTgWarps; ++w) sum += part[w * kDD + e];
            dl[e] = (vs[e] - sum) * beta;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[c] = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s[r][c] = fmaf(ks[warp * 4 + r], dl[lane * 4 + c], s[r][c]);
                acc[c] = fmaf(qs[warp * 4 + r], s[r][c], acc[c]);
            }
            *reinterpret_cast<float4*>(state + r * kDD) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp * kDD + lane * 4 + c] = acc[c];
        __syncthreads();
        float o = 0.f;
        if (e < kDD) {
            for (int w = 0; w < kTgWarps; ++w) o += part[w * kDD + e];
        }
        const float rstd = rsqrtf(block_sum(o * o, red) / (float)kDD + t.eps);
        if (e < kDD) t.attn[h * kDD + e] = o * rstd * l.dn[e] * tg_silu(t.z[h * kDD + e]);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTgThreads) tg35_token_kernel(Tg35Token t) {
    extern __shared__ __align__(16) float sm[];
    __shared__ __align__(16) float qs[Tg35::HD], ks[Tg35::HD];
    __shared__ float red[33];
    float* part = sm;
    float* xr = part + kPart;
    cg::grid_group grid = cg::this_grid();
    const int qg_w = Tg35::HQ * Tg35::Q, kv_w = 2 * Tg35::HK * Tg35::HD;
    for (int i = 0; i < t.nlayers; ++i) {
        const Tg35Layer l = t.layers[i];
        const bool linear = l.hist != nullptr;
        const float rstd = tg_rotate<TG_RMS>(t.x, 0, l.ln1, t.eps, t.d, xr, part, red);
        tg_gemv(l.w1, l.s1, xr, part, t.qkv, linear ? kDC : qg_w, t.d, false);
        tg_gemv(l.w2, l.s2, xr, part, linear ? t.z : t.qkv + qg_w, linear ? kDV : kv_w, t.d, false);
        if (linear) tg35_gates(t, l, rstd, red);
        grid.sync();
        if (linear) {
            tg35_delta(t, l, xr, part, qs, ks, red);
            grid.sync();
            for (int c = blockIdx.x * kTgThreads + threadIdx.x; c < kDC; c += gridDim.x * kTgThreads) {
                const float a = l.hist[kDC + c], b = l.hist[2 * kDC + c];
                l.hist[c] = a;
                l.hist[kDC + c] = b;
                l.hist[2 * kDC + c] = t.qkv[c];
            }
        } else {
            tg_attention<Tg35>(t, l, xr, part, qs, ks, red);
            grid.sync();
        }
        tg_rotate<TG_PLAIN>(t.attn, 0, nullptr, 0.f, kDV, xr, part, red);
        tg_gemv(l.wo, l.so, xr, part, t.x, t.d, kDV, true);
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

// One block for each SM, with kPart + ff floats of shared memory.
template <class T>
int tg_launch(void (*kernel)(T), T t, cudaStream_t stream) {
    if (t.d % 512 || t.ff % 512 || t.d > 16384 || t.ff > 16384 || t.ff < 8192 || t.pos >= 8192) return -1;
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const size_t smem = (kPart + t.ff) * sizeof(float);
    cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    void* args[] = {&t};
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*)kernel, dim3(sms), dim3(kTgThreads), args, smem, stream);
    if (e != cudaSuccess) return (int)e;
    KCHECK();
    return 0;
}

// R rows at once: one block for each SM, with the rows' shared memory.
template <int R>
int tg_rows_launch(TgToken t, cudaStream_t stream) {
    if (t.d % 512 || t.ff % 512 || t.d > kRowsChunk || t.ff > 16384 || t.pos + R > 8192) return -1;
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const size_t smem = (kRowsPart + kRowsChunk * R + kRowsAcc) * sizeof(float);
    cudaFuncSetAttribute((const void*)tg_rows_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    void* args[] = {&t};
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*)tg_rows_kernel<R>, dim3(sms), dim3(kTgThreads), args, smem, stream);
    if (e != cudaSuccess) return (int)e;
    KCHECK();
    return 0;
}

}  // namespace

GPU_API int gpu_tg_gemv_i8(const int8_t* q, const float* s, const float* x, float* out, int N, int K, int accumulate, void* stream) {
    if (K % 16) return -1;
    gemv_i8_kernel<<<(N + 7) / 8, 256, 0, (cudaStream_t)stream>>>(q, s, x, out, N, K, accumulate);
    KCHECK();
    return 0;
}

// Whether the device runs gpu_tg_token: the kernel takes kPart + ff floats of shared memory in every block, more than
// the 64 KB an RTX 20-series offers, where the token goes through the layers one by one.
GPU_API int gpu_tg_can_token(int d, int ff) {
    int ok = 0, dev = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ok, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return 0;
    return ok && d % 512 == 0 && ff % 512 == 0 && d <= 16384 && ff >= 8192 && ff <= 16384 && (kPart + ff) * (int)sizeof(float) <= smem;
}

GPU_API int gpu_tg_token(const void* token, void* stream) {
    return tg_launch(tg_token_kernel, *(const TgToken*)token, (cudaStream_t)stream);
}

GPU_API int gpu_tg35_token(const void* token, void* stream) {
    return tg_launch(tg35_token_kernel, *(const Tg35Token*)token, (cudaStream_t)stream);
}

// `rows` tokens (1 to 4) at once: x, qkv, attn, gu and logits hold that many rows each, at positions pos onward.
GPU_API int gpu_tg_rows(const void* token, int rows, void* stream) {
    const TgToken& t = *(const TgToken*)token;
    switch (rows) {
        case 1: return tg_launch(tg_token_kernel, t, (cudaStream_t)stream);
        case 2: return tg_rows_launch<2>(t, (cudaStream_t)stream);
        case 3: return tg_rows_launch<3>(t, (cudaStream_t)stream);
        case 4: return tg_rows_launch<4>(t, (cudaStream_t)stream);
        default: return -1;
    }
}
