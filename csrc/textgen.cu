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
        tg_attention<Tg3>(t, l, xr, part, qs, ks, red);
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
    return tg_launch(tg_token_kernel, *(const TgToken*)token, (cudaStream_t)stream);
}

GPU_API int gpu_tg35_token(const void* token, void* stream) {
    return tg_launch(tg35_token_kernel, *(const Tg35Token*)token, (cudaStream_t)stream);
}
