// FP4 attention, a test option (SageAttention3-style, written here; Anima only for now). q, k, the softmax's P and v are
// each NVFP4: e2m1 values with an e4m3 scale per 16 along the reduced dimension, multiplied on sm_120a's block-scaled FP4
// tensor cores (mma kind::mxf4nvf4, m16n8k64).
//
// * q and k can go through gpu_qk_norm_rope's per-head RMSNorm and split-half RoPE on the way in (each value rounded to
//   bf16 where it rounds them), so they needn't be written back first.
// * k is smoothed: its mean over the keys is taken off, which moves every logit of a query by the same amount and leaves
//   the softmax as it was. Its block scales are relative to one scale per head, the largest smoothed |k| / (6 * 448).
// * q's block scales are relative to one scale per row, the row's abs-max / (6 * 448). The row scale, k's head scale
//   and the softmax scale make one factor per row, applied with the softmax's shift in a single FMA.
// * P = exp2(S - running max) is at most 1 and goes in as P * 6 * 448, its block scales the block max * 448: the block
//   max comes from the raw scores, before the exponential, and the block's 1 / scale is folded into the exponent. A
//   block whose max is under about 2^-18 of the row's running max rounds to zero. The softmax's sum is P as rounded,
//   taken by the tensor cores as one more column of ones next to v.
// * v's channel scale is its abs-max over the keys / (6 * 448), applied with 1 / sum at the end.
// * P leaves the S fragment in the mma's C layout. A thread's eight values for an A fragment are keys 8 jj + 2 t0 + e
//   (jj 0..3, e 0..1) of each 32, so the v quantizer stores keys in that order: a reduction doesn't care which order.
//
// The quantizers write every operand in its fragment order, so the attention kernel's loads are whole 16-byte copies.
// q, k, v and o: bf16 [b, seq, heads, 128] views with element strides, 16-byte aligned rows. GPL-3.0.
#include "common.cuh"
#include <cuda_fp8.h>

namespace {

constexpr int D = 128;                // head dim
constexpr float PMAX = 6.f * 448.f;   // e2m1's largest value times e4m3's
constexpr int STATS_ROWS = 64;        // keys per partial of k's and v's statistics

// The attention kernel's tile: four warps of 16 query rows, 64 keys a step.
constexpr int BQ = 64, BK = 64;
// One key tile's bytes, in the order the attention kernel stages them.
// Each lane reads 16 bytes at a time: both k-steps of a k fragment, two column tiles of v, or four scale words.
constexpr int KF = BK * D / 2;        // k: 8 column tiles x 32 lanes x 2 k-steps x 8 bytes
constexpr int KS = BK * D / 16;       // k's block scales: 8 keys x (8 column tiles x 2 k-steps) x 4 bytes
constexpr int VF = BK * D / 2;        // v: 8 pairs of column tiles x 32 lanes x 2 x 8 bytes
constexpr int VS = BK * D / 16;       // v's block scales: 8 channels x 16 column tiles x 4 bytes
constexpr int STAGE = KF + KS + VF + VS;

int64_t up64(int64_t n) { return (n + 63) / 64 * 64; }
int64_t al(int64_t n) { return (n + 255) / 256 * 256; }

struct Ws {
    uint8_t *qf, *qs, *kf, *ks, *vf, *vs;
    float *qg, *part, *kmean, *kg, *vg;
    int64_t bytes;
};

Ws carve(void* base, int b, int h, int hk, int lq, int lk) {
    const int64_t plq = up64(lq), plk = up64(lk), chunks = (lk + STATS_ROWS - 1) / STATS_ROWS;
    char* p = (char*)base;
    int64_t n = 0;
    auto take = [&](int64_t bytes) { char* r = p ? p + n : nullptr; n += al(bytes); return r; };
    Ws w;
    w.qf = (uint8_t*)take((int64_t)b * h * plq * D / 2);
    w.qs = (uint8_t*)take((int64_t)b * h * plq * D / 16);
    w.qg = (float*)take((int64_t)b * h * plq * 4);
    w.kf = (uint8_t*)take((int64_t)b * hk * plk * D / 2);
    w.ks = (uint8_t*)take((int64_t)b * hk * plk * D / 16);
    w.vf = (uint8_t*)take((int64_t)b * hk * plk * D / 2);
    w.vs = (uint8_t*)take((int64_t)b * hk * plk * D / 16);
    w.part = (float*)take((int64_t)b * hk * chunks * 4 * D * 4);
    w.kmean = (float*)take((int64_t)b * hk * D * 4);
    w.kg = (float*)take((int64_t)b * hk * 4);
    w.vg = (float*)take((int64_t)b * hk * D * 4);
    w.bytes = n;
    return w;
}

}  // namespace

#if defined(__CUDA_ARCH__) && !(defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define FP4_DEVICE 0
#else
#define FP4_DEVICE 1
#endif
// The kernels load k, v and their scales with cp.async, an sm_80 instruction: HAS_SM80 (common.cuh) leaves them, and
// the launchers' code, out of a build without an sm_80 pass. gpu_fp4_attn_supported refuses the option on such GPUs.

// x (>= 0) rounded to e4m3, as its byte and its value.
__device__ __forceinline__ uint32_t fp4_e4m3(float x, float& back) {
    const __nv_fp8_storage_t r = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    back = __half2float(__half(__nv_cvt_fp8_to_halfraw(r, __NV_E4M3)));
    return r;
}

// Eight values as e2m1, the first in the lowest nibble.
__device__ __forceinline__ uint32_t fp4_pack8(const float* x) {
    uint32_t out = 0;
#if FP4_DEVICE
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(out)
        : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
#endif
    return out;
}

__device__ __forceinline__ uint32_t fp4_pack8(const float* x, float s) {
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; j++) y[j] = x[j] * s;
    return fp4_pack8(y);
}

// d += A . B for a 16x64 e2m1 A and a 64x8 e2m1 B, each 16 of k scaled by an e4m3 byte of sfa (row) and sfb (column).
__device__ __forceinline__ void fp4_mma(float (&d)[4], const uint32_t (&a)[4], uint2 b, uint32_t sfa, uint32_t sfb) {
#if FP4_DEVICE
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    __trap();
#endif
}

__device__ __forceinline__ float fp4_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#if HAS_SM80

__device__ __forceinline__ void fp4_cp16(void* dst, const void* src) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}

__device__ __forceinline__ void fp4_bf16x8(uint4 u, float* x) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
    }
}

#endif  // HAS_SM80

// gpu_qk_norm_rope's per-head RMSNorm (weight w, eps) and split-half RoPE (rope: [rows][64] x (cos, sin)), on the way
// into a quantizer. A null w or rope skips that part.
struct Fp4Norm {
    const float* w;
    const float* rope;
    float eps;
};

#if HAS_SM80

// Channels 16 blk .. + 15 of a row (p, at its head), normalized and rotated as gpu_qk_norm_rope does, rounding to bf16
// where it does; zero when !live. The row's eight threads (blk 0..7, adjacent lanes) call it together.
__device__ __forceinline__ void fp4_row16(const bf16* p, int blk, int row, const Fp4Norm& n, bool live, float* v) {
    if (live) {
        fp4_bf16x8(*reinterpret_cast<const uint4*>(p + blk * 16), v);
        fp4_bf16x8(*reinterpret_cast<const uint4*>(p + blk * 16 + 8), v + 8);
    } else {
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = 0.f;
    }
    if (n.w) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) ss += v[j] * v[j];
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rstd = rsqrtf(ss / (float)D + n.eps);
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = rnd<bf16>(v[j] * rstd * n.w[blk * 16 + j]);
    }
    if (n.rope) {
        const float* r = n.rope + (int64_t)row * D + 2 * ((blk & 3) * 16);
#pragma unroll
        for (int j = 0; j < 16; j++) {
            // channel d pairs with d + 64, held by the thread blk ^ 4
            const float other = __shfl_xor_sync(0xffffffff, v[j], 4);
            const float c = live ? r[2 * j] : 0.f, s = live ? r[2 * j + 1] : 0.f;
            v[j] = rnd<bf16>(blk < 4 ? v[j] * c - other * s : v[j] * c + other * s);
        }
    }
}

// Partial sums, minima and maxima of k and abs-maxima of v over STATS_ROWS keys, per channel: grid (chunks, b * hk), 128
// threads. k's rows are normalized eight threads a row into shared memory, then each thread takes one channel.
__global__ void fp4_kv_stats(const bf16* k, const bf16* v, float* part, int hk, int lk, int chunks, int64_t k_bs, int64_t k_rs,
                             int64_t k_hs, int64_t v_bs, int64_t v_rs, int64_t v_hs, Fp4Norm kn) {
    const int c = blockIdx.x, bh = blockIdx.y, bi = bh / hk, hi = bh % hk, tid = threadIdx.x, r = tid >> 3, blk = tid & 7;
    __shared__ float sm[STATS_ROWS][D + 4];
    float va[16];
#pragma unroll
    for (int j = 0; j < 16; j++) va[j] = 0.f;
    for (int it = 0; it < STATS_ROWS / 16; it++) {
        const int rr = it * 16 + r, row = c * STATS_ROWS + rr;
        float x[16];
        fp4_row16(k + bi * k_bs + (int64_t)row * k_rs + hi * k_hs, blk, row, kn, row < lk, x);
#pragma unroll
        for (int j = 0; j < 16; j += 4) *reinterpret_cast<float4*>(&sm[rr][blk * 16 + j]) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
        if (row < lk) {
            const bf16* vp = v + bi * v_bs + (int64_t)row * v_rs + hi * v_hs + blk * 16;
            fp4_bf16x8(*reinterpret_cast<const uint4*>(vp), x);
            fp4_bf16x8(*reinterpret_cast<const uint4*>(vp + 8), x + 8);
#pragma unroll
            for (int j = 0; j < 16; j++) va[j] = fmaxf(va[j], fabsf(x[j]));
        }
    }
    __syncthreads();
    const int rows = min(STATS_ROWS, lk - c * STATS_ROWS);
    float s = 0.f, mn = INFINITY, mx = -INFINITY, vm = 0.f;
    for (int i = 0; i < rows; i++) {
        const float x = sm[i][tid];
        s += x, mn = fminf(mn, x), mx = fmaxf(mx, x);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j += 4) *reinterpret_cast<float4*>(&sm[r][blk * 16 + j]) = make_float4(va[j], va[j + 1], va[j + 2], va[j + 3]);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; i++) vm = fmaxf(vm, sm[i][tid]);
    float* o = part + ((int64_t)bh * chunks + c) * 4 * D;
    o[tid] = s, o[D + tid] = mn, o[2 * D + tid] = mx, o[3 * D + tid] = vm;
}

// From the partials: k's mean per channel and scale per head, v's scale per channel. Grid b * hk, 128 threads.
__global__ void fp4_kv_final(const float* part, int chunks, int lk, float* kmean, float* kg, float* vg) {
    const int bh = blockIdx.x, d = threadIdx.x;
    float s = 0.f, mn = INFINITY, mx = -INFINITY, va = 0.f;
    for (int c = 0; c < chunks; c++) {
        const float* p = part + ((int64_t)bh * chunks + c) * 4 * D;
        s += p[d], mn = fminf(mn, p[D + d]), mx = fmaxf(mx, p[2 * D + d]), va = fmaxf(va, p[3 * D + d]);
    }
    const float mean = s / (float)lk;
    kmean[(int64_t)bh * D + d] = mean;
    vg[(int64_t)bh * D + d] = va > 0.f ? va / PMAX : 1.f;
    float dev = fmaxf(mx - mean, mean - mn);
    dev = warp_max(dev);
    __shared__ float w[4];
    if ((d & 31) == 0) w[d >> 5] = dev;
    __syncthreads();
    if (d == 0) {
        const float m = fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3]));
        kg[bh] = m > 0.f ? m / PMAX : 1.f;
    }
}

// q (KEY false: a scale per row) or k (KEY true: less its mean, the head's scale) rows to e2m1 in their fragment order.
// Grid (padded rows / 16, b * heads), 128 threads: eight per row, one per 16 channels. Rows past `len` are zero.
template <bool KEY>
__global__ void fp4_quant_rows(const bf16* x, int heads, int len, int plen, int64_t bs, int64_t rs, int64_t hs, Fp4Norm nrm,
                               const float* kmean, const float* kgp, uint8_t* frag, uint8_t* scales, float* glob) {
    const int bh = blockIdx.y, bi = bh / heads, hi = bh % heads;
    const int tid = threadIdx.x, r = tid >> 3, blk = tid & 7;
    const int row = blockIdx.x * 16 + r;
    float v[16];
    fp4_row16(x + bi * bs + (int64_t)row * rs + hi * hs, blk, row, nrm, row < len, v);
    float g;
    if (KEY) {
        const float* mean = kmean + (int64_t)bh * D + blk * 16;
        if (row < len) {
#pragma unroll
            for (int j = 0; j < 16; j++) v[j] -= mean[j];
        }
        g = kgp[bh];
    }
    float bm = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) bm = fmaxf(bm, fabsf(v[j]));
    if (!KEY) {
        float am = bm;
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 4));
        g = am > 0.f ? am / PMAX : 1.f;
    }
    float sbq;
    const uint32_t sb = fp4_e4m3(bm / (6.f * g), sbq);
    const float inv = sbq > 0.f ? 1.f / (sbq * g) : 0.f;
    const int s = blk >> 2;
    if (!KEY) {
        // A operand: lane t0 + 4 (row % 8), register (row / 8) + 2 v2 holds channels 8 t0 + 32 v2 .. + 7 of the k-step
        const int64_t tile = (int64_t)bh * (plen / 16) + blockIdx.x;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int kk = (blk * 2 + h) & 7, t0 = kk & 3, v2 = kk >> 2;
            const int lane = t0 + 4 * (r & 7), reg = (r >> 3) + 2 * v2;
            *reinterpret_cast<uint32_t*>(frag + (tile * 2 + s) * 512 + lane * 16 + reg * 4) = fp4_pack8(v + 8 * h, inv);
        }
        scales[((tile * 2 + s) * 16 + r) * 4 + (blk & 3)] = (uint8_t)sb;
        if (blk == 0) glob[(int64_t)bh * plen + row] = g;
    } else {
        // B operand: lane t0 + 4 (key % 8), register v1 holds channels 8 t0 + 32 v1 .. + 7 of the k-step
        const int64_t tile = (int64_t)bh * (plen / 64) + row / 64;
        const int nt = (row & 63) >> 3, gg = row & 7;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int kk = (blk * 2 + h) & 7, t0 = kk & 3, v1 = kk >> 2;
            const int lane = t0 + 4 * gg;
            *reinterpret_cast<uint32_t*>(frag + ((tile * 8 + nt) * 32 + lane) * 16 + s * 8 + v1 * 4) = fp4_pack8(v + 8 * h, inv);
        }
        scales[((tile * 8 + gg) * 16 + nt * 2 + s) * 4 + (blk & 3)] = (uint8_t)sb;
    }
}

// v to e2m1 per channel, 16 keys a block, in the key order P's fragments take. Grid (padded keys / 64, b * hk), 256
// threads.
__global__ void fp4_quant_v(const bf16* v, int hk, int lk, int plk, int64_t bs, int64_t rs, int64_t hs, const float* vg,
                            uint8_t* frag, uint8_t* scales) {
    __shared__ __align__(16) bf16 sm[BK][D];
    const int tile = blockIdx.x, bh = blockIdx.y, bi = bh / hk, hi = bh % hk, tid = threadIdx.x;
    for (int e = tid; e < BK * D / 8; e += 256) {
        const int row = e >> 4, c8 = e & 15, key = tile * BK + row;
        uint4 u = make_uint4(0, 0, 0, 0);
        if (key < lk) u = *reinterpret_cast<const uint4*>(v + bi * bs + (int64_t)key * rs + hi * hs + c8 * 8);
        *reinterpret_cast<uint4*>(&sm[row][c8 * 8]) = u;
    }
    __syncthreads();
    const int64_t base = (int64_t)bh * (plk / BK) + tile;
    for (int job = tid; job < D * 4; job += 256) {
        const int d = job & (D - 1), i = job >> 7, h2 = i >> 1, t0a = (i & 1) * 2;
        const float g = vg[(int64_t)bh * D + d];
        float x[16];
#pragma unroll
        for (int tt = 0; tt < 2; tt++)
#pragma unroll
            for (int jj = 0; jj < 4; jj++)
#pragma unroll
                for (int e = 0; e < 2; e++) x[tt * 8 + 2 * jj + e] = __bfloat162float(sm[32 * h2 + 8 * jj + 2 * (t0a + tt) + e][d]);
        float bm = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) bm = fmaxf(bm, fabsf(x[j]));
        float sbq;
        const uint32_t sb = fp4_e4m3(bm / (6.f * g), sbq);
        const float inv = sbq > 0.f ? 1.f / (sbq * g) : 0.f;
        const int dt = d >> 3, gg = d & 7;
#pragma unroll
        for (int tt = 0; tt < 2; tt++) {
            const int lane = (t0a + tt) + 4 * gg;
            *reinterpret_cast<uint32_t*>(frag + ((base * 8 + (dt >> 1)) * 32 + lane) * 16 + (dt & 1) * 8 + h2 * 4) =
                fp4_pack8(x + 8 * tt, inv);
        }
        scales[((base * 8 + gg) * 16 + dt) * 4 + i] = (uint8_t)sb;
    }
}

// Grid (padded queries / 64, h, b), 128 threads. 128 registers, so four blocks fit an SM.
__global__ void __launch_bounds__(128, 4) fp4_attn_kernel(const uint8_t* __restrict__ qf, const uint32_t* __restrict__ qs,
        const float* __restrict__ qg, const uint8_t* __restrict__ kf, const uint8_t* __restrict__ ks, const float* __restrict__ kg,
        const uint8_t* __restrict__ vf, const uint8_t* __restrict__ vs, const float* __restrict__ vg, bf16* o, int h, int hk,
        int lq, int lk, int plq, int plk, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale_log2) {
    __shared__ __align__(16) uint8_t smem[2][STAGE];
    __shared__ float vgs[D];
    const int qt = blockIdx.x, hi = blockIdx.y, bi = blockIdx.z, hki = hi / (h / hk);
    const int64_t bhq = (int64_t)bi * h + hi, bhk = (int64_t)bi * hk + hki;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t0 = lane & 3;
    const int nt_k = plk / BK;

    auto load = [&](int t, int stage) {
        uint8_t* dst = smem[stage];
        const uint8_t* src[4] = {kf + (bhk * nt_k + t) * KF, ks + (bhk * nt_k + t) * KS, vf + (bhk * nt_k + t) * VF,
                                 vs + (bhk * nt_k + t) * VS};
        const int size[4] = {KF, KS, VF, VS};
        int at = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            for (int i = tid * 16; i < size[r]; i += 128 * 16) fp4_cp16(dst + at + i, src[r] + i);
            at += size[r];
        }
    };
    load(0, 0);
    asm volatile("cp.async.commit_group;\n");

    const int64_t t16 = bhq * (plq / 16) + qt * 4 + w;
    uint32_t qa[2][4], sfq[2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const uint4 u = *reinterpret_cast<const uint4*>(qf + (t16 * 2 + s) * 512 + lane * 16);
        qa[s][0] = u.x, qa[s][1] = u.y, qa[s][2] = u.z, qa[s][3] = u.w;
        sfq[s] = qs[(t16 * 2 + s) * 16 + g + 8 * (lane & 1)];
    }
    const int r0 = qt * BQ + w * 16 + g, r1 = r0 + 8;
    // the logit of a raw score, in log2 units: q's row scale, k's head scale, the softmax scale; all > 0
    const float kgh = kg[bhk] * scale_log2;
    const float cr[2] = {qg[bhq * plq + r0] * kgh, qg[bhq * plq + r1] * kgh};
    if (tid < D) vgs[tid] = vg[bhk * D + tid];

    float acc[16][4], sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; dt++) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    // every code 1.0 with scale 1.0: P . ones is the row's sum of P as rounded
    const uint2 ones = make_uint2(0x22222222u, 0x22222222u);
    const int tail = lk - (nt_k - 1) * BK;

    for (int t = 0; t < nt_k; t++) {
        if (t + 1 < nt_k) load(t + 1, (t + 1) & 1);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        const uint8_t* st = smem[t & 1];
        const uint32_t* ksc = reinterpret_cast<const uint32_t*>(st + KF);
        const uint8_t* vt = st + KF + KS;
        const uint32_t* vsc = reinterpret_cast<const uint32_t*>(vt + VF);

        float sc[8][4];
        uint4 ksw;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            if (!(nt & 1)) ksw = *reinterpret_cast<const uint4*>(ksc + g * 16 + nt * 2);
            const uint4 b = *reinterpret_cast<const uint4*>(st + (nt * 32 + lane) * 16);
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
            fp4_mma(sc[nt], qa[0], make_uint2(b.x, b.y), sfq[0], (nt & 1) ? ksw.z : ksw.x);
            fp4_mma(sc[nt], qa[1], make_uint2(b.z, b.w), sfq[1], (nt & 1) ? ksw.w : ksw.y);
        }

        if (t == nt_k - 1 && tail < BK) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++)
                    if (nt * 8 + 2 * t0 + e >= tail) sc[nt][e] = sc[nt][2 + e] = -INFINITY;
        }
        // block maxima of the raw scores: row r's block h2 holds columns 4 h2 .. 4 h2 + 3 of this lane and lane ^ 1
        float bm[2][2];
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int h2 = 0; h2 < 2; h2++) {
                float x = fmaxf(fmaxf(fmaxf(sc[4 * h2][2 * r], sc[4 * h2][2 * r + 1]), fmaxf(sc[4 * h2 + 1][2 * r], sc[4 * h2 + 1][2 * r + 1])),
                                fmaxf(fmaxf(sc[4 * h2 + 2][2 * r], sc[4 * h2 + 2][2 * r + 1]), fmaxf(sc[4 * h2 + 3][2 * r], sc[4 * h2 + 3][2 * r + 1])));
                bm[r][h2] = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
            }
        float alpha[2];
        uint32_t pa[4], mine[2] = {0, 0};
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float rm = fmaxf(bm[r][0], bm[r][1]);
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
            // every tile holds a real key, so the new maximum is finite
            const float mn = fmaxf(m[r], rm * cr[r]);
            alpha[r] = fp4_ex2(m[r] - mn);
            m[r] = mn;
#pragma unroll
            for (int h2 = 0; h2 < 2; h2++) {
                // the block's largest P, its scale, and P * 6 * 448 / scale as one exponent
                float sbq;
                const uint32_t sb = fp4_e4m3(fp4_ex2(fmaf(bm[r][h2], cr[r], -mn)) * 448.f, sbq);
                const float bias = sbq > 0.f ? __log2f(PMAX / sbq) - mn : -INFINITY;
                float x[8];
#pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    x[2 * jj] = fp4_ex2(fmaf(sc[4 * h2 + jj][2 * r], cr[r], bias));
                    x[2 * jj + 1] = fp4_ex2(fmaf(sc[4 * h2 + jj][2 * r + 1], cr[r], bias));
                }
                pa[r + 2 * h2] = fp4_pack8(x);
                mine[r] |= sb << (8 * h2);
            }
        }
        if (__any_sync(0xffffffff, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < 16; dt++) acc[dt][0] *= alpha[0], acc[dt][1] *= alpha[0], acc[dt][2] *= alpha[1], acc[dt][3] *= alpha[1];
            sum[0] *= alpha[0], sum[1] *= alpha[0], sum[2] *= alpha[1], sum[3] *= alpha[1];
        }
        // the row's four block scales: this lane holds blocks t0 / 2 and 2 + t0 / 2, lane ^ 2 the other two
        uint32_t word[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const uint32_t other = __shfl_xor_sync(0xffffffff, mine[r], 2);
            const uint32_t lo = (t0 >> 1) ? other : mine[r], hb = (t0 >> 1) ? mine[r] : other;
            word[r] = (lo & 0xff) | (hb & 0xff) << 8 | (lo >> 8 & 0xff) << 16 | (hb >> 8 & 0xff) << 24;
        }
        const uint32_t sfp = (lane & 1) ? word[1] : word[0];
        uint4 vsw;
#pragma unroll
        for (int dp = 0; dp < 8; dp++) {
            if (!(dp & 1)) vsw = *reinterpret_cast<const uint4*>(vsc + g * 16 + dp * 2);
            const uint4 b = *reinterpret_cast<const uint4*>(vt + (dp * 32 + lane) * 16);
            fp4_mma(acc[2 * dp], pa, make_uint2(b.x, b.y), sfp, (dp & 1) ? vsw.z : vsw.x);
            fp4_mma(acc[2 * dp + 1], pa, make_uint2(b.z, b.w), sfp, (dp & 1) ? vsw.w : vsw.y);
        }
        fp4_mma(sum, pa, ones, sfp, 0x38383838u);
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n");

    const float f0 = 1.f / sum[0], f1 = 1.f / sum[2];
    bf16* ob = o + bi * o_bs + hi * o_hs;
#pragma unroll
    for (int dt = 0; dt < 16; dt++) {
        const int d = dt * 8 + 2 * t0;
        const float g0 = vgs[d], g1 = vgs[d + 1];
        if (r0 < lq)
            *reinterpret_cast<__nv_bfloat162*>(ob + r0 * o_rs + d) = __floats2bfloat162_rn(acc[dt][0] * g0 * f0, acc[dt][1] * g1 * f0);
        if (r1 < lq)
            *reinterpret_cast<__nv_bfloat162*>(ob + r1 * o_rs + d) = __floats2bfloat162_rn(acc[dt][2] * g0 * f1, acc[dt][3] * g1 * f1);
    }
}
#endif  // HAS_SM80

// 1 when this build and GPU run FP4 attention: built for sm_120a or sm_121a (CUDA_ARCH 120 or 121), on such a GPU.
GPU_API int gpu_fp4_attn_supported() {
#ifdef FP4_ATTN
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return 0;
    return major == 12;
#else
    return 0;
#endif
}

GPU_API int64_t gpu_fp4_attn_workspace(int b, int h, int hk, int lq, int lk) {
    return carve(nullptr, b, h, hk, lq, lk).bytes;
}

// gpu_fp4_attn with q and k taken through gpu_qk_norm_rope(qw, kw, eps, rope, rope_mode 2) first, in the quantizers: q
// and k in memory are left as they are. A null qw, kw or rope skips that part.
GPU_API int gpu_fp4_attn_norm_rope(const void* q, const void* k, const void* v, void* o, void* ws, int b, int lq, int lk, int h,
                                   int hk, int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs,
                                   int64_t v_bs, int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale,
                                   const float* qw, const float* kw, float eps, const float* rope, void* stream) {
    if (!gpu_fp4_attn_supported()) return -402;
    if (b < 1 || lq < 1 || lk < 1 || hk < 1 || h % hk) return -403;
    auto al16 = [](const void* p, int64_t bs, int64_t rs, int64_t hs) {
        return (uintptr_t)p % 16 == 0 && bs % 8 == 0 && rs % 8 == 0 && hs % 8 == 0;
    };
    if (!al16(q, q_bs, q_rs, q_hs) || !al16(k, k_bs, k_rs, k_hs) || !al16(v, v_bs, v_rs, v_hs) || (uintptr_t)o % 4 ||
        o_bs % 2 || o_rs % 2 || o_hs % 2)
        return -404;
    cudaStream_t st = (cudaStream_t)stream;
#if HAS_SM80
    const Ws w = carve(ws, b, h, hk, lq, lk);
    const int plq = (int)up64(lq), plk = (int)up64(lk), chunks = (lk + STATS_ROWS - 1) / STATS_ROWS;
    const bf16 *qp = (const bf16*)q, *kp = (const bf16*)k, *vp = (const bf16*)v;
    const Fp4Norm qn{qw, rope, eps}, kn{kw, rope, eps};
    fp4_kv_stats<<<dim3(chunks, b * hk), D, 0, st>>>(kp, vp, w.part, hk, lk, chunks, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, kn);
    fp4_kv_final<<<b * hk, D, 0, st>>>(w.part, chunks, lk, w.kmean, w.kg, w.vg);
    fp4_quant_rows<false><<<dim3(plq / 16, b * h), 128, 0, st>>>(qp, h, lq, plq, q_bs, q_rs, q_hs, qn, nullptr, nullptr, w.qf, w.qs,
                                                                   w.qg);
    fp4_quant_rows<true><<<dim3(plk / 16, b * hk), 128, 0, st>>>(kp, hk, lk, plk, k_bs, k_rs, k_hs, kn, w.kmean, w.kg, w.kf, w.ks,
                                                                   nullptr);
    fp4_quant_v<<<dim3(plk / BK, b * hk), 256, 0, st>>>(vp, hk, lk, plk, v_bs, v_rs, v_hs, w.vg, w.vf, w.vs);
    fp4_attn_kernel<<<dim3(plq / BQ, h, b), 128, 0, st>>>(w.qf, (const uint32_t*)w.qs, w.qg, w.kf, w.ks, w.kg, w.vf, w.vs, w.vg,
                                                          (bf16*)o, h, hk, lq, lk, plq, plk, o_bs, o_rs, o_hs,
                                                          scale * 1.4426950408889634f);
    return cudaGetLastError() == cudaSuccess ? 0 : -401;
#else
    // Not reached: a GPU this was built without the kernels for fails gpu_fp4_attn_supported above.
    return -402;
#endif
}

// Attention of q over k and v in FP4, as gpu_int8_attn takes them: q/k/v/o bf16 [b, seq, heads, 128] with element
// strides (batch, row, head), hk dividing h; k and v's batch stride may be 0. Rows and heads start on 16 bytes.
GPU_API int gpu_fp4_attn(const void* q, const void* k, const void* v, void* o, void* ws, int b, int lq, int lk, int h, int hk,
                         int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs,
                         int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale, void* stream) {
    return gpu_fp4_attn_norm_rope(q, k, v, o, ws, b, lq, lk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs,
                                  o_rs, o_hs, scale, nullptr, nullptr, 0.f, nullptr, stream);
}
