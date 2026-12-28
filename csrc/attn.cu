// FlashAttention-2 forward (bf16, head dim 128, 64 or 256, no dropout/mask) wrapped behind a C ABI.
// Only the kernel variants this pipeline needs are instantiated. Below sm_80 (an RTX 20-series) FlashAttention-2 has
// no kernels: sm_75 runs tiled attention in fp16 on its tensor cores (gpu_tiled), older GPUs exact attention in f32
// (gpu_exact); both leave out the lse the same way.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// Exact attention in f32 for GPUs below sm_75, which have no tensor cores: one block takes 64 query rows of one (batch, head) through the keys KCH at a
// time with an online softmax. D / 64 threads share a row, one to each 64 of its channels: each sums its channels'
// products into the scores, the row's threads add theirs with shuffles, and each keeps its own channels of the output.
// lse is FlashAttention's: the natural log-sum-exp of the scaled scores, [b, h, sq].
// ---------------------------------------------------------------------------------------------
namespace gpu_exact {

constexpr int EX_Q = 64;                                            // query rows a block takes
// keys a tile takes, so that k (bf16, transposed) and v (f32) fit in 48 KB with any head width
template <int D> constexpr int ex_keys() { return D == 64 ? 64 : D == 128 ? 32 : 16; }
template <int D> constexpr int ex_pitch() { return ex_keys<D>() + 8; }   // 16-byte aligned rows

template <int D>
__global__ void __launch_bounds__(EX_Q * (D / 64)) attn_exact_kernel(
    const bf16* q, const bf16* k, const bf16* v, bf16* o, float* lse, int sq, int sk, int h, int hk, int64_t q_bs,
    int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs, int64_t v_rs, int64_t v_hs,
    int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale) {
    constexpr int KCH = ex_keys<D>(), PITCH = ex_pitch<D>(), TPR = D / 64, THREADS = EX_Q * TPR;
    __shared__ bf16 ks[D][PITCH];     // k transposed: [channel][key]
    __shared__ float vs[KCH][D];
    const int tid = threadIdx.x, row = tid / TPR, c0 = (tid % TPR) * 64;
    const int q0 = blockIdx.x * EX_Q, hq = blockIdx.y, bi = blockIdx.z, kh = hq / (h / hk);
    const int qr = q0 + row;
    const bool live = qr < sq;
    float qv[64], acc[64] = {}, sp[KCH];
    if (live) {
        const bf16* qp = q + bi * q_bs + (int64_t)qr * q_rs + hq * q_hs + c0;
        for (int c = 0; c < 64; ++c) qv[c] = __bfloat162float(qp[c]);
    } else {
        for (int c = 0; c < 64; ++c) qv[c] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int k0 = 0; k0 < sk; k0 += KCH) {
        __syncthreads();  // the previous tile's v is read
        // consecutive threads take consecutive channels of a key
        for (int i = tid; i < KCH * D; i += THREADS) {
            const int j = i / D, c = i % D;
            const int64_t kr = k0 + j;
            ks[c][j] = kr < sk ? k[bi * k_bs + kr * k_rs + kh * k_hs + c] : bf16(0.f);
        }
        __syncthreads();
        for (int j = 0; j < KCH; ++j) sp[j] = 0.f;
        for (int c = 0; c < 64; ++c) {
            const float qc = qv[c];
            const bf16* kr = ks[c0 + c];
            for (int j = 0; j < KCH; ++j) sp[j] += qc * __bfloat162float(kr[j]);
        }
        for (int w = 1; w < TPR; w <<= 1)
            for (int j = 0; j < KCH; ++j) sp[j] += __shfl_xor_sync(0xffffffffu, sp[j], w);
        float mx = -INFINITY;
        for (int j = 0; j < KCH; ++j) {
            sp[j] = k0 + j < sk ? sp[j] * scale : -INFINITY;
            mx = fmaxf(mx, sp[j]);
        }
        const float nm = fmaxf(m, mx);
        const float corr = m == -INFINITY ? 0.f : __expf(m - nm);
        float sum = 0.f;
        for (int j = 0; j < KCH; ++j) {
            const float p = __expf(sp[j] - nm);
            sp[j] = p;
            sum += p;
        }
        l = l * corr + sum;
        m = nm;
        for (int c = 0; c < 64; ++c) acc[c] *= corr;
        __syncthreads();  // k is read
        for (int i = tid; i < KCH * D; i += THREADS) {
            const int j = i / D, c = i % D;
            const int64_t kr = k0 + j;
            vs[j][c] = kr < sk ? __bfloat162float(v[bi * v_bs + kr * v_rs + kh * v_hs + c]) : 0.f;
        }
        __syncthreads();
        for (int j = 0; j < KCH; ++j) {
            const float p = sp[j];
            if (p == 0.f) continue;
            const float* vr = vs[j] + c0;
            for (int c = 0; c < 64; ++c) acc[c] += p * vr[c];
        }
    }
    if (!live) return;
    bf16* op = o + bi * o_bs + (int64_t)qr * o_rs + hq * o_hs + c0;
    for (int c = 0; c < 64; ++c) op[c] = __float2bfloat16_rn(acc[c] / l);
    if (lse && tid % TPR == 0) lse[((int64_t)bi * h + hq) * sq + qr] = m + logf(l);
}

}  // namespace gpu_exact
using namespace gpu_exact;

static int exact_attn(const void* q, const void* k, const void* v, void* o, float* lse, int b, int sq, int sk, int h, int hk,
                      int d, int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs,
                      int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale, cudaStream_t st) {
    dim3 grid((sq + EX_Q - 1) / EX_Q, h, b);
#define EXACT(D) attn_exact_kernel<D><<<grid, EX_Q * (D / 64), 0, st>>>(     (const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)o, lse, sq, sk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale)
    if (d == 64) { EXACT(64); }
    else if (d == 256) { EXACT(256); }
    else { EXACT(128); }
#undef EXACT
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Tiled attention in fp16 on the tensor cores, for sm_75: Turing has them, but without the bf16 multiply and cp.async
// FlashAttention-2 is written for. A block takes BM query rows of one (batch, head) through the keys BN at a time, a
// warp to 16 rows, with FlashAttention's online softmax in f32. The tiles are as large as the 64 KB of shared memory and
// a thread's registers hold, which leaves a block alone on its SM, so each tile's k and v are read from memory into
// registers while the tile before is computed. On an RTX 2060 that reaches 10 TFLOPS at head dim 128 (4096 x 4096, 24
// heads), of 12.7: smaller tiles were 2 to 3 times slower, and reading k and v after the sync twice as slow. q, k and v are rounded to fp16 as they are read (bf16
// is exact in fp16 within its range), and P is rounded to fp16 before it multiplies v, so the result meets the exact
// attention above in all but its last digits. Head dim 64 or 128; 256 takes two passes of 128 output channels, as many
// as a thread's accumulators hold. Shared memory: q [BM, KD] (k [BN, KD] overlays it), and v transposed [VD, BN]; the
// pitches keep the fragment loads conflict-free.
// ---------------------------------------------------------------------------------------------
namespace gpu_tiled {

template <int KD, int BM, int BN>
struct Tiled {
    static constexpr int VD = KD == 256 ? 128 : KD;
    static constexpr int WARPS = BM / 16, THREADS = WARPS * 32, NT = BN / 8;   // NT: 8-key columns of the score tile
    static constexpr int QP = KD + 16, KP = KD + 16, VP = BN + 8;
    static constexpr int V_OFFSET = BM == 128 ? BN * KP : (BM * QP > BN * KP ? BM * QP : BN * KP);
    // The 128-row tiles read Q straight into registers. Smaller tiles reuse Q's space for K.
    static constexpr int SMEM = (V_OFFSET + VD * VP) * 2;
};

// D += A * B on the tensor cores: a 16x8 tile of f32, A 16x8 and B 8x8 in fp16, each a thread's fragments. Turing's
// fp16 multiply is 8 wide (the 16-wide one needs sm_80).
__device__ __forceinline__ void mma1688(float* d, const uint* a, uint b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
#else
    for (int i = 0; i < 4; ++i) d[i] += (float)a[i & 1] * (float)b;
#endif
}

// two bf16 as one fp16 pair
__device__ __forceinline__ uint bf2_to_h2(uint x) {
    const __nv_bfloat162 b = *(const __nv_bfloat162*)&x;
    const __half2 h = __floats2half2_rn(__bfloat162float(b.x), __bfloat162float(b.y));
    return *(const uint*)&h;
}

// 8 bf16 at p as 4 fp16 pairs, in one load where the 8-element runs are 16-byte aligned
template <bool Vec>
__device__ __forceinline__ void load8(const bf16* p, uint* h) {
    if (Vec) {
        const uint4 x = *(const uint4*)p;
        h[0] = bf2_to_h2(x.x); h[1] = bf2_to_h2(x.y); h[2] = bf2_to_h2(x.z); h[3] = bf2_to_h2(x.w);
    } else {
        __half2 h2[4];
        for (int j = 0; j < 4; ++j) h2[j] = __floats2half2_rn(__bfloat162float(p[2 * j]), __bfloat162float(p[2 * j + 1]));
        memcpy(h, h2, 16);
    }
}

__device__ __forceinline__ void load8_any(bool vec, const bf16* p, uint* h) {
    if (vec) load8<true>(p, h); else load8<false>(p, h);
}

// whether load8 may take its one-load form for a row of stride rs from p
__device__ __forceinline__ bool vec8(const bf16* p, int64_t rs) { return (uintptr_t)p % 16 == 0 && rs % 8 == 0; }

// q, k, v: bf16 [b, seq, heads, d] with channels contiguous; o the same; lse as the exact attention's. vc0: the first of
// the VD output channels.
template <int KD, int BM, int BN>
__global__ void __launch_bounds__(Tiled<KD, BM, BN>::THREADS) attn_tiled_kernel(
    const bf16* q, const bf16* k, const bf16* v, bf16* o, float* lse, int sq, int sk, int h, int hk, int64_t q_bs, int64_t q_rs,
    int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs, int64_t v_rs, int64_t v_hs, int64_t o_bs,
    int64_t o_rs, int64_t o_hs, float scale, int vc0) {
    using T = Tiled<KD, BM, BN>;
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BN <= 64, "");
    constexpr int THREADS = T::THREADS, QP = T::QP, KP = T::KP, VP = T::VP, NT = T::NT, VD = T::VD;
    extern __shared__ half smem[];
    half* qs = smem;                                  // query rows, fp16
    half* ks = smem;                                  // keys, fp16, over q once it is read
    half* vs = smem + T::V_OFFSET;   // v transposed: [channel][key]
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, qw = (tid >> 5) * 16 + g;
    const int q0 = blockIdx.x * BM, hq = blockIdx.y, bi = blockIdx.z, kh = hq / (h / hk);
    const bf16* qp = q + bi * q_bs + hq * q_hs;
    const bf16* kp = k + bi * k_bs + kh * k_hs;
    const bf16* vp = v + bi * v_bs + kh * v_hs + vc0;
    const bool qv = vec8(qp, q_rs), kv = vec8(kp, k_rs), vv = vec8(vp, v_rs);

    uint qa[KD / 8][2];                               // q's A fragments, read once
    if constexpr (BM == 128) {
        // Each lane needs just two adjacent channels per fragment. Avoid staging the
        // whole query tile (64 KiB at KD=256) so eight warps can share each K/V tile.
        for (int kk = 0; kk < KD / 8; ++kk) {
            for (int j = 0; j < 2; ++j) {
                const int row = q0 + qw + 8 * j;
                uint z = 0;
                if (row < sq) memcpy(&z, qp + (int64_t)row * q_rs + kk * 8 + t * 2, sizeof(z));
                qa[kk][j] = bf2_to_h2(z);
            }
        }
    } else {
        for (int i = tid; i < BM * (KD / 8); i += THREADS) {
            const int r = i / (KD / 8), c = (i % (KD / 8)) * 8;
            uint x[4];
            if (q0 + r < sq) load8_any(qv, qp + (int64_t)(q0 + r) * q_rs + c, x);
            else x[0] = x[1] = x[2] = x[3] = 0;
            *(uint4*)(qs + r * QP + c) = *(const uint4*)x;
        }
        __syncthreads();
        for (int kk = 0; kk < KD / 8; ++kk) {
            qa[kk][0] = *(const uint*)(qs + qw * QP + kk * 8 + t * 2);
            qa[kk][1] = *(const uint*)(qs + (qw + 8) * QP + kk * 8 + t * 2);
        }
    }

    // Each tile's k is read from memory while the tile before it is computed, into these registers: the block is
    // alone on its SM (the tile fills its shared memory), so nothing else covers the reads' latency.
    constexpr int KCH = BN * (KD / 8) / THREADS;      // k chunks of 8 a thread reads
    constexpr int VCH = VD * BN / 8 / THREADS;       // v chunks of 8 a thread reads
    static_assert(KCH * THREADS * 8 == BN * KD && VCH * THREADS * 8 == BN * VD);
    uint4 kpf[KCH], vpf[VCH];
    auto read_v = [&](int base) {
        for (int i = 0; i < VCH; ++i) {
            const int idx = tid + i * THREADS, c = (idx / BN) * 8, r = idx % BN;
            vpf[i] = vv && base + r < sk ? *(const uint4*)(vp + (int64_t)(base + r) * v_rs + c) : make_uint4(0, 0, 0, 0);
        }
    };
    auto read_k = [&](int base) {
        for (int i = 0; i < KCH; ++i) {
            const int idx = tid + i * THREADS, r = idx / (KD / 8), c = (idx % (KD / 8)) * 8;
            kpf[i] = kv && base + r < sk ? *(const uint4*)(kp + (int64_t)(base + r) * k_rs + c) : make_uint4(0, 0, 0, 0);
        }
    };
    read_k(0);
    read_v(0);

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};  // the softmax state of rows qw and qw + 8
    float acc[VD / 8][4] = {};
    for (int k0 = 0; k0 < sk; k0 += BN) {
        __syncthreads();  // the previous tile's k and v are read
        for (int i = 0; i < KCH; ++i) {
            const int idx = tid + i * THREADS, r = idx / (KD / 8), c = (idx % (KD / 8)) * 8;
            uint x[4];
            if (kv) {
                const uint4 z = kpf[i];
                x[0] = bf2_to_h2(z.x); x[1] = bf2_to_h2(z.y); x[2] = bf2_to_h2(z.z); x[3] = bf2_to_h2(z.w);
            } else if (k0 + r < sk) load8<false>(kp + (int64_t)(k0 + r) * k_rs + c, x);
            else x[0] = x[1] = x[2] = x[3] = 0;
            *(uint4*)(ks + r * KP + c) = *(const uint4*)x;
        }
        for (int i = 0; i < VCH; ++i) {
            const int idx = tid + i * THREADS, c = (idx / BN) * 8, r = idx % BN;   // 8 channels of one key
            uint x[4];
            if (vv) {
                const uint4 z = vpf[i];
                x[0] = bf2_to_h2(z.x); x[1] = bf2_to_h2(z.y); x[2] = bf2_to_h2(z.z); x[3] = bf2_to_h2(z.w);
            } else if (k0 + r < sk) load8<false>(vp + (int64_t)(k0 + r) * v_rs + c, x);
            else x[0] = x[1] = x[2] = x[3] = 0;
            half* xh = (half*)x;
            for (int j = 0; j < 8; ++j) vs[(c + j) * VP + r] = xh[j];
        }
        __syncthreads();
        if (k0 + BN < sk) { read_k(k0 + BN); read_v(k0 + BN); }

        // scores: each thread holds, for the 8 keys of NT columns, its two of each: rows qw (s0, s1) and qw + 8 (s2, s3)
        float s[NT][4] = {};
        for (int kk = 0; kk < KD / 8; ++kk)
            for (int n = 0; n < NT; ++n)
                mma1688(s[n], qa[kk], *(const uint*)(ks + (n * 8 + g) * KP + kk * 8 + t * 2));

        float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {};
        for (int n = 0; n < NT; ++n) {
            const int j0 = k0 + n * 8 + t * 2;
            s[n][0] = j0 < sk ? s[n][0] * scale : -INFINITY;
            s[n][1] = j0 + 1 < sk ? s[n][1] * scale : -INFINITY;
            s[n][2] = j0 < sk ? s[n][2] * scale : -INFINITY;
            s[n][3] = j0 + 1 < sk ? s[n][3] * scale : -INFINITY;
            mx[0] = fmaxf(mx[0], fmaxf(s[n][0], s[n][1]));
            mx[1] = fmaxf(mx[1], fmaxf(s[n][2], s[n][3]));
        }
        // a row's 4 threads add theirs: the other three are lanes 1, 2 and 3 away
        for (int i = 0; i < 2; ++i) {
            const float x1 = __shfl_xor_sync(0xffffffffu, mx[i], 1), x2 = __shfl_xor_sync(0xffffffffu, mx[i], 2), x3 = __shfl_xor_sync(0xffffffffu, mx[i], 3);
            mx[i] = fmaxf(mx[i], fmaxf(x1, fmaxf(x2, x3)));
        }
        float corr[2];
        for (int i = 0; i < 2; ++i) {
            corr[i] = m[i] == -INFINITY ? 0.f : __expf(m[i] - fmaxf(m[i], mx[i]));
            m[i] = fmaxf(m[i], mx[i]);
        }
        for (int n = 0; n < NT; ++n)
            for (int i = 0; i < 4; ++i) {
                const int r = i >> 1;
                const float p = s[n][i] == -INFINITY ? 0.f : __expf(s[n][i] - m[r]);
                s[n][i] = p;
                sum[r] += p;
            }
        for (int i = 0; i < 2; ++i) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1) + __shfl_xor_sync(0xffffffffu, sum[i], 2) + __shfl_xor_sync(0xffffffffu, sum[i], 3);
            l[i] = l[i] * corr[i] + sum[i];
        }
        for (int n = 0; n < VD / 8; ++n) {
            acc[n][0] *= corr[0]; acc[n][1] *= corr[0];
            acc[n][2] *= corr[1]; acc[n][3] *= corr[1];
        }
        // o += P * v: the P fragments are the score fragments, keys for k
        for (int kk = 0; kk < BN / 8; ++kk) {
            uint a[2];
            const __half2 p0 = __floats2half2_rn(s[kk][0], s[kk][1]), p1 = __floats2half2_rn(s[kk][2], s[kk][3]);
            a[0] = *(const uint*)&p0; a[1] = *(const uint*)&p1;
            for (int n = 0; n < VD / 8; ++n) mma1688(acc[n], a, *(const uint*)(vs + (n * 8 + g) * VP + kk * 8 + t * 2));
        }
    }
    if (q0 + qw >= sq) return;
    bf16* o0 = o + bi * o_bs + (int64_t)(q0 + qw) * o_rs + hq * o_hs + vc0;
    bf16* o1 = o + bi * o_bs + (int64_t)(q0 + qw + 8) * o_rs + hq * o_hs + vc0;
    const bool r1 = q0 + qw + 8 < sq;
    for (int n = 0; n < VD / 8; ++n) {
        // a thread holds channels t * 2 and t * 2 + 1 of each 8 of its two rows
        o0[n * 8 + t * 2] = __float2bfloat16_rn(acc[n][0] / l[0]);
        o0[n * 8 + t * 2 + 1] = __float2bfloat16_rn(acc[n][1] / l[0]);
        if (r1) {
            o1[n * 8 + t * 2] = __float2bfloat16_rn(acc[n][2] / l[1]);
            o1[n * 8 + t * 2 + 1] = __float2bfloat16_rn(acc[n][3] / l[1]);
        }
    }
    if (vc0 == 0 && t == 0) {
        lse[((int64_t)bi * h + hq) * sq + q0 + qw] = m[0] + logf(l[0]);
        if (r1) lse[((int64_t)bi * h + hq) * sq + q0 + qw + 8] = m[1] + logf(l[1]);
    }
}

}  // namespace gpu_tiled
using namespace gpu_tiled;

// gpu_tiled_attn_d on one head width KD and tile BM x BN; d 256 is two launches, the second on output channels 128..255
template <int KD, int BM, int BN>
static int tiled_attn(const void* q, const void* k, const void* v, void* o, float* lse, int b, int sq, int sk, int h, int hk,
                      int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs,
                      int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale, int vc0, cudaStream_t st) {
    using T = Tiled<KD, BM, BN>;
    static_assert(T::SMEM <= 64 * 1024, "Turing's 64 KB of shared memory");
    dim3 grid((sq + BM - 1) / BM, h, b);
    auto kernel = attn_tiled_kernel<KD, BM, BN>;
    static bool configured = false;
    if (!configured) {
        if (T::SMEM > 48 * 1024) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
        configured = true;
    }
    kernel<<<grid, T::THREADS, T::SMEM, st>>>((const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)o, lse, sq, sk, h, hk, q_bs, q_rs,
                                              q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, vc0);
    return (int)cudaGetLastError();
}

// The tiles: (query rows, keys) a block takes, by head width
#define T64_BM 64
#define T64_BN 64
#define T128_BM 128
#define T128_BN 64
#define T256_BM 128
#define T256_BN 32

// gpu_flash_attn_d on the tensor cores of sm_75 (the others refuse: -402); variant is not theirs and is ignored.
GPU_API int gpu_tiled_attn_d(const void* q, const void* k, const void* v, void* o, float* lse, int b, int sq, int sk, int h, int hk,
                             int d, int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs, int64_t k_hs, int64_t v_bs,
                             int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs, int64_t o_hs, float scale, void* stream) {
    if (h % hk != 0) return -1;
    if (d != 128 && d != 64 && d != 256) return -2;
    if (sk <= 0) return -3;
    if (device_cc() < 75) return -402;
    cudaStream_t st = (cudaStream_t)stream;
    if (d == 64) return tiled_attn<64, T64_BM, T64_BN>(q, k, v, o, lse, b, sq, sk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, 0, st);
    if (d == 128) return tiled_attn<128, T128_BM, T128_BN>(q, k, v, o, lse, b, sq, sk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, 0, st);
    const int r = tiled_attn<256, T256_BM, T256_BN>(q, k, v, o, lse, b, sq, sk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, 0, st);
    return r ? r : tiled_attn<256, T256_BM, T256_BN>(q, k, v, o, lse, b, sq, sk, h, hk, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, 128, st);
}

// FlashAttention-2, whose kernels need sm_80 (HAS_SM80 in common.cuh).
#if HAS_SM80
#include "namespace_config.h"
#include "flash_fwd_launch_template.h"

using namespace FLASH_NAMESPACE;

namespace gpu_fa {

template <typename Traits, bool EvenMN>
void launch_variant(Flash_fwd_params& params, cudaStream_t stream) {
    constexpr size_t smem = Traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    // <Traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>
    auto kernel = &flash_fwd_kernel<Traits, false, false, false, false, EvenMN, true, false, false>;
    static bool configured = false;
    if (!configured) {
        if (smem >= 48 * 1024) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        configured = true;
    }
    kernel<<<grid, Traits::kNThreads, smem, stream>>>(params);
}

template <typename Traits>
void launch_traits(Flash_fwd_params& params, cudaStream_t stream) {
    const bool even = params.seqlen_k % Traits::kBlockN == 0 && params.seqlen_q % Traits::kBlockM == 0;
    if (even) launch_variant<Traits, true>(params, stream);
    else launch_variant<Traits, false>(params, stream);
}

using TraitsA = Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::bfloat16_t>;
using TraitsB = Flash_fwd_kernel_traits<128, 128, 32, 4, false, false, cutlass::bfloat16_t>;
// head dim 64, the tiles FlashAttention's own launcher picks for it
using Traits64 = Flash_fwd_kernel_traits<64, 128, 128, 4, false, false, cutlass::bfloat16_t>;
// head dim 256 (Ideogram 4.6): FlashAttention's sm86 tiles, 96 KB of shared memory
using Traits256 = Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::bfloat16_t>;

int round_up(int x, int m) { return (x + m - 1) / m * m; }

}  // namespace gpu_fa
using namespace gpu_fa;

#endif  // HAS_SM80

// q/k/v/o: bf16, layout [b, seq, heads, d] with arbitrary batch/row/head strides (elements), d 128, 64 or 256.
// lse: float scratch [b, h, seqlen_q]. variant 0: 128x64 tiles, 1: 128x32 tiles (head dim 128 only).
GPU_API int gpu_flash_attn_d(const void* q, const void* k, const void* v, void* o, float* lse, int b, int sq, int sk,
                               int h, int hk, int d, int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs,
                               int64_t k_hs, int64_t v_bs, int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs,
                               int64_t o_hs, float scale, int variant, void* stream) {
    if (h % hk != 0) return -1;
    if (d != 128 && d != 64 && d != 256) return -2;
    // sm_75: the tensor cores in fp16
    if (device_cc() >= 75 && device_cc() < 80) return gpu_tiled_attn_d(q, k, v, o, lse, b, sq, sk, h, hk, d, q_bs, q_rs, q_hs, k_bs, k_rs,
                                                                      k_hs, v_bs, v_rs, v_hs, o_bs, o_rs, o_hs, scale, stream);
#if HAS_SM80
    // FlashAttention-2's kernels need sm_80 (cp.async, bf16 matrix multiply); older GPUs than sm_75 run the exact
    // attention below, as does every GPU of a build without them.
    if (device_cc() >= 80) {
        Flash_fwd_params p;
        memset(&p, 0, sizeof(p));
        p.is_bf16 = true;
        p.q_ptr = const_cast<void*>(q);
        p.k_ptr = const_cast<void*>(k);
        p.v_ptr = const_cast<void*>(v);
        p.o_ptr = o;
        p.q_batch_stride = q_bs; p.q_row_stride = q_rs; p.q_head_stride = q_hs;
        p.k_batch_stride = k_bs; p.k_row_stride = k_rs; p.k_head_stride = k_hs;
        p.v_batch_stride = v_bs; p.v_row_stride = v_rs; p.v_head_stride = v_hs;
        p.o_batch_stride = o_bs; p.o_row_stride = o_rs; p.o_head_stride = o_hs;
        p.h = h;
        p.h_k = hk;
        p.h_h_k_ratio = h / hk;
        p.softmax_lse_ptr = lse;
        p.b = b;
        p.seqlen_q = sq;
        p.seqlen_k = sk;
        p.d = d;
        p.d_rounded = d;
        p.seqlen_q_rounded = round_up(sq, 128);
        p.seqlen_k_rounded = round_up(sk, 128);
        p.scale_softmax = scale;
        p.scale_softmax_log2 = scale * 1.4426950408889634f;
        p.p_dropout = 1.f;
        p.p_dropout_in_uint8_t = 255;
        p.rp_dropout = 1.f;
        p.scale_softmax_rp_dropout = scale;
        p.window_size_left = -1;
        p.window_size_right = -1;
        p.softcap = 0.f;
        p.is_causal = false;
        p.is_seqlens_k_cumulative = true;
        p.num_splits = 1;
        cudaStream_t st = (cudaStream_t)stream;
        if (d == 64) launch_traits<Traits64>(p, st);
        else if (d == 256) launch_traits<Traits256>(p, st);
        else if (variant == 1) launch_traits<TraitsB>(p, st);
        else launch_traits<TraitsA>(p, st);
        KCHECK();
        return 0;
    }
#endif
    return exact_attn(q, k, v, o, lse, b, sq, sk, h, hk, d, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs,
                          o_hs, scale, (cudaStream_t)stream);
}

GPU_API int gpu_flash_attn(const void* q, const void* k, const void* v, void* o, float* lse, int b, int sq, int sk,
                             int h, int hk, int64_t q_bs, int64_t q_rs, int64_t q_hs, int64_t k_bs, int64_t k_rs,
                             int64_t k_hs, int64_t v_bs, int64_t v_rs, int64_t v_hs, int64_t o_bs, int64_t o_rs,
                             int64_t o_hs, float scale, int variant, void* stream) {
    return gpu_flash_attn_d(q, k, v, o, lse, b, sq, sk, h, hk, 128, q_bs, q_rs, q_hs, k_bs, k_rs, k_hs, v_bs, v_rs, v_hs, o_bs, o_rs,
                            o_hs, scale, variant, stream);
}
