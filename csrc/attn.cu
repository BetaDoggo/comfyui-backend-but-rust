// FlashAttention-2 forward (bf16, head dim 128, 64 or 256, no dropout/mask) wrapped behind a C ABI.
// Only the kernel variants this pipeline needs are instantiated. Below sm_80 (an RTX 20-series) FlashAttention-2 has
// no kernels, and the same calls run exact attention in f32 (gpu_exact), which leaves out the lse the same way.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// Exact attention in f32 for below sm_80: one block takes 64 query rows of one (batch, head) through the keys KCH at a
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

// gpu_flash_attn_d on a GPU below sm_80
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
#if HAS_SM80
    // FlashAttention-2's kernels need sm_80 (cp.async, bf16 matrix multiply); the others run the exact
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
