/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified by comfy-rust: Spark-H3's patch (github.com/zechengtang/Spark-H3, comfyui/patches/comfy-kitchen-
 * spark-v0.2.39.patch at 916ee61) applied, then the video may follow `video_start` prefix rows on input and the
 * summaries read K/V with a row stride.
 *
 * Spark-H3's global virtual-query reweighting.  Each key block is summarized
 * around the mean target-video query (AK, AV, log-mass).  Unrouted blocks are
 * then accumulated for every real query row into the same online-softmax
 * carrier consumed by Sol's exact INT8 kernel.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

namespace {
using namespace sol;
constexpr int HD = HEAD_DIM, BLK = BLOCK;

__device__ __forceinline__ float anchor_to_f32(float x) { return x; }
__device__ __forceinline__ float anchor_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
__device__ __forceinline__ void store_anchor(float* out, float x) { *out = x; }
__device__ __forceinline__ void store_anchor(__nv_bfloat16* out, float x) {
    *out = __float2bfloat16(x);
}

__device__ __forceinline__ int source_token(
    int t, const void* __restrict__ permutation, int index64,
    int video_tokens, int bh, int video_start = 0) {
    int s = t;
    if (permutation && t < video_tokens) {
        const int64_t off = (int64_t)bh * video_tokens + t;
        s = index64 ? (int)((const int64_t*)permutation)[off]
                    : ((const int32_t*)permutation)[off];
    }
    // comfy-rust: the video's rows can follow `video_start` prefix rows, which then come after the video in the
    // packed order, as sol_exact's output scatter places them
    if (video_start) {
        if (s < video_tokens) s += video_start;
        else if (s < video_tokens + video_start) s -= video_tokens;
    }
    return s;
}

template <typename A>
__global__ void spark_anchor_from_blocks_kernel(
    const float* __restrict__ qmean, A* __restrict__ anchor,
    int video_tokens, int NPAD) {
    const int bh = blockIdx.x, d = threadIdx.x;
    float sum = 0.f;
    const int blocks = (video_tokens + BLK - 1) / BLK;
    for (int qb = 0; qb < blocks; ++qb) {
        const int len = min(BLK, video_tokens - qb * BLK);
        sum = fmaf(qmean[((int64_t)bh * NPAD + qb) * HD + d], (float)len, sum);
    }
    store_anchor(anchor + (int64_t)bh * HD + d, sum / (float)video_tokens);
}

template <typename E, typename A>
__global__ void spark_anchor_kernel(const E* __restrict__ q,
                                    A* __restrict__ anchor,
                                    int T, int H, int video_tokens) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, d = threadIdx.x;
    float sum = 0.f;
    for (int t = 0; t < video_tokens; ++t)
        sum += to_f32(q[((int64_t)b * T + t) * H * HD + h * HD + d]);
    store_anchor(anchor + (int64_t)bh * HD + d, sum / (float)video_tokens);
}

template <typename E, typename A>
__global__ void spark_summary_kernel(
    const E* __restrict__ k, const E* __restrict__ v,
    const A* __restrict__ anchor,
    __nv_bfloat16* __restrict__ ak, __nv_bfloat16* __restrict__ av,
    float* __restrict__ lm, int T, int H, int NTB, float scale_log2,
    const void* __restrict__ permutation, int index64, int video_tokens) {
    __shared__ float scores[BLK];
    __shared__ float reduce[HD];
    __shared__ float smax, sden;
    const int kb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = kb * BLK, len = min(BLK, T - t0);
    const A* a = anchor + (int64_t)bh * HD;

    for (int i = warp; i < len; i += 4) {
        float dot = 0.f;
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const E* row = k + ((int64_t)b * T + src_t) * H * HD + h * HD;
        #pragma unroll
        for (int d = lane; d < HD; d += 32)
            dot = fmaf(anchor_to_f32(a[d]), to_f32(row[d]), dot);
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) scores[i] = dot * scale_log2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = NEG;
        for (int i = 0; i < len; ++i) m = fmaxf(m, scores[i]);
        float den = 0.f;
        // The weight depends only on the block row, not on the output
        // channel.  Materialize it once here: the old channel loop below
        // recomputed the same 64 exp2 values independently in all 128
        // threads (8192 exp2 calls per block).
        for (int i = 0; i < len; ++i) {
            const float w = exp2f(scores[i] - m);
            scores[i] = w;
            den += w;
        }
        smax = m;
        sden = den;
    }
    __syncthreads();

    const int d = threadIdx.x;
    float sk = 0.f, sv = 0.f;
    for (int i = 0; i < len; ++i) {
        const float w = scores[i];
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const int64_t off = ((int64_t)b * T + src_t) * H * HD + h * HD + d;
        sk = fmaf(w, to_f32(k[off]), sk);
        sv = fmaf(w, to_f32(v[off]), sv);
    }
    sk /= sden;
    sv /= sden;
    const int64_t out = ((int64_t)bh * NTB + kb) * HD + d;
    ak[out] = __float2bfloat16(sk);
    av[out] = __float2bfloat16(sv);
    reduce[d] = anchor_to_f32(a[d]) * sk;
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] += reduce[d + width];
        __syncthreads();
    }
    if (d == 0)
        lm[(int64_t)bh * NTB + kb] =
            smax + log2f(sden) - reduce[0] * scale_log2;
}

template <typename E>
__global__ void spark_tail_kernel(
    const E* __restrict__ q, const uint32_t* __restrict__ bits,
    const __nv_bfloat16* __restrict__ ak,
    const __nv_bfloat16* __restrict__ av,
    const float* __restrict__ lm, const float* __restrict__ vsc,
    __nv_bfloat16* __restrict__ row_o, float* __restrict__ row_m,
    float* __restrict__ row_l,
    int T, int H, int NQ, int NTB, float scale_log2) {
    const int qb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (NTB + 31) >> 5;
    const uint32_t* my_bits = bits + ((int64_t)bh * NQ + qb) * W;
    const int d0 = lane * 4;

    for (int ri = warp; ri < BLK; ri += 4) {
        const int t = qb * BLK + ri;
        if (t >= T) continue;
        const E* qrow = q + ((int64_t)b * T + t) * H * HD + h * HD;
        float qv[4], oval[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) qv[j] = to_f32(qrow[d0 + j]);
        float m = NEG, l = 0.f;
        for (int kb = 0; kb < NTB; ++kb) {
            if (!(my_bits[kb >> 5] & (1u << (kb & 31)))) continue;
            const int64_t base = ((int64_t)bh * NTB + kb) * HD;
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                dot = fmaf(qv[j], __bfloat162float(ak[base + d0 + j]), dot);
            #pragma unroll
            for (int off = 16; off; off >>= 1)
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale_log2 +
                                lm[(int64_t)bh * NTB + kb];
            const float mn = fmaxf(m, score);
            const float alpha = m <= NEG ? 0.f : exp2f(m - mn);
            const float beta = exp2f(score - mn);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                oval[j] = oval[j] * alpha + beta * __bfloat162float(av[base + d0 + j]);
            l = l * alpha + beta;
            m = mn;
        }
        const int64_t out = ((int64_t)b * T + t) * H * HD + h * HD + d0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float scaled = l > 0.f ? oval[j] * (255.f / vsc[(int64_t)bh * HD + d0 + j]) : 0.f;
            row_o[out + j] = __float2bfloat16(scaled);
        }
        if (lane == 0) {
            const int64_t s = ((int64_t)b * T + t) * H + h;
            row_m[s] = m;
            row_l[s] = l * 255.f;
        }
    }
}

template <typename E>
void launch_typed(const void* q, const void* k, const void* v,
                  const void* bits, const void* vsc,
                  void* anchor, void* ak, void* av, void* lm,
                  void* row_o, void* row_m, void* row_l,
                  int B, int T, int H, int video_tokens, int NQ, int NTB,
                  float scale_log2, cudaStream_t stream) {
    spark_anchor_kernel<E, float><<<B * H, HD, 0, stream>>>(
        (const E*)q, (float*)anchor, T, H, video_tokens);
    spark_summary_kernel<E, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
        (const E*)k, (const E*)v, (const float*)anchor,
        (__nv_bfloat16*)ak, (__nv_bfloat16*)av, (float*)lm,
        T, H, NTB, scale_log2, nullptr, 0, 0);
    spark_tail_kernel<E><<<dim3(NQ, B * H), 128, 0, stream>>>(
        (const E*)q, (const uint32_t*)bits, (const __nv_bfloat16*)ak,
        (const __nv_bfloat16*)av, (const float*)lm, (const float*)vsc,
        (__nv_bfloat16*)row_o, (float*)row_m, (float*)row_l,
        T, H, NQ, NTB, scale_log2);
}

__global__ void spark_quant_summary_kernel(
    const __nv_bfloat16* __restrict__ ak,
    const __nv_bfloat16* __restrict__ av,
    const float* __restrict__ lm, const float* __restrict__ kmean,
    const float* __restrict__ vsc,
    int8_t* __restrict__ rki, float2* __restrict__ rksb,
    int8_t* __restrict__ rv, int NTB, int RTP) {
    __shared__ float sred[HD];
    const int kb = blockIdx.x, bh = blockIdx.y, d = threadIdx.x;
    const int64_t src = ((int64_t)bh * NTB + kb) * HD + d;
    const float x = __bfloat162float(ak[src]) - kmean[(int64_t)bh * HD + d];
    sred[d] = fabsf(x);
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) sred[d] = fmaxf(sred[d], sred[d + width]);
        __syncthreads();
    }
    const float kscale = fmaxf(sred[0] / 127.f, 1e-8f);
    const int physical = (kb / BLK) * BLK + perm_key_inv(kb % BLK);
    rki[((int64_t)bh * RTP + physical) * HD + perm_d(d)] = q8(x, 1.f / kscale);
    const int vpos = (kb / BLK) * BLK + perm_d(kb % BLK);
    rv[((int64_t)bh * HD + d) * RTP + vpos] =
        q8(__bfloat162float(av[src]), 1.f / vsc[(int64_t)bh * HD + d]);
    if (d == 0)
        rksb[(int64_t)bh * RTP + physical] =
            make_float2(kscale, lm[(int64_t)bh * NTB + kb]);
}

// Direct Spark path: form the weighted block summaries and immediately
// quantize them into the layout consumed by sol_exact_kernel.  The previous
// implementation wrote AK/AV/LM to global memory and launched a second CTA
// per block to read them back for quantization.  Keeping the rounded BF16
// summaries in registers preserves the old arithmetic while removing that
// round trip and one full-grid launch.
template <typename E, typename A>
__global__ void spark_summary_quant_kernel(
    const E* __restrict__ k, const E* __restrict__ v,
    const A* __restrict__ anchor,
    __nv_bfloat16* __restrict__ ak, __nv_bfloat16* __restrict__ av,
    float* __restrict__ lm, const float* __restrict__ kmean,
    const float* __restrict__ vsc,
    int8_t* __restrict__ rki, float2* __restrict__ rksb,
    int8_t* __restrict__ rv,
    int T, int H, int NTB, int RTP, float scale_log2,
    const void* __restrict__ permutation, int index64, int video_tokens,
    int64_t rs, int video_start) {
    __shared__ float scores[BLK];
    __shared__ float reduce[HD];
    __shared__ float smax, sden, slm;
    const int kb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = kb * BLK, len = min(BLK, T - t0);
    const A* a = anchor + (int64_t)bh * HD;

    for (int i = warp; i < len; i += 4) {
        float dot = 0.f;
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh, video_start);
        const E* row = k + ((int64_t)b * T + src_t) * rs + h * HD;
        #pragma unroll
        for (int d = lane; d < HD; d += 32)
            dot = fmaf(anchor_to_f32(a[d]), to_f32(row[d]), dot);
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) scores[i] = dot * scale_log2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = NEG;
        for (int i = 0; i < len; ++i) m = fmaxf(m, scores[i]);
        float den = 0.f;
        // Global reweight has one shared anchor, hence one shared softmax
        // weight per token.  Compute the 64 weights once per block instead
        // of repeating the same exp2 in every output-channel thread.
        for (int i = 0; i < len; ++i) {
            const float w = exp2f(scores[i] - m);
            scores[i] = w;
            den += w;
        }
        smax = m;
        sden = den;
    }
    __syncthreads();

    const int d = threadIdx.x;
    float sk = 0.f, sv = 0.f;
    for (int i = 0; i < len; ++i) {
        const float w = scores[i];
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh, video_start);
        const int64_t off = ((int64_t)b * T + src_t) * rs + h * HD + d;
        sk = fmaf(w, to_f32(k[off]), sk);
        sv = fmaf(w, to_f32(v[off]), sv);
    }
    sk /= sden;
    sv /= sden;
    const __nv_bfloat16 sk_bf = __float2bfloat16(sk);
    const __nv_bfloat16 sv_bf = __float2bfloat16(sv);
    // Preserve the old LM definition: anchor dot the unrounded FP32 weighted
    // key, while the exact branch consumes the BF16-rounded/INT8 key.
    reduce[d] = anchor_to_f32(a[d]) * sk;
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] += reduce[d + width];
        __syncthreads();
    }
    if (d == 0) {
        slm = smax + log2f(sden) - reduce[0] * scale_log2;
    }
    __syncthreads();

    const float x = __bfloat162float(sk_bf) - kmean[(int64_t)bh * HD + d];
    reduce[d] = fabsf(x);
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] = fmaxf(reduce[d], reduce[d + width]);
        __syncthreads();
    }
    const float kscale = fmaxf(reduce[0] / 127.f, 1e-8f);
    const int physical = (kb / BLK) * BLK + perm_key_inv(kb % BLK);
    rki[((int64_t)bh * RTP + physical) * HD + perm_d(d)] = q8(x, 1.f / kscale);
    const int vpos = (kb / BLK) * BLK + perm_d(kb % BLK);
    rv[((int64_t)bh * HD + d) * RTP + vpos] =
        q8(__bfloat162float(sv_bf), 1.f / vsc[(int64_t)bh * HD + d]);
    if (d == 0)
        rksb[(int64_t)bh * RTP + physical] = make_float2(kscale, slm);
}

// The Sol chunk producer has already quantized each token. Decode directly
// from its carriers so Spark's weighted virtual KV never needs full BF16 K/V.
template <typename A>
__global__ void spark_summary_quant_carriers_kernel(
    const int8_t* __restrict__ kiP, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vTi, const A* __restrict__ anchor,
    __nv_bfloat16* __restrict__ ak, __nv_bfloat16* __restrict__ av,
    float* __restrict__ lm, const float* __restrict__ stale_kmean,
    const float* __restrict__ current_kmean, const float* __restrict__ vsc,
    int8_t* __restrict__ rki, float2* __restrict__ rksb,
    int8_t* __restrict__ rv,
    int T, int Tp, int NTB, int RTP, float scale_log2) {
    __shared__ float scores[BLK];
    __shared__ float reduce[HD];
    __shared__ float smax, sden, slm;
    // V is channel-major. Stage adjacent token bytes cooperatively instead
    // of issuing one strided global load per channel for every token. The
    // four-byte padding rotates shared-memory banks across channels.
    __shared__ __align__(4) int8_t value_tile[HD][BLK + 4];
    const int kb = blockIdx.x, bh = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int len = min(BLK, T - kb * BLK);
    const A* a = anchor + (int64_t)bh * HD;

    for (int idx = threadIdx.x; idx < HD * (BLK / 4); idx += HD) {
        const int channel = idx / (BLK / 4), token = (idx % (BLK / 4)) * 4;
        *reinterpret_cast<uint32_t*>(&value_tile[channel][token]) =
            *reinterpret_cast<const uint32_t*>(
                vTi + ((int64_t)bh * HD + channel) * Tp + kb * BLK + token);
    }

    for (int i = warp; i < len; i += 4) {
        const int physical = kb * BLK + perm_key_inv(i);
        const float sc = ksb[(int64_t)bh * Tp + physical].x;
        float dot = 0.f;
        #pragma unroll
        for (int d = lane; d < HD; d += 32) {
            const float k = (float)kiP[((int64_t)bh * Tp + physical) * HD + perm_d(d)] * sc
                            + stale_kmean[(int64_t)bh * HD + d];
            dot = fmaf(anchor_to_f32(a[d]), k, dot);
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) scores[i] = dot * scale_log2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = NEG;
        for (int i = 0; i < len; ++i) m = fmaxf(m, scores[i]);
        float den = 0.f;
        for (int i = 0; i < len; ++i) {
            const float weight = exp2f(scores[i] - m);
            scores[i] = weight;
            den += weight;
        }
        smax = m;
        sden = den;
    }
    __syncthreads();
    const int d = threadIdx.x;
    float sk = 0.f, sv = 0.f;
    for (int i = 0; i < len; ++i) {
        const int physical = kb * BLK + perm_key_inv(i);
        const float sc = ksb[(int64_t)bh * Tp + physical].x;
        const float kval = (float)kiP[((int64_t)bh * Tp + physical) * HD + perm_d(d)] * sc
                           + stale_kmean[(int64_t)bh * HD + d];
        const float vval = (float)value_tile[d][perm_d(i)]
                           * vsc[(int64_t)bh * HD + d];
        sk = fmaf(scores[i], kval, sk);
        sv = fmaf(scores[i], vval, sv);
    }
    sk /= sden;
    sv /= sden;
    const __nv_bfloat16 sk_bf = __float2bfloat16(sk);
    const __nv_bfloat16 sv_bf = __float2bfloat16(sv);
    const int64_t summary = ((int64_t)bh * NTB + kb) * HD + d;
    ak[summary] = sk_bf;
    av[summary] = sv_bf;
    reduce[d] = anchor_to_f32(a[d]) * sk;
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] += reduce[d + width];
        __syncthreads();
    }
    if (d == 0) slm = smax + log2f(sden) - reduce[0] * scale_log2;
    __syncthreads();
    if (d == 0) lm[(int64_t)bh * NTB + kb] = slm;
    const float x = __bfloat162float(sk_bf) - current_kmean[(int64_t)bh * HD + d];
    reduce[d] = fabsf(x);
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] = fmaxf(reduce[d], reduce[d + width]);
        __syncthreads();
    }
    const float kscale = fmaxf(reduce[0] / 127.f, 1e-8f);
    const int out_key = (kb / BLK) * BLK + perm_key_inv(kb % BLK);
    rki[((int64_t)bh * RTP + out_key) * HD + perm_d(d)] = q8(x, 1.f / kscale);
    const int out_value = (kb / BLK) * BLK + perm_d(kb % BLK);
    rv[((int64_t)bh * HD + d) * RTP + out_value] =
        q8(__bfloat162float(sv_bf), 1.f / vsc[(int64_t)bh * HD + d]);
    if (d == 0) rksb[(int64_t)bh * RTP + out_key] = make_float2(kscale, slm);
}

}  // namespace

extern "C" void launch_spark_reweight(
    const void* q, const void* k, const void* v,
    const void* bits, const void* vsc,
    void* anchor, void* ak, void* av, void* lm,
    void* row_o, void* row_m, void* row_l,
    int B, int T, int H, int video_tokens, int NQ, int NTB,
    float scale_log2, int elem, cudaStream_t stream) {
    if (video_tokens <= 0 || video_tokens > T)
        throw std::runtime_error("spark_reweight: video_tokens must lie in (0, T]");
    if (elem == SOL_FP16)
        launch_typed<__half>(q, k, v, bits, vsc, anchor, ak, av, lm,
                             row_o, row_m, row_l, B, T, H, video_tokens,
                             NQ, NTB, scale_log2, stream);
    else
        launch_typed<__nv_bfloat16>(q, k, v, bits, vsc, anchor, ak, av, lm,
                                    row_o, row_m, row_l, B, T, H, video_tokens,
                                    NQ, NTB, scale_log2, stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("spark_reweight: kernel launch failed: ") +
                                 cudaGetErrorString(err));
}

extern "C" void launch_spark_reweight_tokens(
    const void* qmean, const void* k, const void* v,
    const void* kmean, const void* vsc,
    void* anchor, void* ak, void* av, void* lm,
    void* rki, void* rksb, void* rv,
    int B, int T, int H, int video_tokens, int NQ, int NTB, int NPAD, int RTP,
    const void* permutation, int permutation_index64,
    int anchor_bf16,
    float scale_log2, int elem, int64_t rs, int video_start, cudaStream_t stream) {
    if (video_tokens <= 0 || video_tokens > T)
        throw std::runtime_error("spark_reweight_tokens: video_tokens must lie in (0, T]");
    if (elem == SOL_FP16 && anchor_bf16) {
        spark_anchor_from_blocks_kernel<__nv_bfloat16><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (__nv_bfloat16*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__half, __nv_bfloat16><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __half*)k, (const __half*)v, (const __nv_bfloat16*)anchor,
            (__nv_bfloat16*)ak, (__nv_bfloat16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens, rs, video_start);
    } else if (elem == SOL_FP16) {
        spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (float*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__half, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __half*)k, (const __half*)v, (const float*)anchor,
            (__nv_bfloat16*)ak, (__nv_bfloat16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens, rs, video_start);
    } else if (anchor_bf16) {
        spark_anchor_from_blocks_kernel<__nv_bfloat16><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (__nv_bfloat16*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__nv_bfloat16, __nv_bfloat16><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
            (const __nv_bfloat16*)anchor,
            (__nv_bfloat16*)ak, (__nv_bfloat16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens, rs, video_start);
    } else {
        spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (float*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__nv_bfloat16, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (const float*)anchor,
            (__nv_bfloat16*)ak, (__nv_bfloat16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens, rs, video_start);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("spark_reweight_tokens: kernel launch failed: ") +
                                 cudaGetErrorString(err));
}

extern "C" void launch_spark_reweight_carriers(
    const void* qmean, const void* kiP, const void* ksb, const void* vTi,
    const void* stale_kmean, const void* current_kmean, const void* vsc,
    void* anchor, void* ak, void* av, void* lm,
    void* rki, void* rksb, void* rv,
    int B, int T, int Tp, int H, int video_tokens, int NTB, int NPAD, int RTP,
    int anchor_bf16, float scale_log2, cudaStream_t stream) {
    if (video_tokens <= 0 || video_tokens > T)
        throw std::runtime_error("spark_reweight_carriers: invalid video_tokens");
    if (anchor_bf16) {
        spark_anchor_from_blocks_kernel<__nv_bfloat16><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (__nv_bfloat16*)anchor, video_tokens, NPAD);
        spark_summary_quant_carriers_kernel<__nv_bfloat16><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const int8_t*)kiP, (const float2*)ksb, (const int8_t*)vTi,
            (const __nv_bfloat16*)anchor, (__nv_bfloat16*)ak, (__nv_bfloat16*)av,
            (float*)lm, (const float*)stale_kmean, (const float*)current_kmean,
            (const float*)vsc, (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, Tp, NTB, RTP, scale_log2);
    } else {
        spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (float*)anchor, video_tokens, NPAD);
        spark_summary_quant_carriers_kernel<float><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const int8_t*)kiP, (const float2*)ksb, (const int8_t*)vTi,
            (const float*)anchor, (__nv_bfloat16*)ak, (__nv_bfloat16*)av,
            (float*)lm, (const float*)stale_kmean, (const float*)current_kmean,
            (const float*)vsc, (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, Tp, NTB, RTP, scale_log2);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("spark_reweight_carriers: kernel launch failed: ") +
                                 cudaGetErrorString(err));
}
