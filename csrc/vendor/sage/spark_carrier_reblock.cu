/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified by comfy-rust: Spark-H3's patch (github.com/zechengtang/Spark-H3, comfyui/patches/comfy-kitchen-
 * spark-v0.2.39.patch at 916ee61) applied.
 *
 * Reorder the Sol chunk producer's quantized carriers head by head. The
 * temporary buffers are one carrier at a time, so BF16 Q/K/V stay absent.
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "sol_layout.cuh"

namespace {
using namespace sol;
constexpr int HD = HEAD_DIM, BLK = BLOCK;
constexpr int REORDER_ROWS = 16;

__device__ __forceinline__ int source_token(
    const void* permutation, int index64, int video_tokens, int head, int t) {
    if (!permutation || t >= video_tokens) return t;
    const int64_t at = (int64_t)head * video_tokens + t;
    return index64 ? (int)((const int64_t*)permutation)[at]
                   : ((const int32_t*)permutation)[at];
}

__global__ void reorder_q(const int8_t* src, const float* scales,
                          int8_t* dst, float* dst_scales,
                          const void* permutation, int index64,
                          int T, int H, int video_tokens) {
    // A warp copies one aligned 128-byte row with 32-bit transactions; four
    // warps process different tokens instead of serializing 16 bytewise rows.
    const int h = blockIdx.y, d = (threadIdx.x & 31) * 4;
    const int row = threadIdx.x >> 5;
    #pragma unroll 4
    for (int j = row; j < REORDER_ROWS; j += 4) {
        const int t = blockIdx.x * REORDER_ROWS + j;
        if (t >= T) continue;
        const int from = source_token(permutation, index64, video_tokens, h, t);
        *reinterpret_cast<uint32_t*>(dst + ((int64_t)t * H + h) * HD + d) =
            *reinterpret_cast<const uint32_t*>(src + ((int64_t)from * H + h) * HD + d);
        if (d == 0) dst_scales[(int64_t)t * H + h] = scales[(int64_t)from * H + h];
    }
}

__global__ void reorder_k(const int8_t* src, const float2* scales,
                          int8_t* dst, float2* dst_scales,
                          const void* permutation, int index64,
                          int T, int Tp, int video_tokens) {
    const int h = blockIdx.y, d = (threadIdx.x & 31) * 4;
    const int row = threadIdx.x >> 5;
    #pragma unroll 4
    for (int j = row; j < REORDER_ROWS; j += 4) {
        const int t = blockIdx.x * REORDER_ROWS + j;
        if (t >= Tp) continue;
        const int out = t / BLK * BLK + perm_key_inv(t % BLK);
        if (t < T) {
            const int from = source_token(permutation, index64, video_tokens, h, t);
            const int in = from / BLK * BLK + perm_key_inv(from % BLK);
            *reinterpret_cast<uint32_t*>(dst + ((int64_t)h * Tp + out) * HD + d) =
                *reinterpret_cast<const uint32_t*>(src + ((int64_t)h * Tp + in) * HD + d);
            if (d == 0) dst_scales[(int64_t)h * Tp + out] = scales[(int64_t)h * Tp + in];
        } else {
            *reinterpret_cast<uint32_t*>(dst + ((int64_t)h * Tp + out) * HD + d) = 0;
            if (d == 0) dst_scales[(int64_t)h * Tp + out] = make_float2(0.f, NEG);
        }
    }
}

__global__ void reorder_qk_shared(
    const int8_t* qsrc, const float* qscales,
    const int8_t* ksrc, const float2* kscales,
    int8_t* qdst, float* qdst_scales,
    int8_t* kdst, float2* kdst_scales,
    const void* permutation, int index64,
    int T, int Tp, int H, int video_tokens) {
    const int h = blockIdx.y, d = threadIdx.x;
    #pragma unroll 4
    for (int j = 0; j < REORDER_ROWS; ++j) {
        const int t = blockIdx.x * REORDER_ROWS + j;
        if (t >= Tp) continue;
        const int kout = t / BLK * BLK + perm_key_inv(t % BLK);
        if (t < T) {
            const int from = source_token(permutation, index64, video_tokens, h, t);
            qdst[((int64_t)t * H + h) * HD + d] = qsrc[((int64_t)from * H + h) * HD + d];
            if (d == 0) qdst_scales[(int64_t)t * H + h] = qscales[(int64_t)from * H + h];
            const int kin = from / BLK * BLK + perm_key_inv(from % BLK);
            kdst[((int64_t)h * Tp + kout) * HD + d] = ksrc[((int64_t)h * Tp + kin) * HD + d];
            if (d == 0) kdst_scales[(int64_t)h * Tp + kout] = kscales[(int64_t)h * Tp + kin];
        } else {
            kdst[((int64_t)h * Tp + kout) * HD + d] = 0;
            if (d == 0) kdst_scales[(int64_t)h * Tp + kout] = make_float2(0.f, NEG);
        }
    }
}

__global__ void reorder_v(const int8_t* src, int8_t* dst,
                          const void* permutation, int index64,
                          int T, int Tp, int video_tokens) {
    __shared__ int from_physical[BLK];
    const int block = blockIdx.x, h = blockIdx.y;
    if (threadIdx.x < BLK) {
        const int t = block * BLK + threadIdx.x;
        const int from = t < T ? source_token(permutation, index64, video_tokens, h, t) : 0;
        from_physical[threadIdx.x] = from / BLK * BLK + perm_d(from % BLK);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < HD * BLK; idx += blockDim.x) {
        const int d = idx / BLK, s = idx % BLK;
        const int t = block * BLK + s;
        const int out = block * BLK + perm_d(s);
        dst[((int64_t)h * HD + d) * Tp + out] =
            t < T ? src[((int64_t)h * HD + d) * Tp + from_physical[s]] : 0;
    }
}

__global__ void rebuild_block_stats(
    const int8_t* qiP, const float* qs,
    const int8_t* kiP, const float2* ksb,
    const int8_t* vTi, const float* stale_kmean, const float* vsc,
    float* qmean, int8_t* cen8, float* cens,
    float* ksum, __nv_bfloat16* vcT,
    int T, int H, int Tp, int NQ, int NPAD) {
    __shared__ float partial_q[4][HD];
    __shared__ float partial_k[4][HD];
    __shared__ float partial_v[4][HD];
    __shared__ float reduce[HD];
    __shared__ __align__(4) int8_t value_tile[HD][BLK + 4];
    const int block = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x, lane = threadIdx.y;
    if (block >= NQ) return;
    const int len = min(BLK, T - block * BLK);
    // Coalesce channel-major V reads while retaining the original summation
    // order. Padding avoids bank conflicts when lanes consume channels.
    for (int idx = lane * HD + d; idx < HD * (BLK / 4); idx += HD * 4) {
        const int channel = idx / (BLK / 4), token = (idx % (BLK / 4)) * 4;
        *reinterpret_cast<uint32_t*>(&value_tile[channel][token]) =
            *reinterpret_cast<const uint32_t*>(
                vTi + ((int64_t)h * HD + channel) * Tp + block * BLK + token);
    }
    __syncthreads();
    float sq = 0.f, sk = 0.f, sv = 0.f;
    for (int i = lane; i < len; i += 4) {
        const int t = block * BLK + i;
        sq += (float)qiP[((int64_t)t * H + h) * HD + perm_d(d)] * qs[(int64_t)t * H + h];
        const int kp = block * BLK + perm_key_inv(i);
        sk += (float)kiP[((int64_t)h * Tp + kp) * HD + perm_d(d)] *
              ksb[(int64_t)h * Tp + kp].x + stale_kmean[(int64_t)h * HD + d];
        sv += (float)value_tile[d][perm_d(i)] *
              vsc[(int64_t)h * HD + d];
    }
    partial_q[lane][d] = sq;
    partial_k[lane][d] = sk;
    partial_v[lane][d] = sv;
    __syncthreads();
    if (lane == 0) {
        sq = partial_q[0][d] + partial_q[1][d] + partial_q[2][d] + partial_q[3][d];
        sk = partial_k[0][d] + partial_k[1][d] + partial_k[2][d] + partial_k[3][d];
        sv = partial_v[0][d] + partial_v[1][d] + partial_v[2][d] + partial_v[3][d];
        const float mean = sq / (float)len;
        qmean[((int64_t)h * NPAD + block) * HD + d] = mean;
        ksum[((int64_t)h * NPAD + block) * HD + d] = sk;
        vcT[((int64_t)h * HD + d) * NPAD + block] = __float2bfloat16(sv);
        reduce[d] = fabsf(mean);
    }
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (lane == 0 && d < width)
            reduce[d] = fmaxf(reduce[d], reduce[d + width]);
        __syncthreads();
    }
    const float sc = fmaxf(reduce[0] / 127.f, 1e-8f);
    if (lane == 0) {
        const float mean = sq / (float)len;
        cen8[((int64_t)h * NQ + block) * HD + perm_d(d)] = q8(mean, 1.f / sc);
        if (d == 0) cens[(int64_t)h * NQ + block] = sc;
    }
}
} // namespace

extern "C" void launch_spark_carrier_reblock(
    void* qiP, void* qs, void* kiP, void* ksb, void* vTi,
    void* qmean, void* cen8, void* cens, void* ksum, void* vcT,
    const void* stale_kmean, const void* vsc,
    void* temp_carrier, void* temp_scales,
    const void* qperm, const void* kperm, int index64,
    int T, int Tp, int H, int NQ, int NPAD, int video_tokens,
    int direct_output,
    cudaStream_t stream) {
    const size_t qbytes = (size_t)T * H * HD;
    const size_t kvbytes = (size_t)H * Tp * HD;
    // With a shared permutation, Q is the only carrier that needs separate
    // storage. After Q has been read, its old workspace slot can hold K;
    // after K has been read, its old slot can hold V. Run these kernels in
    // order so each source is consumed before its slot is reused.
    int8_t* qdst = (int8_t*)temp_carrier;
    int8_t* kdst = direct_output ? (int8_t*)qiP : qdst;
    int8_t* vdst = direct_output ? (int8_t*)kiP : qdst;
    float* qsdst = (float*)temp_scales;
    float2* ksdst = direct_output
        ? (float2*)(qsdst + (size_t)H * Tp) : (float2*)temp_scales;
    if (direct_output) {
        reorder_q<<<dim3((T + REORDER_ROWS - 1) / REORDER_ROWS, H), HD, 0, stream>>>(
            (const int8_t*)qiP, (const float*)qs,
            qdst, qsdst, qperm, index64, T, H, video_tokens);
        reorder_k<<<dim3((Tp + REORDER_ROWS - 1) / REORDER_ROWS, H), HD, 0, stream>>>(
            (const int8_t*)kiP, (const float2*)ksb,
            kdst, ksdst, kperm, index64, T, Tp, video_tokens);
    } else {
        reorder_q<<<dim3((T + REORDER_ROWS - 1) / REORDER_ROWS, H), HD, 0, stream>>>(
            (const int8_t*)qiP, (const float*)qs,
            qdst, qsdst,
            qperm, index64, T, H, video_tokens);
        cudaMemcpyAsync(qiP, qdst, qbytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(qs, qsdst, (size_t)T * H * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        reorder_k<<<dim3((Tp + REORDER_ROWS - 1) / REORDER_ROWS, H), HD, 0, stream>>>(
            (const int8_t*)kiP, (const float2*)ksb,
            kdst, ksdst,
            kperm, index64, T, Tp, video_tokens);
        cudaMemcpyAsync(kiP, kdst, kvbytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(ksb, ksdst, (size_t)H * Tp * sizeof(float2), cudaMemcpyDeviceToDevice, stream);
    }
    reorder_v<<<dim3((Tp + BLK - 1) / BLK, H), 256, 0, stream>>>(
        (const int8_t*)vTi, vdst,
        kperm, index64, T, Tp, video_tokens);
    if (!direct_output)
        cudaMemcpyAsync(vTi, vdst, kvbytes, cudaMemcpyDeviceToDevice, stream);
    rebuild_block_stats<<<dim3(NQ, H), dim3(HD, 4), 0, stream>>>(
        direct_output ? qdst : (const int8_t*)qiP,
        direct_output ? qsdst : (const float*)qs,
        direct_output ? kdst : (const int8_t*)kiP,
        direct_output ? ksdst : (const float2*)ksb,
        direct_output ? vdst : (const int8_t*)vTi,
        (const float*)stale_kmean, (const float*)vsc,
        (float*)qmean, (int8_t*)cen8, (float*)cens,
        (float*)ksum, (__nv_bfloat16*)vcT,
        T, H, Tp, NQ, NPAD);
}
