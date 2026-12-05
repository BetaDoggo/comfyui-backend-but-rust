// SPDX-License-Identifier: Apache-2.0
//
// Modified by comfy-rust: Spark-H3's patch (github.com/zechengtang/Spark-H3, comfyui/patches/comfy-kitchen-
// spark-v0.2.39.patch at 916ee61) applied.
// KV reweight summaries are independent of query granularity. This consumer
// evaluates one centroid per query block, then hands shared o/m/l to Sol exact.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "sol_layout.cuh"

namespace {
using namespace sol;
constexpr int HD = HEAD_DIM, BK = BLOCK, THREADS = 128;
constexpr int KC = TILE_KC, NT = TILE_NT, NKT = TILE_NKT;
constexpr int LDK = TILE_LDK, LDV = TILE_LDV;

__global__ void spark_block_tail_kernel(
    const int8_t* cen, const float* cs, const int8_t* ki,
    const float2* ks, const int8_t* vt, const uint32_t* bits,
    __nv_bfloat16* out, float* om, float* ol,
    int nq, int nk, int storage, float scale_log2)
{
#if SOL_SM80
    __shared__ __align__(16) int8_t sk[2 * BK * LDK];
    __shared__ __align__(16) int8_t sv[2 * HD * LDV];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, qd = lane & 3, bh = blockIdx.y;
    const int rows[2] = {int(blockIdx.x) * 64 + warp * 16 + g,
                         int(blockIdx.x) * 64 + warp * 16 + g + 8};
    uint32_t qa[KC][4];
    float qsc[2];
    for (int r = 0; r < 2; ++r) {
        const int qr = min(rows[r], nq - 1);
        const int8_t* p = cen + ((int64_t)bh * nq + qr) * HD;
        qsc[r] = cs[(int64_t)bh * nq + qr] * scale_log2;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            const uint2 a = *reinterpret_cast<const uint2*>(p + kc * 32 + qd * 8);
            qa[kc][r] = a.x;
            qa[kc][r + 2] = a.y;
        }
    }
    float acc[NT][4] = {};
    float m[2] = {NEG, NEG}, l[2] = {}, c[2] = {NEG, NEG};
    const int words = (nk + 31) / 32, groups = (nk + BK - 1) / BK;
    auto stage = [&](int gb, int buf) {
        for (int i = tid; i < BK * (HD / 16); i += THREADS) {
            const int p = i / (HD / 16), d = i % (HD / 16);
            cp_async16(sk + buf * BK * LDK + p * LDK + ((d ^ swz_k(p)) << 4),
                       ki + ((int64_t)bh * storage + gb * BK + p) * HD + d * 16);
        }
        for (int i = tid; i < HD * 4; i += THREADS) {
            const int d = i >> 2, p = i & 3;
            cp_async16(sv + buf * HD * LDV + d * LDV + ((p ^ swz_v(d)) << 4),
                       vt + ((int64_t)bh * HD + d) * storage + gb * BK + p * 16);
        }
    };
    stage(0, 0);
    cp_commit();
    for (int gb = 0; gb < groups; ++gb) {
        const int buf = gb & 1;
        if (gb + 1 < groups) stage(gb + 1, (gb + 1) & 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        uint32_t mask[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            for (int w = 0; w < 2; ++w) {
                uint32_t b = 0;
                if (qd == 0 && rows[r] < nq && gb * 2 + w < words)
                    b = bits[((int64_t)bh * nq + rows[r]) * words + gb * 2 + w];
                mask[r][w] = __shfl_sync(0xffffffffu, b, 0, 4);
            }
        }
        int32_t scores[NKT][4];
        tile_qk(sk + buf * BK * LDK, qa, g, qd, scores);
        float prob[NKT][4], bmax[2] = {m[0] - 20.f, m[1] - 20.f};
        bool has[2] = {};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            const int slot = nt * 8 + qd * 2;
            const float4 sb = *reinterpret_cast<const float4*>(
                ks + (int64_t)bh * storage + gb * BK + slot);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1, j = e & 1;
                const int logical = perm_key(slot + j);
                const bool live = gb * BK + logical < nk &&
                    (mask[r][logical >> 5] & (1u << (logical & 31)));
                const float s = live ? fmaf(float(scores[nt][e]),
                    qsc[r] * (j ? sb.z : sb.x), j ? sb.w : sb.y) : NEG;
                prob[nt][e] = s;
                if (s > TILE_MASKED) { has[r] = true; bmax[r] = fmaxf(bmax[r], s); }
            }
        }
        tile_softmax_pv<true>(prob, bmax, has, sv + buf * HD * LDV,
                             g, qd, m, l, c, acc);
        __syncthreads();
    }
    cp_wait<0>();
    for (int r = 0; r < 2; ++r) if (rows[r] < nq) {
        const int64_t row = (int64_t)bh * nq + rows[r];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int d = nt * 8 + qd * 2;
            out[row * HD + d] = __float2bfloat16(acc[nt][r * 2]);
            out[row * HD + d + 1] = __float2bfloat16(acc[nt][r * 2 + 1]);
        }
        if (qd == 0) { om[row] = c[r]; ol[row] = l[r]; }
    }
#endif
}
}

void launch_spark_block_tail(const void* cen, const void* cs, const void* ki,
    const void* ks, const void* vt, const void* bits,
    void* out, void* om, void* ol, int bh, int nq, int nk, int storage,
    float scale_log2, cudaStream_t stream)
{
    spark_block_tail_kernel<<<dim3((nq + 63) / 64, bh), THREADS, 0, stream>>>(
        (const int8_t*)cen, (const float*)cs, (const int8_t*)ki,
        (const float2*)ks, (const int8_t*)vt, (const uint32_t*)bits,
        (__nv_bfloat16*)out, (float*)om, (float*)ol, nq, nk, storage, scale_log2);
}
