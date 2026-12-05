/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified by comfy-rust: Spark-H3's patch (github.com/zechengtang/Spark-H3, comfyui/patches/comfy-kitchen-
 * spark-v0.2.39.patch at 916ee61) applied.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Sol-Attn exact branch: each query block walks its routed key-block list,
// resuming the online softmax (o/m/l) from route's handover.
//
// All-INT8 MMA. The PV A operand wants 4 consecutive keys per lane where the
// score C layout gives 2; sol::perm_key (applied host-side to K and its
// scales) makes the repack free: score n-tiles (4kk, 4kk+1) hold lane q's
// logical keys 32kk+4q..+3. sK and the K scales are indexed by PHYSICAL slot,
// sVt by LOGICAL key. K scales/bias are read straight from global ((ks, bias)
// of an adjacent column pair is one aligned 16 B load). Inputs are padded to
// Tp so the cp.async copies run unconditionally. The V scale and the 1/255 P
// scale are constant across key blocks and fold into the epilogue.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "sol_layout.cuh"

namespace {
using namespace sol;

constexpr int HD = HEAD_DIM, BQ = BLOCK, BK = BLOCK;
constexpr int NWARP = BQ / 16, NTHREADS = NWARP * 32;
constexpr int KC = TILE_KC, NKT = TILE_NKT, NT = TILE_NT;   // tile shapes: sol_layout.cuh
constexpr int LDK = TILE_LDK, LDV = TILE_LDV;               // 128 B / 64 B rows, XOR-swizzled
constexpr int NSTAGE = 2;      // pipeline depth; occupancy beats depth here

// qi:  [B,T,H,D] int8
// qs:  [B,T,H] f32
// kiP: [B*H,Tp,D] int8 (perm_key + perm_d)   ksb: [B*H,Tp] float2 = (ks, bias)
// vTi: [B*H,D,Tp] int8 (transposed; perm_d on keys, no perm_key)   vsc: [B*H,D] f32
// sm_120 fits 3 blocks/SM without spilling; sm_89 would spill, so Ada is unbounded.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS, 3)
#else
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS)
#endif

template <typename TOut>
__global__ void SOL_EXACT_BOUNDS sol_exact_kernel(
    const int8_t* __restrict__ qi, const float* __restrict__ qs,
    const int8_t* __restrict__ kiP, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vTi, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const __nv_bfloat16* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const __nv_bfloat16* __restrict__ row_o, const float* __restrict__ row_m,
    const float* __restrict__ row_l,
    const int8_t* __restrict__ vRow,          // [B*H,Tp,D] int8, row-major (token tiles)
    const uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int n_tok,
    const int8_t* __restrict__ token_kiP, const float2* __restrict__ token_ksb,
    int token_storage, int token_q_group,
    const void* __restrict__ output_permutation, int permutation_index64,
    int video_tokens, int video_start,
    TOut* __restrict__ out,
    int T, int Tp, int H, int NTB, float scale_log2)
{
#if SOL_SM80
    __shared__ __align__(16) int8_t sK[NSTAGE * BK * LDK];
    __shared__ __align__(16) int8_t sVt[NSTAGE * HD * LDV];
#define SK(b)   (sK   + (size_t)(b) * BK * LDK)
#define SVT(b)  (sVt  + (size_t)(b) * HD * LDV)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int q_block = blockIdx.x, bh = blockIdx.y;
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = (int64_t)batch * T * H * HD + (int64_t)head * HD;
    const int64_t bh_s    = (int64_t)batch * T * H + head;
    const int64_t vT_base = (int64_t)bh * HD * Tp;
    const int64_t vsc_base = (int64_t)bh * HD;
    const int64_t kp_base = (int64_t)bh * Tp;   // pre-permuted K is [B*H, Tp, D]
    const int64_t kd_base = (int64_t)bh * Tp * HD;

    const int q_row0 = q_block * BQ + warp * 16 + g;

    uint32_t qa[KC][4];
    float qsc[2];
    {
        const int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        const int8_t* p0 = qi + bh_base + (int64_t)r0 * H * HD;
        const int8_t* p1 = qi + bh_base + (int64_t)r1 * H * HD;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            const int c0 = kc * 32 + qd * 8;      // perm_d put a0 and a2 side by side
            const uint2 a0 = *reinterpret_cast<const uint2*>(p0 + c0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(p1 + c0);
            qa[kc][0] = a0.x; qa[kc][2] = a0.y;
            qa[kc][1] = a1.x; qa[kc][3] = a1.y;
        }
        qsc[0] = qs[bh_s + (int64_t)r0 * H] * scale_log2;
        qsc[1] = qs[bh_s + (int64_t)r1 * H] * scale_log2;
    }

    const uint16_t* my_idx = blk_idx + (int64_t)(bh * gridDim.x + q_block) * NTB;
    const int n_blocks = blk_cnt[bh * gridDim.x + q_block];

    // Resume route's block-shared state, or Spark's query-row-specific state.
    float o_acc[NT][4];
    float m_r[2], l_r[2], c_r[2];   // c_r: scale o_acc / l_r are carried in
    {
        const int64_t qb_s = (int64_t)bh * gridDim.x + q_block;
        const int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        const int64_t row_s0 = (int64_t)batch * T * H + (int64_t)r0 * H + head;
        const int64_t row_s1 = (int64_t)batch * T * H + (int64_t)r1 * H + head;
        const __nv_bfloat16* orow0 = row_o ? row_o + row_s0 * HD : o_part + qb_s * HD;
        const __nv_bfloat16* orow1 = row_o ? row_o + row_s1 * HD : o_part + qb_s * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            o_acc[nt][0] = __bfloat162float(orow0[c]);
            o_acc[nt][1] = __bfloat162float(orow0[c + 1]);
            o_acc[nt][2] = __bfloat162float(orow1[c]);
            o_acc[nt][3] = __bfloat162float(orow1[c + 1]);
        }
        m_r[0] = row_m ? row_m[row_s0] : m_part[qb_s];
        m_r[1] = row_m ? row_m[row_s1] : m_part[qb_s];
        c_r[0] = m_r[0]; c_r[1] = m_r[1];
        l_r[0] = row_l ? row_l[row_s0] : l_part[qb_s];
        l_r[1] = row_l ? row_l[row_s1] : l_part[qb_s];
    }

#define SOLX_STAGE(kbi, buf)                                               \
    {                                                                      \
        const int64_t k0_ = (int64_t)(kbi) * BK;   /* kbi is a block id */ \
        constexpr int VEC = HD / 16;                                       \
        for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {             \
            const int p = idx / VEC, c16 = idx % VEC;                      \
            cp_async16(SK(buf) + p * LDK + ((c16 ^ swz_k(p)) << 4),        \
                       kiP + kd_base + (k0_ + p) * HD + c16 * 16);         \
        }                                                                  \
        for (int idx = tid; idx < HD * 4; idx += NTHREADS) {               \
            const int c = idx >> 2, part = idx & 3;                        \
            cp_async16(SVT(buf) + c * LDV + ((part ^ swz_v(c)) << 4),      \
                       vTi + vT_base + (int64_t)c * Tp + k0_ + part * 16); \
        }                                                                  \
    }

    #pragma unroll
    for (int st = 0; st < NSTAGE - 1; ++st) {
        if (st < n_blocks) {
            SOLX_STAGE(my_idx[st], st);
        }
        cp_commit();
    }

    auto compute_tile = [&](int cur, const float2* kb_src) {
        int32_t s_acc[NKT][4];
        tile_qk(SK(cur), qa, g, qd, s_acc);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};   // floor: 2^-20 under the running max
        bool has[2] = {true, true};                         // routed blocks always hold live keys
        tile_scores<true>(s_acc, kb_src, qsc, qd, p_val, bmax);
        tile_softmax_pv<false>(p_val, bmax, has, SVT(cur), g, qd, m_r, l_r, c_r, o_acc);
    };

    auto compute_virtual_tile = [&](int cur, const float2* kb_src,
                                    uint32_t bits0, uint32_t bits1,
                                    int logical_base) {
        int32_t s_acc[NKT][4];
        tile_qk(SK(cur), qa, g, qd, s_acc);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
        bool has[2] = {false, false};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            const int c0 = nt * 8 + qd * 2;
            const float4 kb4 = *reinterpret_cast<const float4*>(kb_src + c0);
            const int logical0 = logical_base + perm_key(c0);
            const int logical1 = logical_base + perm_key(c0 + 1);
            const int local0 = logical0 - logical_base;
            const int local1 = logical1 - logical_base;
            const bool live0 = logical0 < NTB &&
                ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
            const bool live1 = logical1 < NTB &&
                ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
            const float k0s = live0 ? kb4.x : 0.f;
            const float m0 = live0 ? kb4.y : NEG;
            const float k1s = live1 ? kb4.z : 0.f;
            const float m1 = live1 ? kb4.w : NEG;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1;
                const float s = (e & 1)
                    ? fmaf((float)s_acc[nt][e], qsc[row] * k1s, m1)
                    : fmaf((float)s_acc[nt][e], qsc[row] * k0s, m0);
                p_val[nt][e] = s;
                if (s > TILE_MASKED) {
                    has[row] = true;
                    bmax[row] = fmaxf(bmax[row], s);
                }
            }
        }
        tile_softmax_pv<true>(p_val, bmax, has, SVT(cur), g, qd,
                              m_r, l_r, c_r, o_acc);
    };

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int cur = kb % NSTAGE;
        const int64_t cur_k0 = (int64_t)my_idx[kb] * BK;
        const int ahead = kb + NSTAGE - 1;
        if (ahead < n_blocks) {
            SOLX_STAGE(my_idx[ahead], ahead % NSTAGE);
        }
        cp_commit();
        cp_wait<NSTAGE - 1>();
        __syncthreads();

        compute_tile(cur, ksb + kp_base + cur_k0);
        __syncthreads();   // next iteration refills `cur`
    }
#undef SOLX_STAGE

    // token tiles: the listed tokens gathered into the block layout
    if (n_tok > 0) {
        cp_wait<0>();
        __syncthreads();
        // (scale, bias) go in the idle stage-1 V buffer: more static smem would cost a CTA/SM
        float2* sKsb = reinterpret_cast<float2*>(SVT(1));
        const bool bitmap_groups = tok_cnt == nullptr && tok_idx != nullptr && token_q_group == 0;
        if (bitmap_groups) {
            const int W = (NTB + 31) >> 5;
            const uint32_t* my_bits = tok_idx +
                ((int64_t)bh * gridDim.x + q_block) * W;
            constexpr int VEC = HD / 16;
            const int groups = (NTB + BK - 1) / BK;
            auto stage_virtual = [&](int gb, int buf) {
                const int base_ = gb * BK;
                for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                    const int p = idx / VEC, c16 = idx % VEC;
                    cp_async16(SK(buf) + p * LDK + ((c16 ^ swz_k(p)) << 4),
                               token_kiP + ((int64_t)bh * token_storage + base_ + p) * HD + c16 * 16);
                }
                for (int idx = tid; idx < HD * 4; idx += NTHREADS) {
                    const int c = idx >> 2, part = idx & 3;
                    cp_async16(SVT(buf) + c * LDV + ((part ^ swz_v(c)) << 4),
                               vRow + ((int64_t)bh * HD + c) * token_storage + base_ + part * 16);
                }
            };
            // Use the same uniform commit cadence as the exact prefill.
            #pragma unroll
            for (int st = 0; st < NSTAGE - 1; ++st) {
                if (st < groups) stage_virtual(st, st);
                cp_commit();
            }
            for (int gb = 0; gb < groups; ++gb) {
                const int cur = gb % NSTAGE;
                const int ahead = gb + NSTAGE - 1;
                if (ahead < groups) stage_virtual(ahead, ahead % NSTAGE);
                cp_commit();
                cp_wait<NSTAGE - 1>();
                __syncthreads();
                const int base = gb * BK;
                const int word = gb * 2;
                uint32_t bits0 = lane == 0 ? my_bits[word] : 0u;
                uint32_t bits1 = lane == 0 && base + 32 < NTB ? my_bits[word + 1] : 0u;
                bits0 = __shfl_sync(0xffffffffu, bits0, 0);
                bits1 = __shfl_sync(0xffffffffu, bits1, 0);
                if (bits0 | bits1)
                    compute_virtual_tile(
                        cur, token_ksb + (int64_t)bh * token_storage + base,
                        bits0, bits1, base);
                __syncthreads();
            }
        } else {
        // Spark's direct route appends the complement to the unused suffix of
        // the official uint16 route row (tok_idx/tok_cnt null).  Stock Sol
        // token routing keeps its uint32 list path.
        const bool appended_tokens = tok_cnt == nullptr;
        const int NG = appended_tokens ? 0 : (gridDim.x + token_q_group - 1) / token_q_group;
        const int64_t qs_tok = appended_tokens ? 0 : (int64_t)bh * NG + q_block / token_q_group;
        const int n_sel = appended_tokens ? NTB - n_blocks : min(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = appended_tokens ? nullptr : tok_idx + qs_tok * n_tok;
        const uint16_t* appended = appended_tokens ? my_idx + n_blocks : nullptr;
        constexpr int VEC = HD / 16;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = min(BK, n_sel - ti * BK);
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int p = idx / VEC, c16 = idx % VEC, jj = perm_key(p);
                int8_t* dst = SK(0) + p * LDK + ((c16 ^ swz_k(p)) << 4);
                if (jj < nvalid) {
                    const uint32_t t = appended_tokens ? appended[ti * BK + jj] : my_tok[ti * BK + jj];
                    const int64_t physical = (int64_t)(t >> 6) * BK + perm_key_inv(t & 63);
                    const int8_t* src_k = token_kiP
                        ? token_kiP + ((int64_t)bh * token_storage + physical) * HD
                        : kiP + kd_base + physical * HD;
                    cp_async16(dst, src_k + c16 * 16);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < BK) {
                const int jj = perm_key(tid);
                float2 kb = make_float2(0.f, NEG);
                if (jj < nvalid) {
                    const uint32_t t = appended_tokens ? appended[ti * BK + jj] : my_tok[ti * BK + jj];
                    const int64_t physical = (int64_t)(t >> 6) * BK + perm_key_inv(t & 63);
                    kb = token_ksb
                        ? token_ksb[(int64_t)bh * token_storage + physical]
                        : ksb[kp_base + physical];
                }
                sKsb[tid] = kb;
            }
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int j = idx / VEC, c16 = idx % VEC, kp = perm_d(j);
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (j < nvalid) {
                    const uint32_t t = appended_tokens ? appended[ti * BK + j] : my_tok[ti * BK + j];
                    raw = *reinterpret_cast<const uint4*>(
                        vRow + ((int64_t)bh * token_storage + t) * HD + c16 * 16);
                }
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int c = c16 * 16 + i;
                    SVT(0)[c * LDV + (((kp >> 4) ^ swz_v(c)) << 4) + (kp & 15)] = (int8_t)b[i];
                }
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            compute_tile(0, sKsb);
            __syncthreads();
        }
        }
    }

    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv0 = 1.f / fmaxf(l_r[0], 1e-30f);
    const float inv1 = 1.f / fmaxf(l_r[1], 1e-30f);
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = q_row0 + rr * 8;
        if (r >= T) continue;
        const float inv = rr ? inv1 : inv0;
        int dst_r = r;
        if (output_permutation && r < video_tokens) {
            const int64_t off = (int64_t)bh * video_tokens + r;
            dst_r = permutation_index64 ? (int)((const int64_t*)output_permutation)[off]
                                        : ((const int32_t*)output_permutation)[off];
        }
        if (video_start) {
            if (dst_r < video_tokens) dst_r += video_start;
            else if (dst_r < video_tokens + video_start) dst_r -= video_tokens;
        }
        TOut* orow = out + bh_base + (int64_t)dst_r * H * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            orow[c]     = from_f32<TOut>(o_acc[nt][rr * 2]     * inv * vsc[vsc_base + c]);
            orow[c + 1] = from_f32<TOut>(o_acc[nt][rr * 2 + 1] * inv * vsc[vsc_base + c + 1]);
        }
    }
#endif  // SOL_SM80
}

}  // namespace

void launch_sol_exact(
    const void* qi, const void* qs, const void* kiP, const void* ksb,
    const void* vTi, const void* vsc,
    const void* blk_idx, const void* blk_cnt,
    const void* o_part, const void* m_part, const void* l_part,
    const void* row_o, const void* row_m, const void* row_l,
    const void* vRow, const void* tok_idx, const void* tok_cnt, int n_tok, void* out,
    const void* token_kiP, const void* token_ksb, int token_storage, int token_q_group,
    const void* output_permutation, int permutation_index64, int video_tokens,
    int video_start,
    int B, int T, int Tp, int H, int NQ, int NTB,
    float scale_log2, int elem, cudaStream_t stream)
{
    dim3 grid(NQ, B * H);
#define SOLX_LAUNCH(TOut)                                                              \
    sol_exact_kernel<TOut><<<grid, NTHREADS, 0, stream>>>(                             \
        (const int8_t*)qi, (const float*)qs, (const int8_t*)kiP, (const float2*)ksb,   \
        (const int8_t*)vTi, (const float*)vsc,                                         \
        (const uint16_t*)blk_idx, (const int32_t*)blk_cnt,                             \
        (const __nv_bfloat16*)o_part, (const float*)m_part, (const float*)l_part,     \
        (const __nv_bfloat16*)row_o, (const float*)row_m, (const float*)row_l,         \
        (const int8_t*)vRow, (const uint32_t*)tok_idx, (const int32_t*)tok_cnt, n_tok, \
        (const int8_t*)token_kiP, (const float2*)token_ksb, token_storage, token_q_group, \
        output_permutation, permutation_index64, video_tokens, video_start,              \
        (TOut*)out, T, Tp, H, NTB, scale_log2)
    if (elem == sol::SOL_FP16) SOLX_LAUNCH(__half);
    else SOLX_LAUNCH(__nv_bfloat16);
#undef SOLX_LAUNCH
}
