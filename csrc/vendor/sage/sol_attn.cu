/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified by comfy-rust: Spark-H3's patch (github.com/zechengtang/Spark-H3, comfyui/patches/comfy-kitchen-
 * spark-v0.2.39.patch at 916ee61) applied, then the video may follow `video_start` prefix rows on input and the
 * summaries read K/V with a row stride.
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

// Sol-Attn (arXiv 2607.24027) orchestration over one caller-allocated workspace:
//   preprocess  quantize Q/K/V, pool K/V per block, routing threshold
//   vtranspose  INT8 V^T for the exact stage's PV operand
//   route       choose the routed blocks; approximate tail from the centroids
//   exact       walk each routed list, resuming route's online softmax
// Entry paths: `launch_sol_attn` (post-rope q/k/v) or the chunked producer
// (`sol_producer_begin/chunk`, then `launch_sol_attn_core`). sm_80+, tuned
// for sm_120; tensors are (B, T, H, 128) bf16 or fp16 (the chunked producer
// takes bf16 only).

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to
// link instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           void*, const void*, const void*,
                           int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, float, float, int,
                           const void*, const void*, int, int, int, cudaStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_producer(
    const void* qkv, const void* fab, const void* qw, const void* kw,
    void* qbf, void* kbf, void* vbf,
    const void* kmean, const void* vscale,
    void* qiP, void* qs, void* kiP, void* ksb, void* vTi, void* vRow, void* vcT,
    void* ksumP, void* cen8, void* cens, void* qmean, void* vamax_next,
    const void* blen, float rope_eps, int rot,
    int t0, int M, int T, int Tp, int H, int NPAD, int NQ, int fab_start,
    cudaStream_t stream);
void launch_sol_finish(void*, void*, void*, void*, const void*, const void*, void*,
                       const void*, int, int, int, int, int, int, float, float,
                       cudaStream_t);
void launch_sol_pooled_tokens(const void*, const void*, const void*, const void*,
                              const void*, void*, void*, void*, const void*, const void*,
                              int, int, int, int, int,
                              cudaStream_t);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int,
                           int64_t, int64_t, int64_t, int, const void*, int, int, int,
                           cudaStream_t);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, void*, void*, void*, void*, void*,
                      void*, void*, const void*, int, int,
                      int, int, int, int, int, int, int, int, int, int, int,
                      float, cudaStream_t);
void launch_sol_exact(
    const void*, const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*,
    const void*, const void*, const void*, int, void*,
    const void*, const void*, int, int,
    const void*, int, int, int,
    int, int, int, int, int, int, float, int, cudaStream_t);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      int, int, int, int, int, int, int, int, int, int, float, cudaStream_t);
int sol_token_splits(int, int, int);
extern "C" void launch_spark_reweight(
    const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, void*,
    int, int, int, int, int, int, float, int, cudaStream_t);
extern "C" void launch_spark_reweight_tokens(
    const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, void*,
    int, int, int, int, int, int, int, int, const void*, int,
    int, float, int, int64_t, int, cudaStream_t);

extern "C" void launch_spark_reweight_carriers(
    const void*, const void*, const void*, const void*,
    const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, void*,
    int, int, int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" void launch_spark_carrier_reblock(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    const void*, const void*, void*, void*, const void*, const void*, int,
    int, int, int, int, int, int, int, cudaStream_t);

void launch_spark_block_tail(const void*, const void*, const void*, const void*,
    const void*, const void*, void*, void*, void*, int, int, int, int,
    float, cudaStream_t);

namespace {

constexpr int HD = sol::HEAD_DIM;
constexpr int BLK = sol::BLOCK;

inline size_t align16(size_t n) { return (n + 15u) & ~(size_t)15u; }

// Workspace carve-up, a function of the shape and the token budget; exported by sol_attn_plan.
struct Plan {
    int Tp, NTB, NPAD, NQ;
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, scratch, total;

    Plan(int B, int T, int H, int n_tok) {
        NTB = (T + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;      // route reads pooled keys in 64-block groups
        NQ = NTB;
        const size_t bh = (size_t)B * H, tok = (size_t)B * T * H;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align16(o + bytes); return s; };
        qiP     = take(tok * HD);
        qs      = take(tok * sizeof(float));
        kiP     = take(bh * Tp * HD);
        ksb     = take(bh * Tp * 2 * sizeof(float));
        vTi     = take(bh * HD * Tp);
        vsc     = take(bh * HD * sizeof(float));
        kciP    = take(bh * NPAD * HD);
        kcs     = take(bh * NPAD * sizeof(float));
        vcT     = take(bh * HD * NPAD * sizeof(uint16_t));
        thr     = take(bh * NQ * sizeof(float));
        idx     = take(bh * NQ * NTB * sizeof(uint16_t));   // the only T^2 term
        cnt     = take(bh * NQ * sizeof(int32_t));
        cen8    = take(bh * NQ * HD);
        cens    = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)
        oPart   = take(bh * NQ * HD * sizeof(uint16_t));
        mPart   = take(bh * NQ * sizeof(float));
        lPart   = take(bh * NQ * sizeof(float));
        statsV  = take(bh * HD * sizeof(float));   // producer vamax accumulator
        qmean   = take(bh * NPAD * HD * sizeof(float));   // f32 query-block means (coarse branch)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + sol::TOK_GROUP - 1) / sol::TOK_GROUP, W = (NTB + 31) / 32;
        vRow    = take(on * bh * Tp * HD);
        tokRef  = take(on * bh * NQ * sizeof(float));             // per query block (route)
        tokBits = take(on * bh * NQ * W * sizeof(uint32_t));
        gCen8   = take(on * bh * NG * HD);                         // per group
        gCens   = take(on * bh * NG * sizeof(float));
        gRef    = take(on * bh * NG * sizeof(float));
        gBits   = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx  = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt  = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * sol::TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * bh;   // CTAs of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts = (size_t)sol_token_splits(B, H, (int)NG) * bh * NG;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        total = o;
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > sol::NTOK_MAX || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to "
                                 + std::to_string(sol::NTOK_MAX) + ", got " + std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int num_heads) {
    if ((seq_len + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: seq_len too long for 16-bit block ids");
    // gridDim.y for every stage.
    if ((int64_t)batch * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

// Optional per-query tail storage. Keep the original workspace/producer ABI
// and default block-tail offsets unchanged.
struct QueryTailPlan {
    size_t bits, keys, scales, values, total;
    QueryTailPlan(int B, int T, int H) {
        const size_t n = (T + BLK - 1) / BLK, bh = (size_t)B * H;
        const size_t pad = ((n + BLK - 1) / BLK) * BLK;
        bits = 0;
        keys = align16(bh * n * ((n + 31) / 32) * sizeof(uint32_t));
        scales = align16(keys + bh * pad * HD);
        values = align16(scales + bh * pad * sizeof(float2));
        total = align16(values + bh * pad * HD);
    }
};

// route + exact over a populated workspace. The cudaGetLastError covers every
// stage launched before it; without it a rejected launch leaves route's
// handover values in `out`.
void run_route_exact(const Plan& p, char* w, const void* ext_threshold, void* out,
                     const void* blen, int topk_count, int tail,
                     int batch, int seq_len, int num_heads,
                     int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                     float scale_log2, int elem, int n_tok, cudaStream_t stream,
                     void* query_tail_workspace = nullptr, const void* exact_kmean = nullptr)
{
    if (query_tail_workspace && (!tail || n_tok))
        throw std::runtime_error("sol_attn: query tail requires tail=True and token_aug=0");
    const QueryTailPlan qp(batch, seq_len, num_heads);
    char* qt = reinterpret_cast<char*>(query_tail_workspace);
    void* tail_bits = qt ? qt + qp.bits : nullptr;
    const int route_tail = qt ? 0 : tail;
    // top-k mode: the caller supplies the per-query-block threshold
    const void* thr = ext_threshold ? ext_threshold : (const void*)(w + p.thr);
    // with token routing route also flags the unrouted blocks and leaves their tail to the token stage
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     n_tok ? w + p.tokRef : nullptr, n_tok ? w + p.tokBits : nullptr,
                     tail_bits,
                     blen, topk_count, route_tail, 1, batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, scale_log2, stream);
    // Fixed Top-K uses the first pass only to choose an exact fp16 score
    // threshold.  Re-running the stock threshold route retains Sol's pooled
    // tail semantics without the Python-side block-mean/GEMM/topk duplicate.
    if (topk_count >= 0 && tail)
        launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs,
                         w + p.vcT, w + p.vsc, w + p.thr,
                         w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                         n_tok ? w + p.tokRef : nullptr,
                         n_tok ? w + p.tokBits : nullptr, tail_bits,
                         blen, -1, route_tail, 1, batch, seq_len, num_heads,
                         p.NTB, p.NPAD, p.NQ, sink_start, sink_end,
                         sink_q_start, sink_q_end, scale_log2, stream);
    if (n_tok)
        launch_sol_token(w + p.qmean, w + p.tokRef, w + p.tokBits,
                         w + p.gCen8, w + p.gCens, w + p.gRef, w + p.gBits,
                         w + p.kiP, w + p.ksb, w + p.vTi, w + p.tokTiles, w + p.tokTileCnt,
                         w + p.tokHist, w + p.tokIdx, w + p.tokCnt,
                         w + p.tokPartO, w + p.tokPartM, w + p.tokPartL,
                         w + p.oPart, w + p.mPart, w + p.lPart,
                         batch, p.Tp, num_heads, p.NQ, p.NPAD, p.NTB, n_tok, tail,
                         sink_q_start, sink_q_end, scale_log2, stream);
    if (qt) {
        // Same selected blocks, but every real query consumes the pooled keys
        // and values in the existing fused exact/virtual-token MMA kernel.
        // A summary has mean V and log2(block length) bias, preserving mass.
        launch_sol_pooled_tokens(w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                                 blen, qt + qp.keys, qt + qp.scales, qt + qp.values,
                                 w + p.scratch, exact_kmean,
                                 batch, seq_len, num_heads, p.NTB, p.NPAD, stream);
        launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                         w + p.vTi, w + p.vsc, w + p.idx, w + p.cnt,
                         w + p.oPart, w + p.mPart, w + p.lPart,
                         nullptr, nullptr, nullptr,
                         qt + qp.values, tail_bits, nullptr, p.NTB, out,
                         qt + qp.keys, qt + qp.scales, p.NPAD, 0,
                         nullptr, 0, 0, 0,
                         batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                         scale_log2, elem, stream);
    } else launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, nullptr,
                     w + p.vRow, w + p.tokIdx, w + p.tokCnt, n_tok, out,
                     nullptr, nullptr, p.Tp, sol::TOK_GROUP,
                     nullptr, 0, 0, 0,
                     batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("sol_attn: kernel launch failed: ")
                                 + cudaGetErrorString(err));
}

}  // namespace

extern "C" size_t sol_query_tail_bytes(int B, int T, int H) {
    validate_shape(B, T, H);
    return QueryTailPlan(B, T, H).total;
}

namespace {

// Reweight summary construction depends on preprocess' qmean/kmean/vscale,
// but is independent of V transpose and route selection.  A per-host-thread
// nonblocking stream lets those two branches overlap without exposing stream
// management through the Python API.  The main stream waits before exact
// attention consumes the quantized virtual K/V buffers.
struct SparkAuxStream {
    int device = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t preprocess_done = nullptr;
    cudaEvent_t summary_done = nullptr;

    void ensure() {
        int current = -1;
        cudaGetDevice(&current);
        if (stream && current == device) return;
        if (stream) {
            cudaEventDestroy(preprocess_done);
            cudaEventDestroy(summary_done);
            cudaStreamDestroy(stream);
        }
        device = current;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&preprocess_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&summary_done, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("spark_attn: failed to create auxiliary CUDA stream");
    }

    ~SparkAuxStream() {
        if (!stream) return;
        cudaEventDestroy(preprocess_done);
        cudaEventDestroy(summary_done);
        cudaStreamDestroy(stream);
    }
};

thread_local SparkAuxStream spark_aux_stream;

}  // namespace

// Plan dims and slot offsets, in the order sol_attn_plan_names lists them.
extern "C" const char* const sol_attn_plan_names[] = {
    "Tp", "NTB", "NPAD", "NQ",
    "qiP", "qs", "kiP", "ksb", "vTi", "vsc", "kciP", "kcs", "vcT", "thr", "cen8", "cens",
    "idx", "cnt", "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokIdx", "tokCnt", "tokRef", "tokHist", "tokBits", "tokTiles", "tokTileCnt",
    "gCen8", "gCens", "gRef", "gBits", "tokPartO", "tokPartM", "tokPartL",
    "scratch", "total", nullptr,
};
// Writes the values into out[0..count) and returns count; writes nothing if
// cap < count, so a caller with a fixed buffer can detect a grown Plan.
extern "C" int sol_attn_plan(int batch, int seq_len, int num_heads, int n_tok, int64_t* out, int cap) {
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, num_heads, n_tok);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ,
        (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksb, (int64_t)p.vTi,
        (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT, (int64_t)p.thr,
        (int64_t)p.cen8, (int64_t)p.cens, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.oPart,
        (int64_t)p.mPart, (int64_t)p.lPart, (int64_t)p.statsV, (int64_t)p.qmean,
        (int64_t)p.vRow, (int64_t)p.tokIdx, (int64_t)p.tokCnt, (int64_t)p.tokRef, (int64_t)p.tokHist,
        (int64_t)p.tokBits, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt,
        (int64_t)p.gCen8, (int64_t)p.gCens, (int64_t)p.gRef, (int64_t)p.gBits,
        (int64_t)p.tokPartO, (int64_t)p.tokPartM, (int64_t)p.tokPartL,
        (int64_t)p.scratch, (int64_t)p.total,
    };
    const int count = (int)(sizeof(v) / sizeof(v[0]));
    if (cap >= count)
        for (int i = 0; i < count; ++i) out[i] = v[i];
    return count;
}

// ---- chunked producer path ----
extern "C" void sol_producer_begin(void* workspace, int batch, int seq_len,
                                   int num_heads, int n_tok, cudaStream_t stream) {
    validate_shape(batch, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const size_t bh = (size_t)batch * num_heads;
    // route reads vcT's pad columns; statsV is an atomicMax accumulator
    cudaMemsetAsync(w + p.vcT, 0, bh * HD * p.NPAD * sizeof(uint16_t), stream);
    cudaMemsetAsync(w + p.statsV, 0, bh * HD * sizeof(float), stream);
}

extern "C" void sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream)
{
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    launch_sol_producer(qkv, fab, qw, kw, nullptr, nullptr, nullptr, kmean, vscale,
                        w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                        w + p.vTi, n_tok ? w + p.vRow : nullptr, w + p.vcT, w + p.scratch,
                        w + p.cen8, w + p.cens, w + p.qmean, w + p.statsV,
                        blen, rope_eps, rot_dim, t0, M, seq_len, p.Tp, num_heads,
                        p.NPAD, p.NQ, 0, stream);
}

// Experimental direct graft of the original BSA producer. It retains all
// original INT8 carrier/statistics work and additionally writes BF16 Q/K/V;
// Spark subsequently runs its current-step preprocess and route independently.
extern "C" void sol_producer_chunk_materialize(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    void* qout, void* kout, void* vout,
    float rope_eps, int rot_dim, int t0, int M,
    int batch, int seq_len, int num_heads, cudaStream_t stream)
{
    const Plan p(batch, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    launch_sol_producer(qkv, fab, qw, kw, qout, kout, vout, kmean, vscale,
                        w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                        w + p.vTi, nullptr, w + p.vcT, w + p.scratch,
                        w + p.cen8, w + p.cens, w + p.qmean, w + p.statsV,
                        nullptr, rope_eps, rot_dim, t0, M, seq_len, p.Tp,
                        num_heads, p.NPAD, p.NQ, t0, stream);
}

// vscale: the [B*H, HD] f32 scale the producer quantized V with.
// kmean_next / vamax_out ([B*H, HD] f32) receive this step's statistics.
extern "C" void launch_sol_attn_core(
    void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail,
    int batch, int seq_len, int num_heads,
    float tau, float scale, const void* ext_threshold, int topk_count,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int n_tok, cudaStream_t stream, void* query_tail_workspace, const void* exact_kmean)
{
    validate_shape(batch, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = (size_t)batch * num_heads * HD * sizeof(float);
    cudaMemcpyAsync(w + p.vsc, vscale, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr,
                      w + p.cen8, w + p.cens, kmean_next, blen,
                      batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                      tau, scale_log2, stream);
    run_route_exact(p, w, ext_threshold, out, blen, topk_count, tail, batch, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, scale_log2,
                    sol::SOL_BF16, n_tok, stream, query_tail_workspace, exact_kmean);
    cudaMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, cudaMemcpyDeviceToDevice, stream);
}

extern "C" void launch_sol_attn(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int num_heads, int head_dim, int elem,
    float tau, float scale, const void* key_bias,
    const void* ext_threshold, const void* blen, int topk_count, int tail,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int n_tok, cudaStream_t stream, void* query_tail_workspace)
{
    if (head_dim != HD)
        throw std::runtime_error("sol_attn supports head_dim 128, got " + std::to_string(head_dim));
    validate_shape(batch, seq_len, num_heads);
    validate_token_aug(n_tok);

    const Plan p(batch, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                          w + p.kciP, w + p.kcs, w + p.vcT, w + p.thr,
                          w + p.cen8, w + p.cens, w + p.vsc, w + p.qmean, w + p.scratch,
                          key_bias, blen,
                          batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ,
                          qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
                          tau, scale_log2, elem, nullptr, nullptr, 0, 0, 0, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, n_tok ? w + p.vRow : nullptr, batch, seq_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, nullptr, 0, 0, 0, stream);
    run_route_exact(p, w, ext_threshold, out, blen, topk_count, tail, batch, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, scale_log2, elem, n_tok, stream,
                    query_tail_workspace);
}

// Direct Spark-H3 path: official Sol preprocessing/routing/exact kernels with
// a global virtual-query tail.  Optional reblocking is fused into input loads
// and the exact output scatter; no legacy attention backend is involved.
extern "C" void launch_spark_attn(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    void* route_bits, void* anchor, void* ak, void* av, void* lm,
    void* rki, void* rksb, void* rv,
    int batch, int seq_len, int num_heads, int head_dim, int elem,
    int video_tokens, int anchor_bf16, int topk_count, int video_start,
    const void* query_permutation, const void* key_permutation,
    int permutation_index64,
    float tau, float scale, const void* ext_threshold,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h, cudaStream_t stream, int block_tail,
    int reweight, int force_local_blocks)
{
    if (head_dim != HD)
        throw std::runtime_error("spark_attn supports head_dim 128");
    // comfy-rust: the summaries read K and V with one row stride
    if (reweight && (ks_t != vs_t || batch != 1))
        throw std::runtime_error("spark_attn: K and V need one row stride, batch 1");
    validate_shape(batch, seq_len, num_heads);
    const Plan p(batch, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                          w + p.kciP, w + p.kcs, w + p.vcT, w + p.thr,
                          w + p.cen8, w + p.cens, w + p.vsc, w + p.qmean, w + p.scratch,
                          nullptr, nullptr,
                          batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ,
                          qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
                          tau, scale_log2, elem, query_permutation, key_permutation,
                          permutation_index64, video_tokens, video_start, stream);
    const int rtp = ((p.NTB + BLK - 1) / BLK) * BLK;
    const size_t bh = (size_t)batch * num_heads;
    const void* kmean = reinterpret_cast<const float*>(w + p.scratch) +
                        bh * p.NPAD * HD;
    if (reweight) {
    spark_aux_stream.ensure();
    cudaEventRecord(spark_aux_stream.preprocess_done, stream);
    cudaStreamWaitEvent(spark_aux_stream.stream, spark_aux_stream.preprocess_done, 0);
    launch_spark_reweight_tokens(
        w + p.qmean, k, v, kmean, w + p.vsc,
        anchor, ak, av, lm, rki, rksb, rv,
        batch, seq_len, num_heads, video_tokens, p.NQ, p.NTB, p.NPAD, rtp,
        key_permutation, permutation_index64,
        anchor_bf16,
        scale_log2, elem, ks_t, video_start, spark_aux_stream.stream);
    cudaEventRecord(spark_aux_stream.summary_done, spark_aux_stream.stream);
    } else {
        // Matched ablation: identical selector and tail consumer, ordinary
        // pooled KV instead of global-anchor weighted KV. No duplicate route.
        launch_sol_pooled_tokens(w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
            nullptr, rki, rksb, rv, w + p.scratch, nullptr,
            batch, seq_len, num_heads, p.NTB, p.NPAD, stream);
    }
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, nullptr,
                          batch, seq_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, key_permutation,
                          permutation_index64, video_tokens, video_start, stream);
    const void* thr = ext_threshold ? ext_threshold : (const void*)(w + p.thr);
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs,
                     w + p.vcT, w + p.vsc, thr,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, route_bits, nullptr, topk_count, 0,
                     force_local_blocks,
                     batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, scale_log2, stream);
    if (reweight) cudaStreamWaitEvent(stream, spark_aux_stream.summary_done, 0);
    if (block_tail)
        launch_spark_block_tail(w + p.cen8, w + p.cens, rki, rksb, rv, route_bits,
            w + p.oPart, w + p.mPart, w + p.lPart,
            batch * num_heads, p.NQ, p.NTB, rtp, scale_log2, stream);
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                     w + p.vTi, w + p.vsc, w + p.idx, w + p.cnt,
                     w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, nullptr,
                     block_tail ? nullptr : rv, block_tail ? nullptr : route_bits,
                     nullptr, block_tail ? 0 : p.NTB, out,
                     rki, rksb, rtp, 0,
                     query_permutation, permutation_index64, video_tokens, video_start,
                     batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("spark_attn: kernel launch failed: ") +
                                 cudaGetErrorString(err));
}

// Spark over the original Sol chunk producer's INT8 carriers. The caller has
// already streamed all fused QKV chunks into workspace. Optional head-wise
// permutations remap the carriers before routing, reweighting and exact attention.
extern "C" void launch_spark_attn_chunked_core(
    void* workspace, void* out, const void* stale_kmean, const void* vscale,
    void* kmean_next, void* vamax_out,
    void* route_bits, void* anchor, void* ak, void* av, void* lm,
    void* rki, void* rksb, void* rv,
    int seq_len, int num_heads, int video_tokens, int anchor_bf16,
    int topk_count, float tau, float scale,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int block_tail, int reweight, int force_local_blocks,
    void* temp_carrier, void* temp_scales,
    const void* query_permutation, const void* key_permutation,
    int permutation_index64, int video_start,
    cudaStream_t stream)
{
    validate_shape(1, seq_len, num_heads);
    const Plan p(1, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = (size_t)num_heads * HD * sizeof(float);
    cudaMemcpyAsync(w + p.vsc, vscale, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    const bool shared_layout = query_permutation && query_permutation == key_permutation;
    const size_t carrier_bytes = (size_t)num_heads * p.Tp * HD;
    const size_t scale_floats = (size_t)num_heads * p.Tp * 2;
    // For very short unaligned sequences, Q plus its scales is smaller than
    // the padded K carrier; retain the one-slot copy fallback in that case.
    const bool reuse_workspace = shared_layout && p.kiP - p.qiP >= carrier_bytes;
    const bool borrow_output = reuse_workspace && temp_carrier == out;
    const void* qi = borrow_output ? w + p.vTi : (reuse_workspace ? temp_carrier : w + p.qiP);
    const void* qs = reuse_workspace ? temp_scales : w + p.qs;
    const void* ki = reuse_workspace ? w + p.qiP : w + p.kiP;
    const void* ks = reuse_workspace ? (const void*)((float*)temp_scales + scale_floats / 2) : (const void*)(w + p.ksb);
    const void* vi = reuse_workspace ? w + p.kiP : w + p.vTi;
    if (query_permutation) {
        if (!key_permutation || !temp_carrier || !temp_scales)
            throw std::runtime_error("spark_attn_chunked: incomplete reblock buffers");
        launch_spark_carrier_reblock(
            w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi,
            w + p.qmean, w + p.cen8, w + p.cens, w + p.scratch, w + p.vcT,
            stale_kmean, w + p.vsc, temp_carrier, temp_scales,
            query_permutation, key_permutation, permutation_index64,
            seq_len, p.Tp, num_heads, p.NQ, p.NPAD, video_tokens,
            reuse_workspace ? 1 : 0, stream);
    }
    const int rtp = ((p.NTB + BLK - 1) / BLK) * BLK;
    if (reweight || borrow_output) {
        // Finish/route do not read Q. Preserve it in the dead V slot while
        // routing runs, then release the borrowed output before exact writes.
        spark_aux_stream.ensure();
        cudaEventRecord(spark_aux_stream.preprocess_done, stream);
        cudaStreamWaitEvent(spark_aux_stream.stream, spark_aux_stream.preprocess_done, 0);
        if (borrow_output)
            cudaMemcpyAsync(w + p.vTi, temp_carrier,
                (size_t)seq_len * num_heads * HD, cudaMemcpyDeviceToDevice,
                spark_aux_stream.stream);
    }
    if (reweight) {
        launch_spark_reweight_carriers(
            w + p.qmean, ki, ks, vi,
            stale_kmean, stale_kmean, w + p.vsc,
            anchor, ak, av, lm, rki, rksb, rv,
            1, seq_len, p.Tp, num_heads, video_tokens, p.NTB, p.NPAD, rtp,
            anchor_bf16, scale_log2, spark_aux_stream.stream);
    }
    if (reweight || borrow_output)
        cudaEventRecord(spark_aux_stream.summary_done, spark_aux_stream.stream);
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr,
                      w + p.cen8, w + p.cens, kmean_next, nullptr,
                      1, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                      tau, scale_log2, stream);
    if (!reweight) {
        launch_sol_pooled_tokens(w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
            nullptr, rki, rksb, rv, w + p.scratch, nullptr,
            1, seq_len, num_heads, p.NTB, p.NPAD, stream);
    }
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs,
                     w + p.vcT, w + p.vsc, w + p.thr,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, route_bits, nullptr, topk_count, 0,
                     force_local_blocks, 1, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, scale_log2, stream);
    if (reweight || borrow_output) cudaStreamWaitEvent(stream, spark_aux_stream.summary_done, 0);
    if (block_tail)
        launch_spark_block_tail(w + p.cen8, w + p.cens, rki, rksb, rv, route_bits,
            w + p.oPart, w + p.mPart, w + p.lPart,
            num_heads, p.NQ, p.NTB, rtp, scale_log2, stream);
    launch_sol_exact(qi, qs, ki, ks,
                     vi, w + p.vsc, w + p.idx, w + p.cnt,
                     w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, nullptr,
                     block_tail ? nullptr : rv, block_tail ? nullptr : route_bits,
                     nullptr, block_tail ? 0 : p.NTB, out,
                     rki, rksb, rtp, 0, query_permutation,
                     permutation_index64, video_tokens, video_start,
                     1, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, sol::SOL_BF16, stream);
    cudaMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("spark_attn_chunked: kernel launch failed: ") +
                                 cudaGetErrorString(err));
}
