// Spark-H3 block-sparse attention (Tang et al., arXiv 2611.24256; github.com/zechengtang/Spark-H3 at 916ee61) on
// MiniMax H3's rows. Batch 1, head dim 128; q/k/v are post-rope bf16 [T, H, 128] with any row and head stride, the
// output is contiguous [T, H, 128]. The rows are a prefix (text, conditions, audio) of `video_start` rows, then the
// video's `video` rows.
//
// The attention itself is Spark-H3's patch of comfy-kitchen's Sol-Attn kernels (vendor/sage, `launch_spark_attn`),
// with the video read first and the prefix after it: the video's 64-row key blocks are routed top-k by their int8
// centroids, every block holding a prefix row or the video's last partial rows is exact for every query and attends
// everything, and each query attends the blocks it didn't route through their summaries around the mean video query
// (the anchor-weighted key and value and the block's log-mass).
//
// The reblock, Spark-H3's landmark-tree-v2 on its ComfyUI defaults ("q_reuse_k", fanout 16 in powers of two, 32
// midpoint landmarks, cosine, two centre updates, parent order), reorders each head's video rows so that rows with
// similar keys share a 64-row block. Ported from its PyTorch reference (h3_sparse_attention/landmark_v2_terminal.py's
// node_split_reference, landmark_tree_v2.py, reblock_hierarchy.py, mahalanobis_kmeans.py):
//   features   the video's keys times the Cholesky factor of the queries' non-centred second moment, sampled at the
//              midpoints of the video's 3-D Hilbert order (one sample per 64 rows), with a trace-scaled ridge
//   remainder  the video's rows past a multiple of 64 with the largest feature norm go last, outside the tree
//   tree       each node of b > 1 blocks splits into the largest power of two up to 16 children, budgets halved
//              (ceil first); 32 midpoint landmarks fit a binary proxy tree whose directions split the node's rows by
//              capacity, ties by row; children keep their parent's order and split again with fresh landmarks
// Queries reuse the keys' order. The host gives the Hilbert samples and the tree's levels (`spark_levels` in h3.rs).
#include "common.cuh"

#include <cstdint>
#include <mma.h>
#include <exception>

extern "C" int sol_attn_plan(int batch, int seq_len, int num_heads, int n_tok, int64_t* out, int cap);
extern "C" void launch_spark_attn(const void* q, const void* k, const void* v, void* out, void* workspace, void* route_bits,
                                  void* anchor, void* ak, void* av, void* lm, void* rki, void* rksb, void* rv, int batch,
                                  int seq_len, int num_heads, int head_dim, int elem, int video_tokens, int anchor_bf16,
                                  int topk_count, int video_start, const void* query_permutation,
                                  const void* key_permutation, int permutation_index64, float tau, float scale,
                                  const void* ext_threshold, int sink_start, int sink_end, int sink_q_start,
                                  int sink_q_end, int64_t qs_b, int64_t qs_t, int64_t qs_h, int64_t ks_b, int64_t ks_t,
                                  int64_t ks_h, int64_t vs_b, int64_t vs_t, int64_t vs_h, cudaStream_t stream,
                                  int block_tail, int reweight, int force_local_blocks);

namespace spark {

constexpr int D = 128;
constexpr int BLK = 64;
constexpr int LM = 32;       // landmarks per node
constexpr int MAXC = 16;     // children per node
constexpr int MAXR = MAXC - 1;  // proxy records per node
constexpr int SLOTS = 2 * MAXC - 1;
constexpr int SC = 16;       // score stride per row: the records, padded
constexpr int LEVEL_THREADS = 512;
constexpr int LEVEL_WARPS = LEVEL_THREADS / 32;

inline size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

// The attention's buffers besides the Sol workspace, as Spark-H3's `spark_attn` allocates them.
struct Aux {
    size_t bits, anchor, ak, av, lm, rki, rksb, rv, total;
    Aux(int t, int h) {
        const size_t ntb = (t + BLK - 1) / BLK, words = (ntb + 31) / 32, rtp = (ntb + BLK - 1) / BLK * BLK;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align256(o + bytes); return s; };
        bits = take(h * ntb * words * 4);
        anchor = take(h * D * 4);
        ak = take(h * ntb * D * 2);
        av = take(h * ntb * D * 2);
        lm = take(h * ntb * 4);
        rki = take(h * rtp * D);
        rksb = take(h * rtp * 8);
        rv = take(h * rtp * D);
        total = o;
    }
};

// One head chunk's reblock scratch.
struct Scratch {
    size_t moment, factor, feat, scores, tags, cur, nxt, norms, total;
    Scratch(int video, int hc) {
        const size_t v = video, n = hc;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align256(o + bytes); return s; };
        moment = take(n * D * D * 4);
        factor = take(n * D * D * 2);
        feat = take(n * v * D * 2);
        scores = take(n * v * SC * 4);
        tags = take(n * v);
        cur = take(n * v * 4);
        nxt = take(n * v * 4);
        norms = take(n * v * 4);
        total = o;
    }
};

// ---- the metric ----

#if HAS_SM80
// m[h] = sum over the samples of q q^T / n, for the video's rows `samples` (relative to `video_start`). One CTA per
// head, 256 threads, each an 8x8 tile of the 128x128 result over 64-sample tiles.
__global__ void moment_kernel(const bf16* q, int64_t rs, int64_t hs, int video_start, const int* samples, int n, int h0,
                              float* m) {
    __shared__ float tile[64][D + 1];
    const int hh = blockIdx.x, head = h0 + hh, tid = threadIdx.x;
    const int ti = tid / 16, tj = tid % 16;
    float acc[8][8] = {};
    for (int s0 = 0; s0 < n; s0 += 64) {
        __syncthreads();
        for (int i = tid; i < 64 * D; i += 256) {
            const int r = i / D, d = i % D;
            tile[r][d] = s0 + r < n ? __bfloat162float(q[(int64_t)(video_start + samples[s0 + r]) * rs + (int64_t)head * hs + d]) : 0.f;
        }
        __syncthreads();
        for (int r = 0; r < 64; ++r) {
            float a[8], b[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                a[x] = tile[r][ti * 8 + x];
                b[x] = tile[r][tj * 8 + x];
            }
#pragma unroll
            for (int x = 0; x < 8; ++x)
#pragma unroll
                for (int y = 0; y < 8; ++y) acc[x][y] = fmaf(a[x], b[y], acc[x][y]);
        }
    }
    float* out = m + (int64_t)hh * D * D;
#pragma unroll
    for (int x = 0; x < 8; ++x)
#pragma unroll
        for (int y = 0; y < 8; ++y) out[(ti * 8 + x) * D + tj * 8 + y] = acc[x][y] / (float)n;
}
#endif  // HAS_SM80

#if HAS_SM80
// The ridge (eps times the mean of the diagonal) and the lower Cholesky factor, as bf16 [128, 128] with zeros above
// the diagonal. One CTA of 128 threads per head, the matrix in 64 KB of shared memory.
__global__ void cholesky_kernel(const float* m, float eps, bf16* factor) {
    extern __shared__ float a[];  // [D][D + 1]
    __shared__ float red[33];
    const int hh = blockIdx.x, i = threadIdx.x;
    constexpr int P = D + 1;
    const float* src = m + (int64_t)hh * D * D;
    for (int j = 0; j < D; ++j) a[i * P + j] = src[i * D + j];
    __syncthreads();
    const float trace = block_sum(a[i * P + i], red) / (float)D;
    a[i * P + i] += eps * trace;
    __syncthreads();
    for (int k = 0; k < D; ++k) {
        if (i == k) a[k * P + k] = sqrtf(fmaxf(a[k * P + k], 1e-30f));
        __syncthreads();
        if (i > k) a[i * P + k] /= a[k * P + k];
        __syncthreads();
        if (i > k) {
            const float lik = a[i * P + k];
            for (int j = k + 1; j <= i; ++j) a[i * P + j] -= lik * a[j * P + k];
        }
        __syncthreads();
    }
    bf16* out = factor + (int64_t)hh * D * D;
    for (int j = 0; j < D; ++j) out[i * D + j] = __float2bfloat16(j <= i ? a[i * P + j] : 0.f);
}
#endif  // HAS_SM80

// feat[h][t] = k[video_start + t] @ L, bf16 from f32 sums on tensor cores, as Spark-H3's bf16 bmm. Grid
// (ceil(video / 64), heads), 256 threads: warp w makes rows 16 (w / 2) .. +16 and columns 64 (w % 2) .. +64.
constexpr int PROJ_SMEM = (D * D + 64 * D) * 2;  // L and the rows as bf16; the f32 results reuse it
#if HAS_SM80
__global__ void __launch_bounds__(256) project_kernel(const bf16* k, int64_t rs, int64_t hs, int video_start, int video,
                                                      int h0, const bf16* factor, bf16* feat) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char proj_sm[];
    bf16* L = (bf16*)proj_sm;  // [D][D]
    bf16* x = L + D * D;       // [64][D]
    float* o = (float*)proj_sm;  // [64][D], after the products
    const int hh = blockIdx.y, head = h0 + hh, tid = threadIdx.x, warp = tid >> 5, t0 = blockIdx.x * 64;
    const int rows = min(64, video - t0);
    const uint4* f = (const uint4*)(factor + (int64_t)hh * D * D);
    for (int i = tid; i < D * D / 8; i += 256) ((uint4*)L)[i] = f[i];
    for (int i = tid; i < 64 * D / 8; i += 256) {
        const int r = i / (D / 8), c = i % (D / 8);
        ((uint4*)x)[i] = r < rows ? *(const uint4*)(k + (int64_t)(video_start + t0 + r) * rs + (int64_t)head * hs + c * 8)
                                  : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int r0 = (warp >> 1) * 16, c0 = (warp & 1) * 64;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) wmma::fill_fragment(acc[c], 0.f);
#pragma unroll
    for (int kk = 0; kk < D; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
        wmma::load_matrix_sync(a, x + r0 * D + kk, D);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
            wmma::load_matrix_sync(b, L + kk * D + c0 + c * 16, D);
            wmma::mma_sync(acc[c], a, b, acc[c]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; ++c) wmma::store_matrix_sync(o + r0 * D + c0 + c * 16, acc[c], D, wmma::mem_row_major);
    __syncthreads();
    bf16* out = feat + ((int64_t)hh * video + t0) * D;
    for (int i = tid; i < rows * D / 2; i += 256)
        ((__nv_bfloat162*)out)[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
}
#endif  // HAS_SM80

// ---- block scan helpers ----

#if HAS_SM80
// Exclusive prefix sum of `v` over the block, and the block's total.
__device__ int block_excl_scan(int v, int* tot, int* warp_sums) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < nw ? warp_sums[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < nw) warp_sums[lane] = w;
    }
    __syncthreads();
    const int before = (warp ? warp_sums[warp - 1] : 0) + x - v;
    *tot = warp_sums[nw - 1];
    __syncthreads();
    return before;
}
#endif  // HAS_SM80

// ---- the remainder ----

#if HAS_SM80
// Per head (one CTA of 1024 threads): the video's `video % 64` rows of largest squared feature norm (ties to the lower
// row) go last in row order, the others first in row order, into both cur and nxt.
__global__ void remainder_kernel(const bf16* feat, int video, uint32_t* norms, int* cur, int* nxt) {
    __shared__ uint32_t hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_k;
    const int hh = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rem = video % BLK, act = video - rem;
    int* c = cur + (int64_t)hh * video;
    int* n = nxt + (int64_t)hh * video;
    if (rem == 0) {
        for (int t = tid; t < video; t += blockDim.x) c[t] = n[t] = t;
        return;
    }
    const bf16* f = feat + (int64_t)hh * video * D;
    uint32_t* nb = norms + (int64_t)hh * video;
    // squared norms, a warp per row; non-negative floats order as their bits
    for (int t = warp; t < video; t += blockDim.x / 32) {
        float s = 0.f;
        for (int d = lane; d < D; d += 32) {
            const float x = __bfloat162float(f[(int64_t)t * D + d]);
            s = fmaf(x, x, s);
        }
        s = warp_sum(s);
        if (lane == 0) nb[t] = __float_as_uint(s);
    }
    // the rem-th largest, a byte at a time
    if (tid == 0) {
        s_prefix = 0;
        s_k = rem;
    }
    __syncthreads();
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        for (int t = tid; t < video; t += blockDim.x)
            if ((nb[t] & mask) == prefix) atomicAdd(&hist[(nb[t] >> shift) & 255], 1u);
        __syncthreads();
        if (tid == 0) {
            int k = s_k, cum = 0;
            for (int b = 255; b >= 0; --b) {
                if (cum + (int)hist[b] >= k) {
                    s_k = k - cum;
                    s_prefix = prefix | ((uint32_t)b << shift);
                    break;
                }
                cum += hist[b];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t thr = s_prefix;
    const int ties = s_k;  // rows equal to thr that go to the remainder, the lowest first
    int eq_run = 0, ex_run = 0;
    for (int t0 = 0; t0 < video; t0 += blockDim.x) {
        const int t = t0 + tid;
        const bool live = t < video;
        const uint32_t v = live ? nb[t] : 0;
        const int eq = live && v == thr;
        int eq_tot;
        const int eq_before = block_excl_scan(eq, &eq_tot, warp_sums);
        const int ex = live && (v > thr || (eq && eq_run + eq_before < ties));
        int ex_tot;
        const int ex_before = block_excl_scan(ex, &ex_tot, warp_sums);
        if (live) {
            const int at = ex ? act + ex_run + ex_before : t - (ex_run + ex_before);
            c[at] = n[at] = t;
        }
        eq_run += eq_tot;
        ex_run += ex_tot;
    }
}
#endif  // HAS_SM80

// ---- one level of the tree ----

struct Record {
    int slot, lc, rc, lt, rt, depth;  // tags: >= 0 another record, < 0 the leaf child -1 - tag
};

__device__ __forceinline__ uint64_t score_key(float s, int row) {
    if (s == 0.f) s = 0.f;  // -0 as +0
    const uint32_t b = __float_as_uint(s);
    const uint32_t ordered = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return ((uint64_t)ordered << 32) | (uint32_t)row;
}

#if HAS_SM80
// The proxy split of record r by one warp, lane i landmark i: the farthest valid pair seeds the two centres, two
// rounds assign the landmarks by capacity along the centres' unit difference and move each centre to its weighted
// raw mean. Writes the record's direction and its children's landmark weights.
__device__ void proxy_split(int r, const Record* rec, const bf16 (*cen)[D], const float (*unit)[D + 1], const float (*dist)[LM + 1],
                            int (*wts)[LM], float (*dirs)[D], float* dir_scratch) {
    const int lane = threadIdx.x & 31;
    const Record R = rec[r];
    const int w = wts[R.slot][lane];
    const bool valid = w > 0;
    const unsigned vmask = __ballot_sync(0xffffffffu, valid);
    int first, second;
    if (__popc(vmask) < 2) {
        first = second = __ffs(vmask) - 1;
    } else {
        float best = -INFINITY;
        int idx = LM * LM;
        if (valid)
            for (int j = lane + 1; j < LM; ++j)
                if ((vmask >> j) & 1) {
                    const float dd = dist[lane][j];
                    if (dd > best) {
                        best = dd;
                        idx = lane * LM + j;
                    }
                }
        float top = best;
#pragma unroll
        for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        int pick = best == top ? idx : LM * LM;
#pragma unroll
        for (int o = 16; o; o >>= 1) pick = min(pick, __shfl_xor_sync(0xffffffffu, pick, o));
        first = pick / LM;
        second = pick % LM;
    }
    // each lane holds dims lane*4 .. lane*4+3 of the centres
    float left[4], right[4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
        left[x] = __bfloat162float(cen[first][lane * 4 + x]);
        right[x] = __bfloat162float(cen[second][lane * 4 + x]);
    }
    int lw = 0, rw = w;
    auto direction = [&](float* dir) {
        float nl = 0.f, nr = 0.f;
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            nl = fmaf(left[x], left[x], nl);
            nr = fmaf(right[x], right[x], nr);
        }
        nl = fmaxf(sqrtf(warp_sum(nl)), 1e-12f);
        nr = fmaxf(sqrtf(warp_sum(nr)), 1e-12f);
#pragma unroll
        for (int x = 0; x < 4; ++x) dir[x] = right[x] / nr - left[x] / nl;
    };
    for (int it = 0; it < 2; ++it) {
        float dir[4];
        direction(dir);
#pragma unroll
        for (int x = 0; x < 4; ++x) dir_scratch[lane * 4 + x] = dir[x];
        __syncwarp();
        float delta = 0.f;
        for (int d = 0; d < D; ++d) delta = fmaf(unit[lane][d], dir_scratch[d], delta);
        __syncwarp();
        // stable rank by (delta, landmark), the weight before it in that order, and what fits on the left
        int rank = 0, before = 0;
        for (int j = 0; j < LM; ++j) {
            const float dj = __shfl_sync(0xffffffffu, delta, j);
            const int wj = __shfl_sync(0xffffffffu, w, j);
            const bool earlier = dj < delta || (dj == delta && j < lane);
            rank += earlier;
            before += earlier ? wj : 0;
        }
        (void)rank;
        lw = min(max(R.lc - before, 0), w);
        rw = w - lw;
        float nl[4] = {}, nr[4] = {};
        for (int j = 0; j < LM; ++j) {
            const float a = (float)__shfl_sync(0xffffffffu, lw, j), b = (float)__shfl_sync(0xffffffffu, rw, j);
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const float c = __bfloat162float(cen[j][lane * 4 + x]);
                nl[x] = fmaf(a, c, nl[x]);
                nr[x] = fmaf(b, c, nr[x]);
            }
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            left[x] = nl[x] / (float)R.lc;
            right[x] = nr[x] / (float)R.rc;
        }
    }
    float dir[4];
    direction(dir);
#pragma unroll
    for (int x = 0; x < 4; ++x) dirs[r][lane * 4 + x] = dir[x];
    wts[2 * r + 1][lane] = lw;
    wts[2 * r + 2][lane] = rw;
}
#endif  // HAS_SM80

#if HAS_SM80
// One level: each CTA splits one node of `budget` blocks starting at block `start` (nodes[i] = (start, budget)) of
// one head, from cur into nxt; nodes of one block are copied.
__global__ void __launch_bounds__(LEVEL_THREADS) level_kernel(const bf16* feat, int video, const int2* nodes,
                                                              const int* cur, int* nxt, float* scores, uint8_t* tags) {
    // static shared memory stays under 48 KB: the landmarks are bf16 (they are feature rows), their unit vectors share
    // a pool with the routing's histograms, and at most 8 records (the 16 children's last depth) split at once
    __shared__ bf16 cen[LM][D];
    // rows padded by one word: a warp reads a column of them, a row per lane
    __shared__ __align__(16) unsigned char pool[LM * (D + 1) * 4];
    float (*unit)[D + 1] = (float (*)[D + 1])pool;
    uint32_t (*hist)[256] = (uint32_t (*)[256])pool;
    __shared__ float cnorm[LM];
    __shared__ float dist[LM][LM + 1];
    __shared__ int wts[SLOTS][LM];
    __shared__ float dirs[MAXR][D];
    __shared__ float dir_scratch[MAXC / 2][D];
    __shared__ Record rec[MAXR];
    __shared__ int n_rec, max_depth, n_child;
    __shared__ int caps[MAXC], offs[MAXC], run[MAXC];
    __shared__ uint64_t prefix[MAXR];
    __shared__ int kth[MAXR];
    __shared__ int tie[MAXC / 2], need[MAXC / 2], slot_of[MAXR];
    __shared__ int warp_cnt[LEVEL_WARPS][MAXC];

    const int hh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int2 node = nodes[blockIdx.x];
    const int start = node.x * BLK, budget = node.y, n = budget * BLK;
    const int* in = cur + (int64_t)hh * video + start;
    int* out = nxt + (int64_t)hh * video + start;
    if (budget == 1) {
        for (int p = tid; p < BLK; p += blockDim.x) out[p] = in[p];
        return;
    }
    const bf16* f = feat + (int64_t)hh * video * D;
    float* sc = scores + ((int64_t)hh * video + start) * SC;
    uint8_t* tg = tags + (int64_t)hh * video + start;

    // children: the largest power of two up to 16, budgets halved ceil-first; then the proxy records breadth first
    if (tid == 0) {
        int count = 1;
        while (count * 2 <= min(budget, MAXC)) count *= 2;
        int b[MAXC], nb = 1;
        b[0] = budget;
        while (nb < count) {
            int t[MAXC];
            for (int i = 0; i < nb; ++i) {
                t[2 * i] = (b[i] + 1) / 2;
                t[2 * i + 1] = b[i] / 2;
            }
            nb *= 2;
            for (int i = 0; i < nb; ++i) b[i] = t[i];
        }
        n_child = count;
        int o = 0;
        for (int i = 0; i < count; ++i) {
            caps[i] = b[i] * BLK;
            offs[i] = o;
            run[i] = 0;
            o += caps[i];
        }
        // split_topology: (start, end, slot, depth) pending ranges of children
        int ps[2 * MAXC], pe[2 * MAXC], pslot[2 * MAXC], pd[2 * MAXC], np = 0, nr = 0, md = 0;
        if (count > 1) {
            ps[0] = 0;
            pe[0] = count;
            pslot[0] = 0;
            pd[0] = 0;
            np = 1;
        }
        for (int q = 0; q < np; ++q) {
            const int a = ps[q], e = pe[q], mid = a + (e - a + 1) / 2, id = nr++;
            Record R;
            R.slot = pslot[q];
            R.depth = pd[q];
            R.lc = 0;
            R.rc = 0;
            for (int i = a; i < mid; ++i) R.lc += caps[i];
            for (int i = mid; i < e; ++i) R.rc += caps[i];
            const int ranges[2][3] = {{a, mid, 2 * id + 1}, {mid, e, 2 * id + 2}};
            int tagv[2];
            for (int s = 0; s < 2; ++s) {
                if (ranges[s][1] - ranges[s][0] == 1) {
                    tagv[s] = -1 - ranges[s][0];
                } else {
                    tagv[s] = np;
                    ps[np] = ranges[s][0];
                    pe[np] = ranges[s][1];
                    pslot[np] = ranges[s][2];
                    pd[np] = pd[q] + 1;
                    ++np;
                }
            }
            R.lt = tagv[0];
            R.rt = tagv[1];
            rec[id] = R;
            md = max(md, R.depth);
        }
        n_rec = nr;
        max_depth = md;
    }
    // landmarks: the midpoints of 32 equal ranges of the node's rows, weighted by the ranges' sizes
    for (int i = tid; i < LM * D; i += blockDim.x) {
        const int l = i / D, d = i % D;
        const int s = l * n / LM, e = (l + 1) * n / LM;
        cen[l][d] = f[(int64_t)in[s + (e - s) / 2] * D + d];
        if (d == 0) wts[0][l] = e - s;
    }
    __syncthreads();
    for (int l = warp; l < LM; l += LEVEL_WARPS) {
        float s = 0.f;
        for (int d = lane; d < D; d += 32) {
            const float c = __bfloat162float(cen[l][d]);
            s = fmaf(c, c, s);
        }
        s = warp_sum(s);
        if (lane == 0) cnorm[l] = fmaxf(sqrtf(s), 1e-12f);
    }
    __syncthreads();
    for (int i = tid; i < LM * D; i += blockDim.x) unit[i / D][i % D] = __bfloat162float(cen[i / D][i % D]) / cnorm[i / D];
    __syncthreads();
    for (int i = tid; i < LM * LM; i += blockDim.x) {
        const int a = i / LM, b = i % LM;
        float s = 0.f;
        for (int d = 0; d < D; ++d) s = fmaf(unit[a][d], unit[b][d], s);
        dist[a][b] = 1.f - s;
    }
    __syncthreads();
    // the proxy tree, a depth at a time, a warp per record
    for (int dep = 0; dep <= max_depth; ++dep) {
        int seen = 0;
        for (int r = 0; r < n_rec; ++r) {
            if (rec[r].depth != dep) continue;
            if (seen == warp) proxy_split(r, rec, cen, unit, dist, wts, dirs, dir_scratch[warp]);
            ++seen;
        }
        __syncthreads();
    }
    // every row's cosine to every record's direction: a warp per row, SCORE_ROWS rows at a time so that their loads
    // overlap; lane r stores record r's
    const int nr = n_rec;
    constexpr int SCORE_ROWS = 4;
    for (int p0 = warp * SCORE_ROWS; p0 < n; p0 += LEVEL_WARPS * SCORE_ROWS) {
        float v[SCORE_ROWS][4], inv[SCORE_ROWS], mine[SCORE_ROWS];
#pragma unroll
        for (int i = 0; i < SCORE_ROWS; ++i) {
            const int p = min(p0 + i, n - 1);
            const uint2 raw = *(const uint2*)(f + (int64_t)in[p] * D + lane * 4);
            const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x, hi = *(const __nv_bfloat162*)&raw.y;
            v[i][0] = __low2float(lo);
            v[i][1] = __high2float(lo);
            v[i][2] = __low2float(hi);
            v[i][3] = __high2float(hi);
            mine[i] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < SCORE_ROWS; ++i) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) s = fmaf(v[i][k], v[i][k], s);
            inv[i] = 1.f / fmaxf(sqrtf(warp_sum(s)), 1e-12f);
        }
        for (int r = 0; r < nr; ++r) {
#pragma unroll
            for (int i = 0; i < SCORE_ROWS; ++i) {
                float dot = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) dot = fmaf(v[i][k] * inv[i], dirs[r][lane * 4 + k], dot);
                dot = warp_sum(dot);
                if (lane == r) mine[i] = dot;
            }
        }
#pragma unroll
        for (int i = 0; i < SCORE_ROWS; ++i) {
            const int p = p0 + i;
            if (p >= n) break;
            if (lane < nr) sc[(int64_t)p * SC + lane] = mine[i];
            if (lane == 0) tg[p] = 0;
        }
    }
    __syncthreads();
    // route a depth at a time: each record keeps its lc smallest (score, row) on the left
    for (int dep = 0; dep <= max_depth; ++dep) {
        int ids[MAXC / 2], cnt = 0;
        for (int r = 0; r < nr; ++r)
            if (rec[r].depth == dep) ids[cnt++] = r;
        if (tid < cnt) {
            prefix[ids[tid]] = 0;
            kth[ids[tid]] = rec[ids[tid]].lc;
        }
        if (tid < MAXR) {
            int sl = -1;
            for (int i = 0; i < cnt; ++i)
                if (ids[i] == tid) sl = i;
            slot_of[tid] = sl;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (shift == 24) {
                // the score's bits are fixed: the row's are needed only where the kth key's score is shared by rows
                // on both sides of the cut. Elsewhere every row with that score goes left.
                if (tid < cnt) need[tid] = kth[ids[tid]] < tie[tid];
                __syncthreads();
                bool any = false;
                for (int i = 0; i < cnt; ++i) any |= need[i] != 0;
                if (tid < cnt && !need[tid]) prefix[ids[tid]] |= 0xffffffffull;
                __syncthreads();
                if (!any) break;
            }
            for (int i = tid; i < cnt * 256; i += blockDim.x) hist[i / 256][i % 256] = 0;
            __syncthreads();
            const uint64_t high = shift == 56 ? 0 : ~0ull << (shift + 8);
            for (int p = tid; p < n; p += blockDim.x) {
                const int r = tg[p];
                if (r >= MAXR) continue;
                const int slot = slot_of[r];
                if (slot < 0 || (shift < 32 && !need[slot])) continue;
                const uint64_t key = score_key(sc[(int64_t)p * SC + r], in[p]);
                if ((key & high) != (prefix[r] & high)) continue;
                atomicAdd(&hist[slot][(key >> shift) & 255], 1u);
            }
            __syncthreads();
            if (tid < cnt && (shift >= 32 || need[tid])) {
                const int r = ids[tid];
                int k = kth[r], cum = 0;
                for (int b = 0; b < 256; ++b) {
                    if (cum + (int)hist[tid][b] >= k) {
                        kth[r] = k - cum;
                        prefix[r] |= (uint64_t)b << shift;
                        if (shift == 32) tie[tid] = hist[tid][b];
                        break;
                    }
                    cum += hist[tid][b];
                }
            }
            __syncthreads();
        }
        for (int p = tid; p < n; p += blockDim.x) {
            const int r = tg[p];
            if (r >= MAXR || rec[r].depth != dep) continue;
            const uint64_t key = score_key(sc[(int64_t)p * SC + r], in[p]);
            const int t = key <= prefix[r] ? rec[r].lt : rec[r].rt;
            tg[p] = (uint8_t)(t >= 0 ? t : 128 + (-1 - t));
        }
        __syncthreads();
    }
    // the children in order, each in its parent's order
    for (int p0 = 0; p0 < n; p0 += blockDim.x) {
        const int p = p0 + tid;
        const bool live = p < n;
        const int c = live ? tg[p] - 128 : MAXC;
        for (int i = tid; i < LEVEL_WARPS * MAXC; i += blockDim.x) warp_cnt[i / MAXC][i % MAXC] = 0;
        __syncthreads();
        const unsigned peers = __match_any_sync(0xffffffffu, c);
        const int rank = __popc(peers & ((1u << lane) - 1));
        if (live && rank == 0) warp_cnt[warp][c] = __popc(peers);
        __syncthreads();
        int base = 0;
        if (live) {
            base = run[c];
            for (int w = 0; w < warp; ++w) base += warp_cnt[w][c];
        }
        __syncthreads();
        if (tid < n_child)
            for (int w = 0; w < LEVEL_WARPS; ++w) run[tid] += warp_cnt[w][tid];
        if (live) out[offs[c] + base + rank] = in[p];
        __syncthreads();
    }
}
#endif  // HAS_SM80

}  // namespace spark

using namespace spark;

// Bytes of the attention's own buffers for `t` rows and `h` heads, besides the Sol workspace (gpu_sol_attn_workspace
// with no extra tokens).
GPU_API int64_t gpu_spark_aux_bytes(int t, int h) { return (int64_t)Aux(t, h).total; }

// Bytes of the reblock's scratch for `hc` heads of `video` rows.
GPU_API int64_t gpu_spark_reblock_bytes(int video, int hc) { return (int64_t)Scratch(video, hc).total; }

// Heads h0 .. h0 + hc of the video's reblock into perm [H, video] (int32, rows relative to video_start). `samples`
// holds the `n` Hilbert midpoints, `levels` the tree's levels: level i is the (first block, blocks) pairs
// levels[level_at[i] .. level_at[i + 1]).
GPU_API int gpu_spark_reblock(const void* q, const void* k, int64_t rs, int64_t hs, int video_start, int video, int h0,
                              int hc, const int* samples, int n, const int* levels, const int* level_at, int n_levels,
                              float eps, void* scratch, int* perm, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (video < BLK || n < 1 || hc < 1) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const Scratch s(video, hc);
    char* w = (char*)scratch;
    float* moment = (float*)(w + s.moment);
    bf16* factor = (bf16*)(w + s.factor);
    bf16* feat = (bf16*)(w + s.feat);
    int* cur = (int*)(w + s.cur);
    int* nxt = (int*)(w + s.nxt);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(cholesky_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, D * (D + 1) * 4);
        cudaFuncSetAttribute(project_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, PROJ_SMEM);
        configured = true;
    }
    moment_kernel<<<hc, 256, 0, st>>>((const bf16*)q, rs, hs, video_start, samples, n, h0, moment);
    cholesky_kernel<<<hc, D, D * (D + 1) * 4, st>>>(moment, eps, factor);
    project_kernel<<<dim3((video + 63) / 64, hc), 256, PROJ_SMEM, st>>>((const bf16*)k, rs, hs, video_start, video, h0,
                                                                              factor, feat);
    remainder_kernel<<<hc, 1024, 0, st>>>(feat, video, (uint32_t*)(w + s.norms), cur, nxt);
    for (int i = 0; i < n_levels; ++i) {
        const int nodes = level_at[i + 1] - level_at[i];
        level_kernel<<<dim3(nodes, hc), LEVEL_THREADS, 0, st>>>(feat, video, (const int2*)levels + level_at[i], cur, nxt,
                                                                (float*)(w + s.scores), (uint8_t*)(w + s.tags));
        int* t = cur;
        cur = nxt;
        nxt = t;
    }
    KCHECK();
    return (int)cudaMemcpyAsync(perm + (int64_t)h0 * video, cur, (size_t)hc * video * 4, cudaMemcpyDeviceToDevice, st);
#else
    return -402;
#endif
}

// Spark-H3's attention over `t` rows: the prefix's `video_start` rows, then the video's `video`. `perm` [H, video]
// (or null) orders each head's video rows for both queries and keys. `topk` key blocks of the video's full blocks are
// exact per query block, besides the prefix and the video's last partial block; -1 routes every block exactly.
// `reweight` 0 summarises the unrouted blocks by their plain means instead of the anchor's weights.
GPU_API int gpu_spark_attn(const void* q, const void* k, const void* v, void* out, void* ws, void* aux, int t, int h,
                           int64_t rs, int64_t hs, int video_start, int video, int topk, const int* perm, int reweight,
                           void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (t <= 0 || video <= 0 || video_start + video != t || rs % 8 || hs % 8 || (uintptr_t)q % 16 || (uintptr_t)k % 16 ||
        (uintptr_t)v % 16)
        return -1;
    const Aux a(t, h);
    char* x = (char*)aux;
    const int ntb = (t + BLK - 1) / BLK, sink = video / BLK;
    const float scale = 0.08838834764831845f;  // 128^-0.5
    try {
        // all exact: Spark-H3's topk_ratio 1 is tau routing at -1e9
        launch_spark_attn(q, k, v, out, ws, x + a.bits, x + a.anchor, x + a.ak, x + a.av, x + a.lm, x + a.rki, x + a.rksb,
                          x + a.rv, 1, t, h, D, 0, video, 0, topk, video_start, perm, perm, 0, topk < 0 ? -1e9f : 1.0f,
                          scale, nullptr, sink, ntb, sink, ntb, rs * t, rs, hs, rs * t, rs, hs, rs * t, rs, hs,
                          (cudaStream_t)stream, 0, reweight, perm ? 0 : 1);
    } catch (const std::exception&) {
        return -2;
    }
    KCHECK();
    return 0;
#else
    return -402;
#endif
}
