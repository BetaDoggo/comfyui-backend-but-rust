// MAGI-2: its 4-bit and trellis-coded weights, the hyper-connections around every branch, attention with sinks, the fixed
// set of experts, and the video and audio decoders. Rows are tokens; the residual is four streams of a row side by side.
#include "common.cuh"
#include <cuda_fp8.h>

namespace {

inline unsigned blocks_of(int64_t n) { return (unsigned)((n + 255) / 256); }

__device__ __forceinline__ float fp8_e4m3(uint8_t v) { return __half2float(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)); }

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------
// Two 4-bit codes a byte, low nibble first, through a codebook and an fp8 scale per 16 columns, to the int8 grid the
// GEMMs read. The row scales stay as stored. A thread decodes 16 columns.
__global__ void w4_decode_kernel(const uint8_t* q, const uint8_t* rel, const float* book, int8_t* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint2 codes = ((const uint2*)q)[i];
    const float s = fp8_e4m3(rel[i]);
    uint4 o;
    int8_t* b = (int8_t*)&o;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = ((j < 8 ? codes.x : codes.y) >> (4 * (j & 7))) & 15u;
        b[j] = (int8_t)fminf(127.f, fmaxf(-127.f, nearbyintf(book[c] * s)));
    }
    ((uint4*)out)[i] = o;
}

// The int8 grid of trellis-coded rows, for `joined` experts side by side in one row of a weight: 127 is the largest value
// a row of any of them can hold, `peak` being the codebook's. rel [joined * n][groups], row_scale [joined * n] -> out [n].
__global__ void trellis_scale_kernel(const uint8_t* rel, const float* row_scale, float peak, float* out, int64_t n, int groups, int joined) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float most = 0.f;
    for (int e = 0; e < joined; ++e) {
        const int64_t r = e * n + i;
        float g = 0.f;
        for (int j = 0; j < groups; ++j) g = fmaxf(g, fabsf(fp8_e4m3(rel[r * groups + j])));
        most = fmaxf(most, g * fabsf(row_scale[r]));
    }
    out[i] = fmaxf(most * peak / 127.f, 1e-30f);
}

// Trellis codes: each step's 10-bit window of the row's bit stream picks two values from `book` [1024][2], scaled per 64
// columns and per row. 2-bit rows are a nibble a step, low nibble first; 1.5-bit rows three bits a step in big-endian
// triplets of 8 steps. Written to the grid above, which is far finer than the codes: expert e's row n is the columns from
// e * K of row n. A thread decodes 16 columns.
template <bool Triplets>
__global__ void trellis_decode_kernel(const uint8_t* q, const uint8_t* rel, const float* row_scale, const float2* book, const float* grid, int8_t* out,
                                      int64_t n, int K, int joined) {
    const int per = K / 16;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= joined * n * per) return;
    const int64_t r = i / per, e = r / n, row = r - e * n;
    const int t = (int)(i % per);
    const float s = fp8_e4m3(rel[r * (K / 64) + t / 4]) * row_scale[r] / grid[row];
    uint4 o;
    int8_t* v = (int8_t*)&o;
    auto put = [&](int step, unsigned edge) {
        const float2 b = book[edge];
        v[step * 2] = (int8_t)fminf(127.f, fmaxf(-127.f, nearbyintf(b.x * s)));
        v[step * 2 + 1] = (int8_t)fminf(127.f, fmaxf(-127.f, nearbyintf(b.y * s)));
    };
    if (Triplets) {
        const uint8_t* b = q + r * (per * 3) + t * 3;
        const unsigned before = t ? b[-1] & 0x7Fu : 0u;
        const unsigned win = (before << 24) | ((unsigned)b[0] << 16) | ((unsigned)b[1] << 8) | b[2];
#pragma unroll
        for (int j = 0; j < 8; ++j) put(j, (win >> (21 - 3 * j)) & 0x3FFu);
    } else {
        const uint8_t* b = q + r * (per * 4) + t * 4;
        unsigned last = t ? b[-1] : 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned cur = b[j], lo = cur & 15u, hi = cur >> 4;
            put(2 * j, ((last & 3u) << 8) | ((last >> 4) << 4) | lo);
            put(2 * j + 1, (((last >> 4) & 3u) << 8) | (lo << 4) | hi);
            last = cur;
        }
    }
    ((uint4*)out)[(row * joined + e) * per + t] = o;
}

// ---------------------------------------------------------------------------------------------
// Hyper-connections
// ---------------------------------------------------------------------------------------------
constexpr int STREAMS = 4, LOGITS = 2 * STREAMS + STREAMS * STREAMS;

// bf16 rows of K over their root mean square, unscaled, as f32.
__global__ void rms_f32_kernel(const bf16* x, float* out, int K) {
    __shared__ float red[33];
    const int64_t at = (int64_t)blockIdx.x * K;
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float v = ldf(x, at + k);
        ss += v * v;
    }
    const float r = rsqrtf(block_sum(ss, red) / (float)K + 1e-6f);
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[at + k] = ldf(x, at + k) * r;
}

// The logits of a row become, in place, the weights of its branch input [4] and output [4], and the matrix [4][4] that
// mixes its streams, made doubly stochastic by 20 Sinkhorn iterations. All rounded to bf16.
__global__ void mhc_weights_kernel(float* h, int64_t rows) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    h += i * LOGITS;
    const float eps = 1e-12f;
    float m[STREAMS][STREAMS];
    for (int a = 0; a < STREAMS; ++a) {
        float top = -INFINITY, sum = 0.f;
        for (int b = 0; b < STREAMS; ++b) top = fmaxf(top, h[2 * STREAMS + a * STREAMS + b]);
        for (int b = 0; b < STREAMS; ++b) sum += m[a][b] = expf(h[2 * STREAMS + a * STREAMS + b] - top);
        for (int b = 0; b < STREAMS; ++b) m[a][b] = m[a][b] / sum + eps;
    }
    for (int it = 0; it < 20; ++it) {
        for (int b = 0; b < STREAMS; ++b) {
            float sum = eps;
            for (int a = 0; a < STREAMS; ++a) sum += m[a][b];
            for (int a = 0; a < STREAMS; ++a) m[a][b] /= sum;
        }
        for (int a = 0; a < STREAMS; ++a) {
            float sum = eps;
            for (int b = 0; b < STREAMS; ++b) sum += m[a][b];
            for (int b = 0; b < STREAMS; ++b) m[a][b] /= sum;
        }
    }
    for (int a = 0; a < STREAMS; ++a) {
        h[a] = rnd<bf16>(sigmoid_f(h[a]));
        h[STREAMS + a] = rnd<bf16>(2.f * sigmoid_f(h[STREAMS + a]));
        for (int b = 0; b < STREAMS; ++b) h[2 * STREAMS + a * STREAMS + b] = rnd<bf16>(m[a][b]);
    }
}

// The branch input: the streams' weighted sum.
__global__ void mhc_in_kernel(const bf16* s, const float* h, bf16* out, int64_t n, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / C, c = i % C;
    float v = 0.f;
    for (int a = 0; a < STREAMS; ++a) v += h[t * LOGITS + a] * ldf(s, (t * STREAMS + a) * C + c);
    stf(out, i, v);
}

// The streams mixed among themselves, in place, each plus its share of the branch's output.
__global__ void mhc_out_kernel(bf16* s, const float* h, const bf16* y, int64_t n, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / C, c = i % C;
    h += t * LOGITS + STREAMS;
    s += t * STREAMS * C + c;
    const float add = ldf(y, i);
    float v[STREAMS];
    for (int a = 0; a < STREAMS; ++a) v[a] = ldf(s, (int64_t)a * C);
    for (int a = 0; a < STREAMS; ++a) {
        float o = 0.f;
        for (int b = 0; b < STREAMS; ++b) o += h[STREAMS + a * STREAMS + b] * v[b];
        stf(s, (int64_t)a * C, o + h[a] * add);
    }
}

// ---------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------
constexpr int HEAD = 128;

// q and k of a row, in place: RMSNorm per head with the weight of their kind, then the split-half rotation by the row's
// [sin 64 | cos 64]. Heads 0 to hq - 1 are q's, the next hk k's.
__global__ void qk_kernel(bf16* x, int64_t stride, const float* qw, const float* kw, const float* rope, int hq, int hk) {
    __shared__ float red[33], v[HEAD];
    const int64_t t = blockIdx.y;
    const int h = blockIdx.x, i = threadIdx.x;
    const float* w = h < hq ? qw : kw;
    x += t * stride + (int64_t)h * HEAD;
    const float e = ldf(x, i);
    v[i] = e * rsqrtf(block_sum(e * e, red) / (float)HEAD + 1e-6f) * w[i];
    __syncthreads();
    rope += t * HEAD;
    const int j = i & 63;
    const float sn = rope[j], cs = rope[64 + j], a = v[j], b = v[64 + j];
    stf(x, i, i < 64 ? a * cs - b * sn : b * cs + a * sn);
}

// Attention's output [rows][heads][128] in place: times the softmax mass a head's sink leaves to the tokens, by the
// log-sum-exp of its scores [heads][rows], then times the sigmoid of its gate [rows][heads].
__global__ void sink_gate_kernel(bf16* x, const float* lse, const float* sinks, const float* gate, int64_t rows, int heads) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * HEAD) return;
    const int64_t th = i / HEAD, t = th / heads;
    const int h = (int)(th % heads);
    const float v = rnd<bf16>(ldf(x, i) * sigmoid_f(lse[h * rows + t] - sinks[h]));
    stf(x, i, v * sigmoid_f(gate[th]));
}

// ---------------------------------------------------------------------------------------------
// MLPs
// ---------------------------------------------------------------------------------------------
// Clamped SwiGLU of `groups` [gate F | linear F] pairs a row, each times its group's weight in `mul`, rows `mul_stride` apart.
__global__ void swiglu7_kernel(const bf16* x, const float* mul, int mul_stride, bf16* out, int64_t n, int groups, int F) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t g = i / F, at = g * 2 * F + i % F;
    const float gate = fminf(ldf(x, at), 7.f), lin = fmaxf(-7.f, fminf(7.f, ldf(x, at + F)));
    stf(out, i, gate * sigmoid_f(1.702f * gate) * (lin + 1.f) * (mul ? mul[g / groups * mul_stride + g % groups] : 1.f));
}

// How much each of a head's `experts` weighs in a row: the row goes to the 8 with the best sigmoid score plus bias, each
// weighing its score over the sum of theirs times the model's 5.16, and the others nothing. A warp scores every eighth.
__global__ void route_kernel(const bf16* x, int64_t stride, const float* w, const float* bias, float* out, int K, int experts) {
    __shared__ float score[256];
    const int lane = threadIdx.x & 31;
    const int64_t t = blockIdx.x;
    for (int e = threadIdx.x >> 5; e < experts; e += 8) {
        float v = 0.f;
        for (int k = lane; k < K; k += 32) v += ldf(x, t * stride + k) * w[(int64_t)e * K + k];
        v = sigmoid_f(warp_sum(v));
        if (lane == 0) score[e] = v;
    }
    __syncthreads();
    const int i = threadIdx.x;
    float mine = 0.f;
    if (i < experts) {
        const float s = score[i] + bias[i];
        int better = 0;
        for (int j = 0; j < experts; ++j) {
            const float o = score[j] + bias[j];
            better += o > s || (o == s && j < i);
        }
        mine = better < 8 ? score[i] : 0.f;
    }
    __syncthreads();
    if (i < experts) score[i] = mine;
    __syncthreads();
    if (i >= experts) return;
    float sum = 0.f;
    for (int j = 0; j < experts; ++j) sum += score[j];
    out[t * experts + i] = score[i] / fmaxf(sum, 1e-12f) * 5.16f;
}

// Adds the next experts' rows of K to the head's sum, and after the last writes it to rows `stride` apart.
__global__ void head_sum_kernel(const bf16* part, float* sum, bf16* out, int64_t stride, int64_t n, int K, int first, int last) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = ldf(part, i) + (first ? 0.f : sum[i]);
    if (last) stf(out, i / K * stride + i % K, v);
    else sum[i] = v;
}

// a + (b + c)
__global__ void add3_kernel(bf16* a, const bf16* b, const bf16* c, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(a, i, ldf(a, i) + rnd<bf16>(ldf(b, i) + ldf(c, i)));
}

// ---------------------------------------------------------------------------------------------
// Decoders
// ---------------------------------------------------------------------------------------------
// The patches of output frame `to`, rows [y0, y0 + rows), of a convolution `kt` frames by `ks` x `ks` over frames
// [T][H][W][C] whose pixels each count `up` times in height and width: out[(y - y0) * Wo + x][((t * ks + y) * ks + x) * C
// + c]. Zero past the edges, the first and last frames repeated past the ends.
template <typename T>
__global__ void im2col_kernel(const T* in, int frames, int H, int W, int C, int kt, int ks, int up, int to, int y0, int64_t n, T* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int Ho = H * up, Wo = W * up, taps = kt * ks * ks;
    const int c = (int)(i % C), tap = (int)(i / C % taps);
    const int64_t p = i / C / taps;
    const int y = y0 + (int)(p / Wo) + tap / ks % ks - ks / 2, x = (int)(p % Wo) + tap % ks - ks / 2;
    const int f = min(max(to + tap / (ks * ks) - kt / 2, 0), frames - 1);
    out[i] = y < 0 || y >= Ho || x < 0 || x >= Wo ? T(0.f) : in[(((int64_t)f * H + y / up) * W + x / up) * C + c];
}

// Each pixel's C channels over their root mean square, then act: 0 none, 1 SiLU, 2 ReLU. A warp to a pixel.
template <typename T>
__global__ void pixel_norm_kernel(const T* in, T* out, int64_t pixels, int C, float eps, int act) {
    const int64_t p = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= pixels) return;
    const int lane = threadIdx.x & 31;
    in += p * C;
    out += p * C;
    float ss = 0.f;
    for (int c = lane; c < C; c += 32) {
        const float v = ldf(in, c);
        ss += v * v;
    }
    const float r = rsqrtf(warp_sum(ss) / (float)C + eps);
    for (int c = lane; c < C; c += 32) {
        const float v = ldf(in, c) * r;
        stf(out, c, act == 1 ? silu_f(v) : act == 2 ? fmaxf(v, 0.f) : v);
    }
}

template <typename T>
__global__ void add_kernel(T* x, const T* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(x, i, ldf(x, i) + ldf(y, i));
}

// x + sin^2(e^alpha x) / e^beta per channel of [C][T]
__global__ void snake_beta_kernel(const float* x, float* out, const float* alpha, const float* beta, int64_t n, int T) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i / T);
    const float s = sinf(x[i] * expf(alpha[c]));
    out[i] = x[i] + s * s / (expf(beta[c]) + 1e-9f);
}

}  // namespace

// q [N, K / 2], rel [N, K / 16], book [16] -> out int8 [N, K]
GPU_API int gpu_magi2_w4_decode(const void* q, const void* rel, const float* book, void* out, int64_t N, int64_t K, void* stream) {
    if (K % 16) return -1;
    const int64_t n = N * (K / 16);
    w4_decode_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const uint8_t*)q, (const uint8_t*)rel, book, (int8_t*)out, n);
    KCHECK();
    return 0;
}

// Trellis codes of `joined` weights [n][K], q [joined * n, K / 4] or, with `triplets`, [joined * n, 3K / 16]; rel
// [joined * n, K / 64], row_scale [joined * n], book [1024, 2] with its largest value -> int8 [n, joined * K], scales [n]
GPU_API int gpu_magi2_trellis_decode(const void* q, const void* rel, const float* row_scale, const void* book, float peak, int triplets, void* out,
                                     float* scales, int64_t n, int K, int joined, void* stream) {
    if (K % 64) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    trellis_scale_kernel<<<blocks_of(n), 256, 0, st>>>((const uint8_t*)rel, row_scale, peak, scales, n, K / 64, joined);
    KCHECK();
    const unsigned g = blocks_of(joined * n * (K / 16));
    auto decode = triplets ? trellis_decode_kernel<true> : trellis_decode_kernel<false>;
    decode<<<g, 256, 0, st>>>((const uint8_t*)q, (const uint8_t*)rel, row_scale, (const float2*)book, scales, (int8_t*)out, n, K, joined);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_rms_f32(const void* x, float* out, int rows, int K, void* stream) {
    rms_f32_kernel<<<rows, 512, 0, (cudaStream_t)stream>>>((const bf16*)x, out, K);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_mhc_in(const void* s, float* logits, void* out, int64_t rows, int C, void* stream) {
    mhc_weights_kernel<<<blocks_of(rows), 256, 0, (cudaStream_t)stream>>>(logits, rows);
    KCHECK();
    mhc_in_kernel<<<blocks_of(rows * C), 256, 0, (cudaStream_t)stream>>>((const bf16*)s, logits, (bf16*)out, rows * C, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_mhc_out(void* s, const float* weights, const void* y, int64_t rows, int C, void* stream) {
    mhc_out_kernel<<<blocks_of(rows * C), 256, 0, (cudaStream_t)stream>>>((bf16*)s, weights, (const bf16*)y, rows * C, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_qk(void* x, int64_t stride, const float* qw, const float* kw, const float* rope, int rows, int hq, int hk, void* stream) {
    // the grid's y goes to 65535
    for (int at = 0; at < rows; at += 32768) {
        const int n = rows - at < 32768 ? rows - at : 32768;
        qk_kernel<<<dim3(hq + hk, n), HEAD, 0, (cudaStream_t)stream>>>((bf16*)x + at * stride, stride, qw, kw, rope + (int64_t)at * HEAD, hq, hk);
        KCHECK();
    }
    return 0;
}

GPU_API int gpu_magi2_sink_gate(void* x, const float* lse, const float* sinks, const float* gate, int64_t rows, int heads, void* stream) {
    sink_gate_kernel<<<blocks_of(rows * heads * HEAD), 256, 0, (cudaStream_t)stream>>>((bf16*)x, lse, sinks, gate, rows, heads);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_swiglu7(const void* x, const float* mul, int mul_stride, void* out, int64_t rows, int groups, int F, void* stream) {
    const int64_t n = rows * groups * F;
    swiglu7_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, mul, mul_stride, (bf16*)out, n, groups, F);
    KCHECK();
    return 0;
}

// w [experts, K], bias [experts] -> out [rows, experts]
GPU_API int gpu_magi2_route(const void* x, int64_t stride, const float* w, const float* bias, float* out, int rows, int K, int experts, void* stream) {
    if (experts < 8 || experts > 256) return -1;
    route_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16*)x, stride, w, bias, out, K, experts);
    KCHECK();
    return 0;
}

// part bf16 and sum f32 [rows, K], out bf16 [rows, stride]
GPU_API int gpu_magi2_head_sum(const void* part, float* sum, void* out, int64_t stride, int64_t rows, int K, int first, int last, void* stream) {
    const int64_t n = rows * K;
    head_sum_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const bf16*)part, sum, (bf16*)out, stride, n, K, first, last);
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_add3(void* a, const void* b, const void* c, int64_t n, void* stream) {
    add3_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((bf16*)a, (const bf16*)b, (const bf16*)c, n);
    KCHECK();
    return 0;
}

// In f32 or fp16, `out` of the same type.
GPU_API int gpu_magi2_im2col(int dt, const void* in, int frames, int H, int W, int C, int kt, int ks, int up, int to, int y0, int rows, void* out, void* stream) {
    const int64_t n = (int64_t)rows * W * up * kt * ks * ks * C;
    if (dt == DT_F32) im2col_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const float*)in, frames, H, W, C, kt, ks, up, to, y0, n, (float*)out);
    else if (dt == DT_F16) im2col_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const half*)in, frames, H, W, C, kt, ks, up, to, y0, n, (half*)out);
    else return -4;
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_pixel_norm(int dt, const void* in, void* out, int64_t pixels, int C, float eps, int act, void* stream) {
    const unsigned g = (unsigned)((pixels + 7) / 8);
    if (dt == DT_F32) pixel_norm_kernel<<<g, 256, 0, (cudaStream_t)stream>>>((const float*)in, (float*)out, pixels, C, eps, act);
    else if (dt == DT_F16) pixel_norm_kernel<<<g, 256, 0, (cudaStream_t)stream>>>((const half*)in, (half*)out, pixels, C, eps, act);
    else return -4;
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_add(int dt, void* x, const void* y, int64_t n, void* stream) {
    if (dt == DT_F32) add_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((float*)x, (const float*)y, n);
    else if (dt == DT_F16) add_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((half*)x, (const half*)y, n);
    else return -4;
    KCHECK();
    return 0;
}

GPU_API int gpu_magi2_snake(const float* x, float* out, const float* alpha, const float* beta, int C, int T, void* stream) {
    const int64_t n = (int64_t)C * T;
    snake_beta_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>(x, out, alpha, beta, n, T);
    KCHECK();
    return 0;
}
