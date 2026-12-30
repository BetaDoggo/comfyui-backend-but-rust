// DreamLite2: the U-shaped transformer's convolutions, linear attention and conditioning, and TAEF2, its tiny Flux.2
// autoencoder. Everything is f32, but for the kernels named f16, and channel-last: an image is [H, W, C], its tokens [H * W, C].
#include "common.cuh"
#include "mma.cuh"
#include <algorithm>

namespace {

// One f32 element a thread, 256 threads a block.
inline unsigned blocks_of(int64_t n) { return (unsigned)((n + 255) / 256); }

// ---------------------------------------------------------------------------------------------
// Depthwise 7x7 convolution with zero padding. w [C, 49], the taps in row order; b [C]. A block takes a tile of 16x16
// positions of four channels and reads it with its border once; a thread takes one position.
// ---------------------------------------------------------------------------------------------
constexpr int DW_T = 16, DW_S = DW_T + 6;

__global__ void dwconv7_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ out, int H,
                               int W, int C) {
    __shared__ float4 tile[DW_S * DW_S], taps[49];
    const int c = blockIdx.z * 4, y0 = blockIdx.y * DW_T, x0 = blockIdx.x * DW_T;
    for (int i = threadIdx.x; i < DW_S * DW_S; i += blockDim.x) {
        const int y = y0 + i / DW_S - 3, xx = x0 + i % DW_S - 3;
        tile[i] = y >= 0 && y < H && xx >= 0 && xx < W ? *(const float4*)(x + ((int64_t)y * W + xx) * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (threadIdx.x < 49) {
        const float* t = w + (int64_t)c * 49 + threadIdx.x;
        taps[threadIdx.x] = make_float4(t[0], t[49], t[98], t[147]);
    }
    __syncthreads();
    const int ty = threadIdx.x / DW_T, tx = threadIdx.x % DW_T;
    if (y0 + ty >= H || x0 + tx >= W) return;
    float4 a = *(const float4*)(b + c);
    for (int i = 0; i < 49; ++i) {
        const float4 v = tile[(ty + i / 7) * DW_S + tx + i % 7], t = taps[i];
        a.x = fmaf(v.x, t.x, a.x);
        a.y = fmaf(v.y, t.y, a.y);
        a.z = fmaf(v.z, t.z, a.z);
        a.w = fmaf(v.w, t.w, a.w);
    }
    *(float4*)(out + ((int64_t)(y0 + ty) * W + x0 + tx) * C + c) = a;
}

// x[r, c] += y[r, c] * (one + mul[c]) + add[c], `add` optional: a gated residual (one 0), or FiLM's (one 1).
__global__ void add_scaled_kernel(float* x, const float* y, const float* mul, const float* add, float one, int64_t n, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C);
    x[i] += fmaf(y[i], one + mul[c], add ? add[c] : 0.f);
}

// PixelShuffle(2): [H, W, 4C] -> [2H, 2W, C]
__global__ void shuffle2_kernel(const float* in, float* out, int H, int W, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)H * W * C * 4) return;
    const int c = (int)(i % C);
    const int64_t p = i / C;
    const int y = (int)(p / (2 * W)), x = (int)(p % (2 * W));
    out[i] = in[((int64_t)(y / 2) * W + x / 2) * 4 * C + c * 4 + (y & 1) * 2 + (x & 1)];
}

// ---------------------------------------------------------------------------------------------
// GroupNorm over an [P, C] image: the group's sums in double, a fixed share for each block, so a run repeats exactly.
// stats: [G][GN_PARTS][2] doubles.
// ---------------------------------------------------------------------------------------------
constexpr int GN_PARTS = 64;

__global__ void gn_sums_kernel(const float* x, int64_t P, int C, int G, double* stats) {
    __shared__ double red[8][2];
    const int g = blockIdx.y, cpg = C / G;
    const int64_t n = P * cpg;
    double s = 0., q = 0.;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)GN_PARTS * blockDim.x) {
        const double v = x[(i / cpg) * C + g * cpg + i % cpg];
        s += v;
        q += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, o);
        q += __shfl_xor_sync(0xffffffff, q, o);
    }
    if ((threadIdx.x & 31) == 0) {
        red[threadIdx.x >> 5][0] = s;
        red[threadIdx.x >> 5][1] = q;
    }
    __syncthreads();
    if (threadIdx.x) return;
    s = q = 0.;
    for (int i = 0; i < 8; ++i) {
        s += red[i][0];
        q += red[i][1];
    }
    double* o = stats + ((int64_t)g * GN_PARTS + blockIdx.x) * 2;
    o[0] = s;
    o[1] = q;
}

// The group's mean and 1 / sqrt(var + eps) over its first two stats, as floats
__global__ void gn_stats_kernel(double* stats, int G, double n, float eps, float* ms) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    double s = 0., q = 0.;
    for (int i = 0; i < GN_PARTS; ++i) {
        s += stats[((int64_t)g * GN_PARTS + i) * 2];
        q += stats[((int64_t)g * GN_PARTS + i) * 2 + 1];
    }
    const double mean = s / n, var = q / n - mean * mean;
    ms[2 * g] = (float)mean;
    ms[2 * g + 1] = (float)(1. / sqrt((var > 0. ? var : 0.) + (double)eps));
}

__global__ void gn_apply_kernel(float* x, int64_t n, int C, int G, const float* ms, const float* w, const float* b) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C), g = c / (C / G);
    x[i] = fmaf((x[i] - ms[2 * g]) * ms[2 * g + 1], w[c], b[c]);
}

// ---------------------------------------------------------------------------------------------
// RMSNorm of the D-wide heads of rows `stride` apart, times w [D], then RoPE that pairs each value of a head's first half
// with its second half's: rope [L][D / 2][(cos, sin)], or null. In place.
// ---------------------------------------------------------------------------------------------
__global__ void head_norm_kernel(float* x, int64_t stride, const float* w, float eps, int D) {
    __shared__ float red[33];
    const int i = threadIdx.x;
    float* row = x + (int64_t)blockIdx.x * stride + (int64_t)blockIdx.y * D;
    const float e = i < D ? row[i] : 0.f;
    const float r = rsqrtf(block_sum(e * e, red) / (float)D + eps);
    if (i < D) row[i] = e * r * w[i];
}

__global__ void rope_kernel(float* x, int64_t stride, const float* rope, int H, int D) {
    const int t = blockIdx.x, h = threadIdx.x / (D / 2) + blockIdx.y * (blockDim.x / (D / 2)), j = threadIdx.x % (D / 2);
    if (h >= H) return;
    float* row = x + (int64_t)t * stride + (int64_t)h * D;
    const float* r = rope + ((int64_t)t * (D / 2) + j) * 2;
    const float a = row[j], b = row[D / 2 + j];
    row[j] = a * r[0] - b * r[1];
    row[D / 2 + j] = b * r[0] + a * r[1];
}

// ---------------------------------------------------------------------------------------------
// Linear attention with RoPE in the numerator alone. q and k arrive normalized; f(x) = elu(x) + 1:
//   out_i = (sum_j v_j rope(f(k_j))^T) rope(f(q_i)) / (f(q_i) . sum_j f(k_j))
// for heads of 32. qkv [L, 3D] f32, q, k and v one after another in a row. The sums over j are made in parts of LA_PART
// tokens, then added in order, so a run repeats exactly.
// ---------------------------------------------------------------------------------------------
constexpr int HD = 32, LA_PART = 64, LA_SUM = HD * HD + HD;

__device__ __forceinline__ float feature(float x) { return (x > 0.f ? x : expm1f(x)) + 1.f; }

// One head's part: [v][k] sums of v * rope(f(k)), then [k] sums of f(k). A warp takes one value of v at a time.
__global__ void la_part_kernel(const float* __restrict__ qkv, const float* __restrict__ rope, float* __restrict__ parts, int L, int D, int heads) {
    __shared__ float kr[LA_PART][HD], v[LA_PART][HD];
    const int part = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int first = part * LA_PART, n = min(LA_PART, L - first);
    float ksum = 0.f;
    float* out = parts + ((int64_t)h * ((L + LA_PART - 1) / LA_PART) + part) * LA_SUM;
    for (int t = warp; t < n; t += warps) {
        const float* row = qkv + (int64_t)(first + t) * 3 * D + D + h * HD;
        const float f = feature(row[lane]);
        const float* r = rope + ((int64_t)(first + t) * (HD / 2) + (lane & 15)) * 2;
        const float other = __shfl_xor_sync(0xffffffffu, f, 16);
        kr[t][lane] = lane < 16 ? f * r[0] - other * r[1] : f * r[0] + other * r[1];
        v[t][lane] = row[D + lane];
        ksum += f;
    }
    __syncthreads();
    // each warp's share of the sum of f(k), added up through shared memory below
    __shared__ float ks[8][HD];
    ks[warp][lane] = ksum;
    __syncthreads();
    if (warp == 0) {
        float s = 0.f;
        for (int i = 0; i < warps; ++i) s += ks[i][lane];
        out[HD * HD + lane] = s;
    }
    for (int c = warp; c < HD; c += warps) {
        float s = 0.f;
        for (int t = 0; t < n; ++t) s = fmaf(v[t][c], kr[t][lane], s);
        out[c * HD + lane] = s;
    }
}

__global__ void la_sum_kernel(const float* parts, float* sums, int nparts, int heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * LA_SUM) return;
    const int h = i / LA_SUM, e = i % LA_SUM;
    double s = 0.;
    for (int p = 0; p < nparts; ++p) s += parts[((int64_t)h * nparts + p) * LA_SUM + e];
    sums[i] = (float)s;
}

__global__ void la_out_kernel(const float* __restrict__ qkv, const float* __restrict__ rope, const float* __restrict__ sums, float* __restrict__ out,
                              int L, int D) {
    __shared__ float kv[HD][HD];
    const int h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const float* s = sums + (int64_t)h * LA_SUM;
    for (int c = warp; c < HD; c += warps) kv[c][lane] = s[c * HD + lane];
    const float ks = s[HD * HD + lane];
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        const int t = blockIdx.x * warps * 8 + warp * 8 + r;
        if (t >= L) break;
        const float f = feature(qkv[(int64_t)t * 3 * D + h * HD + lane]);
        const float den = fmaxf(warp_sum(f * ks), 1e-6f);
        const float* rp = rope + ((int64_t)t * (HD / 2) + (lane & 15)) * 2;
        const float other = __shfl_xor_sync(0xffffffffu, f, 16);
        const float q = lane < 16 ? f * rp[0] - other * rp[1] : f * rp[0] + other * rp[1];
        // out[c] = kv[c] . q: each lane holds one q and passes it round the warp
        float acc = 0.f, qv = q;
        for (int i = 0; i < HD; ++i) {
            const int at = (lane + i) & 31;
            acc = fmaf(kv[lane][at], qv, acc);
            qv = __shfl_sync(0xffffffffu, qv, (lane + 1) & 31);
        }
        out[(int64_t)t * D + h * HD + lane] = acc / den;
    }
}

// ---------------------------------------------------------------------------------------------
// Softmax attention with heads of 32 in fp16 on sm_75's tensor cores, after attn.cu's gpu_tiled: a block takes 64 query rows
// of one head through the keys 64 at a time, a warp to 16 rows, with the online softmax and every sum in f32. q, k and v are
// first packed by head, [3][heads][L][32], in fp16; v by 1/16, so that only values past a million would overflow.
// ---------------------------------------------------------------------------------------------
constexpr int FA_T = 64, FA_P = HD + 16, FA_VP = FA_T + 8;
constexpr float FA_V = 16.f;

__global__ void attn_pack_kernel(const float* qkv, half* out, int L, int heads) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t each = (int64_t)heads * L * HD;
    if (i >= 3 * each) return;
    const int which = (int)(i / each), h = (int)(i % each / (L * HD)), r = (int)(i / HD % L);
    const float v = qkv[((int64_t)r * 3 + which) * heads * HD + h * HD + i % HD];
    out[i] = __float2half_rn(which == 2 ? v / FA_V : v);
}

__global__ void __launch_bounds__(128) attn32_kernel(const half* q, const half* k, const half* v, float* out, int L, int heads, float scale) {
    __shared__ __align__(16) half ks[FA_T * FA_P];
    __shared__ __align__(16) half vs[HD * FA_VP];  // transposed: [channel][key]
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, row = blockIdx.x * FA_T + (tid >> 5) * 16 + g;
    const int64_t head = (int64_t)blockIdx.y * L * HD;
    uint qa[HD / 8][2];
    for (int i = 0; i < HD / 8; ++i)
        for (int j = 0; j < 2; ++j) qa[i][j] = row + 8 * j < L ? *(const uint*)(q + head + (int64_t)(row + 8 * j) * HD + i * 8 + t * 2) : 0;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {}, acc[HD / 8][4] = {};
    for (int k0 = 0; k0 < L; k0 += FA_T) {
        __syncthreads();  // the last tile is read
        for (int i = tid; i < FA_T * HD / 8; i += 128) {
            const int r = i / (HD / 8), c = i % (HD / 8) * 8;
            uint4 a = make_uint4(0, 0, 0, 0), b = a;
            if (k0 + r < L) {
                a = *(const uint4*)(k + head + (int64_t)(k0 + r) * HD + c);
                b = *(const uint4*)(v + head + (int64_t)(k0 + r) * HD + c);
            }
            *(uint4*)(ks + r * FA_P + c) = a;
            for (int j = 0; j < 8; ++j) vs[(c + j) * FA_VP + r] = ((const half*)&b)[j];
        }
        __syncthreads();
        float s[FA_T / 8][4] = {};
        for (int i = 0; i < HD / 8; ++i)
            for (int n = 0; n < FA_T / 8; ++n) mma1688(s[n], qa[i], *(const uint*)(ks + (n * 8 + g) * FA_P + i * 8 + t * 2));
        // a thread holds two keys of each 8 for rows `row` (0, 1) and `row` + 8 (2, 3); a row's four threads are lanes 0 to 3
        float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {}, corr[2];
        for (int n = 0; n < FA_T / 8; ++n)
            for (int i = 0; i < 4; ++i) {
                s[n][i] = k0 + n * 8 + t * 2 + (i & 1) < L ? s[n][i] * scale : -INFINITY;
                mx[i >> 1] = fmaxf(mx[i >> 1], s[n][i]);
            }
        for (int i = 0; i < 2; ++i) {
            for (int o = 2; o; o >>= 1) mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], o));
            const float top = fmaxf(m[i], mx[i]);
            corr[i] = m[i] == -INFINITY ? 0.f : __expf(m[i] - top);
            m[i] = top;
        }
        for (int n = 0; n < FA_T / 8; ++n)
            for (int i = 0; i < 4; ++i) {
                s[n][i] = s[n][i] == -INFINITY ? 0.f : __expf(s[n][i] - m[i >> 1]);
                sum[i >> 1] += s[n][i];
            }
        for (int i = 0; i < 2; ++i) {
            for (int o = 2; o; o >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], o);
            l[i] = l[i] * corr[i] + sum[i];
        }
        for (int n = 0; n < HD / 8; ++n)
            for (int i = 0; i < 4; ++i) acc[n][i] *= corr[i >> 1];
        for (int i = 0; i < FA_T / 8; ++i) {
            const __half2 p0 = __floats2half2_rn(s[i][0], s[i][1]), p1 = __floats2half2_rn(s[i][2], s[i][3]);
            const uint a[2] = {*(const uint*)&p0, *(const uint*)&p1};
            for (int n = 0; n < HD / 8; ++n) mma1688(acc[n], a, *(const uint*)(vs + (n * 8 + g) * FA_VP + i * 8 + t * 2));
        }
    }
    for (int j = 0; j < 2; ++j) {
        if (row + 8 * j >= L) continue;
        float* o = out + (int64_t)(row + 8 * j) * heads * HD + blockIdx.y * HD;
        for (int n = 0; n < HD / 8; ++n)
            for (int i = 0; i < 2; ++i) o[n * 8 + t * 2 + i] = acc[n][j * 2 + i] / l[j] * FA_V;
    }
}

// Rows y0 to y0 + rows of an image, f32 to fp16; rows outside it are zero.
__global__ void strip_in_kernel(const float* x, half* out, int H, int W, int C, int y0, int rows) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, line = (int64_t)W * C;
    if (i >= rows * line) return;
    const int64_t y = y0 + i / line;
    out[i] = __float2half_rn(y >= 0 && y < H ? x[y * line + i % line] : 0.f);
}

__global__ void strip_out_kernel(const half* x, const float* b, float* out, int64_t n, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(x[i]) + (b ? b[i % C] : 0.f);
}

// ---------------------------------------------------------------------------------------------
// TAEF2
// ---------------------------------------------------------------------------------------------
// The 3x3 neighbourhoods of output rows y0 .. y0 + rows of a convolution with padding 1, [rows * (W / stride), 9 * C], in
// (tap, channel) order.
__global__ void im2col3_kernel(const float* in, int H, int W, int C, int stride, int y0, int rows, float* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int ow = W / stride;
    if (i >= (int64_t)rows * ow * 9 * C) return;
    const int c = (int)(i % C);
    const int64_t r = i / C;
    const int tap = (int)(r % 9);
    const int64_t p = r / 9;
    const int y = (y0 + (int)(p / ow)) * stride + tap / 3 - 1, x = (int)(p % ow) * stride + tap % 3 - 1;
    out[i] = y >= 0 && y < H && x >= 0 && x < W ? in[((int64_t)y * W + x) * C + c] : 0.f;
}

__global__ void upsample2_kernel(const float* in, float* out, int H, int W, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)H * W * C * 4) return;
    const int64_t p = i / C;
    const int y = (int)(p / (2 * W)), x = (int)(p % (2 * W));
    out[i] = in[((int64_t)(y / 2) * W + x / 2) * C + i % C];
}

// mode 0: relu; 1: 3 tanh(x / 3), TAESD's soft clamp; 2: relu(x + y)
__global__ void act_kernel(float* x, const float* y, int64_t n, int mode) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = mode == 1 ? tanhf(v / 3.f) * 3.f : fmaxf(mode == 2 ? v + y[i] : v, 0.f);
}

// The latent, channel first [C, P] <-> channel last [P, C], times `scale`
__global__ void latent_layout_kernel(const float* in, float* out, int64_t P, int C, float scale, int to_last) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * C) return;
    out[i] = scale * (to_last ? in[(i % C) * P + i / C] : in[(i % P) * C + i / P]);
}

// round(clamp(x, 0, 1) * 255), halves to even as torch rounds them
__global__ void rgb8_kernel(const float* x, uint8_t* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint8_t)rintf(fminf(fmaxf(x[i], 0.f), 1.f) * 255.f);
}

}  // namespace

#define ST ((cudaStream_t)stream)

GPU_API int gpu_dl2_dwconv7(const float* x, const float* w, const float* b, float* out, int H, int W, int C, void* stream) {
    if (C % 4) return -1;
    dwconv7_kernel<<<dim3((W + DW_T - 1) / DW_T, (H + DW_T - 1) / DW_T, C / 4), DW_T * DW_T, 0, ST>>>(x, w, b, out, H, W, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_add_scaled(float* x, const float* y, const float* mul, const float* add, float one, int64_t rows, int C, void* stream) {
    add_scaled_kernel<<<blocks_of(rows * C), 256, 0, ST>>>(x, y, mul, add, one, rows * C, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_shuffle2(const float* in, float* out, int H, int W, int C, void* stream) {
    shuffle2_kernel<<<blocks_of((int64_t)H * W * C * 4), 256, 0, ST>>>(in, out, H, W, C);
    KCHECK();
    return 0;
}

// In place. `scratch` holds gpu_dl2_group_norm_scratch(G) bytes.
GPU_API int64_t gpu_dl2_group_norm_scratch(int G) { return (int64_t)G * (GN_PARTS * 2 * sizeof(double) + 2 * sizeof(float)); }
GPU_API int gpu_dl2_group_norm(float* x, int64_t P, int C, int G, const float* w, const float* b, float eps, void* scratch, void* stream) {
    if (C % G) return -1;
    double* stats = (double*)scratch;
    float* ms = (float*)(stats + (int64_t)G * GN_PARTS * 2);
    gn_sums_kernel<<<dim3(GN_PARTS, G), 256, 0, ST>>>(x, P, C, G, stats);
    gn_stats_kernel<<<(G + 31) / 32, 32, 0, ST>>>(stats, G, (double)P * (C / G), eps, ms);
    gn_apply_kernel<<<blocks_of(P * C), 256, 0, ST>>>(x, P * C, C, G, ms, w, b);
    KCHECK();
    return 0;
}

// D at most 128. The rotation needs D a multiple of 32.
GPU_API int gpu_dl2_head_norm(float* x, int64_t stride, const float* w, float eps, const float* rope, int L, int H, int D, void* stream) {
    if (D > 128 || (rope && D % 32)) return -1;
    head_norm_kernel<<<dim3(L, H), (D + 31) / 32 * 32, 0, ST>>>(x, stride, w, eps, D);
    if (rope) {
        const int per = 256 / (D / 2);
        rope_kernel<<<dim3(L, (H + per - 1) / per), per * (D / 2), 0, ST>>>(x, stride, rope, H, D);
    }
    KCHECK();
    return 0;
}

// qkv [L, 3 * heads * 32] with q and k normalized -> out [L, heads * 32]. `scratch` holds gpu_dl2_linear_attn_scratch bytes.
GPU_API int64_t gpu_dl2_linear_attn_scratch(int L, int heads) {
    return (int64_t)((L + LA_PART - 1) / LA_PART + 1) * heads * LA_SUM * sizeof(float);
}
GPU_API int gpu_dl2_linear_attn(const float* qkv, const float* rope, float* out, int L, int heads, float* scratch, void* stream) {
    const int parts = (L + LA_PART - 1) / LA_PART, D = heads * HD;
    float* sums = scratch + (int64_t)parts * heads * LA_SUM;
    la_part_kernel<<<dim3(parts, heads), 256, 0, ST>>>(qkv, rope, scratch, L, D, heads);
    la_sum_kernel<<<blocks_of((int64_t)heads * LA_SUM), 256, 0, ST>>>(scratch, sums, parts, heads);
    la_out_kernel<<<dim3((L + 63) / 64, heads), 256, 0, ST>>>(qkv, rope, sums, out, L, D);
    KCHECK();
    return 0;
}

// qkv [L, 3 * heads * 32] with q and k normalized and turned -> out [L, heads * 32]. fp16, on sm_75's tensor cores (-402 without).
GPU_API int gpu_dl2_attn_f16(const float* qkv, float* out, int L, int heads, void* stream) {
    if (device_cc() < 75) return -402;
    const int64_t each = (int64_t)heads * L * HD;
    half* p = (half*)scratch_alloc(3 * each * sizeof(half), ST);
    if (!p) return (int)cudaErrorMemoryAllocation;
    attn_pack_kernel<<<blocks_of(3 * each), 256, 0, ST>>>(qkv, p, L, heads);
    attn32_kernel<<<dim3((L + FA_T - 1) / FA_T, heads), 128, 0, ST>>>(p, p + each, p + 2 * each, out, L, heads, 1.f / sqrtf((float)HD));
    scratch_free(p, ST);
    KCHECK();
    return 0;
}

GPU_API int gpu_conv2d_f16(const void* x, const void* w, const void* bias, void* out, int N, int H, int W, int C, int Cout, int R, int stride, void* stream);

// A 3x3 convolution of an f32 image [H, W, C] to [H, W, Cout] with zero padding, multiplied in fp16 on the tensor cores: w
// fp16 [Cout, 9, C], b f32 or null. Taken in strips with a row of border on each side, under 64 MB of scratch.
GPU_API int gpu_dl2_conv3_f16(const float* x, const half* w, const float* b, float* out, int H, int W, int C, int Cout, void* stream) {
    const int64_t line = (int64_t)W * C, oline = (int64_t)W * Cout;
    const int most = (int)std::min((int64_t)H, std::max((int64_t)1, (int64_t)(64 << 20) / 2 / (line + oline) - 2));
    half* in = (half*)scratch_alloc((most + 2) * (line + oline) * 2, ST);
    if (!in) return (int)cudaErrorMemoryAllocation;
    half* res = in + (most + 2) * line;
    int r = 0;
    for (int y = 0; y < H && !r; y += most) {
        const int n = std::min(most, H - y);
        strip_in_kernel<<<blocks_of((n + 2) * line), 256, 0, ST>>>(x, in, H, W, C, y - 1, n + 2);
        r = gpu_conv2d_f16(in, w, nullptr, res, 1, n + 2, W, C, Cout, 3, 1, stream);
        if (!r) strip_out_kernel<<<blocks_of(n * oline), 256, 0, ST>>>(res + oline, b, out + y * oline, n * oline, Cout);
    }
    scratch_free(in, ST);
    return r ? r : (int)cudaGetLastError();
}

GPU_API int gpu_dl2_im2col3(const float* in, int H, int W, int C, int stride, int y0, int rows, float* out, void* stream) {
    im2col3_kernel<<<blocks_of((int64_t)rows * (W / stride) * 9 * C), 256, 0, ST>>>(in, H, W, C, stride, y0, rows, out);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_upsample2(const float* in, float* out, int H, int W, int C, void* stream) {
    upsample2_kernel<<<blocks_of((int64_t)H * W * C * 4), 256, 0, ST>>>(in, out, H, W, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_act(float* x, const float* y, int64_t n, int mode, void* stream) {
    act_kernel<<<blocks_of(n), 256, 0, ST>>>(x, y, n, mode);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_latent_layout(const float* in, float* out, int64_t P, int C, float scale, int to_last, void* stream) {
    latent_layout_kernel<<<blocks_of(P * C), 256, 0, ST>>>(in, out, P, C, scale, to_last);
    KCHECK();
    return 0;
}

GPU_API int gpu_dl2_rgb8(const float* x, uint8_t* out, int64_t n, void* stream) {
    rgb8_kernel<<<blocks_of(n), 256, 0, ST>>>(x, out, n);
    KCHECK();
    return 0;
}
