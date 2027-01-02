// LTX 2.5 (src/ltx.rs, src/ltxte.rs, src/ltxvae.rs): what its transformer, text encoder and decoders need beside the
// shared kernels.
#include "common.cuh"
#include <cuda_fp8.h>

namespace {

inline unsigned blocks_of(int64_t n) { return (unsigned)((n + 255) / 256); }

// ---------------------------------------------------------------------------------------------
// Weights: NVFP4 to int8 behind ConvRot's rotation
// ---------------------------------------------------------------------------------------------
// Four of a rotation's values, twice what fht256_rows_smem makes of them, added in its order so that they round alike.
__device__ __forceinline__ void turn4(float& x0, float& x1, float& x2, float& x3) {
    const float a = x0 + x1, b = x0 - x1, c = x2, d = x3;
    x0 = a + c - d;
    x1 = a - c + d;
    x2 = b + c + d;
    x3 = c - b + d;
}

__device__ __forceinline__ void turn16(float* v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) turn4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) turn4(v[i], v[4 + i], v[8 + i], v[12 + i]);
}

// A block takes 16 rows by 256 columns, which rotate by themselves, and a thread 16 values of two rows, first neighbours
// and then those 16 apart. With `Max` the blocks of a row find its scale together, and otherwise read it: reading the
// file's 4 bits twice costs less than writing rows out in between. The values are those of gpu_nvfp4_dequant and
// gpu_convrot_requant, one after the other.
template <bool Max>
__global__ void nvfp4_int8_kernel(const uint64_t* q, const uint8_t* sf, float scale2, int8_t* out, float* scales, int k) {
    constexpr int kRow = 16 * 17 + 4;  // 16 groups of 16 values, padded to keep the threads on different banks both ways
    __shared__ float wb[16 * kRow];
    const int row0 = blockIdx.x * 16, col0 = blockIdx.y * 256;
    const int i = threadIdx.x % 16, c = col0 / 16 + i;  // the block of 16 columns that has one scale
    float v[16];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = threadIdx.x / 16 + t * 8, row = row0 + r, rr = row % 128;
        const uint64_t bits = q[(int64_t)row * (k / 16) + c];
        const int64_t tile = (int64_t)(row / 128) * (k / 64) + c / 4;
        const uint8_t e = sf[tile * 512 + rr % 32 * 16 + rr / 32 * 4 + c % 4];
        // a code is a power of two or 1.5 times one, and only the 1.5 can round
        const float one = rnd<bf16>(scale2 * rnd<bf16>(__half2float(__nv_cvt_fp8_to_halfraw(e, __NV_E4M3)))), more = rnd<bf16>(1.5f * one);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned x = (unsigned)(bits >> (4 * (j ^ 1))), mag = x & 7;
            const float power = __uint_as_float((mag < 2 ? mag * 0x3f000000u : ((mag & 6) + 252) << 22) | (x & 8) << 28);
            v[j] = power * (mag > 2 && mag & 1 ? more : one);
        }
        turn16(v);
#pragma unroll
        for (int j = 0; j < 16; ++j) wb[r * kRow + i * 17 + j] = v[j];
    }
    __syncthreads();
    float w[2][16];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = threadIdx.x / 16 + t * 8;
#pragma unroll
        for (int j = 0; j < 16; ++j) w[t][j] = wb[r * kRow + j * 17 + i];
        turn16(w[t]);
    }
    if constexpr (Max) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            float mx = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(w[t][j]));
#pragma unroll
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            // positive floats order as ints
            const float scale = fmaxf(fminf(mx * 0.0625f, FLT_MAX) * (1.f / 127.f), 1.0e-30f);
            if (!i) atomicMax(reinterpret_cast<int*>(scales + row0 + threadIdx.x / 16 + t * 8), __float_as_int(scale));
        }
    } else {
        __syncthreads();
        auto* o8 = reinterpret_cast<int8_t*>(wb);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int r = threadIdx.x / 16 + t * 8;
            const float scale = scales[row0 + r] * 16.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) o8[r * 256 + j * 16 + i] = (int8_t)fminf(127.f, fmaxf(-128.f, rintf(w[t][j] / scale)));
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int r = threadIdx.x / 16 + t * 8;
            *reinterpret_cast<uint4*>(out + (int64_t)(row0 + r) * k + col0 + i * 16) = *reinterpret_cast<const uint4*>(o8 + r * 256 + i * 16);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------------------------
// Queries or keys in place: each `span` values of a row over their root mean square, times w [span], then the two halves
// of every head of d turned by an angle per pair. LTX's norms span the whole row, and its angles differ from head to head:
// pair p of a row, after `pad` pairs that stay, turns by freqs[(p - pad) / axes] * pos[row][(p - pad) % axes]. Pairs count
// from the start again every `period`, which is a head's half where all heads turn alike. A block to a span.
template <bool Round>
__global__ void qk_kernel(bf16* x, int64_t stride, const float* w, float eps, const float* freqs, const float* pos, int spans, int span, int d, int pad,
                          int axes, int period) {
    __shared__ float red[33];
    const int64_t row = blockIdx.x / spans;
    const int first = (int)(blockIdx.x % spans) * (span / 2), half_d = d / 2;
    bf16* v = x + row * stride + (int64_t)first * 2;
    float ss = 0.f;
    for (int p = threadIdx.x; p < span / 2; p += blockDim.x) {
        const int i = p / half_d * d + p % half_d;
        const float a = ldf(v, i), b = ldf(v, i + half_d);
        ss += a * a + b * b;
    }
    const float r = rsqrtf(block_sum(ss, red) / (float)span + eps);
    for (int p = threadIdx.x; p < span / 2; p += blockDim.x) {
        const int i = p / half_d * d + p % half_d, at = (first + p) % period - pad;
        const float a = rnd<bf16>(ldf(v, i) * r * w[i]), b = rnd<bf16>(ldf(v, i + half_d) * r * w[i + half_d]);
        float sn = 0.f, cs = 1.f;
        if (at >= 0) {
            sincosf(freqs[at / axes] * pos[row * axes + at % axes], &sn, &cs);
            if (Round) {
                sn = rnd<bf16>(sn);
                cs = rnd<bf16>(cs);
            }
        }
        stf(v, i, a * cs - b * sn);
        stf(v, i + half_d, a * sn + b * cs);
    }
}

// Each head's d values times 2 sigmoid(logit)
__global__ void gate_kernel(bf16* x, const float* logits, int64_t n, int d) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(x, i, ldf(x, i) * rnd<bf16>(2.f * sigmoid_f(logits[i / d])));
}

// x (1 + scale) + shift, per channel
__global__ void mod_kernel(const bf16* x, const bf16* scale, const bf16* shift, bf16* out, int64_t n, int D) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % D);
    stf(out, i, ldf(x, i) * (1.f + ldf(scale, c)) + ldf(shift, c));
}

// ---------------------------------------------------------------------------------------------
// Text encoder
// ---------------------------------------------------------------------------------------------
__global__ void gelu_mul_kernel(const bf16* gate, const bf16* up, bf16* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(out, i, rnd<bf16>(gelu_tanh_f(ldf(gate, i))) * ldf(up, i));
}

__global__ void add_scaled_kernel(float* x, const bf16* y, float scale, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x[i] + ldf(y, i)) * scale;
}

// ---------------------------------------------------------------------------------------------
// Decoders and the video encoder: channels last, fp16 or f32
// ---------------------------------------------------------------------------------------------
// SiLU of each pixel's C channels over their root mean square. A warp to a pixel.
template <typename T>
__global__ void pixel_norm_kernel(const T* in, T* out, int64_t pixels, int C, float eps) {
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
    for (int c = lane; c < C; c += 32) stf(out, c, silu_f(ldf(in, c) * r));
}

// The patches of rows [y0, ..) of a 3 x 3 x 3 convolution over three frames [H][W][C], zero past the edges:
// out[((y - y0) * W + x)][((t * 3 + ky) * 3 + kx) * C + c]
template <typename T>
__global__ void im2col3_kernel(const T* f0, const T* f1, const T* f2, int H, int W, int C, int y0, int64_t n, T* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C), tap = (int)(i / C % 27);
    const int64_t p = i / C / 27;
    const int y = y0 + (int)(p / W) + tap / 3 % 3 - 1, x = (int)(p % W) + tap % 3 - 1;
    const T* f = tap < 9 ? f0 : tap < 18 ? f1 : f2;
    out[i] = y < 0 || y >= H || x < 0 || x >= W ? T(0.f) : f[((int64_t)y * W + x) * C + c];
}

// The patches of rows [y0, ..) of a 3 x 3 convolution over [H][W][C] whose values each count `up` times both ways. Rows are
// time, and only see the past: the zeros above them are two deep.
template <typename T>
__global__ void im2col_causal_kernel(const T* in, int H, int W, int C, int up, int y0, int64_t n, T* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C), tap = (int)(i / C % 9), Wo = W * up;
    const int64_t p = i / C / 9;
    const int y = y0 + (int)(p / Wo) + tap / 3 - 2, x = (int)(p % Wo) + tap % 3 - 1;
    out[i] = y < 0 || x < 0 || x >= Wo ? T(0.f) : in[((int64_t)(y / up) * W + x / up) * C + c];
}

// Frame `t` of the pt that [H][W][C * pt * ps * ps] holds, each ps times as high and wide
template <typename T>
__global__ void unfold_kernel(const T* in, T* out, int W, int C, int pt, int ps, int t, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C), x = (int)(i / C % (W * ps)), y = (int)(i / C / (W * ps));
    out[i] = in[((int64_t)(y / ps) * W + x / ps) * C * pt * ps * ps + ((c * pt + t) * ps + y % ps) * ps + x % ps];
}

// The encoder's downsampling: pt frames [H * ps][W * ps] as one of [H][W], their pixels side by side in the channels. What
// the convolution gave, y of Cy channels, plus the mean of every `group` neighbours of x's.
template <typename T>
__global__ void fold_kernel(const T* y0, const T* y1, const T* x0, const T* x1, T* out, int W, int Cy, int Cx, int pt, int ps, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int parts = pt * ps * ps, Co = Cy * parts, c = (int)(i % Co), group = Cx * parts / Co;
    const int64_t px = i / Co % W, py = i / Co / W;
    auto at = [&](const T* a, const T* b, int C, int k) {
        const int part = k % parts, t = part / (ps * ps), dy = part / ps % ps, dx = part % ps;
        return ldf(t ? b : a, ((py * ps + dy) * W * ps + px * ps + dx) * C + k / parts);
    };
    float mean = 0.f;
    for (int g = 0; g < group; ++g) mean += at(x0, x1, Cx, c * group + g);
    stf(out, i, at(y0, y1, Cy, c) + mean / (float)group);
}

}  // namespace

// An NVFP4 weight [n][k] with its block scales and the scale of them all -> int8 behind ConvRot's rotation, and a scale a row
GPU_API int gpu_nvfp4_int8(const void* q, const void* sf, float scale2, void* out, float* scales, int n, int k, void* stream) {
    if (n <= 0 || n % 128 || k <= 0 || k % 256) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const dim3 grid(n / 16, k / 256);
    if (cudaMemsetAsync(scales, 0, n * sizeof(float), st) != cudaSuccess) return -3;
    nvfp4_int8_kernel<true><<<grid, 128, 0, st>>>((const uint64_t*)q, (const uint8_t*)sf, scale2, nullptr, scales, k);
    nvfp4_int8_kernel<false><<<grid, 128, 0, st>>>((const uint64_t*)q, (const uint8_t*)sf, scale2, (int8_t*)out, scales, k);
    KCHECK();
    return 0;
}

// x bf16 [rows][stride], the first spans * span values of each. `round` takes the sines to bf16, as ComfyUI does.
GPU_API int gpu_ltx_qk(void* x, int64_t stride, const float* w, float eps, const float* freqs, const float* pos, int rows, int spans, int span, int d, int pad,
                       int axes, int period, int round, void* stream) {
    if (span % d || d % 2 || period <= 0 || axes <= 0) return -1;
    const unsigned blocks = (unsigned)rows * spans;
    cudaStream_t st = (cudaStream_t)stream;
    if (round) qk_kernel<true><<<blocks, 256, 0, st>>>((bf16*)x, stride, w, eps, freqs, pos, spans, span, d, pad, axes, period);
    else qk_kernel<false><<<blocks, 256, 0, st>>>((bf16*)x, stride, w, eps, freqs, pos, spans, span, d, pad, axes, period);
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_gate(void* x, const float* logits, int64_t rows, int heads, int d, void* stream) {
    const int64_t n = rows * heads * d;
    gate_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((bf16*)x, logits, n, d);
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_mod(const void* x, const void* scale, const void* shift, void* out, int64_t rows, int D, void* stream) {
    const int64_t n = rows * D;
    mod_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (const bf16*)scale, (const bf16*)shift, (bf16*)out, n, D);
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_gelu_mul(const void* gate, const void* up, void* out, int64_t n, void* stream) {
    gelu_mul_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>((const bf16*)gate, (const bf16*)up, (bf16*)out, n);
    KCHECK();
    return 0;
}

// x f32 = (x + y) * scale, y bf16
GPU_API int gpu_ltx_add_scaled(float* x, const void* y, float scale, int64_t n, void* stream) {
    add_scaled_kernel<<<blocks_of(n), 256, 0, (cudaStream_t)stream>>>(x, (const bf16*)y, scale, n);
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_pixel_norm(int dt, const void* in, void* out, int64_t pixels, int C, float eps, void* stream) {
    const unsigned g = (unsigned)((pixels + 7) / 8);
    if (dt == DT_F32) pixel_norm_kernel<<<g, 256, 0, (cudaStream_t)stream>>>((const float*)in, (float*)out, pixels, C, eps);
    else if (dt == DT_F16) pixel_norm_kernel<<<g, 256, 0, (cudaStream_t)stream>>>((const half*)in, (half*)out, pixels, C, eps);
    else return -4;
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_im2col3(int dt, const void* f0, const void* f1, const void* f2, int H, int W, int C, int y0, int rows, void* out, void* stream) {
    const int64_t n = (int64_t)rows * W * 27 * C;
    cudaStream_t st = (cudaStream_t)stream;
    if (dt == DT_F32) im2col3_kernel<<<blocks_of(n), 256, 0, st>>>((const float*)f0, (const float*)f1, (const float*)f2, H, W, C, y0, n, (float*)out);
    else if (dt == DT_F16) im2col3_kernel<<<blocks_of(n), 256, 0, st>>>((const half*)f0, (const half*)f1, (const half*)f2, H, W, C, y0, n, (half*)out);
    else return -4;
    KCHECK();
    return 0;
}

GPU_API int gpu_ltx_im2col_causal(int dt, const void* in, int H, int W, int C, int up, int y0, int rows, void* out, void* stream) {
    const int64_t n = (int64_t)rows * W * up * 9 * C;
    cudaStream_t st = (cudaStream_t)stream;
    if (dt == DT_F32) im2col_causal_kernel<<<blocks_of(n), 256, 0, st>>>((const float*)in, H, W, C, up, y0, n, (float*)out);
    else if (dt == DT_F16) im2col_causal_kernel<<<blocks_of(n), 256, 0, st>>>((const half*)in, H, W, C, up, y0, n, (half*)out);
    else return -4;
    KCHECK();
    return 0;
}

// in [H][W][C * pt * ps * ps] -> out [H * ps][W * ps][C]
GPU_API int gpu_ltx_unfold(int dt, const void* in, void* out, int H, int W, int C, int pt, int ps, int t, void* stream) {
    const int64_t n = (int64_t)H * ps * W * ps * C;
    cudaStream_t st = (cudaStream_t)stream;
    if (dt == DT_F32) unfold_kernel<<<blocks_of(n), 256, 0, st>>>((const float*)in, (float*)out, W, C, pt, ps, t, n);
    else if (dt == DT_F16) unfold_kernel<<<blocks_of(n), 256, 0, st>>>((const half*)in, (half*)out, W, C, pt, ps, t, n);
    else return -4;
    KCHECK();
    return 0;
}

// H and W are the output's, whose channels are Cy * pt * ps * ps.
GPU_API int gpu_ltx_fold(int dt, const void* y0, const void* y1, const void* x0, const void* x1, void* out, int H, int W, int Cy, int Cx, int pt, int ps,
                         void* stream) {
    if (Cx % Cy) return -1;
    const int64_t n = (int64_t)H * W * Cy * pt * ps * ps;
    cudaStream_t st = (cudaStream_t)stream;
    if (dt == DT_F32) fold_kernel<<<blocks_of(n), 256, 0, st>>>((const float*)y0, (const float*)y1, (const float*)x0, (const float*)x1, (float*)out, W, Cy, Cx, pt, ps, n);
    else if (dt == DT_F16) fold_kernel<<<blocks_of(n), 256, 0, st>>>((const half*)y0, (const half*)y1, (const half*)x0, (const half*)x1, (half*)out, W, Cy, Cx, pt, ps, n);
    else return -4;
    KCHECK();
    return 0;
}
