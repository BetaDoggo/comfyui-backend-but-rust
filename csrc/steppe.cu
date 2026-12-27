// Steppe's latent upscalers and translators, and AyVAE: windowed attention with its relative position bias and region
// mask, the feed-forward's depthwise convolution, LayerNorm over a cyclically shifted band of rows, and the affine norms
// AyVAE's networks use in place of GroupNorm. Channel-last bf16 throughout, each result rounded where torch rounds it.
#include "common.cuh"

constexpr int WIN = 8;           // a window's side
constexpr int WTOK = WIN * WIN;  // its tokens
constexpr int HEAD = 64;         // width of a head

// ---------------------------------------------------------------------------------------------
// Attention of whole window rows: qkv bf16 [h, W, 3D] (h and W multiples of 8, D = heads * 64; q, k and v one after
// another in a row) -> out bf16 [h, W, D]. q and k are RMS-normalized over a head, times qw and kw (bf16 [64]) if given.
// bias, if given, is bf16 [heads, 225], added to the logits at (dy + 7) * 15 + dx + 7, d the query's place less the key's.
// `shifted` rows start at y0 of an H-row image rolled by 4: tokens of the last window row or column attend only the ones
// that came from the same side of the roll.
// One block per window and head; a warp takes 8 of the 64 queries.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ int side_of(int p, int n) { return p < n - WIN ? 0 : (p < n - WIN / 2 ? 1 : 2); }

__global__ void window_attn_kernel(const bf16* qkv, bf16* out, const bf16* qw, const bf16* kw, const bf16* bias, float eps, int W, int heads,
                                   int H, int y0, int shifted) {
    // as bf16, which is how torch holds them too: 24 KB, where floats would pass the 48 KB a block may have
    __shared__ bf16 q[HEAD][WTOK], k[HEAD][WTOK], v[WTOK][HEAD];
    __shared__ float p[8][WTOK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int D = heads * HEAD, cols = W / WIN;
    const int64_t id = blockIdx.x;
    const int head = (int)(id % heads);
    const int wx = (int)(id / heads % cols), wy = (int)(id / heads / cols);
    const int64_t base = ((int64_t)wy * WIN * W + (int64_t)wx * WIN);
    for (int r = 0; r < 8; ++r) {
        const int t = warp * 8 + r;
        const bf16* row = qkv + (base + (int64_t)(t / WIN) * W + t % WIN) * 3 * D + head * HEAD;
        float a[2], b[2];
        float sa = 0.f, sb = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            a[j] = __bfloat162float(row[c]);
            b[j] = __bfloat162float(row[D + c]);
            v[t][c] = row[2 * D + c];
            sa += a[j] * a[j];
            sb += b[j] * b[j];
        }
        const float ra = rsqrtf(warp_sum(sa) / HEAD + eps), rb = rsqrtf(warp_sum(sb) / HEAD + eps);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            q[c][t] = __float2bfloat16_rn(a[j] * ra * (qw ? __bfloat162float(qw[c]) : 1.f));
            k[c][t] = __float2bfloat16_rn(b[j] * rb * (kw ? __bfloat162float(kw[c]) : 1.f));
        }
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        const int t = warp * 8 + r, ty = t / WIN, tx = t % WIN;
        float l[2] = {0.f, 0.f};
#pragma unroll 8
        for (int c = 0; c < HEAD; ++c) {
            const float qc = __bfloat162float(q[c][t]);
            l[0] = fmaf(qc, __bfloat162float(k[c][lane]), l[0]);
            l[1] = fmaf(qc, __bfloat162float(k[c][lane + 32]), l[1]);
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int o = lane + 32 * j, oy = o / WIN, ox = o % WIN;
            l[j] *= 0.125f;
            if (bias) l[j] += __bfloat162float(bias[head * 225 + (ty - oy + 7) * 15 + tx - ox + 7]);
            if (shifted) {
                const int gy = y0 + wy * WIN, gx = wx * WIN;
                if (side_of(gy + ty, H) != side_of(gy + oy, H) || side_of(gx + tx, W) != side_of(gx + ox, W)) l[j] = -INFINITY;
            }
            mx = fmaxf(mx, l[j]);
        }
        mx = warp_max(mx);
        l[0] = expf(l[0] - mx);
        l[1] = expf(l[1] - mx);
        const float inv = 1.f / warp_sum(l[0] + l[1]);
        p[warp][lane] = l[0] * inv;
        p[warp][lane + 32] = l[1] * inv;
        __syncwarp();
        float o0 = 0.f, o1 = 0.f;
#pragma unroll 8
        for (int j = 0; j < WTOK; ++j) {
            const float w = p[warp][j];
            o0 = fmaf(w, __bfloat162float(v[j][lane]), o0);
            o1 = fmaf(w, __bfloat162float(v[j][lane + 32]), o1);
        }
        __syncwarp();
        bf16* dst = out + (base + (int64_t)ty * W + tx) * D + head * HEAD;
        dst[lane] = __float2bfloat16_rn(o0);
        dst[lane + 32] = __float2bfloat16_rn(o1);
    }
}

GPU_API int gpu_steppe_window_attn(const void* qkv, void* out, const void* qw, const void* kw, const void* bias, float eps, int h, int W,
                                   int heads, int H, int y0, int shifted, void* stream) {
    if (h % WIN || W % WIN) return -1;
    const int64_t n = (int64_t)(h / WIN) * (W / WIN) * heads;
    if (n > 0)
        window_attn_kernel<<<(unsigned)n, 256, 0, (cudaStream_t)stream>>>((const bf16*)qkv, (bf16*)out, (const bf16*)qw, (const bf16*)kw,
                                                                          (const bf16*)bias, eps, W, heads, H, y0, shifted);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// AyVAE's middle block: one head of C channels in 8x8 windows from the origin, the image's last row and column repeated
// into the windows that overhang it. qkv bf16 [H, W, 3C] -> out bf16 [H, W, C]. One block per window; a warp takes 4
// queries, its lanes C / 32 channels each.
// ---------------------------------------------------------------------------------------------
__global__ void mid_attn_kernel(const bf16* qkv, bf16* out, int H, int W, int C) {
    __shared__ float p[16][WTOK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cols = (W + WIN - 1) / WIN;
    const int wx = (blockIdx.x % cols) * WIN, wy = (blockIdx.x / cols) * WIN;
    const int m = C / 32;
    const float scale = 1.f / sqrtf((float)C);
    auto row = [&](int t) {
        const int y = min(wy + t / WIN, H - 1), x = min(wx + t % WIN, W - 1);
        return qkv + ((int64_t)y * W + x) * 3 * C;
    };
    for (int r = 0; r < 4; ++r) {
        const int t = warp * 4 + r, y = wy + t / WIN, x = wx + t % WIN;
        if (y >= H || x >= W) continue;
        float q[16], a[16];
        const bf16* qr = row(t);
        for (int c = 0; c < m; ++c) {
            q[c] = __bfloat162float(qr[lane + 32 * c]);
            a[c] = 0.f;
        }
        float mine[2] = {-INFINITY, -INFINITY}, mx = -INFINITY;
        for (int j = 0; j < WTOK; ++j) {
            const bf16* kr = row(j) + C;
            float s = 0.f;
            for (int c = 0; c < m; ++c) s = fmaf(q[c], __bfloat162float(kr[lane + 32 * c]), s);
            s = warp_sum(s) * scale;
            mx = fmaxf(mx, s);
            if ((j & 31) == lane) mine[j >> 5] = s;
        }
        mine[0] = expf(mine[0] - mx);
        mine[1] = expf(mine[1] - mx);
        const float inv = 1.f / warp_sum(mine[0] + mine[1]);
        p[warp][lane] = mine[0] * inv;
        p[warp][lane + 32] = mine[1] * inv;
        __syncwarp();
        for (int j = 0; j < WTOK; ++j) {
            const bf16* vr = row(j) + 2 * C;
            const float w = p[warp][j];
            for (int c = 0; c < m; ++c) a[c] = fmaf(w, __bfloat162float(vr[lane + 32 * c]), a[c]);
        }
        __syncwarp();
        bf16* dst = out + ((int64_t)y * W + x) * C;
        for (int c = 0; c < m; ++c) dst[lane + 32 * c] = __float2bfloat16_rn(a[c]);
    }
}

GPU_API int gpu_ayvae_mid_attn(const void* qkv, void* out, int H, int W, int C, void* stream) {
    if (C % 32 || C > 512) return -1;
    const int64_t n = (int64_t)((H + WIN - 1) / WIN) * ((W + WIN - 1) / WIN);
    if (n > 0) mid_attn_kernel<<<(unsigned)n, 512, 0, (cudaStream_t)stream>>>((const bf16*)qkv, (bf16*)out, H, W, C);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// LayerNorm over the channels of rows [y0, y0 + h) of the H x W image x rolled up and left by `shift`:
// out[y, x] = norm(x[(y0 + y + shift) % H, (x + shift) % W]). With w and b (bf16 [D]) the norm is affine; with ms and sh
// (bf16 [D]) the result is n * (1 + ms) + sh. `mode` 1 applies SiLU last; each step is rounded to bf16 but for mode 2,
// which rounds only the result, as torch's autocast runs it. One block per token.
// ---------------------------------------------------------------------------------------------
__global__ void ln_kernel(const bf16* x, bf16* out, const bf16* w, const bf16* b, const bf16* ms, const bf16* sh, float eps, int H, int W, int D,
                          int y0, int shift, int mode) {
    __shared__ float red[33];
    const int64_t id = blockIdx.x;
    const int y = (int)((id / W + y0 + shift) % H), xx = (int)((id % W + shift) % W);
    const bf16* r = x + ((int64_t)y * W + xx) * D;
    bf16* o = out + id * D;
    float s = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) s += __bfloat162float(r[c]);
    const float mean = block_sum(s, red) / D;
    s = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float d = __bfloat162float(r[c]) - mean;
        s += d * d;
    }
    const float rstd = rsqrtf(block_sum(s, red) / D + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float n = (__bfloat162float(r[c]) - mean) * rstd;
        if (w) n = fmaf(n, __bfloat162float(w[c]), __bfloat162float(b[c]));
        if (mode == 2) {
            if (ms) n = n * rnd<bf16>(1.f + __bfloat162float(ms[c])) + __bfloat162float(sh[c]);
        } else {
            n = rnd<bf16>(n);
            if (ms) n = rnd<bf16>(rnd<bf16>(n * rnd<bf16>(1.f + __bfloat162float(ms[c]))) + __bfloat162float(sh[c]));
            if (mode == 1) n = silu_f(n);
        }
        o[c] = __float2bfloat16_rn(n);
    }
}

GPU_API int gpu_steppe_ln(const void* x, void* out, const void* w, const void* b, const void* ms, const void* sh, float eps, int H, int W, int D,
                          int y0, int h, int shift, int mode, void* stream) {
    const int64_t n = (int64_t)h * W;
    if (n > 0)
        ln_kernel<<<(unsigned)n, 128, 0, (cudaStream_t)stream>>>((const bf16*)x, (bf16*)out, (const bf16*)w, (const bf16*)b, (const bf16*)ms,
                                                                 (const bf16*)sh, eps, H, W, D, y0, shift, mode);
    KCHECK();
    return 0;
}

// x[(y0 + y + shift) % H, (x + shift) % W] += gate * y[y, x] for a band of h rows, the product rounded first: ln_kernel's
// rolled band added back. gate is bf16 [D].
__global__ void add_band_kernel(bf16* x, const bf16* y, const bf16* gate, int64_t n, int H, int W, int D, int y0, int shift) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % D);
    const int64_t t = i / D;
    const int yy = (int)((t / W + y0 + shift) % H), xx = (int)((t % W + shift) % W);
    bf16* d = x + ((int64_t)yy * W + xx) * D + c;
    *d = __float2bfloat16_rn(__bfloat162float(*d) + rnd<bf16>(__bfloat162float(gate[c]) * __bfloat162float(y[i])));
}

GPU_API int gpu_steppe_add_band(void* x, const void* y, const void* gate, int H, int W, int D, int y0, int h, int shift, void* stream) {
    const int64_t n = (int64_t)h * W * D;
    if (n > 0)
        add_band_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, (const bf16*)y, (const bf16*)gate, n, H, W, D, y0,
                                                                                       shift);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Depthwise 3x3 convolution with zero padding: rows [top, top + h) of the convolution of x bf16 [Hin, W, C]. w is bf16
// [9, C], the taps in row order; b bf16 [C]. act 0 stores the result, 1 its tanh-GELU, 2 x plus the result.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void unpack8(const bf16* p, float* v) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const bf16* h = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(h[i]);
}
__device__ __forceinline__ void pack8(bf16* p, const float* v) {
    uint4 u;
    bf16* h = reinterpret_cast<bf16*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __float2bfloat16_rn(v[i]);
    *reinterpret_cast<uint4*>(p) = u;
}

__global__ void dwconv3_kernel(const bf16* x, const bf16* w, const bf16* b, bf16* out, int64_t n8, int Hin, int W, int C, int top, int act) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int C8 = C / 8, c = (int)(i % C8) * 8;
    const int64_t t = i / C8;
    const int y = (int)(t / W) + top, xx = (int)(t % W);
    float a[8], v[8], u[8], center[8];
    unpack8(b + c, a);
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        if (y + dy < 0 || y + dy >= Hin) continue;
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (xx + dx < 0 || xx + dx >= W) continue;
            unpack8(x + ((int64_t)(y + dy) * W + xx + dx) * C + c, v);
            unpack8(w + (dy * 3 + dx + 4) * C + c, u);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = fmaf(v[j], u[j], a[j]);
            if (dy == 0 && dx == 0)
#pragma unroll
                for (int j = 0; j < 8; ++j) center[j] = v[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] = rnd<bf16>(a[j]);
        if (act == 1) a[j] = gelu_tanh_f(a[j]);
        if (act == 2) a[j] += center[j];
    }
    pack8(out + t * C + c, a);
}

GPU_API int gpu_steppe_dwconv3(const void* x, const void* w, const void* b, void* out, int Hin, int W, int C, int top, int h, int act, void* stream) {
    if (C % 8) return -1;
    const int64_t n8 = (int64_t)h * W * (C / 8);
    if (n8 > 0)
        dwconv3_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (const bf16*)w, (const bf16*)b, (bf16*)out, n8,
                                                                                       Hin, W, C, top, act);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// AyVAE's norms on x bf16 [H, W, C]: v = w * x + b (with w, bf16 [C]), then v * cy + cb (with cy and cb, bf16
// [H / s, W / s, C], one value per s x s cell; `one` makes the factor 1 + cy), then SiLU (with silu). Each step rounds
// once, as addcmul does. out may be x.
// ---------------------------------------------------------------------------------------------
__global__ void cell_norm_kernel(const bf16* x, bf16* out, const bf16* w, const bf16* b, const bf16* cy, const bf16* cb, int64_t n8, int W, int C,
                                 int s, int one, int silu) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int C8 = C / 8, c = (int)(i % C8) * 8;
    const int64_t t = i / C8;
    float v[8], f[8], g[8];
    unpack8(x + t * C + c, v);
    if (w) {
        unpack8(w + c, f);
        unpack8(b + c, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = rnd<bf16>(fmaf(v[j], f[j], g[j]));
    }
    if (cy) {
        const int64_t cell = (t / W / s) * (W / s) + t % W / s;
        unpack8(cy + cell * C + c, f);
        unpack8(cb + cell * C + c, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = rnd<bf16>(fmaf(v[j], one ? rnd<bf16>(1.f + f[j]) : f[j], g[j]));
    }
    if (silu)
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = silu_f(v[j]);
    pack8(out + t * C + c, v);
}

GPU_API int gpu_ayvae_norm(const void* x, void* out, const void* w, const void* b, const void* cy, const void* cb, int H, int W, int C, int s,
                           int one, int silu, void* stream) {
    if (C % 8) return -1;
    const int64_t n8 = (int64_t)H * W * (C / 8);
    if (n8 > 0)
        cell_norm_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (bf16*)out, (const bf16*)w, (const bf16*)b,
                                                                                         (const bf16*)cy, (const bf16*)cb, n8, W, C, s, one, silu);
    KCHECK();
    return 0;
}

// AyVAE's downsample: conv is the stride 1 convolution of x (both bf16 [H, W, C]); out [H / 2, W / 2, C] is its even rows
// and columns, which are the stride 2 convolution with one pixel of padding on every side, plus x's 2x2 means.
__global__ void down_kernel(const bf16* conv, const bf16* x, bf16* out, int64_t n8, int W, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int C8 = C / 8, c = (int)(i % C8) * 8;
    const int64_t t = i / C8;
    const int64_t src = ((t / (W / 2)) * 2 * W + (t % (W / 2)) * 2) * C + c;
    float v[8], m[8], u[8];
    unpack8(conv + src, v);
    unpack8(x + src, m);
    const int64_t at[3] = {C, (int64_t)W * C, (int64_t)W * C + C};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        unpack8(x + src + at[k], u);
#pragma unroll
        for (int j = 0; j < 8; ++j) m[j] += u[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] += rnd<bf16>(m[j] * 0.25f);
    pack8(out + t * C + c, v);
}

GPU_API int gpu_ayvae_down(const void* conv, const void* x, void* out, int H, int W, int C, void* stream) {
    if (C % 8 || H % 2 || W % 2) return -1;
    const int64_t n8 = (int64_t)(H / 2) * (W / 2) * (C / 8);
    if (n8 > 0)
        down_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)conv, (const bf16*)x, (bf16*)out, n8, W, C);
    KCHECK();
    return 0;
}

// The shifted windows of AyVAE's window decoder: x bf16 [H, W, C] at (s, s) of zeros [Hp, Wp, C].
__global__ void place_kernel(const bf16* x, bf16* out, int64_t n8, int H, int W, int C, int Wp, int s) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int C8 = C / 8, c = (int)(i % C8) * 8;
    const int64_t t = i / C8;
    const int y = (int)(t / Wp) - s, xx = (int)(t % Wp) - s;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (y >= 0 && y < H && xx >= 0 && xx < W) v = *reinterpret_cast<const uint4*>(x + ((int64_t)y * W + xx) * C + c);
    *reinterpret_cast<uint4*>(out + t * C + c) = v;
}

GPU_API int gpu_ayvae_place(const void* x, void* out, int H, int W, int C, int Hp, int Wp, int s, void* stream) {
    if (C % 8) return -1;
    const int64_t n8 = (int64_t)Hp * Wp * (C / 8);
    if (n8 > 0) place_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (bf16*)out, n8, H, W, C, Wp, s);
    KCHECK();
    return 0;
}

// x[y, x] += gain * y[y + s, x + s] for x bf16 [H, W, C] and y bf16 [.., Wp, C], the product rounded first.
__global__ void add_placed_kernel(bf16* x, const bf16* y, int64_t n8, int W, int C, int Wp, int s, float gain) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int C8 = C / 8, c = (int)(i % C8) * 8;
    const int64_t t = i / C8;
    float v[8], u[8];
    unpack8(x + t * C + c, v);
    unpack8(y + ((t / W + s) * Wp + t % W + s) * C + c, u);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] += rnd<bf16>(gain * u[j]);
    pack8(x + t * C + c, v);
}

GPU_API int gpu_ayvae_add_placed(void* x, const void* y, int H, int W, int C, int Wp, int s, float gain, void* stream) {
    if (C % 8) return -1;
    const int64_t n8 = (int64_t)H * W * (C / 8);
    if (n8 > 0) add_placed_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, (const bf16*)y, n8, W, C, Wp, s, gain);
    KCHECK();
    return 0;
}
