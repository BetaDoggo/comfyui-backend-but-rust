// Custom kernels for the Krea 2, Anima and MOSS Image pipelines (DiTs, Qwen text encoders, VAE decoders).
//
// Where ComfyUI materializes an intermediate tensor in the activation dtype (bf16 for the DiT),
// the kernels round to that dtype at the same point (rnd<T>) so results track ComfyUI closely.
#include "common.cuh"
#include <cuda_fp8.h>

// ---------------------------------------------------------------------------------------------
// Row prologue -> optional ConvRot rotation -> per-row int8 quantization.
// Produces the A operand (+ per-row scales) of the fused int8 GEMM.
// ---------------------------------------------------------------------------------------------
// LN_MOD: LayerNorm then addcmul(shift, n, 1 + scale) (Trellis 2), one rounding after the norm and one after the
// addcmul. LN_AFFINE: LayerNorm with weight and bias, rounded once; LN_AFFINE_SILU then rounds silu of that.
enum { PRO_PLAIN = 0, PRO_RMS = 1, PRO_GATE = 2, PRO_SWIGLU = 3, PRO_LAYERNORM = 4, PRO_SILU = 5, PRO_GELU = 6, PRO_ADALN = 7,
       PRO_SITU = 8, PRO_LN_MOD = 9, PRO_LN_AFFINE = 10, PRO_GELU_TANH = 11, PRO_LN_AFFINE_SILU = 12,
       PRO_SITU_FAST = 13 };

template <int PRO> __device__ __forceinline__ constexpr bool is_ln() {
    return PRO == PRO_LAYERNORM || PRO == PRO_LN_MOD || PRO == PRO_LN_AFFINE || PRO == PRO_LN_AFFINE_SILU;
}

struct QuantParams {
    const void* x;       // PLAIN/RMS: input row; GATE: attention output; SWIGLU: [gate | up] row
    int64_t x_stride;    // elements between rows of x
    const void* g;       // GATE: gate logits
    int64_t g_stride;
    int64_t up_offset;   // SWIGLU: column of `up` inside the x row; SITU: of `gate`
    const float* norm_w; // RMS weight (zero-centered offset already applied); null = 1
    float eps;
    const void* mod_scale;  // RMS/LAYERNORM modulation (T): v = (1 + scale) * v + shift; null = none
    const void* mod_shift;
    int8_t* q;           // [M, K]
    float* scales;       // [M]
    int K;
    int rotate;
    float* out_f;        // if set: write the (rotated) fp32 row here instead of quantizing
    const float* norm_b; // LN_AFFINE bias
    const int* idx;      // PLAIN, quantizing: the row of x each output row reads; null = in order
    uint8_t* sf;         // if set: q is NVFP4 for gemm_fp4.cu, [M, K/2] e2m1 with these e4m3 scales per 16 of k,
    int sf_rows;         //   stored [K/128][sf_rows][8]
    const bf16* smooth;  // SmoothQuant's per-column divisor, applied after the prologue; the quotient isn't rounded
                         //   again, as tela quantizes it
};

// |x| as an e2m1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6), rounded to nearest even and saturated, with x's sign in bit 3: the
// same bits as cvt.rn.satfinite.e2m1x2, which only sm_120a has.
__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float a = fabsf(x);
    const uint32_t c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return c | (x < 0.f && c ? 8u : 0u);
}

// One normalized element after the prologue's norm, for the LayerNorm variants.
template <typename T, int PRO>
__device__ __forceinline__ float ln_finish(float n, int c, const QuantParams& p, float ms, float sh) {
    if (PRO == PRO_LN_MOD) return rnd<T>(fmaf(rnd<T>(n), rnd<T>(1.f + ms), sh));
    if (PRO == PRO_LN_AFFINE) return rnd<T>(fmaf(n, p.norm_w[c], p.norm_b[c]));
    if (PRO == PRO_LN_AFFINE_SILU) return rnd<T>(silu_f(rnd<T>(fmaf(n, p.norm_w[c], p.norm_b[c]))));
    return n;
}

template <typename T> __device__ __forceinline__ float finite_max();
template <> __device__ __forceinline__ float finite_max<float>() { return FLT_MAX; }
template <> __device__ __forceinline__ float finite_max<bf16>() { return 3.38953139e38f; }

// Vectorized 8-element loads (16-byte aligned rows).
__device__ __forceinline__ void load8(const bf16* p, float* v) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ void load8(const float* p, float* v) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// One block per row; warp w owns 256-wide groups w, w + nwarps, ... (at most MAXG). Each lane
// holds 8 consecutive elements of each of its groups in registers; the 256-point transform runs in
// a per-warp shared buffer with warp-level syncs only.
constexpr int kMaxGroupsPerWarp = 4;
// Floats of a warp's ConvRot buffer: 256 values, one pad after every 8.
constexpr int kRotPad = 288;

// MOSS's exact SiTU uses more registers than its fast approximation. Give
// each warp two groups there. Only the row maximum crosses groups in SiTU.
template <int PRO, int Width>
constexpr int quant_groups = Width && PRO == PRO_SITU ? 2 : kMaxGroupsPerWarp;

template <typename T, int PRO, bool H3 = false, int Width = 0>
__global__ void __launch_bounds__(Width ? Width / (8 * quant_groups<PRO, Width>) : 1024) quant_rows_kernel(QuantParams p, bf16* activation = nullptr) {
    extern __shared__ float wbuf[];  // [nwarps][kRotPad]
    __shared__ float red[33];
    constexpr int G = quant_groups<PRO, Width>;
    // Preserve the generic norm reduction and rounding order for Anima and MOSS.
    if constexpr (Width) {
        p.K = Width;
        constexpr bool situ = PRO == PRO_SITU || PRO == PRO_SITU_FAST;
        p.x_stride = situ ? 2 * Width : Width;
        if constexpr (situ) p.up_offset = Width;
        p.rotate = 1;
        p.idx = nullptr;
        p.smooth = nullptr;
        p.sf = nullptr;
        p.out_f = nullptr;
    }
    const int K = p.K;
    const int ngroups = K >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = Width ? Width / (256 * G) : blockDim.x >> 5;
    const int64_t m = blockIdx.x;
    const T* x = (const T*)p.x + (PRO == PRO_PLAIN && p.idx ? (int64_t)p.idx[m] : m) * p.x_stride;
    float v[G][8];

    // prologue -> v
    float ss = 0.f;
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int g = warp + gi * nwarps;
        if (g >= ngroups) break;
        const int c = (g << 8) + lane * 8;
        if (PRO == PRO_GATE) {
            float a[8], gg[8];
            load8(x + c, a);
            load8((const T*)p.g + m * p.g_stride + c, gg);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] = rnd<T>(a[j] * rnd<T>(sigmoid_f(gg[j])));
        } else if (PRO == PRO_SWIGLU) {
            float a[8], u[8];
            load8(x + c, a);
            load8(x + p.up_offset + c, u);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] = rnd<T>(rnd<T>(silu_f(a[j])) * u[j]);
        } else if (PRO == PRO_SITU || PRO == PRO_SITU_FAST) {
            float a[8], u[8];
            load8(x + c, a);
            load8(x + p.up_offset + c, u);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] = PRO == PRO_SITU ? situ_f(a[j], u[j]) : situ_fast_f(a[j], u[j]);
        } else {
            load8(x + c, v[gi]);
            if (PRO == PRO_RMS || (PRO == PRO_ADALN && !H3)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) ss += v[gi][j] * v[gi][j];
            } else if (is_ln<PRO>()) {
#pragma unroll
                for (int j = 0; j < 8; ++j) ss += v[gi][j];
            } else if (PRO == PRO_SILU) {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[gi][j] = rnd<T>(silu_f(v[gi][j]));
            } else if (PRO == PRO_GELU) {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[gi][j] = rnd<T>(gelu_f(v[gi][j]));
            } else if (PRO == PRO_GELU_TANH) {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[gi][j] = rnd<T>(gelu_tanh_f(v[gi][j]));
            }
        }
    }
    if (H3 && PRO == PRO_ADALN) {
        // Match the 512-thread reduction of prologue_rows_kernel.
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const float a = ldf(x, k);
            ss += a * a;
        }
    }
    if (is_ln<PRO>()) {
        const float mean = block_sum(ss, red) / (float)K;
        ss = 0.f;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            if (warp + gi * nwarps >= ngroups) break;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[gi][j] -= mean;
                ss += v[gi][j] * v[gi][j];
            }
        }
    }
    if (PRO == PRO_RMS || is_ln<PRO>() || PRO == PRO_ADALN) {
        ss = block_sum(ss, red);
        const float rstd = rsqrtf(ss / (float)K + p.eps);
        const T* ms = (const T*)p.mod_scale;
        const T* sh = (const T*)p.mod_shift;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int g = warp + gi * nwarps;
            if (g >= ngroups) break;
            const int c = (g << 8) + lane * 8;
            float msv[8], shv[8];
            if (Width ? (PRO == PRO_LAYERNORM || PRO == PRO_ADALN) : ms != nullptr) {
                load8(ms + c, msv);
                load8(sh + c, shv);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n = v[gi][j] * rstd;
                if (PRO == PRO_ADALN) {  // one rounding, like the fused rms_adaln
                    v[gi][j] = rnd<T>(n * (1.f + msv[j]) + shv[j]);
                    continue;
                }
                if (PRO != PRO_LAYERNORM && PRO != PRO_RMS) {
                    v[gi][j] = ln_finish<T, PRO>(n, c + j, p, ms ? msv[j] : 0.f, ms ? shv[j] : 0.f);
                    continue;
                }
                if (p.norm_w) n *= p.norm_w[c + j];
                n = rnd<T>(n);
                if (Width ? PRO == PRO_LAYERNORM : ms != nullptr) {
                    const float a = rnd<T>(1.f + msv[j]);
                    n = rnd<T>(a * n);
                    n = rnd<T>(n + shv[j]);
                }
                v[gi][j] = n;
            }
        }
    }

    if (p.smooth) {
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int g = warp + gi * nwarps;
            if (g >= ngroups) break;
            float sv[8];
            const int c = (g << 8) + lane * 8;
            load8(p.smooth + c, sv);
            if (H3) {
                // The low-rank projection consumes the rounded, unsmoothed activation.
                uint4 pack;
                auto* pairs = reinterpret_cast<__nv_bfloat162*>(&pack);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    pairs[j] = __floats2bfloat162_rn(v[gi][2 * j], v[gi][2 * j + 1]);
                *reinterpret_cast<uint4*>(activation + m * K + c) = pack;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] /= sv[j];
        }
    }

    // ConvRot: 4 radix-4 stages (strides 1, 4, 16, 64) per group, same op order as comfy-kitchen. Element i sits at
    // i + i / 8 in the warp's buffer: unpadded, each lane's 8-wide stride put 8 lanes on one bank.
    float amax = 0.f;
    float* wb = wbuf + warp * kRotPad;
    auto at = [](int i) { return i + (i >> 3); };
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int g = warp + gi * nwarps;
        if (g >= ngroups) break;
        if (p.rotate) {
            // stride 1 stays inside each lane's 8 values, so it runs in registers
#pragma unroll
            for (int bb = 0; bb < 2; ++bb) {
                float* x = v[gi] + 4 * bb;
                const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
#pragma unroll
                for (int d = 0; d < 4; ++d) wb[lane * 9 + 4 * bb + d] = 0.5f * h4_row(d, x0, x1, x2, x3);
            }
            __syncwarp();
#pragma unroll
            for (int stage = 1; stage < 4; ++stage) {
                const int s = 1 << (2 * stage);
#pragma unroll
                for (int bb = 0; bb < 2; ++bb) {
                    const int r = lane * 2 + bb;
                    const int i0 = (r / s) * (s << 2) + (r % s);
                    const int a0 = at(i0), a1 = at(i0 + s), a2 = at(i0 + 2 * s), a3 = at(i0 + 3 * s);
                    const float x0 = wb[a0], x1 = wb[a1], x2 = wb[a2], x3 = wb[a3];
                    wb[a0] = 0.5f * h4_row(0, x0, x1, x2, x3);
                    wb[a1] = 0.5f * h4_row(1, x0, x1, x2, x3);
                    wb[a2] = 0.5f * h4_row(2, x0, x1, x2, x3);
                    wb[a3] = 0.5f * h4_row(3, x0, x1, x2, x3);
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) v[gi][j] = wb[lane * 9 + j];
            __syncwarp();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[gi][j]));
    }

    if (p.out_f) {
        float* o = p.out_f + m * (int64_t)K;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int g = warp + gi * nwarps;
            if (g >= ngroups) break;
            const int c = (g << 8) + lane * 8;
            *reinterpret_cast<float4*>(o + c) = make_float4(v[gi][0], v[gi][1], v[gi][2], v[gi][3]);
            *reinterpret_cast<float4*>(o + c + 4) = make_float4(v[gi][4], v[gi][5], v[gi][6], v[gi][7]);
        }
        return;
    }

    amax = block_max(amax, red);
    if (p.sf) {
        // NVFP4: the row's scale is its abs-max / (6 * 448), so the largest block's e4m3 scale is 448
        const float rs = fmaxf(fminf(amax, finite_max<T>()) * (1.f / 2688.f), 1.0e-30f);
        if (threadIdx.x == 0) p.scales[m] = rs;
        uint8_t* q = (uint8_t*)p.q + m * (int64_t)(K / 2);
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const int g = warp + gi * nwarps;
            if (g >= ngroups) break;
            const int c = (g << 8) + lane * 8;
            float t[8], bm = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = p.smooth ? v[gi][j] : rnd<T>(v[gi][j]);
                bm = fmaxf(bm, fabsf(t[j]));
            }
            // a block of 16 is this lane's 8 and its neighbour's
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(bm / (6.f * rs), __NV_SATFINITE, __NV_E4M3);
            const float sv = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
            const float inv = sv > 0.f ? 1.f / (sv * rs) : 0.f;
            uint32_t o = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) o |= e2m1_code(t[j] * inv) << (4 * j);
            *reinterpret_cast<uint32_t*>(q + c / 2) = o;
            if (!(lane & 1)) p.sf[((int64_t)(c >> 7) * p.sf_rows + m) * 8 + ((c & 127) >> 4)] = s8;
        }
        return;
    }
    const float scale = fmaxf(fminf(amax, finite_max<T>()) * (1.f / 127.f), 1.0e-30f);
    if (threadIdx.x == 0) p.scales[m] = scale;
    const float scale_t = p.smooth ? scale : rnd<T>(scale);
    int8_t* q = p.q + m * (int64_t)K;
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int g = warp + gi * nwarps;
        if (g >= ngroups) break;
        const int c = (g << 8) + lane * 8;
        char4 o[2];
        int8_t* ob = reinterpret_cast<int8_t*>(o);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // a smoothed row has no reference to match, so it is rounded once
            float t = p.smooth ? v[gi][j] / scale_t : rnd<T>(rnd<T>(v[gi][j]) / scale_t);
            ob[j] = (int8_t)fminf(127.f, fmaxf(-128.f, nearbyintf(t)));
        }
        *reinterpret_cast<uint2*>(q + c) = *reinterpret_cast<uint2*>(o);
    }
}

template <int PRO, int Width>
static int fixed_quant(const QuantParams& p, int rows, cudaStream_t st) {
    constexpr int warps = Width / (256 * quant_groups<PRO, Width>);
    quant_rows_kernel<bf16, PRO, false, Width><<<rows, warps * 32, warps * kRotPad * sizeof(float), st>>>(p);
    KCHECK();
    return 0;
}

GPU_API int gpu_anima_quant(int pro, const void* x, const void* scale, const void* shift, float eps,
                            int8_t* q, float* scales, int rows, int width, void* stream) {
    QuantParams p{x, width, nullptr, 0, 0, nullptr, eps, scale, shift, q, scales, width, 1, nullptr};
    auto st = (cudaStream_t)stream;
    if (pro == PRO_LAYERNORM && width == 2048 && scale && shift) return fixed_quant<PRO_LAYERNORM, 2048>(p, rows, st);
    if (pro == PRO_PLAIN && width == 2048) return fixed_quant<PRO_PLAIN, 2048>(p, rows, st);
    if (pro == PRO_GELU && width == 8192) return fixed_quant<PRO_GELU, 8192>(p, rows, st);
    return -1;
}

template <typename T, int PRO>
static int launch_quant(const QuantParams& p, int M, cudaStream_t st) {
    const int ngroups = p.K / 256;
    const int warps = (ngroups + kMaxGroupsPerWarp - 1) / kMaxGroupsPerWarp;
    if (warps > 32) return -2;
    quant_rows_kernel<T, PRO><<<M, warps * 32, p.rotate ? warps * kRotPad * sizeof(float) : 0, st>>>(p);
    KCHECK();
    return 0;
}

GPU_API int gpu_quant_rows(int dtype, int prologue, const void* x, int64_t x_stride, const void* g,
                             int64_t g_stride, int64_t up_offset, const float* norm_w, float eps,
                             const void* mod_scale, const void* mod_shift, int8_t* q, float* scales,
                             int M, int K, int rotate, void* stream) {
    if ((K % 256) != 0) return -1;
    QuantParams p{x, x_stride, g, g_stride, up_offset, norm_w, eps, mod_scale, mod_shift, q, scales, K, rotate, nullptr};
    cudaStream_t st = (cudaStream_t)stream;
    // MOSS int8 on Turing. The up and gate halves occupy one interleaved row.
    if (dtype == DT_BF16 && rotate && (K == 3072 || K == 8192) && device_cc() == 75) {
        if (K == 3072 && x_stride == K) {
            if (prologue == PRO_ADALN && mod_scale && mod_shift) return fixed_quant<PRO_ADALN, 3072>(p, M, st);
            if (prologue == PRO_PLAIN) return fixed_quant<PRO_PLAIN, 3072>(p, M, st);
        }
        if (K == 8192 && x_stride == 2 * K && up_offset == K) {
            if (prologue == PRO_SITU) return fixed_quant<PRO_SITU, 8192>(p, M, st);
            if (prologue == PRO_SITU_FAST) return fixed_quant<PRO_SITU_FAST, 8192>(p, M, st);
        }
    }
#define QDISPATCH(T)                                                   \
    switch (prologue) {                                                \
        case PRO_PLAIN: return launch_quant<T, PRO_PLAIN>(p, M, st);   \
        case PRO_RMS: return launch_quant<T, PRO_RMS>(p, M, st);       \
        case PRO_GATE: return launch_quant<T, PRO_GATE>(p, M, st);     \
        case PRO_SWIGLU: return launch_quant<T, PRO_SWIGLU>(p, M, st); \
        case PRO_LAYERNORM: return launch_quant<T, PRO_LAYERNORM>(p, M, st); \
        case PRO_SILU: return launch_quant<T, PRO_SILU>(p, M, st);     \
        case PRO_GELU: return launch_quant<T, PRO_GELU>(p, M, st);     \
        case PRO_ADALN: return launch_quant<T, PRO_ADALN>(p, M, st);   \
        case PRO_SITU: return launch_quant<T, PRO_SITU>(p, M, st);             case PRO_SITU_FAST: return launch_quant<T, PRO_SITU_FAST>(p, M, st); \
        case PRO_LN_MOD: return launch_quant<T, PRO_LN_MOD>(p, M, st); \
        case PRO_LN_AFFINE: return launch_quant<T, PRO_LN_AFFINE>(p, M, st); \
        case PRO_GELU_TANH: return launch_quant<T, PRO_GELU_TANH>(p, M, st); \
        default: return -3;                                            \
    }
    if (dtype == DT_BF16) { QDISPATCH(bf16) }
    if (dtype == DT_F32) { QDISPATCH(float) }
#undef QDISPATCH
    return -4;
}

// gpu_quant_rows writing NVFP4 for gemm_fp4.cu: q [M, K/2] e2m1, its e4m3 block scales sf [K/128][sf_rows][8] (sf_rows
// at least M; gpu_fp4_gemm reads M rounded up to 128 of them), scales [M] f32.
GPU_API int gpu_quant_rows_fp4(int dtype, int prologue, const void* x, int64_t x_stride, const float* norm_w, float eps,
                                 const void* mod_scale, const void* mod_shift, void* q, void* sf, float* scales, int M, int K,
                                 int sf_rows, int rotate, void* stream) {
    if ((K % 256) != 0 || sf_rows < M) return -1;
    QuantParams p{x, x_stride, nullptr, 0, 0, norm_w, eps, mod_scale, mod_shift, (int8_t*)q, scales, K, rotate, nullptr,
                  nullptr, nullptr, (uint8_t*)sf, sf_rows};
    cudaStream_t st = (cudaStream_t)stream;
    switch (dtype * 100 + prologue) {
        case DT_BF16 * 100 + PRO_PLAIN: return launch_quant<bf16, PRO_PLAIN>(p, M, st);
        case DT_BF16 * 100 + PRO_LAYERNORM: return launch_quant<bf16, PRO_LAYERNORM>(p, M, st);
        case DT_BF16 * 100 + PRO_GELU: return launch_quant<bf16, PRO_GELU>(p, M, st);
        case DT_F32 * 100 + PRO_PLAIN: return launch_quant<float, PRO_PLAIN>(p, M, st);
        default: return -3;
    }
}

// gpu_quant_rows_fp4 with PRO_PLAIN of bf16 rows divided column by column by `smooth` (bf16 [K]), SmoothQuant's
// scales, without a rotation: the activations of an SVDQuant NVFP4 checkpoint's linears (MiniMax H3's from tela).
// With a null `sf`, q is [M, K] int8 behind ConvRot's rotation instead, for gpu_h3_fp4_int8.
GPU_API int gpu_quant_rows_fp4_smooth(const void* x, int64_t x_stride, const void* smooth, void* q, void* sf, float* scales, int M, int K,
                                        int sf_rows, void* stream) {
    if ((K % 256) != 0 || (sf && sf_rows < M) || !smooth) return -1;
    QuantParams p{x, x_stride, nullptr, 0, 0, nullptr, 0.f, nullptr, nullptr, (int8_t*)q, scales, K, !sf, nullptr,
                  nullptr, nullptr, (uint8_t*)sf, sf_rows, (const bf16*)smooth};
    return launch_quant<bf16, PRO_PLAIN>(p, M, (cudaStream_t)stream);
}

// Produce the bf16 input to both low-rank corrections and the FP4 input to the base GEMM, or with a null `sf` its
// rotated int8 input, as gpu_quant_rows_fp4_smooth.
GPU_API int gpu_h3_quant(int pro, const void* x, const void* scale, const void* shift, float eps, const void* smooth,
                         void* activation, void* q, void* sf, float* scales, int M, int K, int sf_rows, void* stream) {
    if (K % 256 || (sf && sf_rows < M) || !smooth || !activation) return -1;
    QuantParams p{x, pro == PRO_SWIGLU ? 2 * K : K, nullptr, 0, K, nullptr, eps, scale, shift, (int8_t*)q, scales, K, !sf,
                  nullptr, nullptr, nullptr, (uint8_t*)sf, sf_rows, (const bf16*)smooth};
    const size_t rot = sf ? 0 : kRotPad * sizeof(float);
    if (pro == PRO_ADALN && K == 5376 && scale && shift)
        quant_rows_kernel<bf16, PRO_ADALN, true><<<M, 512, 16 * rot, (cudaStream_t)stream>>>(p, (bf16*)activation);
    else if (pro == PRO_SWIGLU && K == 14336)
        quant_rows_kernel<bf16, PRO_SWIGLU, true><<<M, 448, 14 * rot, (cudaStream_t)stream>>>(p, (bf16*)activation);
    else return -2;
    KCHECK();
    return 0;
}

// gpu_quant_rows with PRO_PLAIN of the bf16 rows x[idx[m]].
GPU_API int gpu_quant_rows_indexed(const void* x, int64_t x_stride, const int* idx, int8_t* q, float* scales, int M, int K, void* stream) {
    if ((K % 256) != 0) return -1;
    QuantParams p{x, x_stride, nullptr, 0, 0, nullptr, 0.f, nullptr, nullptr, q, scales, K, 1, nullptr, nullptr, idx};
    return launch_quant<bf16, PRO_PLAIN>(p, M, (cudaStream_t)stream);
}

// gpu_quant_rows with a LayerNorm bias, for PRO_LN_AFFINE.
GPU_API int gpu_quant_rows_b(int dtype, int prologue, const void* x, int64_t x_stride, const float* norm_w, const float* norm_b,
                               float eps, const void* mod_scale, const void* mod_shift, int8_t* q, float* scales, int M, int K,
                               int rotate, void* stream) {
    if ((K % 256) != 0) return -1;
    QuantParams p{x, x_stride, nullptr, 0, 0, norm_w, eps, mod_scale, mod_shift, q, scales, K, rotate, nullptr, norm_b};
    cudaStream_t st = (cudaStream_t)stream;
    if (dtype != DT_BF16) return -4;
    switch (prologue) {
        case PRO_LN_MOD: return launch_quant<bf16, PRO_LN_MOD>(p, M, st);
        case PRO_LN_AFFINE: return launch_quant<bf16, PRO_LN_AFFINE>(p, M, st);
        default: return -3;
    }
}

// Same prologues + ConvRot rotation, fp32 output (weight-only int8 path: x_rot @ (q*s)^T).
GPU_API int gpu_rotate_rows_f32(int prologue, const float* x, int64_t x_stride, int64_t up_offset,
                                  const float* norm_w, float eps, float* out, int M, int K, void* stream) {
    if ((K % 256) != 0) return -1;
    QuantParams p{x, x_stride, nullptr, 0, up_offset, norm_w, eps, nullptr, nullptr, nullptr, nullptr, K, 1, out};
    cudaStream_t st = (cudaStream_t)stream;
    switch (prologue) {
        case PRO_PLAIN: return launch_quant<float, PRO_PLAIN>(p, M, st);
        case PRO_RMS: return launch_quant<float, PRO_RMS>(p, M, st);
        case PRO_SWIGLU: return launch_quant<float, PRO_SWIGLU>(p, M, st);
        default: return -3;
    }
}

// int8 [N, K] * scale[n] -> fp32 [N, K]
__global__ void dequant_i8_kernel(const int8_t* q, const float* s, float* out, int64_t N, int64_t K) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= N * K) return;
    const char4 v = *reinterpret_cast<const char4*>(q + i);
    const float sc = s[i / K];
    *reinterpret_cast<float4*>(out + i) = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
}
GPU_API int gpu_dequant_i8(const int8_t* q, const float* s, float* out, int64_t N, int64_t K, void* stream) {
    if (K % 4) return -1;
    const int64_t n4 = N * K / 4;
    dequant_i8_kernel<<<(unsigned)((n4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(q, s, out, N, K);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Same prologues without quantization: writes the activation (T) for a bf16/f32 GEMM.
// ---------------------------------------------------------------------------------------------
template <typename T, int PRO>
__global__ void prologue_rows_kernel(QuantParams p, T* out, int64_t out_stride) {
    __shared__ float red[33];
    const int K = p.K;
    const int64_t m = blockIdx.x;
    const T* x = (const T*)p.x + m * p.x_stride;
    T* o = out + m * out_stride;
    if (PRO == PRO_RMS || is_ln<PRO>() || PRO == PRO_ADALN) {
        float mean = 0.f;
        if (is_ln<PRO>()) {
            for (int k = threadIdx.x; k < K; k += blockDim.x) mean += ldf(x, k);
            mean = block_sum(mean, red) / (float)K;
        }
        float ss = 0.f;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const float v = ldf(x, k) - mean;
            ss += v * v;
        }
        ss = block_sum(ss, red);
        const float rstd = rsqrtf(ss / (float)K + p.eps);
        const T* ms = (const T*)p.mod_scale;
        const T* sh = (const T*)p.mod_shift;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float n = (ldf(x, k) - mean) * rstd;
            if (PRO == PRO_ADALN) {
                stf(o, k, n * (1.f + ldf(ms, k)) + ldf(sh, k));
                continue;
            }
            if (PRO != PRO_LAYERNORM && PRO != PRO_RMS) {
                stf(o, k, ln_finish<T, PRO>(n, k, p, ms ? ldf(ms, k) : 0.f, ms ? ldf(sh, k) : 0.f));
                continue;
            }
            if (p.norm_w) n *= p.norm_w[k];
            n = rnd<T>(n);
            if (ms) {
                const float a = rnd<T>(1.f + ldf(ms, k));
                n = rnd<T>(a * n);
                n = rnd<T>(n + ldf(sh, k));
            }
            stf(o, k, n);
        }
    } else if (PRO == PRO_GATE) {
        const T* g = (const T*)p.g + m * p.g_stride;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const float s = rnd<T>(sigmoid_f(ldf(g, k)));
            stf(o, k, ldf(x, k) * s);
        }
    } else if (PRO == PRO_SWIGLU) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const float s = rnd<T>(silu_f(ldf(x, k)));
            stf(o, k, s * ldf(x, p.up_offset + k));
        }
    } else if (PRO == PRO_SILU) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) stf(o, k, silu_f(ldf(x, k)));
    } else if (PRO == PRO_GELU) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) stf(o, k, gelu_f(ldf(x, k)));
    } else if (PRO == PRO_GELU_TANH) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) stf(o, k, gelu_tanh_f(ldf(x, k)));
    } else if (PRO == PRO_SITU) {
        // the eager op chain: every intermediate tensor is rounded
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const float hidden = ldf(x, k), gate = ldf(x, p.up_offset + k);
            const float capped = rnd<T>(4.f * rnd<T>(stable_tanh(rnd<T>(gate / 4.f))));
            const float g = rnd<T>(capped * rnd<T>(sigmoid_f(gate)));
            const float h = rnd<T>(25.f * rnd<T>(stable_tanh(rnd<T>(hidden / 25.f))));
            stf(o, k, g * h);
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) stf(o, k, ldf(x, k));
    }
}

GPU_API int gpu_prologue_rows(int dtype, int prologue, const void* x, int64_t x_stride, const void* g,
                                int64_t g_stride, int64_t up_offset, const float* norm_w, float eps,
                                const void* mod_scale, const void* mod_shift, void* out, int64_t out_stride,
                                int M, int K, void* stream) {
    QuantParams p{x, x_stride, g, g_stride, up_offset, norm_w, eps, mod_scale, mod_shift, nullptr, nullptr, K, 0, nullptr};
    cudaStream_t st = (cudaStream_t)stream;
    const int threads = K >= 2048 ? 512 : 256;
#define PDISPATCH(T)                                                                                       \
    switch (prologue) {                                                                                    \
        case PRO_PLAIN: prologue_rows_kernel<T, PRO_PLAIN><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;   \
        case PRO_RMS: prologue_rows_kernel<T, PRO_RMS><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;       \
        case PRO_GATE: prologue_rows_kernel<T, PRO_GATE><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        case PRO_SWIGLU: prologue_rows_kernel<T, PRO_SWIGLU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_LAYERNORM: prologue_rows_kernel<T, PRO_LAYERNORM><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_SILU: prologue_rows_kernel<T, PRO_SILU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        case PRO_GELU: prologue_rows_kernel<T, PRO_GELU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        case PRO_ADALN: prologue_rows_kernel<T, PRO_ADALN><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;   \
        case PRO_SITU: prologue_rows_kernel<T, PRO_SITU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        default: return -3;                                                                                \
    }
    if (dtype == DT_BF16) { PDISPATCH(bf16) }
    else if (dtype == DT_F32) { PDISPATCH(float) }
    else return -4;
#undef PDISPATCH
    KCHECK();
    return 0;
}

// gpu_prologue_rows for the LayerNorm variants with a bias, and the plain ones, in bf16, f16 or f32.
GPU_API int gpu_prologue_rows_b(int dtype, int prologue, const void* x, int64_t x_stride, const float* norm_w,
                                  const float* norm_b, float eps, const void* mod_scale, const void* mod_shift, void* out,
                                  int64_t out_stride, int M, int K, void* stream) {
    QuantParams p{x, x_stride, nullptr, 0, 0, norm_w, eps, mod_scale, mod_shift, nullptr, nullptr, K, 0, nullptr, norm_b};
    cudaStream_t st = (cudaStream_t)stream;
    const int threads = K >= 2048 ? 512 : K >= 256 ? 256 : 64;
#define BDISPATCH(T)                                                                                       \
    switch (prologue) {                                                                                    \
        case PRO_PLAIN: prologue_rows_kernel<T, PRO_PLAIN><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;   \
        case PRO_LAYERNORM: prologue_rows_kernel<T, PRO_LAYERNORM><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_LN_MOD: prologue_rows_kernel<T, PRO_LN_MOD><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_LN_AFFINE: prologue_rows_kernel<T, PRO_LN_AFFINE><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_LN_AFFINE_SILU: prologue_rows_kernel<T, PRO_LN_AFFINE_SILU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        case PRO_SILU: prologue_rows_kernel<T, PRO_SILU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        case PRO_GELU: prologue_rows_kernel<T, PRO_GELU><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break;     \
        case PRO_GELU_TANH: prologue_rows_kernel<T, PRO_GELU_TANH><<<M, threads, 0, st>>>(p, (T*)out, out_stride); break; \
        default: return -3;                                                                                \
    }
    if (dtype == DT_BF16) { BDISPATCH(bf16) }
    else if (dtype == DT_F16) { BDISPATCH(half) }
    else if (dtype == DT_F32) { BDISPATCH(float) }
    else return -4;
#undef BDISPATCH
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Per-head RMSNorm of q and k (head dim 32 * EPL) + rotary embedding, in place.
// rope_mode 1: interleaved pairs (Flux/Krea2 EmbedND), 2: split-half (Llama/Qwen/Cosmos).
// rope table: [L][D/2] x (cos, sin) float.
// ---------------------------------------------------------------------------------------------
template <typename T, int EPL>
__global__ void qk_norm_rope_kernel(T* buf, int64_t row_stride, int q_off, int k_off, int hq, int hk,
                                    const float* qw, const float* kw, float eps, const float* rope,
                                    int rope_mode, int L) {
    constexpr int D = 32 * EPL, PP = EPL / 2;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int heads = hq + hk;
    if (warp >= L * heads) return;
    const int t = warp / heads, h = warp % heads;
    const bool isq = h < hq;
    T* x = buf + (int64_t)t * row_stride + (isq ? q_off + h * D : k_off + (h - hq) * D);
    const float* w = isq ? qw : kw;
    // element indices owned by this lane
    int idx[EPL];
#pragma unroll
    for (int i = 0; i < PP; ++i) {
        if (rope_mode == 2) {
            idx[i] = PP * lane + i;
            idx[PP + i] = D / 2 + PP * lane + i;
        } else {
            idx[i] = EPL * lane + i;
            idx[PP + i] = EPL * lane + PP + i;
        }
    }
    float v[EPL];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        v[i] = ldf(x, idx[i]);
        ss += v[i] * v[i];
    }
    ss = warp_sum(ss);
    const float rstd = rsqrtf(ss / (float)D + eps);
#pragma unroll
    for (int i = 0; i < EPL; ++i) v[i] = rnd<T>(v[i] * rstd * (w ? w[idx[i]] : 1.f));
    if (rope && rope_mode == 1) {
        const float* r = rope + (int64_t)t * D;
#pragma unroll
        for (int pi = 0; pi < PP; ++pi) {
            const int j = PP * lane + pi;
            const float c = r[2 * j], s = r[2 * j + 1];
            const float a = v[2 * pi], b = v[2 * pi + 1];
            v[2 * pi] = c * a - s * b;
            v[2 * pi + 1] = s * a + c * b;
        }
    } else if (rope && rope_mode == 2) {
        const float* r = rope + (int64_t)t * D;
#pragma unroll
        for (int pi = 0; pi < PP; ++pi) {
            const int j = PP * lane + pi;
            const float c = r[2 * j], s = r[2 * j + 1];
            const float a = v[pi], b = v[PP + pi];
            v[pi] = a * c - b * s;
            v[PP + pi] = b * c + a * s;
        }
    }
#pragma unroll
    for (int i = 0; i < EPL; ++i) stf(x, idx[i], v[i]);
}

GPU_API int gpu_qk_norm_rope(int dtype, int head_dim, void* buf, int64_t row_stride, int q_off, int k_off, int hq,
                               int hk, const float* qw, const float* kw, float eps, const float* rope, int rope_mode,
                               int L, void* stream) {
    const int64_t warps = (int64_t)L * (hq + hk);
    const int threads = 256;
    const int blocks = (int)((warps * 32 + threads - 1) / threads);
    cudaStream_t st = (cudaStream_t)stream;
#define QKN(T, EPL) qk_norm_rope_kernel<T, EPL><<<blocks, threads, 0, st>>>((T*)buf, row_stride, q_off, k_off, hq, hk, qw, kw, eps, rope, rope_mode, L)
    if (dtype == DT_BF16 && head_dim == 128) QKN(bf16, 4);
    else if (dtype == DT_BF16 && head_dim == 64) QKN(bf16, 2);
    else if (dtype == DT_BF16 && head_dim == 256) QKN(bf16, 8);
    else if (dtype == DT_F32 && head_dim == 128) QKN(float, 4);
    else return -4;
#undef QKN
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// gpu_qk_norm_rope for models whose q and k spike (Qwen-Image): a third of its heads hold one channel at about 700 in q
// and 580 in k for every image token, and choose keys by how far k falls short of that, by 0.1 and less. ComfyUI keeps
// both in f32; in bf16, where the steps there are 4 wide, the attention comes out 58% off. Softmax doesn't see a constant
// added to every key, so the value k saturates at is taken off such a channel in f32, and bf16 then keeps the differences.
// 128 wide heads and interleaved pairs only. Neither pass rounds between the norm and the rotation, as ComfyUI doesn't.
// ---------------------------------------------------------------------------------------------
constexpr int SPIKE_ROWS = 128;        // rows a warp folds before it touches the shared extremes
constexpr float SPIKE_LOGIT = 256.f;   // logits past this lose half a unit or more to bf16

// floats as ints in the same order, for atomicMax
__device__ __forceinline__ int ordered(float v) { const int i = __float_as_int(v); return i >= 0 ? i : i ^ 0x7fffffff; }
__device__ __forceinline__ float unordered(int i) { return __int_as_float(i >= 0 ? i : i ^ 0x7fffffff); }

// a lane's 4 channels of one head's row, normalized and rotated
__device__ __forceinline__ void norm_rope4(const bf16* x, const float* w, float eps, const float* r, int lane, float* v) {
    float ss = 0.f;
    for (int i = 0; i < 4; ++i) {
        v[i] = ldf(x, 4 * lane + i);
        ss += v[i] * v[i];
    }
    const float rstd = rsqrtf(warp_sum(ss) / 128.f + eps);
    for (int i = 0; i < 4; ++i) v[i] *= rstd * w[4 * lane + i];
    for (int p = 0; p < 2; ++p) {
        const float c = r[4 * lane + 2 * p], s = r[4 * lane + 2 * p + 1], a = v[2 * p], b = v[2 * p + 1];
        v[2 * p] = c * a - s * b;
        v[2 * p + 1] = s * a + c * b;
    }
}

__global__ void qk_extremes_kernel(const bf16* buf, int64_t row_stride, int q_off, int k_off, int h, const float* qw, const float* kw, float eps,
                                   const float* rope, int L, int* ext) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int from = warp / (2 * h) * SPIKE_ROWS, at = warp % (2 * h);
    if (from >= L) return;
    const bool isq = at < h;
    const int64_t o = isq ? q_off + at * 128 : k_off + (at - h) * 128;
    float hi[4], lo[4];
    for (int i = 0; i < 4; ++i) hi[i] = lo[i] = -FLT_MAX;
    for (int t = from; t < min(L, from + SPIKE_ROWS); ++t) {
        float v[4];
        norm_rope4(buf + t * row_stride + o, isq ? qw : kw, eps, rope + (int64_t)t * 128, lane, v);
        for (int i = 0; i < 4; ++i) { hi[i] = fmaxf(hi[i], v[i]); lo[i] = fmaxf(lo[i], -v[i]); }
    }
    for (int i = 0; i < 4; ++i) {
        int* e = ext + 2 * (at * 128 + 4 * lane + i);
        atomicMax(e, ordered(hi[i]));
        atomicMax(e + 1, ordered(lo[i]));
    }
}

__global__ void qk_norm_rope_spikes_kernel(bf16* buf, int64_t row_stride, int q_off, int k_off, int h, const float* qw, const float* kw, float eps,
                                           const float* rope, int L, const int* ext, float scale) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= L * 2 * h) return;
    const int t = warp / (2 * h), at = warp % (2 * h);
    const bool isq = at < h;
    bf16* x = buf + t * row_stride + (isq ? q_off + at * 128 : k_off + (at - h) * 128);
    float v[4];
    norm_rope4(x, isq ? qw : kw, eps, rope + (int64_t)t * 128, lane, v);
    for (int i = 0; i < 4; ++i) {
        const int c = 4 * lane + i;
        if (!isq) {
            const int *q = ext + 2 * ((at - h) * 128 + c), *k = ext + 2 * (at * 128 + c);
            const float q0 = unordered(q[0]), q1 = unordered(q[1]), k0 = unordered(k[0]), k1 = unordered(k[1]);
            // the end of k's range that q, which has one sign on a spike, points at
            if (fmaxf(q0, q1) * fmaxf(k0, k1) * scale > SPIKE_LOGIT) v[i] -= q0 > q1 ? k0 : -k1;
        }
        stf(x, c, v[i]);
    }
}

// Folds the extremes of q and k, as qk_norm_rope_spikes takes them, over L more rows into ext, int [2 h][128][2].
GPU_API int gpu_qk_extremes(const void* buf, int64_t row_stride, int q_off, int k_off, int h, const float* qw, const float* kw, float eps,
                            const float* rope, int L, void* ext, int start, void* stream) {
    if (start) cudaMemsetAsync(ext, 0x80, (size_t)h * 2 * 128 * 2 * 4, (cudaStream_t)stream);  // below every float's order
    const int64_t warps = (int64_t)((L + SPIKE_ROWS - 1) / SPIKE_ROWS) * 2 * h;
    qk_extremes_kernel<<<(unsigned)((warps + 7) / 8), 256, 0, (cudaStream_t)stream>>>((const bf16*)buf, row_stride, q_off, k_off, h, qw, kw, eps, rope,
                                                                                     L, (int*)ext);
    KCHECK();
    return 0;
}

GPU_API int gpu_qk_norm_rope_spikes(void* buf, int64_t row_stride, int q_off, int k_off, int h, const float* qw, const float* kw, float eps,
                                    const float* rope, int L, const void* ext, float scale, void* stream) {
    const int64_t warps = (int64_t)L * 2 * h;
    qk_norm_rope_spikes_kernel<<<(unsigned)((warps + 7) / 8), 256, 0, (cudaStream_t)stream>>>((bf16*)buf, row_stride, q_off, k_off, h, qw, kw, eps,
                                                                                              rope, L, (const int*)ext, scale);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Small exact attention, used for text encoders and the Anima LLM adapter (short sequences).
// grid (lq, hq), one thread per head-dim element. q: [lq, hq*d], k and v: [lk, hk*d], out: [lq, hq*d].
// causal: 0 for none, else query i reads the first i + causal keys: 1 when the queries are the keys' tokens, more
// when keys of earlier tokens come before them.
// ---------------------------------------------------------------------------------------------
template <typename T>
__global__ void attn_small_kernel(const T* q, int64_t q_stride, const T* kp, const T* vp, int64_t kv_stride, int hq,
                                  int hk, int lk, T* out, int64_t out_stride, float scale, int causal, int d) {
    extern __shared__ float sm[];
    // blockDim.x is d rounded up to whole warps (the reductions need them), so threads past d only help with the scores
    float* qs = sm;       // d
    float* p = sm + d;    // lk
    __shared__ float red[33];
    const int i = blockIdx.x, h = blockIdx.y, e0 = threadIdx.x;
    const int kh = h / (hq / hk);
    if (e0 < d) qs[e0] = ldf(q, (int64_t)i * q_stride + h * d + e0);
    __syncthreads();
    const int n = causal ? min(lk, i + causal) : lk;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const T* kr = kp + (int64_t)j * kv_stride + kh * d;
        float s = 0.f;
        for (int e = 0; e < d; ++e) s += qs[e] * ldf(kr, e);
        s *= scale;
        p[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float e = expf(p[j] - mx);
        p[j] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    if (e0 >= d) return;
    float acc = 0.f;
    for (int j = 0; j < n; ++j) acc += p[j] * ldf(vp, (int64_t)j * kv_stride + kh * d + e0);
    stf(out, (int64_t)i * out_stride + h * d + e0, acc / sum);
}

// ---------------------------------------------------------------------------------------------
// Tiled exact attention in f32, for the long sequences of text encoders with pictures and of vision towers: one block
// takes 64 query rows of one head through the keys 64 at a time with an online softmax. The scores are the same dot
// products as attn_small_kernel's, summed in the same order; only the softmax's sums run in another order.
// q: [lq, hq*d], k and v: [lk, hk*d], out: [lq, hq*d]; d a multiple of 4, up to 64 * DC.
// ---------------------------------------------------------------------------------------------
constexpr int TA_BQ = 64, TA_BK = 64, TA_LK = TA_BK + 4;

__host__ __device__ inline int attn_tiled_kv_floats(int d, int dp) { return d * TA_LK > TA_BK * dp ? d * TA_LK : TA_BK * dp; }

// BQ query rows a block, 4 threads each: TA_BQ, or half of it where the device has too little shared memory. A row's
// result is the same bits either way.
template <int DC, int BQ>
__global__ void __launch_bounds__(BQ * 4) attn_tiled_f32_kernel(const float* q, int64_t q_stride, const float* kp, const float* vp,
                                                             int64_t kv_stride, int hq, int hk, int lq, int lk, float* out,
                                                             int64_t out_stride, float scale, int causal, int d) {
    constexpr int DP = DC * 64, LQ = BQ + 4, THREADS = BQ * 4;
    extern __shared__ __align__(16) float sm[];
    float* sq = sm;                                       // q tile, transposed: [d][LQ]
    float* skv = sq + d * LQ;                             // k tile transposed [d][TA_LK], then v [TA_BK][DP]
    float* sp = skv + attn_tiled_kv_floats(d, DP);        // probabilities [BQ][TA_LK]
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int q0 = blockIdx.x * BQ, h = blockIdx.y, kh = h / (hq / hk);

    for (int i = tid; i < BQ * d; i += THREADS) {
        const int r = i / d, e = i % d;
        sq[e * LQ + r] = q0 + r < lq ? q[(int64_t)(q0 + r) * q_stride + h * d + e] : 0.f;
    }
    // query row i reads the first min(lk, i + causal) keys
    const int end = causal ? min(lk, q0 + BQ - 1 + causal) : lk;
    float m[4], l[4], o[4][DC * 4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
#pragma unroll
        for (int c = 0; c < DC * 4; ++c) o[i][c] = 0.f;
    }

    for (int k0 = 0; k0 < end; k0 += TA_BK) {
        __syncthreads();  // the previous tile's v and probabilities are read
        for (int i = tid; i < TA_BK * d; i += THREADS) {
            const int j = i / d, e = i % d;
            skv[e * TA_LK + j] = k0 + j < lk ? kp[(int64_t)(k0 + j) * kv_stride + kh * d + e] : 0.f;
        }
        __syncthreads();
        float s[4][4] = {};
        for (int e = 0; e < d; ++e) {
            const float4 a = *reinterpret_cast<const float4*>(sq + e * LQ + ty * 4);
            const float4 b = *reinterpret_cast<const float4*>(skv + e * TA_LK + tx * 4);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] += av[i] * bv[j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = q0 + ty * 4 + i;
            const int lim = causal ? min(lk, row + causal) : lk;
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = k0 + tx * 4 + j < lim ? s[i][j] * scale : -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
            // the 16 threads of a row are one half of a warp
#pragma unroll
            for (int w = 8; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
            const float nm = fmaxf(m[i], mx);
            float p[4], sum = 0.f;
            if (nm == -INFINITY) {
#pragma unroll
                for (int j = 0; j < 4; ++j) p[j] = 0.f;
            } else {
                const float corr = expf(m[i] - nm);
                l[i] *= corr;
#pragma unroll
                for (int c = 0; c < DC * 4; ++c) o[i][c] *= corr;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p[j] = expf(s[i][j] - nm);
                    sum += p[j];
                }
                m[i] = nm;
            }
#pragma unroll
            for (int w = 8; w; w >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, w);
            l[i] += sum;
            *reinterpret_cast<float4*>(sp + (ty * 4 + i) * TA_LK + tx * 4) = make_float4(p[0], p[1], p[2], p[3]);
        }
        __syncthreads();  // the k tile is read and the probabilities are written
        for (int i = tid; i < TA_BK * DP; i += THREADS) {
            const int j = i / DP, e = i % DP;
            skv[i] = k0 + j < lk && e < d ? vp[(int64_t)(k0 + j) * kv_stride + kh * d + e] : 0.f;
        }
        __syncthreads();
        for (int j0 = 0; j0 < TA_BK; j0 += 4) {
            float pv[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 t = *reinterpret_cast<const float4*>(sp + (ty * 4 + i) * TA_LK + j0);
                pv[i][0] = t.x, pv[i][1] = t.y, pv[i][2] = t.z, pv[i][3] = t.w;
            }
#pragma unroll
            for (int jb = 0; jb < 4; ++jb)
#pragma unroll
                for (int c = 0; c < DC; ++c) {
                    const float4 v4 = *reinterpret_cast<const float4*>(skv + (j0 + jb) * DP + c * 64 + tx * 4);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o[i][c * 4 + 0] += pv[i][jb] * v4.x;
                        o[i][c * 4 + 1] += pv[i][jb] * v4.y;
                        o[i][c * 4 + 2] += pv[i][jb] * v4.z;
                        o[i][c * 4 + 3] += pv[i][jb] * v4.w;
                    }
                }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = q0 + ty * 4 + i;
        if (row >= lq) continue;
#pragma unroll
        for (int c = 0; c < DC; ++c)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int e = c * 64 + tx * 4 + x;
                if (e < d) out[(int64_t)row * out_stride + h * d + e] = o[i][c * 4 + x] / l[i];
            }
    }
}

// The tiled kernel, or -1 when d doesn't suit it or the device's shared memory holds no tile.
static int attn_tiled_f32(const float* q, int64_t q_stride, const float* k, const float* v, int64_t kv_stride, int hq, int hk,
                          int d, int lq, int lk, float* out, int64_t out_stride, float scale, int causal, cudaStream_t st) {
    if (d % 4 || d > 128 || d <= 0) return -1;
    const int dc = d > 64 ? 2 : 1;
    auto bytes = [&](int bq) { return ((size_t)d * (bq + 4) + attn_tiled_kv_floats(d, dc * 64) + (size_t)bq * TA_LK) * sizeof(float); };
    // at head dim 128 64 rows take 85 KB, more than an RTX 20-series block has, and 32 rows 60 KB
    const size_t most = (size_t)device_smem_max();
    const int bq = bytes(TA_BQ) <= most ? TA_BQ : TA_BQ / 2;
    const size_t smem = bytes(bq);
    if (smem > most) return -1;
    dim3 grid((lq + bq - 1) / bq, hq);
#define TILED(DC, BQ)                                                                                                   \
    cudaFuncSetAttribute(attn_tiled_f32_kernel<DC, BQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);          \
    attn_tiled_f32_kernel<DC, BQ><<<grid, BQ * 4, smem, st>>>(q, q_stride, k, v, kv_stride, hq, hk, lq, lk, out, out_stride, scale, \
                                                       causal, d)
    if (bq == TA_BQ) {
        if (dc == 1) { TILED(1, TA_BQ); }
        else { TILED(2, TA_BQ); }
    } else {
        if (dc == 1) { TILED(1, TA_BQ / 2); }
        else { TILED(2, TA_BQ / 2); }
    }
#undef TILED
    return 0;
}

// attn_small_kernel alone, whatever the lengths: the tiled kernel's check
GPU_API int gpu_attn_small_ref(int dtype, const void* q, int64_t q_stride, const void* k, const void* v,
                             int64_t kv_stride, int hq, int hk, int d, int lq, int lk, void* out, int64_t out_stride,
                             float scale, int causal, void* stream) {
    dim3 grid(lq, hq);
    const size_t smem = ((size_t)d + lk) * sizeof(float);
    cudaStream_t st = (cudaStream_t)stream;
#define ATTN(T)                                                                                                 \
    if (smem > 48 * 1024) cudaFuncSetAttribute(attn_small_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    attn_small_kernel<T><<<grid, (d + 31) / 32 * 32, smem, st>>>((const T*)q, q_stride, (const T*)k, (const T*)v, kv_stride, hq, hk, lk, \
                                                (T*)out, out_stride, scale, causal, d)
    if (dtype == DT_F32) { ATTN(float); }
    else if (dtype == DT_BF16) { ATTN(bf16); }
    else return -4;
#undef ATTN
    KCHECK();
    return 0;
}

// f32 queries of 64 rows or more go through the tiled kernel; the rest, and bf16, through attn_small_kernel
GPU_API int gpu_attn_small(int dtype, const void* q, int64_t q_stride, const void* k, const void* v,
                             int64_t kv_stride, int hq, int hk, int d, int lq, int lk, void* out, int64_t out_stride,
                             float scale, int causal, void* stream) {
    if (dtype == DT_F32 && lq >= TA_BQ &&
        attn_tiled_f32((const float*)q, q_stride, (const float*)k, (const float*)v, kv_stride, hq, hk, d, lq, lk, (float*)out,
                       out_stride, scale, causal, (cudaStream_t)stream) == 0) {
        KCHECK();
        return 0;
    }
    return gpu_attn_small_ref(dtype, q, q_stride, k, v, kv_stride, hq, hk, d, lq, lk, out, out_stride, scale, causal, stream);
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot embedding rows -> float rows: x = H256 (q * s)   (H256 is its own inverse)
// ---------------------------------------------------------------------------------------------
__global__ void embed_dequant_kernel(const int8_t* q, const float* s, float* out, int K) {
    extern __shared__ float row[];
    const int64_t m = blockIdx.x;
    const float sc = s[m];
    for (int k = threadIdx.x; k < K; k += blockDim.x) row[k] = (float)q[m * K + k] * sc;
    __syncthreads();
    fht256_rows_smem(row, K);
    // ComfyUI returns the dequantized rows in the table's original dtype (bf16)
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[m * K + k] = rnd<bf16>(row[k]);
}

GPU_API int gpu_embed_dequant(const int8_t* q, const float* s, float* out, int M, int K, int rotate, void* stream) {
    if (!rotate) return -1;
    embed_dequant_kernel<<<M, 256, K * sizeof(float), (cudaStream_t)stream>>>(q, s, out, K);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Elementwise helpers (bf16 unless noted)
// ---------------------------------------------------------------------------------------------
__global__ void gelu_tanh_kernel(bf16* x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(gelu_tanh_f(__bfloat162float(x[i])));
}
GPU_API int gpu_gelu_tanh_bf16(void* x, int64_t n, void* stream) {
    gelu_tanh_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, n);
    KCHECK();
    return 0;
}

// x[r, c] = rnd(x[r, c] + rnd(gate[c] * y[r, c]))   (gate may be null)
__global__ void add_gated_kernel(bf16* x, int64_t x_stride, const bf16* y, int64_t y_stride, const bf16* gate,
                                 int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    float v = __bfloat162float(y[(int64_t)r * y_stride + c]);
    if (gate) v = rnd<bf16>(__bfloat162float(gate[c]) * v);
    bf16* px = x + (int64_t)r * x_stride + c;
    *px = __float2bfloat16_rn(__bfloat162float(*px) + v);
}
GPU_API int gpu_add_gated_bf16(void* x, int64_t x_stride, const void* y, int64_t y_stride, const void* gate,
                                 int rows, int cols, void* stream) {
    const int64_t n = (int64_t)rows * cols;
    add_gated_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (bf16*)x, x_stride, (const bf16*)y, y_stride, (const bf16*)gate, rows, cols);
    KCHECK();
    return 0;
}

// out[i] = rnd(a[i] + rnd(b[i]))  with b float or bf16 (modulation vectors)
__global__ void add_vec_kernel(bf16* out, const bf16* a, const void* b, int b_is_f32, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float bv = b_is_f32 ? rnd<bf16>(((const float*)b)[i]) : __bfloat162float(((const bf16*)b)[i]);
    out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + bv);
}
GPU_API int gpu_add_vec_bf16(void* out, const void* a, const void* b, int b_is_f32, int n, void* stream) {
    add_vec_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((bf16*)out, (const bf16*)a, b, b_is_f32, n);
    KCHECK();
    return 0;
}

// out[r * out_stride + i] = rnd(a[r * a_stride + i] + b[i]): add_vec_kernel with bf16 b over `rows` rows
__global__ void add_vec_rows_kernel(bf16* out, int64_t out_stride, const bf16* a, int64_t a_stride, const bf16* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    out[r * out_stride + i] = __float2bfloat16_rn(__bfloat162float(a[r * a_stride + i]) + __bfloat162float(b[i]));
}
GPU_API int gpu_add_vec_rows_bf16(void* out, int64_t out_stride, const void* a, int64_t a_stride, const void* b, int rows, int n,
                                  void* stream) {
    add_vec_rows_kernel<<<dim3((n + 255) / 256, rows), 256, 0, (cudaStream_t)stream>>>((bf16*)out, out_stride, (const bf16*)a, a_stride,
                                                                                       (const bf16*)b, n);
    KCHECK();
    return 0;
}

__global__ void f32_to_bf16_kernel(const float* in, bf16* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
GPU_API int gpu_f32_to_bf16(const float* in, void* out, int64_t n, void* stream) {
    f32_to_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, (bf16*)out, n);
    KCHECK();
    return 0;
}

// Heads of f32 rows to bf16 heads `dp` wide, zero past `d`: in [n] rows of stride `rs`, h heads of d at the row's
// start -> out [n, h, dp]. For flash attention at a head size it has no kernel for: zero columns of q and k add nothing
// to the scores, and zero columns of v give zero columns of output.
__global__ void pad_heads_kernel(const float* in, int64_t rs, bf16* out, int64_t n, int h, int d, int dp) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * h * dp) return;
    const int c = (int)(i % dp);
    const int64_t r = i / dp / h;
    const int hh = (int)(i / dp % h);
    out[i] = c < d ? __float2bfloat16_rn(in[r * rs + hh * d + c]) : __float2bfloat16_rn(0.f);
}
GPU_API int gpu_pad_heads_bf16(const float* in, int64_t rs, void* out, int64_t n, int h, int d, int dp, void* stream) {
    if (d > dp) return -1;
    const int64_t total = n * h * dp;
    pad_heads_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, rs, (bf16*)out, n, h, d, dp);
    KCHECK();
    return 0;
}
// The inverse: bf16 [n, h, dp] -> the first d of each head as f32, rows of stride `rs`.
__global__ void unpad_heads_kernel(const bf16* in, float* out, int64_t rs, int64_t n, int h, int d, int dp) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * h * d) return;
    const int c = (int)(i % d);
    const int64_t r = i / d / h;
    const int hh = (int)(i / d % h);
    out[r * rs + hh * d + c] = __bfloat162float(in[(r * h + hh) * dp + c]);
}
GPU_API int gpu_unpad_heads_bf16(const void* in, float* out, int64_t rs, int64_t n, int h, int d, int dp, void* stream) {
    if (d > dp) return -1;
    const int64_t total = n * h * d;
    unpad_heads_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)in, out, rs, n, h, d, dp);
    KCHECK();
    return 0;
}

// GPU threads torch.randn splits a large tensor across (multiProcessorCount * blocks per SM * 256).
GPU_API int gpu_randn_threads() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return -1;
    return p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / 256) * 256;
}

__global__ void bf16_to_f32_kernel(const bf16* in, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}
GPU_API int gpu_bf16_to_f32(const void* in, float* out, int64_t n, void* stream) {
    bf16_to_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)in, out, n);
    KCHECK();
    return 0;
}

// float8_e4m3fn values times one scale, as comfy_kitchen's dequantize_per_tensor_fp8 multiplies them in float32.
__global__ void e4m3_to_f32_kernel(const uint8_t* in, float* out, int64_t n, float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(in[i], __NV_E4M3))) * scale;
}
GPU_API int gpu_e4m3_to_f32(const void* in, float* out, int64_t n, float scale, void* stream) {
    e4m3_to_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const uint8_t*)in, out, n, scale);
    KCHECK();
    return 0;
}

// out[i] = c[0] * x[0][i] + ... + c[nx-1] * x[nx-1][i]; out may alias any input. Every sampler
// update and CFG is one or two of these.
struct LincombArgs {
    const float* x[4];
    float c[4];
};
__global__ void lincomb_kernel(LincombArgs a, int nx, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 0.f;
    for (int j = 0; j < nx; ++j) v += a.c[j] * a.x[j][i];
    out[i] = v;
}
// RoPE on f32 rows of H heads of d elements, the first half of each head paired with the second half.
// rope: [L][d/2][(cos, sin)], for vision attention, which has no q/k norm.
__global__ void rope_rows_kernel(float* x, int64_t stride, const float* rope, int H, int d) {
    const int64_t l = blockIdx.x;
    const int h = blockIdx.y;
    float* row = x + l * stride + (int64_t)h * d;
    const float* r = rope + l * d;
    const int half = d / 2;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float a = row[j], b = row[half + j], c = r[2 * j], s = r[2 * j + 1];
        row[j] = a * c - b * s;
        row[half + j] = b * c + a * s;
    }
}
GPU_API int gpu_rope_rows(float* x, int64_t stride, const float* rope, int L, int H, int d, void* stream) {
    rope_rows_kernel<<<dim3(L, H), 32, 0, (cudaStream_t)stream>>>(x, stride, rope, H, d);
    KCHECK();
    return 0;
}

// x = gelu(x) on f32, with torch's tanh approximation or the exact erf form.
__global__ void gelu_f32_kernel(float* x, int64_t n, int approximate) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = approximate ? gelu_tanh_f(x[i]) : gelu_f(x[i]);
}
GPU_API int gpu_gelu_f32(float* x, int64_t n, int approximate, void* stream) {
    gelu_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, n, approximate);
    KCHECK();
    return 0;
}

// The samples of a stride 2 conv from its stride 1 output: x [H, W, C] -> out [H/2, W/2, C], taking
// odd rows and columns, whose windows start on even positions.
__global__ void take_odd_kernel(const bf16* x, bf16* out, int H, int W, int C) {
    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ow = W / 2;
    if (p >= (H / 2) * ow) return;
    const int64_t y = p / ow, xx = p % ow;
    const int64_t src = (((2 * y + 1) * W) + 2 * xx + 1) * C;
    for (int c = 0; c < C; ++c) out[p * C + c] = x[src + c];
}
GPU_API int gpu_take_odd(const void* x, void* out, int H, int W, int C, void* stream) {
    const int64_t n = (int64_t)(H / 2) * (W / 2);
    take_odd_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (bf16*)out, H, W, C);
    KCHECK();
    return 0;
}

GPU_API int gpu_lincomb(float* out, int64_t n, int nx, const float* const* x, const float* c, void* stream) {
    if (nx < 1 || nx > 4) return -1;
    LincombArgs a{};
    for (int j = 0; j < nx; ++j) { a.x[j] = x[j]; a.c[j] = c[j]; }
    lincomb_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(a, nx, out, n);
    KCHECK();
    return 0;
}

// Krea2 txtfusion projector: out[l, d] = sum_n x[l*nl + n, d] * w[n]   (Linear(nl -> 1), no bias)
__global__ void layer_project_kernel(const bf16* x, const bf16* w, bf16* out, int L, int nl, int D) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)L * D) return;
    const int l = (int)(i / D), d = (int)(i % D);
    float acc = 0.f;
    for (int n = 0; n < nl; ++n) acc += __bfloat162float(x[((int64_t)l * nl + n) * D + d]) * __bfloat162float(w[n]);
    out[i] = __float2bfloat16_rn(acc);
}
GPU_API int gpu_layer_project(const void* x, const void* w, void* out, int L, int nl, int D, void* stream) {
    const int64_t n = (int64_t)L * D;
    layer_project_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const bf16*)x, (const bf16*)w, (bf16*)out, L, nl, D);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Krea2 patchify / unpatchify + Euler step
// latent: float [C, H, W]; tokens: bf16 [(H/p)*(W/p), C*p*p] in (c, ph, pw) order.
// ---------------------------------------------------------------------------------------------
__global__ void patchify_kernel(const float* lat, bf16* tok, int C, int H, int W, int p) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t)C * H * W;
    if (i >= n) return;
    const int c = (int)(i / ((int64_t)H * W));
    const int y = (int)((i / W) % H), xx = (int)(i % W);
    const int ty = y / p, tx = xx / p, py = y % p, px = xx % p;
    const int64_t t = (int64_t)ty * (W / p) + tx;
    const int f = (c * p + py) * p + px;
    tok[t * (C * p * p) + f] = __float2bfloat16_rn(lat[i]);
}
GPU_API int gpu_patchify(const float* lat, void* tok, int C, int H, int W, int p, void* stream) {
    const int64_t n = (int64_t)C * H * W;
    patchify_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(lat, (bf16*)tok, C, H, W, p);
    KCHECK();
    return 0;
}

// x += v * dt using ComfyUI's arithmetic: denoised = x - v*sigma; d = (x - denoised)/sigma; x = x + d*dt
__global__ void unpatch_euler_kernel(const bf16* tok, int64_t tok_stride, float* lat, int C, int H, int W, int p,
                                     float sigma, float sigma_next, float* denoised_out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t)C * H * W;
    if (i >= n) return;
    const int c = (int)(i / ((int64_t)H * W));
    const int y = (int)((i / W) % H), xx = (int)(i % W);
    const int ty = y / p, tx = xx / p, py = y % p, px = xx % p;
    const int64_t t = (int64_t)ty * (W / p) + tx;
    const int f = (c * p + py) * p + px;
    const float v = __bfloat162float(tok[t * tok_stride + f]);
    const float x = lat[i];
    const float den = x - v * sigma;
    if (denoised_out) denoised_out[i] = den;
    const float d = (x - den) / sigma;
    lat[i] = x + d * (sigma_next - sigma);
}
GPU_API int gpu_unpatch_euler(const void* tok, int64_t tok_stride, float* lat, int C, int H, int W, int p,
                                float sigma, float sigma_next, float* denoised_out, void* stream) {
    const int64_t n = (int64_t)C * H * W;
    unpatch_euler_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const bf16*)tok, tok_stride, lat, C, H, W, p, sigma, sigma_next, denoised_out);
    KCHECK();
    return 0;
}

// Anima output tokens to denoised latent: den = x - v * sigma. Tokens are bf16 [(H/p)*(W/p), p*p*C]
// in (ph, pw, c) order (Cosmos unpatchify), unlike the (c, ph, pw) order of the input side.
__global__ void unpatch_denoised_kernel(const bf16* tok, int64_t tok_stride, const float* lat, float* den, int C, int H,
                                        int W, int p, float sigma) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t)C * H * W;
    if (i >= n) return;
    const int c = (int)(i / ((int64_t)H * W));
    const int y = (int)((i / W) % H), xx = (int)(i % W);
    const int ty = y / p, tx = xx / p, py = y % p, px = xx % p;
    const int64_t t = (int64_t)ty * (W / p) + tx;
    const int f = (py * p + px) * C + c;
    den[i] = lat[i] - __bfloat162float(tok[t * tok_stride + f]) * sigma;
}
GPU_API int gpu_unpatch_denoised(const void* tok, int64_t tok_stride, const float* lat, float* den, int C, int H,
                                   int W, int p, float sigma, void* stream) {
    const int64_t n = (int64_t)C * H * W;
    unpatch_denoised_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const bf16*)tok, tok_stride, lat, den, C, H, W, p, sigma);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Wan VAE decoder helpers (NHWC bf16)
// ---------------------------------------------------------------------------------------------
// latent float [C, H, W] -> NHWC bf16 with process_latent_out: x * std[c] + mean[c]
__global__ void vae_latent_in_kernel(const float* lat, const float* mean, const float* stdv, bf16* out, int C,
                                     int HW) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)C * HW) return;
    const int c = (int)(i / HW), s = (int)(i % HW);
    out[(int64_t)s * C + c] = __float2bfloat16_rn(lat[i] * stdv[c] + mean[c]);
}
GPU_API int gpu_vae_latent_in(const float* lat, const float* mean, const float* stdv, void* out, int C, int HW,
                                void* stream) {
    const int64_t n = (int64_t)C * HW;
    vae_latent_in_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(lat, mean, stdv, (bf16*)out, C, HW);
    KCHECK();
    return 0;
}

// Wan RMS_norm: F.normalize(x, dim=C) * sqrt(C) * gamma, then optional SiLU. One warp per pixel.
template <int VPT>
__global__ void l2norm_silu_kernel(const bf16* x, bf16* out, const bf16* gamma, int64_t P, int C, int silu) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= P) return;
    const bf16* xr = x + pix * C;
    float v[VPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int c = lane + 32 * i;
        v[i] = c < C ? __bfloat162float(xr[c]) : 0.f;
        ss += v[i] * v[i];
    }
    ss = warp_sum(ss);
    const float nrm = fmaxf(rnd<bf16>(sqrtf(ss)), 1e-12f);
    const float sc = sqrtf((float)C);
    bf16* o = out + pix * C;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int c = lane + 32 * i;
        if (c < C) {
            float y = rnd<bf16>(v[i] / nrm);
            y = rnd<bf16>(y * sc);
            y = rnd<bf16>(y * __bfloat162float(gamma[c]));
            if (silu) y = silu_f(y);
            o[c] = __float2bfloat16_rn(y);
        }
    }
}
GPU_API int gpu_l2norm_silu(const void* x, void* out, const void* gamma, int64_t P, int C, int silu, void* stream) {
    const int threads = 256;
    const unsigned blocks = (unsigned)((P * 32 + threads - 1) / threads);
    cudaStream_t st = (cudaStream_t)stream;
    if (C <= 128)
        l2norm_silu_kernel<4><<<blocks, threads, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)gamma, P, C, silu);
    else if (C <= 256)
        l2norm_silu_kernel<8><<<blocks, threads, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)gamma, P, C, silu);
    else if (C <= 512)
        l2norm_silu_kernel<16><<<blocks, threads, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)gamma, P, C, silu);
    else if (C <= 768)
        l2norm_silu_kernel<24><<<blocks, threads, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)gamma, P, C, silu);
    else if (C <= 1152)
        l2norm_silu_kernel<36><<<blocks, threads, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)gamma, P, C, silu);
    else
        return -1;
    KCHECK();
    return 0;
}

// nearest 2x upsample, NHWC
__global__ void upsample2x_kernel(const bf16* x, bf16* out, int H, int W, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t)4 * H * W * C;
    if (i >= n) return;
    const int c = (int)(i % C);
    const int64_t p = i / C;
    const int ox = (int)(p % (2 * W)), oy = (int)(p / (2 * W));
    out[i] = x[((int64_t)(oy >> 1) * W + (ox >> 1)) * C + c];
}
// One thread per input pixel and 8 channels: one 16-byte read, written to all four output pixels.
__global__ void upsample2x_v8_kernel(const uint4* x, uint4* out, int W, int C8, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C8);
    const int64_t p = i / C8;
    const int64_t px = p % W, py = p / W;
    const int64_t row = (int64_t)2 * W * C8;
    const int64_t o = (2 * py * 2 * W + 2 * px) * C8 + c;
    const uint4 v = x[i];
    out[o] = v;
    out[o + C8] = v;
    out[o + row] = v;
    out[o + row + C8] = v;
}
GPU_API int gpu_upsample2x(const void* x, void* out, int H, int W, int C, void* stream) {
    if (C % 8 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)out & 15) == 0) {
        const int64_t n = (int64_t)H * W * (C / 8);
        upsample2x_v8_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const uint4*)x, (uint4*)out, W, C / 8, n);
    } else {
        const int64_t n = (int64_t)4 * H * W * C;
        upsample2x_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, (bf16*)out, H, W, C);
    }
    KCHECK();
    return 0;
}

// Row softmax: in float [rows, n] (pre-scale applied here), out bf16 [rows, n]
__global__ void softmax_rows_kernel(const float* s, bf16* p, int n, float scale) {
    __shared__ float red[33];
    const int64_t r = blockIdx.x;
    const float* sr = s + r * n;
    bf16* pr = p + r * n;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, sr[j] * scale);
    mx = block_max(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += expf(sr[j] * scale - mx);
    sum = block_sum(sum, red);
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < n; j += blockDim.x) pr[j] = __float2bfloat16_rn(expf(sr[j] * scale - mx) * inv);
}
// The same, for rows of at most 1024 * PER: each thread keeps its elements in registers, so the row is read once and
// each exponential computed once, in the same order as above.
template <int PER>
__global__ void __launch_bounds__(1024) softmax_rows_reg_kernel(const float* s, bf16* p, int n, float scale) {
    __shared__ float red[33];
    const int64_t r = blockIdx.x;
    const float* sr = s + r * n;
    bf16* pr = p + r * n;
    float v[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * blockDim.x;
        v[k] = j < n ? sr[j] : 0.f;
        if (j < n) mx = fmaxf(mx, v[k] * scale);
    }
    mx = block_max(mx, red);
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        if (threadIdx.x + k * blockDim.x < n) {
            v[k] = expf(fmaf(v[k], scale, -mx));  // as nvcc contracts sr[j] * scale - mx above
            sum += v[k];
        }
    }
    sum = block_sum(sum, red);
    const float inv = 1.f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * blockDim.x;
        if (j < n) pr[j] = __float2bfloat16_rn(v[k] * inv);
    }
}
GPU_API int gpu_softmax_rows(const float* s, void* p, int rows, int n, float scale, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (n <= 1024 * 16) softmax_rows_reg_kernel<16><<<rows, 1024, 0, st>>>(s, (bf16*)p, n, scale);
    else if (n <= 1024 * 32) softmax_rows_reg_kernel<32><<<rows, 1024, 0, st>>>(s, (bf16*)p, n, scale);
    else softmax_rows_kernel<<<rows, 1024, 0, st>>>(s, (bf16*)p, n, scale);
    KCHECK();
    return 0;
}

// Final VAE output: NHWC bf16 [P, cstride] (first 3 channels) -> RGB8 like ComfyUI SaveImage
__global__ void to_rgb8_kernel(const bf16* x, int cstride, uint8_t* out, int64_t P) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * 3) return;
    const int64_t p = i / 3;
    const int c = (int)(i % 3);
    float v = __bfloat162float(x[p * cstride + c]);
    v = fminf(fmaxf((v + 1.f) / 2.f, 0.f), 1.f);
    v = fminf(fmaxf(255.f * v, 0.f), 255.f);
    out[i] = (uint8_t)v;
}
GPU_API int gpu_to_rgb8(const void* x, int cstride, uint8_t* out, int64_t P, void* stream) {
    to_rgb8_kernel<<<(unsigned)((P * 3 + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)x, cstride, out, P);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// MOSS Image
// ---------------------------------------------------------------------------------------------
// weight * (1 + scale) - 1: the norm weight folded into the scale of a fused rms_adaln.
__global__ void adaln_weight_kernel(const bf16* w, const bf16* sc, bf16* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = rnd<bf16>(1.f + __bfloat162float(sc[i]));
    out[i] = __float2bfloat16_rn(rnd<bf16>(__bfloat162float(w[i]) * a) - 1.f);
}
GPU_API int gpu_adaln_weight(const void* w, const void* sc, void* out, int n, void* stream) {
    adaln_weight_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const bf16*)w, (const bf16*)sc, (bf16*)out, n);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Qwen3.5 GatedDeltaNet (fp32)
// ---------------------------------------------------------------------------------------------
// silu(conv1d(x)): causal depthwise FIR. x, out [L, C]; w [C, 4]
__global__ void delta_conv_kernel(const float* x, const bf16* w, float* out, int L, int C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)L * C) return;
    const int t = (int)(i / C), c = (int)(i % C);
    const bf16* wc = w + (int64_t)c * 4;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int s = t + k - 3;
        if (s >= 0) acc += __bfloat162float(wc[k]) * x[(int64_t)s * C + c];
    }
    out[i] = silu_f(acc);
}
GPU_API int gpu_delta_conv(const float* x, const void* w, float* out, int L, int C, void* stream) {
    const int64_t n = (int64_t)L * C;
    delta_conv_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, (const bf16*)w, out, L, C);
    KCHECK();
    return 0;
}

// One row of the same, after the three rows in hist [3][C], which move up by one.
__global__ void delta_conv_step_kernel(const float* x, float* hist, const bf16* w, float* out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const bf16* wc = w + (int64_t)c * 4;
    const float v[4] = {hist[c], hist[C + c], hist[2 * C + c], x[c]};
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc += __bfloat162float(wc[k]) * v[k];
    out[c] = silu_f(acc);
#pragma unroll
    for (int k = 0; k < 3; ++k) hist[k * C + c] = v[k + 1];
}
GPU_API int gpu_delta_conv_step(const float* x, float* hist, const void* w, float* out, int C, void* stream) {
    delta_conv_step_kernel<<<(C + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, hist, (const bf16*)w, out, C);
    KCHECK();
    return 0;
}

// L2-normalizes the d-wide heads of q and k in place (query | key halves of a [L, 2*H*d] row).
__global__ void delta_normalize_kernel(float* x, int64_t stride, int H, int d) {
    __shared__ float red[33];
    const int64_t r = blockIdx.x;
    const int t = (int)(r / (2 * H)), h = (int)(r % (2 * H));
    float* v = x + (int64_t)t * stride + (int64_t)h * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += v[i] * v[i];
    ss = block_sum(ss, red);
    const float n = fmaxf(sqrtf(ss), 1e-12f);
    for (int i = threadIdx.x; i < d; i += blockDim.x) v[i] /= n;
}

// The delta rule as the plain recursion its chunked form computes: one block per value head, one
// thread per state column, state in shared memory.
__global__ void delta_rule_kernel(const float* mix, const float* a, const float* b, const float* dt, const float* alog,
                                  float* out, int L, int Hv, int Hk, int d, float scale, float* state, int resume) {
    extern __shared__ float sm[];  // state [d][d] | k | q
    float* kq = sm + d * d;
    const int h = blockIdx.x, c = threadIdx.x;
    const int hk = h / (Hv / Hk);
    const int64_t kdim = (int64_t)Hk * d, row = 2 * kdim + (int64_t)Hv * d;
    float* kept = state + (int64_t)h * d * d;
    for (int k = 0; k < d; ++k) sm[k * d + c] = resume ? kept[k * d + c] : 0.f;
    const float decay = -expf(alog[h]);
    for (int s = 0; s < L; ++s) {
        const float* m = mix + (int64_t)s * row;
        kq[c] = m[kdim + (int64_t)hk * d + c];
        kq[d + c] = m[(int64_t)hk * d + c] * scale;
        __syncthreads();
        const float aa = a[(int64_t)s * Hv + h] + dt[h];
        const float g = expf(decay * (aa > 20.f ? aa : log1pf(expf(aa))));
        const float beta = sigmoid_f(b[(int64_t)s * Hv + h]);
        float kvm = 0.f;
        for (int k = 0; k < d; ++k) {
            const float sv = sm[k * d + c] * g;
            sm[k * d + c] = sv;
            kvm = fmaf(kq[k], sv, kvm);
        }
        const float delta = (m[2 * kdim + (int64_t)h * d + c] - kvm) * beta;
        float o = 0.f;
        for (int k = 0; k < d; ++k) {
            const float sv = fmaf(kq[k], delta, sm[k * d + c]);
            sm[k * d + c] = sv;
            o = fmaf(kq[d + k], sv, o);
        }
        out[((int64_t)s * Hv + h) * d + c] = o;
        __syncthreads();
    }
    if (!state) return;
    for (int k = 0; k < d; ++k) kept[k * d + c] = sm[k * d + c];
}
// The same recursion with the state column a thread owns in registers and only q and k in shared memory: at d 128
// the state alone is 64 KB, more than a block has on a GPU below sm_80 (sm_80 and newer have 160 KB and up, where
// delta_rule_kernel runs). Operation for operation the same arithmetic.
template <int D>
__global__ void __launch_bounds__(D) delta_rule_reg_kernel(const float* mix, const float* a, const float* b, const float* dt,
                                                           const float* alog, float* out, int L, int Hv, int Hk, float scale,
                                                           float* state, int resume) {
    __shared__ float kq[2 * D];
    const int h = blockIdx.x, c = threadIdx.x;
    const int hk = h / (Hv / Hk);
    const int64_t kdim = (int64_t)Hk * D, row = 2 * kdim + (int64_t)Hv * D;
    float* kept = state + (int64_t)h * D * D;
    float col[D];                                    // state[0..D)[c]
    for (int k = 0; k < D; ++k) col[k] = resume ? kept[k * D + c] : 0.f;
    const float decay = -expf(alog[h]);
    for (int s = 0; s < L; ++s) {
        const float* m = mix + (int64_t)s * row;
        kq[c] = m[kdim + (int64_t)hk * D + c];
        kq[D + c] = m[(int64_t)hk * D + c] * scale;
        __syncthreads();
        const float aa = a[(int64_t)s * Hv + h] + dt[h];
        const float g = expf(decay * (aa > 20.f ? aa : log1pf(expf(aa))));
        const float beta = sigmoid_f(b[(int64_t)s * Hv + h]);
        float kvm = 0.f;
#pragma unroll
        for (int k = 0; k < D; ++k) {
            const float sv = col[k] * g;
            col[k] = sv;
            kvm = fmaf(kq[k], sv, kvm);
        }
        const float delta = (m[2 * kdim + (int64_t)h * D + c] - kvm) * beta;
        float o = 0.f;
#pragma unroll
        for (int k = 0; k < D; ++k) {
            const float sv = fmaf(kq[k], delta, col[k]);
            col[k] = sv;
            o = fmaf(kq[D + k], sv, o);
        }
        out[((int64_t)s * Hv + h) * D + c] = o;
        __syncthreads();
    }
    if (!state) return;
    for (int k = 0; k < D; ++k) kept[k * D + c] = col[k];
}

// mix [L, q | k | v] is normalized in place. a, b [L, Hv]; dt, alog [Hv]; out [L, Hv, d]. state [Hv, d, d], if not null, is
// where the state goes, and with `resume` where it comes from; otherwise it starts at zero.
GPU_API int gpu_delta_rule(float* mix, const float* a, const float* b, const float* dt, const float* alog, float* out,
                             int L, int Hv, int Hk, int d, float* state, int resume, void* stream) {
    if (resume && !state) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const int64_t row = 2 * (int64_t)Hk * d + (int64_t)Hv * d;
    delta_normalize_kernel<<<L * 2 * Hk, d, 0, st>>>(mix, row, Hk, d);
    const size_t smem = (size_t)(d * d + 2 * d) * sizeof(float);
    const float scale = 1.f / sqrtf((float)d);
    if (d == 128 && device_cc() < 80) {
        delta_rule_reg_kernel<128><<<Hv, d, 0, st>>>(mix, a, b, dt, alog, out, L, Hv, Hk, scale, state, resume);
    } else {
        if (smem > 48 * 1024) cudaFuncSetAttribute(delta_rule_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        delta_rule_kernel<<<Hv, d, smem, st>>>(mix, a, b, dt, alog, out, L, Hv, Hk, d, scale, state, resume);
    }
    KCHECK();
    return 0;
}

__global__ void mul_silu_kernel(float* x, const float* z, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= silu_f(z[i]);
}
GPU_API int gpu_mul_silu(float* x, const float* z, int64_t n, void* stream) {
    mul_silu_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, z, n);
    KCHECK();
    return 0;
}

// RMSNorm of d-wide heads, then split-half RoPE on their first 2*pairs dims. x [L, H, d] with rows
// `stride` elements apart, w [d], rope [L][pairs][(cos, sin)].
__global__ void partial_rope_kernel(float* x, int64_t stride, const float* w, float eps, const float* rope, int H, int d,
                                    int pairs) {
    __shared__ float red[33];
    const int t = blockIdx.x / H, h = blockIdx.x % H, i = threadIdx.x;
    float* v = x + (int64_t)t * stride + (int64_t)h * d;
    const float e = v[i];
    const float rstd = rsqrtf(block_sum(e * e, red) / (float)d + eps);
    if (i < pairs) {
        const float* r = rope + ((int64_t)t * pairs + i) * 2;
        const float a = e * rstd * w[i], b = v[i + pairs] * rstd * w[i + pairs];
        v[i] = a * r[0] - b * r[1];
        v[i + pairs] = b * r[0] + a * r[1];
    } else if (i >= 2 * pairs) {
        v[i] = e * rstd * w[i];
    }
}
GPU_API int gpu_partial_rope(float* x, int64_t stride, const float* w, float eps, const float* rope, int L, int H, int d,
                               int pairs, void* stream) {
    partial_rope_kernel<<<L * H, d, 0, (cudaStream_t)stream>>>(x, stride, w, eps, rope, H, d, pairs);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Flux 2 VAE decoder helpers (NHWC bf16)
// ---------------------------------------------------------------------------------------------
// latent float [64*2, H, W] -> z * s + m, unpacked to NHWC bf16 [2H, 2W, C/4]
__global__ void flux2_latent_in_kernel(const float* lat, const float* mean, const float* stdv, bf16* out, int C, int H, int W) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)C * H * W) return;
    const int cc = (int)(i / ((int64_t)H * W));
    const int y = (int)((i / W) % H), xx = (int)(i % W);
    const float v = rnd<bf16>(rnd<bf16>(rnd<bf16>(lat[i]) * stdv[cc]) + mean[cc]);
    const int c = cc / 4, py = (cc >> 1) & 1, px = cc & 1;
    const int oy = 2 * y + py, ox = 2 * xx + px;
    out[(((int64_t)oy * 2 * W + ox) * (C / 4)) + c] = __float2bfloat16_rn(v);
}
GPU_API int gpu_flux2_latent_in(const float* lat, const float* mean, const float* stdv, void* out, int C, int H, int W,
                                  void* stream) {
    const int64_t n = (int64_t)C * H * W;
    flux2_latent_in_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(lat, mean, stdv, (bf16*)out, C, H, W);
    KCHECK();
    return 0;
}

// GroupNorm statistics of x [P, C]: stats[g] = (mean, 1 / sqrt(var + eps))
__global__ void group_stats_kernel(const bf16* x, float2* stats, int64_t P, int C, int groups, float eps) {
    __shared__ float red[33];
    const int g = blockIdx.x, per = C / groups;
    float sum = 0.f, ss = 0.f;
    for (int64_t p = threadIdx.x; p < P; p += blockDim.x) {
        const bf16* r = x + p * C + g * per;
#pragma unroll 4
        for (int c = 0; c < per; ++c) {
            const float v = __bfloat162float(r[c]);
            sum += v;
            ss += v * v;
        }
    }
    const float nv = 1.f / ((float)P * per);
    const float mean = block_sum(sum, red) * nv;
    const float var = block_sum(ss, red) * nv - mean * mean;
    if (threadIdx.x == 0) stats[g] = make_float2(mean, rsqrtf(fmaxf(var, 0.f) + eps));
}

__global__ void group_apply_kernel(const bf16* x, bf16* out, const bf16* w, const bf16* b, const float2* stats, int64_t n, int C,
                                   int per, int silu) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C);
    const float2 st = stats[c / per];
    const float y = (__bfloat162float(x[i]) - st.x) * st.y * __bfloat162float(w[c]) + __bfloat162float(b[c]);
    out[i] = __float2bfloat16_rn(silu ? silu_f(y) : y);
}

// group_stats_kernel's per-thread sums, each in the same order (pixels t, t + 1024, ..., channels in order), but spread
// over the whole GPU instead of one block per group: thread i takes group i % groups of chain i / groups, so a warp reads
// whole pixels. part[g * 1024 + t] = (sum, sum of squares).
__global__ void group_partials_kernel(const bf16* x, float2* part, int64_t P, int C, int groups) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)1024 * groups) return;
    const int g = (int)(i % groups), t = (int)(i / groups), per = C / groups;
    float sum = 0.f, ss = 0.f;
    for (int64_t p = t; p < P; p += 1024) {
        const bf16* r = x + p * C + g * per;
#pragma unroll 4
        for (int c = 0; c < per; ++c) {
            const float v = __bfloat162float(r[c]);
            sum += v;
            ss += v * v;
        }
    }
    part[(int64_t)g * 1024 + t] = make_float2(sum, ss);
}
// group_stats_kernel's block reduction of those sums, one 1024-thread block per group.
__global__ void group_finish_kernel(const float2* part, float2* stats, int64_t P, int per, float eps) {
    __shared__ float red[33];
    const int g = blockIdx.x;
    const float2 v = part[(int64_t)g * 1024 + threadIdx.x];
    const float nv = 1.f / ((float)P * per);
    const float mean = block_sum(v.x, red) * nv;
    const float var = block_sum(v.y, red) * nv - mean * mean;
    if (threadIdx.x == 0) stats[g] = make_float2(mean, rsqrtf(fmaxf(var, 0.f) + eps));
}
// group_apply_kernel for 8 channels per thread.
__global__ void group_apply_v8_kernel(const uint4* x, uint4* out, const bf16* w, const bf16* b, const float2* stats, int64_t n8, int C8,
                                      int per, int silu) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int c0 = (int)(i % C8) * 8;
    const uint4 u = x[i];
    const bf16* xv = reinterpret_cast<const bf16*>(&u);
    uint4 o;
    bf16* ov = reinterpret_cast<bf16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        const float2 st = stats[c / per];
        const float y = (__bfloat162float(xv[j]) - st.x) * st.y * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        ov[j] = __float2bfloat16_rn(silu ? silu_f(y) : y);
    }
    out[i] = o;
}

// GroupNorm, then optional SiLU. x, out [P, C]; stats is 8 * groups bytes of scratch.
GPU_API int gpu_group_norm(const void* x, void* out, const void* w, const void* b, void* stats, int64_t P, int C, int groups,
                             float eps, int silu, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    float2* part = nullptr;
    if (cudaMallocAsync((void**)&part, (size_t)1024 * groups * sizeof(float2), st) == cudaSuccess) {
        const int64_t chains = (int64_t)1024 * groups;
        group_partials_kernel<<<(unsigned)((chains + 255) / 256), 256, 0, st>>>((const bf16*)x, part, P, C, groups);
        group_finish_kernel<<<groups, 1024, 0, st>>>(part, (float2*)stats, P, C / groups, eps);
        cudaFreeAsync(part, st);
    } else {
        cudaGetLastError();
        group_stats_kernel<<<groups, 1024, 0, st>>>((const bf16*)x, (float2*)stats, P, C, groups, eps);
    }
    const int64_t n = P * C;
    if (C % 8 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)out & 15) == 0) {
        const int64_t n8 = n / 8;
        group_apply_v8_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>((const uint4*)x, (uint4*)out, (const bf16*)w, (const bf16*)b,
                                                                            (const float2*)stats, n8, C / 8, C / groups, silu);
    } else {
        group_apply_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((const bf16*)x, (bf16*)out, (const bf16*)w, (const bf16*)b,
                                                                         (const float2*)stats, n, C, C / groups, silu);
    }
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// ConvRot int8 weights <-> bf16 or f32, to bake LoRAs. The same arithmetic as comfy-kitchen's
// dequantize_int8_convrot_weight and quantize_int8_rowwise_convrot64 with stochastic rounding.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float lora_load(float v) { return v; }
__device__ __forceinline__ float lora_load(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float lora_load(half v) { return __half2float(v); }
__device__ __forceinline__ void lora_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void lora_store(bf16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void lora_store(half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ float noisy_sum(float scaled, float noise, float*) { return scaled + noise; }
__device__ __forceinline__ float noisy_sum(float scaled, float noise, bf16*) {
    return __bfloat162float(__hadd(__float2bfloat16_rn(scaled), __float2bfloat16_rn(noise)));
}

template <typename T>
__global__ void convrot_dequant_kernel(const int8_t* q, const float* s, T* out, int K) {
    extern __shared__ float row[];
    const int64_t m = blockIdx.x;
    const float sc = s[m];
    for (int k = threadIdx.x; k < K; k += blockDim.x) row[k] = (float)q[m * K + k] * sc;
    __syncthreads();
    fht256_rows_smem(row, K);
    for (int k = threadIdx.x; k < K; k += blockDim.x) lora_store(&out[m * K + k], row[k]);
}

__device__ __forceinline__ uint32_t pcg_hash(uint32_t x) {
    const uint32_t state = x * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

template <typename T>
__global__ void convrot_requant_kernel(const T* x, int8_t* q, float* scales, int K, uint64_t seed) {
    // a row of 16384 (FLUX.2 klein 9B) fills all the shared memory an sm_75 block may have
    extern __shared__ float row[];
    const int64_t m = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) row[k] = lora_load(x[m * K + k]);
    __syncthreads();
    fht256_rows_smem(row, K);
    float amax = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(row[k]));
    // the maximum is taken in the row's own first 33 places, put back after
    const float kept = threadIdx.x < 33 ? row[threadIdx.x] : 0.f;
    amax = block_max(amax, row);
    __syncthreads();
    if (threadIdx.x < 33) row[threadIdx.x] = kept;
    __syncthreads();
    const float scale = fmaxf(fminf(amax, finite_max<T>()) * (1.f / 127.f), 1.0e-30f);
    if (threadIdx.x == 0) scales[m] = scale;
    const float scale_t = rnd<T>(scale);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float scaled = rnd<T>(rnd<T>(row[k]) / scale_t);
        if (seed == 0) {
            // torch.round: to nearest, ties to even
            q[m * K + k] = (int8_t)fminf(127.f, fmaxf(-128.f, rintf(scaled)));
            continue;
        }
        const uint64_t key = (uint64_t)(m * K + k) + seed;
        const uint32_t folded = (uint32_t)key ^ (uint32_t)(key >> 32);
        const float v = floorf(noisy_sum(scaled, (float)(pcg_hash(folded) >> 8) * 0x1.0p-24f, (T*)nullptr));
        q[m * K + k] = (int8_t)fminf(127.f, fmaxf(-128.f, v));
    }
}

static int convrot_threads(int K) { return K >= 6144 ? 1024 : 256; }

// out = the weight in its original basis; q [N, K], s [N]
GPU_API int gpu_convrot_dequant(int dtype, const void* q, const void* s, void* out, int64_t N, int K, void* stream) {
    const int smem = K * sizeof(float);
    cudaFuncSetAttribute(convrot_dequant_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(convrot_dequant_kernel<bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (dtype == DT_F32) {
        convrot_dequant_kernel<float><<<(unsigned)N, convrot_threads(K), smem, (cudaStream_t)stream>>>((const int8_t*)q, (const float*)s, (float*)out, K);
    } else {
        convrot_dequant_kernel<bf16><<<(unsigned)N, convrot_threads(K), smem, (cudaStream_t)stream>>>((const int8_t*)q, (const float*)s, (bf16*)out, K);
    }
    KCHECK();
    return 0;
}

// x [N, K] in its original basis -> rotated q [N, K] and row scales s [N]. Seed 0 rounds to nearest, as comfy-kitchen and
// convert_to_quant do without a seed; any other seed rounds stochastically, as ComfyUI does after a LoRA.
GPU_API int gpu_convrot_requant(int dtype, const void* x, void* q, void* s, int64_t N, int K, uint64_t seed, void* stream) {
    const int smem = K * sizeof(float);
    // the limit belongs to the kernel, not the call: a narrow call mustn't lower it under another thread's wide one
    const int limit = smem > 65536 ? smem : 65536;
    cudaFuncSetAttribute(convrot_requant_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(convrot_requant_kernel<bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    if (dtype == DT_F32) {
        convrot_requant_kernel<float><<<(unsigned)N, convrot_threads(K), smem, (cudaStream_t)stream>>>((const float*)x, (int8_t*)q, (float*)s, K, seed);
    } else {
        convrot_requant_kernel<bf16><<<(unsigned)N, convrot_threads(K), smem, (cudaStream_t)stream>>>((const bf16*)x, (int8_t*)q, (float*)s, K, seed);
    }
    KCHECK();
    return 0;
}

template <typename T>
__global__ void lora_add_kernel(T* w, const T* d, float scale, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) lora_store(&w[i], lora_load(w[i]) + rnd<T>(lora_load(d[i]) * scale));
}

// w += scale * d, every intermediate in dtype as torch computes it
GPU_API int gpu_lora_add(int dtype, void* w, const void* d, float scale, int64_t n, void* stream) {
    if (dtype == DT_F32) {
        lora_add_kernel<float><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((float*)w, (const float*)d, scale, n);
    } else if (dtype == DT_F16) {
        lora_add_kernel<half><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((half*)w, (const half*)d, scale, n);
    } else {
        lora_add_kernel<bf16><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)w, (const bf16*)d, scale, n);
    }
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Attention over several key groups merged by their log-sum-exp (SnapRef's biased reference keys)
// ---------------------------------------------------------------------------------------------
// the image's own keys and eight pictures' (Refrain)
#define MERGE_GROUPS 9
struct MergeGroups {
    const bf16* o[MERGE_GROUPS];
    const float* lse[MERGE_GROUPS];
    float bias[MERGE_GROUPS];
};

// out = sum_g w_g o_g / sum_g w_g with w_g = exp(lse_g + bias_g - max): softmax over the keys of every group, with
// bias_g added to the logits of group g's keys. o_g and out bf16 [b, sq, h, d] contiguous; lse_g float [b, h, sq]
// (FlashAttention's), in natural log units.
__global__ void attn_merge_kernel(MergeGroups g, int n, bf16* out, int sq, int h, int d, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int hh = (int)((i / d) % h);
    const int64_t row = i / ((int64_t)d * h);
    const int s = (int)(row % sq);
    const int64_t bi = row / sq;
    const int64_t li = (bi * h + hh) * sq + s;
    float l[MERGE_GROUPS];
    float m = -INFINITY;
    for (int k = 0; k < n; ++k) {
        l[k] = g.lse[k][li] + g.bias[k];
        m = fmaxf(m, l[k]);
    }
    float num = 0.f, den = 0.f;
    for (int k = 0; k < n; ++k) {
        const float w = expf(l[k] - m);
        num += w * __bfloat162float(g.o[k][i]);
        den += w;
    }
    out[i] = __float2bfloat16_rn(num / den);
}

GPU_API int gpu_attn_merge(const MergeGroups* groups, int n, void* out, int b, int sq, int h, int d, void* stream) {
    if (n < 1 || n > MERGE_GROUPS) return -1;
    const int64_t total = (int64_t)b * sq * h * d;
    attn_merge_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(*groups, n, (bf16*)out, sq, h, d, total);
    KCHECK();
    return 0;
}

// x[rows[r] * stride + c] = rnd(x * factors[r]) for c < cols: a bf16 tensor times a float, as torch computes it
// (Krea 2's attention token weights on v)
__global__ void scale_rows_bf16_kernel(bf16* x, int64_t stride, const int* rows, const float* factors, int n, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    bf16* p = x + (int64_t)rows[r] * stride + c;
    *p = __float2bfloat16_rn(__bfloat162float(*p) * factors[r]);
}

GPU_API int gpu_scale_rows_bf16(void* x, int64_t stride, const int* rows, const float* factors, int n, int cols, void* stream) {
    const int64_t total = (int64_t)n * cols;
    if (total == 0) return 0;
    scale_rows_bf16_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, stride, rows, factors, n, cols);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Activation steering (src/steer.rs): statistics of a block's output tokens, and a direction added to them.

// Column sums of bf16 x [rows, cols] added to sum (f32 [cols]); 64 rows per block row of the grid.
__global__ void steer_colsum_kernel(const bf16* x, int rows, int cols, float* sum) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const int r0 = blockIdx.y * 64, r1 = min(rows, r0 + 64);
    float a = 0.f;
    for (int r = r0; r < r1; ++r) a += __bfloat162float(x[(int64_t)r * cols + c]);
    atomicAdd(sum + c, a);
}

// The rows' L2 norms, summed into norm[0]: one block per row.
__global__ void steer_rownorm_kernel(const bf16* x, int cols, float* norm) {
    __shared__ float red[33];
    const bf16* row = x + (int64_t)blockIdx.x * cols;
    float a = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row[c]);
        a += v * v;
    }
    a = block_sum(a, red);
    if (threadIdx.x == 0) atomicAdd(norm, sqrtf(a));
}

GPU_API int gpu_steer_record(const void* x, int rows, int cols, float* sum, float* norm, void* stream) {
    const cudaStream_t s = (cudaStream_t)stream;
    steer_colsum_kernel<<<dim3((cols + 255) / 256, (rows + 63) / 64), 256, 0, s>>>((const bf16*)x, rows, cols, sum);
    KCHECK();
    steer_rownorm_kernel<<<rows, 256, 0, s>>>((const bf16*)x, cols, norm);
    KCHECK();
    return 0;
}

// x[r] += amount * dir for every row; with `preserve`, each row is then scaled back to its old L2 norm.
// One block of 256 threads per row; cols <= 256 * 32.
__global__ void steer_add_kernel(bf16* x, int cols, const float* dir, float amount, int preserve) {
    __shared__ float red[33];
    bf16* row = x + (int64_t)blockIdx.x * cols;
    float v[32];
    float old = 0.f, now = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < cols) {
            const float a = __bfloat162float(row[c]);
            const float b = a + amount * dir[c];
            old += a * a;
            now += b * b;
            v[i] = b;
        }
    }
    float k = 1.f;
    if (preserve) {
        old = block_sum(old, red);
        now = block_sum(now, red);
        k = now > 0.f ? sqrtf(old / now) : 1.f;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < cols) row[c] = __float2bfloat16_rn(v[i] * k);
    }
}

GPU_API int gpu_steer_add(void* x, int rows, int cols, const float* dir, float amount, int preserve, void* stream) {
    if (cols > 256 * 32) return (int)cudaErrorInvalidValue;
    steer_add_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((bf16*)x, cols, dir, amount, preserve);
    KCHECK();
    return 0;
}

// x += alpha * (a - b), all bf16 [rows, cols] with row strides.
__global__ void steer_axpy_kernel(bf16* x, int64_t xs, const bf16* a, const bf16* b, int64_t ys, int rows, int cols, float alpha) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols) return;
    const int64_t r = i / cols, c = i % cols;
    const float d = __bfloat162float(a[r * ys + c]) - __bfloat162float(b[r * ys + c]);
    x[r * xs + c] = __float2bfloat16_rn(__bfloat162float(x[r * xs + c]) + alpha * d);
}

GPU_API int gpu_steer_axpy(void* x, int64_t xs, const void* a, const void* b, int64_t ys, int rows, int cols, float alpha,
                           void* stream) {
    const int64_t n = (int64_t)rows * cols;
    steer_axpy_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, xs, (const bf16*)a,
                                                                                    (const bf16*)b, ys, rows, cols, alpha);
    KCHECK();
    return 0;
}

// Column sums and sums of squares of bf16 x [rows, cols], added to stats (f32 [2][cols]). One block per 32 columns: its
// COLSTATS_LANES row lanes each sum every COLSTATS_LANES-th row, then lane 0 adds the lanes in order. No atomics, so the
// result doesn't depend on scheduling (atomicAdd's order did, and turbo samplers magnify the difference).
#define COLSTATS_LANES 16
__global__ void colstats_kernel(const bf16* x, int rows, int cols, float* stats) {
    __shared__ float ss[COLSTATS_LANES][32], sq[COLSTATS_LANES][32];
    const int c = blockIdx.x * 32 + threadIdx.x;
    float s = 0.f, q = 0.f;
    if (c < cols) {
        for (int r = threadIdx.y; r < rows; r += COLSTATS_LANES) {
            const float v = __bfloat162float(x[(int64_t)r * cols + c]);
            s += v;
            q += v * v;
        }
    }
    ss[threadIdx.y][threadIdx.x] = s;
    sq[threadIdx.y][threadIdx.x] = q;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        for (int l = 1; l < COLSTATS_LANES; ++l) {
            s += ss[l][threadIdx.x];
            q += sq[l][threadIdx.x];
        }
        stats[c] += s;
        stats[cols + c] += q;
    }
}

GPU_API int gpu_colstats(const void* x, int rows, int cols, float* stats, void* stream) {
    colstats_kernel<<<(cols + 31) / 32, dim3(32, COLSTATS_LANES), 0, (cudaStream_t)stream>>>((const bf16*)x, rows, cols, stats);
    KCHECK();
    return 0;
}

// AdaIN of x's columns towards a reference's: x += lambda * ((x - mt) / st * sr + mr - x), where (mt, st) come from
// tstats over trows rows and (mr, sr) from rstats over rrows rows (both f32 [2][cols] of sums and sums of squares).
__global__ void adain_kernel(bf16* x, int rows, int cols, const float* tstats, float trows, const float* rstats, float rrows,
                             float lambda) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols) return;
    const int c = (int)(i % cols);
    const float mt = tstats[c] / trows, vt = fmaxf(tstats[cols + c] / trows - mt * mt, 0.f);
    const float mr = rstats[c] / rrows, vr = fmaxf(rstats[cols + c] / rrows - mr * mr, 0.f);
    const float v = __bfloat162float(x[i]);
    const float y = (v - mt) * sqrtf((vr + 1e-5f) / (vt + 1e-5f)) + mr;
    x[i] = __float2bfloat16_rn(v + lambda * (y - v));
}

GPU_API int gpu_adain(void* x, int rows, int cols, const float* tstats, float trows, const float* rstats, float rrows, float lambda,
                      void* stream) {
    const int64_t n = (int64_t)rows * cols;
    adain_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, rows, cols, tstats, trows, rstats, rrows, lambda);
    KCHECK();
    return 0;
}

GPU_API int gpu_zero_f32(float* x, int64_t n, void* stream) {
    return (int)cudaMemsetAsync(x, 0, n * sizeof(float), (cudaStream_t)stream);
}
