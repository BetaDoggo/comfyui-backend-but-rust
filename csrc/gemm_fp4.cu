// NVFP4 GEMM, a test option for Anima's block projections (w4a4), on sm_120a's block-scaled FP4 tensor cores
// (mma kind::mxf4nvf4, m16n8k64).
//
// A [M, K] (activations) and W [N, K] (weights) are e2m1, two to a byte with the lower k in the low nibble, row-major
// along k. Each 16 of k has an e4m3 scale relative to an f32 scale per row (xs [M], ws [N]). The scales are stored by
// tiles of 128 of k, [K/128][rows][8], so a stage's are one contiguous run: rows is M rounded up to 128 for sfa, N for
// sfw. gpu_quant_rows_fp4 in kernels.cu writes both.
//
//   D[m, n] = bf16(acc * xs[m] * ws[n] + bias[n])                      plain
//   D[m, n] = bf16(resid[m, n] + rscale[n] * that)                     residual, as gpu_int8_gemm_residual
//
// ldmatrix's b16 layout is the mma's FP4 fragment layout: a lane's 4 bytes of a row are its 8 values of k. GPL-3.0.
#include "common.cuh"

#if defined(__CUDA_ARCH__) && !(defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define FP4G_DEVICE 0
#else
#define FP4G_DEVICE 1
#endif
// The kernel loads with cp.async and its low-rank correction multiplies bf16, both sm_80 instructions: HAS_SM80
// (common.cuh) leaves it, and the launchers' code, out of a build without an sm_80 pass. gpu_fp4_gemm_supported
// refuses the option on such GPUs.

namespace {

// 128x128 tiles, 128 of k (64 bytes a row) per stage, eight warps of 64x32
constexpr int BM = 128, BN = 128, BKB = 64, STAGES = 4, THREADS = 256;
constexpr int TILE = BM * BKB;                 // bytes of A (or W) a stage
constexpr int SF = BM * 8;                     // bytes of A's (or W's) block scales a stage
constexpr int STAGE = 2 * TILE + 2 * SF;
constexpr int SMEM = STAGES * STAGE;

#if HAS_SM80

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 or 8 bytes, or zeros where `ok` is false
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Row r's 16-byte chunk c of a stage's 64-byte rows: XOR-swizzled so ldmatrix's eight rows hit eight bank groups.
__device__ __forceinline__ int swz(int r, int c) { return r * BKB + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                    uint32_t sfb) {
#if FP4G_DEVICE
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    __trap();
#endif
}

struct Args {
    const uint8_t *a, *sfa, *w, *sfw;
    const float *xs, *ws;
    const bf16 *bias, *rscale, *resid;
    bf16* d;
    int64_t ldd;
    int M, N, K;
    const bf16 *mid, *up, *adapter;
};

// The main loop has finished using shared memory. Stage the low-rank operands in
// 32-column panels, then apply each correction with the original bf16 rounding.
template <int R>
__device__ __forceinline__ void correct(float (&acc)[4][4][4], const bf16* mid, int stride, const bf16* up,
                                       int m0, int n0, int rows, uint32_t base) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __syncthreads();
#pragma unroll
    for (int panel = 0; panel < R / 32; ++panel) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = tid / 4 + i * 64, col = tid % 4;
            int k = panel * 32 + col * 8;
            bool valid = m0 + row < rows;
            uint32_t dst = base + panel * 2 * TILE + swz(row, col);
            cp16(dst, mid + (int64_t)(valid ? m0 + row : 0) * stride + k, valid);
            cp16(dst + TILE, up + (n0 + row) * R + k, true);
        }
    }
    commit();
    wait<0>();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float delta[4][4] = {};
#pragma unroll
        for (int k = 0; k < R / 16; ++k) {
            const uint32_t panel = base + k / 2 * 2 * TILE;
            const int col = (k % 2) * 2 + lane / 16;
            uint32_t a[4];
            ldsm4(a, panel + swz((warp & 1) * 64 + i * 16 + lane % 16, col));
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                uint32_t b[4];
                ldsm4(b, panel + TILE + swz((warp >> 1) * 32 + j * 8 + lane % 16, col));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float* d = delta[j + h];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[h]), "r"(b[h + 2]));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[i][j][e] = rnd<bf16>(acc[i][j][e] + delta[j][e]);
    }
}

template <bool RESID, bool H3 = false>
__global__ void __launch_bounds__(THREADS, 1) fp4_gemm_kernel(Args p) {
    extern __shared__ __align__(128) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, mat = lane >> 3, mr = lane & 7, t0 = lane & 3;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (H3) {
        // Reuse a weight tile across eight row tiles before advancing along N.
        constexpr int group = 8;
        const int start = blockIdx.y / group * group;
        const int height = min(group, int(gridDim.y) - start);
        const int id = (blockIdx.y - start) * gridDim.x + blockIdx.x;
        // Full groups only need a shift and mask. The final group can have any height.
        const int col = height == group ? id / group : id / height;
        m0 = (start + id - col * height) * BM;
        n0 = col * BN;
    }
    const int kb = p.K / 2, KT = p.K / 128, mpad = (p.M + BM - 1) / BM * BM;

    // this thread's copies of k-tile kt: two 16-byte chunks each of A and W, and for threads 0-127 16 bytes of A's or
    // W's scales
    const uint8_t* ga[2];
    const uint8_t* gw[2];
    uint32_t sa_off[2];
    bool aok[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * THREADS, r = idx >> 2, c = idx & 3;
        aok[i] = m0 + r < p.M;
        ga[i] = p.a + (int64_t)(aok[i] ? m0 + r : 0) * kb + c * 16;
        gw[i] = p.w + (int64_t)(n0 + r) * kb + c * 16;
        sa_off[i] = swz(r, c);
    }
    const uint8_t* gs = tid < 64 ? p.sfa + (int64_t)m0 * 8 + tid * 16 : p.sfw + (int64_t)n0 * 8 + (tid - 64) * 16;
    const int64_t gs_step = tid < 64 ? (int64_t)mpad * 8 : (int64_t)p.N * 8;
    const uint32_t sbase = smem_u32(sm);
    auto load = [&](int kt, int s) {
        const uint32_t base = sbase + s * STAGE;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            cp16(base + sa_off[i], ga[i] + kt * BKB, aok[i]);
            cp16(base + TILE + sa_off[i], gw[i] + kt * BKB, true);
        }
        if (tid < 128) cp16(base + 2 * TILE + tid * 16, gs + kt * gs_step, true);
    };

    // the epilogue's scales, read now so their latency hides behind the main loop
    float xr[4][2], wc[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int m = m0 + wm * 64 + i * 16 + g + 8 * h;
            xr[i][h] = m < p.M ? p.xs[m] : 0.f;
        }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n = n0 + wn * 32 + j * 8 + 2 * t0;
        wc[j][0] = p.ws[n];
        wc[j][1] = p.ws[n + 1];
    }
    // and the residuals: d may be resid, but each is read by the thread that writes it, before it writes it
    __nv_bfloat162 res[4][4][2];
    if (RESID) {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int m = m0 + wm * 64 + i * 16 + g + 8 * h, n = n0 + wn * 32 + j * 8 + 2 * t0;
                    res[j][i][h] = m < p.M ? *reinterpret_cast<const __nv_bfloat162*>(p.resid + (int64_t)m * p.ldd + n)
                                           : __floats2bfloat162_rn(0.f, 0.f);
                }
    }

    // a k-step's fragments of a stage: four m-tiles of A, four n-tiles of W, and their scale words
    struct Frag {
        uint32_t a[4][4], b[4][2], fa[4], fb[4];
    };
    uint32_t a_off[2][4], b_off[2][2];
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
#pragma unroll
        for (int i = 0; i < 4; i++) a_off[ks][i] = swz(wm * 64 + i * 16 + mr + 8 * (mat & 1), 2 * ks + (mat >> 1));
#pragma unroll
        for (int j = 0; j < 2; j++) b_off[ks][j] = TILE + swz(wn * 32 + j * 16 + mr + 8 * (mat >> 1), 2 * ks + (mat & 1));
    }
    const int fa_off = 2 * TILE + (wm * 64 + g + 8 * (lane & 1)) * 8, fb_off = 2 * TILE + SF + (wn * 32 + g) * 8;
    auto frags = [&](Frag& f, int st, int ks) {
        const uint32_t sp = sbase + st * STAGE;
        const uint8_t* sc = sm + st * STAGE;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            // matrices: rows 0-7 / 8-15 of the m-tile, k 0-31 / 32-63 of this k-step
            ldsm4(f.a[i], sp + a_off[ks][i]);
            f.fa[i] = *reinterpret_cast<const uint32_t*>(sc + fa_off + i * 128 + 4 * ks);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            // matrices: n-tile 2 j k 0-31 / 32-63, then n-tile 2 j + 1
            uint32_t r4[4];
            ldsm4(r4, sp + b_off[ks][j]);
            f.b[2 * j][0] = r4[0];
            f.b[2 * j][1] = r4[1];
            f.b[2 * j + 1][0] = r4[2];
            f.b[2 * j + 1][1] = r4[3];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) f.fb[j] = *reinterpret_cast<const uint32_t*>(sc + fb_off + j * 64 + 4 * ks);
    };
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    auto mmas = [&](const Frag& f) {
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) mma(acc[i][j], f.a[i], f.b[j][0], f.b[j][1], f.fa[i], f.fb[j]);
    };

    // every stage filled first; then each k-tile's second k-step loads the next one's first while it multiplies
#pragma unroll
    for (int s = 0; s < STAGES; s++) {
        if (s < KT) load(s, s);
        commit();
    }
    wait<STAGES - 1>();
    __syncthreads();
    Frag f0, f1;
    frags(f0, 0, 0);
    for (int kt = 0; kt < KT; kt++) {
        const int st = kt & (STAGES - 1);
        frags(f1, st, 1);
        mmas(f0);
        // k-tiles up to kt + 1 have landed; every warp has read k-tile kt, so its stage takes kt + STAGES
        wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES < KT) load(kt + STAGES, st);
        commit();
        if (kt + 1 < KT) frags(f0, (kt + 1) & (STAGES - 1), 0);
        mmas(f1);
    }
    wait<0>();

    if (H3) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[i][j][e] = rnd<bf16>(acc[i][j][e] * xr[i][e / 2] * wc[j][e % 2]);
        correct<32>(acc, p.mid, 32, p.up, m0, n0, p.M, sbase);
        if (p.adapter) correct<64>(acc, p.mid + (int64_t)p.M * 32, 64, p.adapter, m0, n0, p.M, sbase);
    }

    // the C layout: c0, c1 at row g, columns 2 t0 and 2 t0 + 1; c2, c3 at row g + 8
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n = n0 + wn * 32 + j * 8 + 2 * t0;
        float bc[2] = {0.f, 0.f}, rc[2] = {0.f, 0.f};
        if (p.bias) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.bias + n));
            bc[0] = f.x;
            bc[1] = f.y;
        }
        if (RESID) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.rscale + n));
            rc[0] = f.x;
            rc[1] = f.y;
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int m = m0 + wm * 64 + i * 16 + g + 8 * h;
                if (m >= p.M) continue;
                const float x = xr[i][h];
                float y0 = H3 ? acc[i][j][2 * h] : rnd<bf16>(acc[i][j][2 * h] * x * wc[j][0] + bc[0]);
                float y1 = H3 ? acc[i][j][2 * h + 1] : rnd<bf16>(acc[i][j][2 * h + 1] * x * wc[j][1] + bc[1]);
                if (RESID) {
                    const float2 f = __bfloat1622float2(res[j][i][h]);
                    y0 = f.x + rc[0] * y0;
                    y1 = f.y + rc[1] * y1;
                }
                *reinterpret_cast<__nv_bfloat162*>(p.d + (int64_t)m * p.ldd + n) = __floats2bfloat162_rn(y0, y1);
            }
    }
}

#endif  // HAS_SM80

}  // namespace

GPU_API int gpu_h3_fp4_gemm(const void* a, const void* sfa, const float* xs, const void* w, const void* sfw,
                            const float* ws, const void* mid, const void* up, const void* adapter, void* d,
                            int M, int N, int K, void* stream) {
#if defined(FP4_ATTN) && HAS_SM80
    if (M <= 0 || N % BN || K % 128 || !mid || !up) return -401;
    static const auto status = cudaFuncSetAttribute(fp4_gemm_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (status != cudaSuccess) return -403;
    Args p{(const uint8_t*)a, (const uint8_t*)sfa, (const uint8_t*)w, (const uint8_t*)sfw, xs, ws,
           nullptr, nullptr, nullptr, (bf16*)d, N, M, N, K, (const bf16*)mid, (const bf16*)up, (const bf16*)adapter};
    dim3 grid(N / BN, (M + BM - 1) / BM);
    fp4_gemm_kernel<false, true><<<grid, THREADS, SMEM, (cudaStream_t)stream>>>(p);
    KCHECK();
    return 0;
#else
    return -400;
#endif
}

// 1 where this build has the FP4 GEMM and the GPU runs it (compute capability 12.x).
GPU_API int gpu_fp4_gemm_supported() {
#if defined(FP4_ATTN)
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major == 12;
#else
    return 0;
#endif
}

// D [M, N] (row stride ldd, bf16) from NVFP4 A [M, K] and W [N, K], their scales as gpu_quant_rows_fp4 writes them; with rscale, D = resid + rscale * that (D may alias
// resid). N and K must be multiples of 128.
GPU_API int gpu_fp4_gemm(const void* a, const void* sfa, const float* xs, const void* w, const void* sfw, const float* ws,
                         const void* bias, const void* rscale, const void* resid, void* d, int64_t ldd, int64_t M, int64_t N,
                         int64_t K, void* stream) {
    if (!gpu_fp4_gemm_supported()) return -400;
    if (N % BN || K % 128 || M <= 0 || ldd % 2) return -401;
    if (rscale && !resid) return -402;
#if HAS_SM80
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(fp4_gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess ||
            cudaFuncSetAttribute(fp4_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess)
            return -403;
        attr = true;
    }
    Args p{(const uint8_t*)a, (const uint8_t*)sfa, (const uint8_t*)w, (const uint8_t*)sfw, xs, ws, (const bf16*)bias,
           (const bf16*)rscale, (const bf16*)resid, (bf16*)d, ldd, (int)M, (int)N, (int)K};
    dim3 grid((unsigned)(N / BN), (unsigned)((M + BM - 1) / BM));
    if (rscale)
        fp4_gemm_kernel<true><<<grid, THREADS, SMEM, (cudaStream_t)stream>>>(p);
    else
        fp4_gemm_kernel<false><<<grid, THREADS, SMEM, (cudaStream_t)stream>>>(p);
    KCHECK();
    return 0;
#else
    // Not reached: a GPU this was built without the kernel for fails gpu_fp4_gemm_supported above.
    return -400;
#endif
}
