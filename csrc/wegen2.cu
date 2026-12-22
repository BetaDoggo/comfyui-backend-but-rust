// Kernels for WeGen2 (WeChatCV): its experts, nvfp4 weights decoded inside grouped GEMMs, the router, AttnRes depth mixing, the
// experts' sum, the pixel patches and the sampler's arithmetic. Rounding follows the model's own code, which runs in
// bf16.
#include "common.cuh"
#include <cuda_fp8.h>

__device__ __forceinline__ float wg_e4m3(uint8_t v) { return __half2float(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)); }

// ---------------------------------------------------------------------------------------------
// The routed experts of a MoE layer in three launches, with no wait on the host: sort the router's picks by expert,
// then two grouped GEMMs over every expert at once that decode the nvfp4 weights straight into tensor-core fragments.
//
// Weights: an expert's matrix [N, K] is q U8 [N, K/2] (element 2i in the low nibble), scales F8_E4M3 [N, K/16] row
// major, and scale_2 one f32 per expert. Each weight is e2m1 * (e4m3 * scale_2) rounded to bf16 once, as the model's
// bf16 weights would be; the products accumulate in f32 and round to bf16 like a bf16 GEMM's output.
//
// A tile is BM rows (16 to 128, picked by the caller from the rows an expert gets) by 128 weight rows; each of its
// eight warps takes all BM rows of 16 weight rows, so a weight fragment is decoded once in the block.
// ---------------------------------------------------------------------------------------------
constexpr int WG_BN = 128, WG_BK = 64, WG_STAGES = 2;
constexpr int WG_QROW = 48;  // a weight row's 32 bytes of a stage, padded against bank conflicts
constexpr int WG_Q_BYTES = WG_BN * WG_QROW;
constexpr int WG_S_BYTES = WG_BN * 4;  // and its four block scales
template <int BM> constexpr int wg_stage() { return BM * WG_BK * 2 + WG_Q_BYTES + WG_S_BYTES; }

// Where expert e's matrix is: `tab[e]` when given, else base + e * stride.
struct WgMat {
    const uint8_t* q;
    const uint8_t* s;
};
struct WgWeights {
    const uint8_t* q;
    int64_t q_stride;
    const uint8_t* s;
    int64_t s_stride;
    const WgMat* tab;
    const float* scale2;  // [E]
};

__device__ __forceinline__ void wg_cp16(void* dst, const void* src, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void wg_cp4(void* dst, const void* src) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void wg_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void wg_ldsm_x4(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two e2m1 values (a byte, the low nibble first) times `s` (the block's e4m3 * scale_2, times 2^14), as bf16x2. The
// nibbles become fp16 bit patterns worth their value / 2^14, so each product is e2m1 * e4m3 * scale_2 rounded once.
__device__ __forceinline__ uint32_t wg_fp4x2(uint32_t b, float s) {
    const uint32_t x = b * 0x1001u;  // the high nibble again at bits 16-19
    const uint32_t h = ((x << 9) & 0x0E000E00u) | ((x << 12) & 0x80008000u);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    __nv_bfloat162 r = __floats2bfloat162_rn(f.x * s, f.y * s);
    return *reinterpret_cast<uint32_t*>(&r);
}

#if HAS_SM80
// The router's picks, idx [A] (A = rows * topk), grouped by expert: off [E + 1] where each expert's positions start,
// tiles [E + 1] where its tiles of `bm` rows start, row [p] the token at position p, and pos [a] the position of pick
// a. The order within an expert is the atomics' and changes nothing: every row of a GEMM is computed on its own.
__global__ void wg_moe_sort_kernel(const int* __restrict__ idx, int A, int topk, int E, int bm, int* off, int* tiles, int* row, int* pos) {
    __shared__ int cnt[256], cur[256];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) atomicAdd(&cnt[idx[a]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, t = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = o;
            cur[e] = o;
            tiles[e] = t;
            o += cnt[e];
            t += (cnt[e] + bm - 1) / bm;
        }
        off[E] = o;
        tiles[E] = t;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) {
        const int p = atomicAdd(&cur[idx[a]], 1);
        row[p] = a / topk;
        pos[a] = p;
    }
}
#endif  // HAS_SM80

GPU_API int gpu_wg_moe_sort(const int* idx, int A, int topk, int E, int bm, int* off, int* tiles, int* row, int* pos, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (E > 256 || bm <= 0) return -1;
    wg_moe_sort_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(idx, A, topk, E, bm, off, tiles, row, pos);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// One BM x WG_BN tile of an expert's GEMM. GATE_UP: the rows are tokens of x (bf16 [tokens][K], picked through `row`)
// and the tile's weight rows are 64 gate rows and the 64 up rows of the same columns (`gate_up_proj` keeps the gate
// first, N = 2 * cols); the output is SwiGLU, bf16(bf16(silu(gate)) * up), into h [positions][cols]. DOWN: the rows are
// h's positions, and the output is bf16 y [positions][cols].
template <bool GATE_UP, int BM>
__global__ void __launch_bounds__(256) wg_moe_gemm_kernel(const bf16* __restrict__ x, int64_t ldx, const int* __restrict__ row,
                                                            const int* __restrict__ off, const int* __restrict__ tiles, int E, WgWeights w,
                                                            int K, int cols, bf16* __restrict__ out) {
    constexpr int MI = BM / 16, A_BYTES = BM * WG_BK * 2, STAGE = wg_stage<BM>();
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int64_t src[BM];
    const int t = blockIdx.x;
    if (t >= tiles[E]) return;
    int lo = 0, hi = E;  // the expert e with tiles[e] <= t < tiles[e + 1]
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (tiles[mid] <= t) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int p0 = off[e] + (t - tiles[e]) * BM;
    const int cnt = min(BM, off[e + 1] - p0);
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    for (int r = tid; r < BM; r += 256) src[r] = r < cnt ? (GATE_UP ? (int64_t)row[p0 + r] : (int64_t)(p0 + r)) * ldx : 0;

    const uint8_t* q = w.tab ? w.tab[e].q : w.q + e * w.q_stride;
    const uint8_t* sc = w.tab ? w.tab[e].s : w.s + e * w.s_stride;
    const float s2 = w.scale2[e];
    const int c0 = blockIdx.y * (GATE_UP ? WG_BN / 2 : WG_BN);
    // this thread's weight row to load: GATE_UP takes 64 gate rows, then the 64 up rows of the same columns
    const int nb = tid >> 1;
    const int64_t wrow = GATE_UP ? (nb < 64 ? c0 + nb : cols + c0 + nb - 64) : c0 + nb;
    const uint8_t* qsrc = q + wrow * (K / 2) + (tid & 1) * 16;
    const uint8_t* ssrc = sc + wrow * (K / 16);
    __syncthreads();
    auto load = [&](int stage, int k0) {
        uint8_t* base = sm + stage * STAGE;
#pragma unroll
        for (int c = tid; c < BM * 8; c += 256) {
            const int r = c >> 3, ch = c & 7;
            wg_cp16(base + r * 128 + ((ch ^ (r & 7)) * 16), x + src[r] + k0 + ch * 8, r < cnt);
        }
        wg_cp16(base + A_BYTES + nb * WG_QROW + (tid & 1) * 16, qsrc + k0 / 2, true);
        if ((tid & 1) == 0) wg_cp4(base + A_BYTES + WG_Q_BYTES + nb * 4, ssrc + k0 / 16);
    };

    float acc[MI][2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    // the warp's two 8-row weight fragments in the tile: GATE_UP a gate fragment and the up fragment of its columns
    int fb[2];
#pragma unroll
    for (int f = 0; f < 2; ++f) fb[f] = GATE_UP ? f * 64 + wn * 8 : wn * 16 + f * 8;

    const int kt = K / WG_BK;
#pragma unroll
    for (int s = 0; s < WG_STAGES - 1; ++s) {
        if (s < kt) load(s, s * WG_BK);
        wg_commit();
    }
    for (int k = 0; k < kt; ++k) {
        wg_wait<WG_STAGES - 2>();
        __syncthreads();
        if (k + WG_STAGES - 1 < kt) load((k + WG_STAGES - 1) % WG_STAGES, (k + WG_STAGES - 1) * WG_BK);
        wg_commit();
        const uint8_t* base = sm + (k % WG_STAGES) * STAGE;
        const uint8_t* qs = base + A_BYTES;
        const uint8_t* ss = qs + WG_Q_BYTES;
#pragma unroll
        for (int kk = 0; kk < WG_BK / 16; ++kk) {
            uint32_t b[2][2];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int n = fb[f] + (lane >> 2);
                // e4m3 * scale_2 as the bf16 weights were made, then 2^14 for wg_fp4x2's nibbles
                const float s = wg_e4m3(ss[n * 4 + kk]) * s2 * 16384.f;
                const uint8_t* qb = qs + n * WG_QROW + kk * 8 + (lane & 3);
                b[f][0] = wg_fp4x2(qb[0], s);
                b[f][1] = wg_fp4x2(qb[4], s);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r = i * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
                uint32_t a[4];
                wg_ldsm_x4(a, base + r * 128 + ((ch ^ (r & 7)) * 16));
#pragma unroll
                for (int f = 0; f < 2; ++f) wg_mma(acc[i][f], a, b[f][0], b[f][1]);
            }
        }
    }
    wg_wait<0>();

    const int g = lane >> 2, tg = lane & 3;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = i * 16 + g + h * 8;
            if (r >= cnt) continue;
            const int64_t p = p0 + r;
            if (GATE_UP) {
                float o[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float gate = rnd<bf16>(acc[i][0][h * 2 + j]), up = rnd<bf16>(acc[i][1][h * 2 + j]);
                    o[j] = rnd<bf16>(silu_f(gate)) * up;
                }
                const int c = c0 + wn * 8 + tg * 2;
                *reinterpret_cast<__nv_bfloat162*>(out + p * cols + c) = __floats2bfloat162_rn(o[0], o[1]);
            } else {
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int c = c0 + wn * 16 + f * 8 + tg * 2;
                    *reinterpret_cast<__nv_bfloat162*>(out + p * cols + c) = __floats2bfloat162_rn(acc[i][f][h * 2], acc[i][f][h * 2 + 1]);
                }
            }
        }
}
#endif  // HAS_SM80

#if HAS_SM80
template <bool GATE_UP, int BM>
static int wg_moe_gemm_launch(dim3 grid, cudaStream_t st, const bf16* x, int64_t ldx, const int* row, const int* off, const int* tiles, int E,
                              const WgWeights& w, int K, int cols, bf16* out) {
    constexpr int smem = WG_STAGES * wg_stage<BM>();
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(wg_moe_gemm_kernel<GATE_UP, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    wg_moe_gemm_kernel<GATE_UP, BM><<<grid, 256, smem, st>>>(x, ldx, row, off, tiles, E, w, K, cols, out);
    return 0;
}
#endif  // HAS_SM80

// gate_up 1: x bf16 [tokens][K], `row` its token at each position, out h [A][cols], from N = 2 * cols weight rows.
// gate_up 0: x is h [A][K], out y [A][cols], N = cols. `bm` is the sort's tile rows, 16, 32, 64 or 128; `max_tiles`
// bounds the tiles: A / bm + E.
GPU_API int gpu_wg_moe_gemm(int gate_up, int bm, const void* x, int64_t ldx, const int* row, const int* off, const int* tiles, int E, int max_tiles,
                            const void* q, int64_t q_stride, const void* s, int64_t s_stride, const void* tab, const float* scale2, int K,
                            int cols, void* out, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (K % WG_BK || cols % (gate_up ? WG_BN / 2 : WG_BN) || max_tiles <= 0) return -1;
    WgWeights w{(const uint8_t*)q, q_stride, (const uint8_t*)s, s_stride, (const WgMat*)tab, scale2};
    const dim3 grid(max_tiles, cols / (gate_up ? WG_BN / 2 : WG_BN));
    cudaStream_t st = (cudaStream_t)stream;
    const bf16* xb = (const bf16*)x;
    bf16* o = (bf16*)out;
#define WG_GEMM(G, B) wg_moe_gemm_launch<G, B>(grid, st, xb, ldx, row, off, tiles, E, w, K, cols, o)
    switch (bm * 2 + (gate_up != 0)) {
        case 16 * 2 + 1: WG_GEMM(true, 16); break;
        case 16 * 2: WG_GEMM(false, 16); break;
        case 32 * 2 + 1: WG_GEMM(true, 32); break;
        case 32 * 2: WG_GEMM(false, 32); break;
        case 64 * 2 + 1: WG_GEMM(true, 64); break;
        case 64 * 2: WG_GEMM(false, 64); break;
        case 128 * 2 + 1: WG_GEMM(true, 128); break;
        case 128 * 2: WG_GEMM(false, 128); break;
        default: return -1;
    }
#undef WG_GEMM
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// ---------------------------------------------------------------------------------------------
// The router (`MixtureOfExperts.forward`) from f32 logits [rows, E]: softmax, the top `topk` (largest first, the lower
// index on ties) and their weights renormalized to sum to one. One warp a row, E <= 256.
// ---------------------------------------------------------------------------------------------
__global__ void wg_route_kernel(const float* __restrict__ logits, int rows, int E, int topk, int* __restrict__ idx, float* __restrict__ wts) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + w;
    if (row >= rows) return;
    constexpr int PER = 8;
    float v[PER];
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        v[j] = e < E ? logits[(int64_t)row * E + e] : -INFINITY;
        m = fmaxf(m, v[j]);
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v[j] = lane + 32 * j < E ? expf(v[j] - m) : 0.f;
        sum += v[j];
    }
    sum = warp_sum(sum);
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = lane + 32 * j < E ? v[j] / sum : -1.f;
    float picked = 0.f;
    int* oi = idx + (int64_t)row * topk;
    float* ow = wts + (int64_t)row * topk;
    for (int t = 0; t < topk; ++t) {
        float best = -1.f;
        int be = 1 << 30;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (v[j] > best || (v[j] == best && e < be)) {
                best = v[j];
                be = e;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        if (lane == 0) {
            oi[t] = be;
            ow[t] = best;
        }
        picked += best;
        if ((be & 31) == lane) v[be >> 5] = -1.f;
    }
    __syncwarp();
    for (int t = lane; t < topk; t += 32) ow[t] = ow[t] / (picked + 1e-20f);
}
#endif  // HAS_SM80

GPU_API int gpu_wg_route(const float* logits, int rows, int E, int topk, int* idx, float* wts, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (E > 256 || topk > E || topk < 1) return -1;
    if (rows > 0) wg_route_kernel<<<(rows + 3) / 4, 128, 0, (cudaStream_t)stream>>>(logits, rows, E, topk, idx, wts);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

// ---------------------------------------------------------------------------------------------
// AttnRes depth mixing (`mix_depth`): each output row is the softmax-weighted sum of the same row of `n` sources, the
// weights from proj . norm(source), as the model rounds it: the RMS norm to bf16, times its bf16 weight, the projection
// to a bf16 logit, the softmax in f32 rounded to bf16, each product and the sum to bf16. A source's row r is its row
// (r % period) at `stride` elements a row: a stride of 0 repeats one row. D = 2048, one block of 256 a row.
// ---------------------------------------------------------------------------------------------
constexpr int kMixMax = 12;
struct MixSources {
    const bf16* p[kMixMax];
    int64_t stride[kMixMax];
    int period[kMixMax];
    int n;
};

#if HAS_SM80
__global__ void __launch_bounds__(256) wg_mix_kernel(MixSources src, const float* __restrict__ norm_w, const float* __restrict__ proj, float eps,
                                                     bf16* __restrict__ out, int64_t out_stride) {
    constexpr int D = 2048, PER = D / 256;
    __shared__ float red[33];
    const int row = blockIdx.x;
    const int c0 = threadIdx.x * PER;
    float x[kMixMax][PER];
    float logit[kMixMax];
    float nw[PER], pw[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        nw[j] = norm_w[c0 + j];
        pw[j] = proj[c0 + j];
    }
#pragma unroll
    for (int s = 0; s < kMixMax; ++s) {
        if (s >= src.n) break;
        const int r = src.period[s] > 0 ? row % src.period[s] : row;
        const bf16* p = src.p[s] + (int64_t)r * src.stride[s] + c0;
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const bf16* b = reinterpret_cast<const bf16*>(&raw);
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            x[s][j] = __bfloat162float(b[j]);
            ss += x[s][j] * x[s][j];
        }
        ss = block_sum(ss, red);
        const float rstd = rsqrtf(ss / D + eps);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < PER; ++j) d += rnd<bf16>(nw[j] * rnd<bf16>(x[s][j] * rstd)) * pw[j];
        logit[s] = rnd<bf16>(block_sum(d, red));
    }
    float m = -INFINITY;
    for (int s = 0; s < src.n; ++s) m = fmaxf(m, logit[s]);
    float sum = 0.f;
    for (int s = 0; s < src.n; ++s) sum += expf(logit[s] - m);
    float acc[PER] = {};
#pragma unroll
    for (int s = 0; s < kMixMax; ++s) {
        if (s >= src.n) break;
        const float w = rnd<bf16>(expf(logit[s] - m) / sum);
#pragma unroll
        for (int j = 0; j < PER; ++j) acc[j] += rnd<bf16>(w * x[s][j]);
    }
    __align__(16) bf16 o[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) o[j] = __float2bfloat16_rn(acc[j]);
    *reinterpret_cast<uint4*>(out + (int64_t)row * out_stride + c0) = *reinterpret_cast<uint4*>(o);
}
#endif  // HAS_SM80

GPU_API int gpu_wg_mix(const void* sources, const float* norm_w, const float* proj, float eps, void* out, int64_t out_stride, int rows, int D,
                       void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    const MixSources& s = *reinterpret_cast<const MixSources*>(sources);
    if (D != 2048 || s.n < 1 || s.n > kMixMax) return -1;
    if (rows > 0) wg_mix_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(s, norm_w, proj, eps, (bf16*)out, out_stride);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// ---------------------------------------------------------------------------------------------
// The experts' sum and the MoE layer's residual, a token a block: its picks' outputs y[pos] times their weights, added
// in f32 by ascending expert as one expert's rows at a time would add them, then x[t] = partial[t] + (bf16(sum) +
// shared[t]), each addition rounded to bf16 (`MixtureOfExperts.forward` and `DecoderLayer.forward`). x may alias
// partial.
// ---------------------------------------------------------------------------------------------
__global__ void wg_moe_finish_kernel(const bf16* __restrict__ y, const int* __restrict__ pos, const int* __restrict__ idx, const float* __restrict__ wts,
                                     int topk, const bf16* __restrict__ shared, const bf16* partial, int64_t p_stride, bf16* x, int64_t x_stride,
                                     int D) {
    __shared__ int sp[64];
    __shared__ float sw[64];
    const int64_t t = blockIdx.x;
    if (threadIdx.x == 0) {
        int se[64];
        for (int k = 0; k < topk; ++k) {
            const int e = idx[t * topk + k];
            int j = k;
            for (; j > 0 && se[j - 1] > e; --j) {
                se[j] = se[j - 1];
                sp[j] = sp[j - 1];
                sw[j] = sw[j - 1];
            }
            se[j] = e;
            sp[j] = pos[t * topk + k];
            sw[j] = wts[t * topk + k];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < topk; ++k) acc = fmaf(__bfloat162float(y[(int64_t)sp[k] * D + c]), sw[k], acc);
        const float mlp = rnd<bf16>(rnd<bf16>(acc) + __bfloat162float(shared[t * D + c]));
        x[t * x_stride + c] = __float2bfloat16_rn(__bfloat162float(partial[t * p_stride + c]) + mlp);
    }
}
#endif  // HAS_SM80

GPU_API int gpu_wg_moe_finish(const void* y, const int* pos, const int* idx, const float* wts, int topk, const void* shared, const void* partial,
                              int64_t p_stride, void* x, int64_t x_stride, int rows, int D, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (topk > 64) return -1;
    if (rows > 0)
        wg_moe_finish_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16*)y, pos, idx, wts, topk, (const bf16*)shared, (const bf16*)partial,
                                                                      p_stride, (bf16*)x, x_stride, D);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// ---------------------------------------------------------------------------------------------
// The patch convolution's input: tokens of 32 x 32 pixels as the sampler keeps them (f32 [tokens][32][32][3], y, x,
// channel), to bf16 rows of the 16 x 16 patches in Conv2d's order ([tokens * 4][3][16][16]), the four patches of a
// token together (top left, top right, bottom left, bottom right).
// ---------------------------------------------------------------------------------------------
__global__ void wg_im2col_kernel(const float* __restrict__ tok, int64_t n, bf16* __restrict__ out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 3072) return;
    const int64_t t = i / 3072;
    const int r = (int)(i % 3072);
    const int sub = r / 768, rem = r % 768;
    const int c = rem / 256, ky = (rem % 256) / 16, kx = rem % 16;
    const int py = (sub >> 1) * 16 + ky, px = (sub & 1) * 16 + kx;
    out[i] = __float2bfloat16_rn(tok[t * 3072 + (py * 32 + px) * 3 + c]);
}
#endif  // HAS_SM80

GPU_API int gpu_wg_im2col(const float* tok, int64_t n, void* out, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (n > 0) wg_im2col_kernel<<<(unsigned)((n * 3072 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(tok, n, (bf16*)out);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// ---------------------------------------------------------------------------------------------
// The sampler: v = (x - clean) / max(t, 1e-5) in f32 (`predict_velocity`), and per-row sums of squares for guidance's
// rescaling.
// ---------------------------------------------------------------------------------------------
__global__ void wg_velocity_kernel(const float* x, const bf16* clean, float t, float* v, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = (x[i] - __bfloat162float(clean[i])) / fmaxf(t, 1e-5f);
}
#endif  // HAS_SM80

GPU_API int gpu_wg_velocity(const float* x, const void* clean, float t, float* v, int64_t n, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (n > 0) wg_velocity_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, (const bf16*)clean, t, v, n);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
__global__ void wg_row_sumsq_kernel(const float* x, int cols, float* out) {
    __shared__ float red[33];
    const float* r = x + (int64_t)blockIdx.x * cols;
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += r[c] * r[c];
    s = block_sum(s, red);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
#endif  // HAS_SM80

GPU_API int gpu_wg_row_sumsq(const float* x, int rows, int cols, float* out, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    if (rows > 0) wg_row_sumsq_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(x, cols, out);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// x[r, c] -= v[r, c] * ratio[r] * delta (the Euler update on the rescaled, guided velocity)
__global__ void wg_euler_kernel(float* x, const float* v, const float* ratio, float delta, int cols, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] - v[i] * ratio[i / cols] * delta;
}
#endif  // HAS_SM80

GPU_API int gpu_wg_euler(float* x, const float* v, const float* ratio, float delta, int rows, int cols, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    const int64_t n = (int64_t)rows * cols;
    if (n > 0) wg_euler_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, v, ratio, delta, cols, n);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}

#if HAS_SM80
// x[r, c] *= ratio[r] (edits' per-token rescale of the text-guided velocity, before image guidance)
__global__ void wg_scale_rows_kernel(float* x, const float* ratio, int cols, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * ratio[i / cols];
}
#endif  // HAS_SM80

GPU_API int gpu_wg_scale_rows(float* x, const float* ratio, int rows, int cols, void* stream) {
#if HAS_SM80
    if (device_cc() < 80) return -402;
    const int64_t n = (int64_t)rows * cols;
    if (n > 0) wg_scale_rows_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, ratio, cols, n);
    KCHECK();
    return 0;
#else
    return -402;
#endif
}
