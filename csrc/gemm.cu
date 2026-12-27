// Dense GEMMs: cuBLASLt (bf16 inputs, fp32 accumulate) and CUTLASS implicit-GEMM conv2d (NHWC bf16). Below sm_80, an
// RTX 20-series, the int8 GEMM goes through cuBLASLt to int32 and a dequant kernel, and the convolutions run in fp16:
// CUTLASS's sm_80 kernels have no tensor-core code there (see device_cc()).
#include "common.cuh"
#include <cublasLt.h>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <cstring>

#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"

// ---------------------------------------------------------------------------------------------
// cuBLASLt
// ---------------------------------------------------------------------------------------------
namespace {

cublasLtHandle_t g_lt = nullptr;
void* g_ws = nullptr;
size_t g_ws_size = 0;
std::mutex g_mu;

struct PlanKey {
    int64_t m, n, k, lda, ldb, ldd;
    int transb, in_dt, out_dt, has_bias, beta_nz, pad;
    bool operator==(const PlanKey& o) const { return memcmp(this, &o, sizeof(PlanKey)) == 0; }
};
struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        const uint64_t* p = reinterpret_cast<const uint64_t*>(&k);
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof(PlanKey) / 8; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return (size_t)h;
    }
};
struct Plan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
};
std::unordered_map<PlanKey, Plan, PlanKeyHash> g_plans;

}  // namespace

GPU_API int gpu_blas_init(size_t workspace_bytes) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_lt) return 0;
    if (cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
    if (cudaMalloc(&g_ws, workspace_bytes) != cudaSuccess) return -2;
    g_ws_size = workspace_bytes;
    return 0;
}

// f32 rounded to a kernel's output type
template <typename Out>
__device__ __forceinline__ Out round_out(float v);
template <> __device__ __forceinline__ float round_out<float>(float v) { return v; }
template <> __device__ __forceinline__ bf16 round_out<bf16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ half round_out<half>(float v) { return __float2half_rn(v); }

// The fp16 GEMM below calls it back for its products
GPU_API int gpu_gemm(const void* A, int64_t lda, const void* B, int64_t ldb, void* D, int64_t ldd, const void* bias,
                       int64_t M, int64_t N, int64_t K, int transb, int in_dt, int out_dt, float alpha, float beta,
                       void* stream);

// ---------------------------------------------------------------------------------------------
// --fp16-shortcuts: bf16 GEMMs in fp16 on Turing, whose tensor cores have no bf16 (cuBLASLt multiplies bf16 without
// them there, several times slower). Each row of A and W is scaled by a power of two that puts its largest value just
// under 2^15, which fp16 holds with 8-bit mantissas exact down to 2^-32 of it, and the f32 sums are scaled back, so
// nothing overflows. What differs from the bf16 GEMM is the order and rounding of the sums.
// ---------------------------------------------------------------------------------------------
static bool g_fp16_shortcuts = false;

// Refuses (-402) a GPU that isn't a Turing or Volta: older ones have no tensor cores, newer ones have bf16 ones.
GPU_API int gpu_set_fp16_shortcuts(int on) {
    if (on && (device_cc() < 70 || device_cc() >= 80)) return -402;
    g_fp16_shortcuts = on != 0;
    return 0;
}

// Row r of bf16 `in` [rows][stride] times a power of two, to fp16 [rows][k]; inv[r] undoes it. A block to a row.
__global__ void bf16_rows_to_f16_kernel(const bf16* in, int64_t stride, half* out, float* inv, int64_t k) {
    const bf16* x = in + (int64_t)blockIdx.x * stride;
    half* o = out + (int64_t)blockIdx.x * k;
    float mx = 0.f;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    __shared__ float warp_max[8];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = 0.f;
    for (int w = 0; w < (int)blockDim.x / 32; ++w) mx = fmaxf(mx, warp_max[w]);
    // 2^e <= mx < 2^(e + 1); a row of zeros or with an infinity is left alone, and e is held where 2^+-(14 - e) is normal
    int e = 14;
    if (mx > 0.f && !isinf(mx)) e = max(-110, min(126, ilogbf(mx)));
    const float scale = ldexpf(1.f, 14 - e);
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) o[i] = __float2half_rn(__bfloat162float(x[i]) * scale);
    if (threadIdx.x == 0) inv[blockIdx.x] = ldexpf(1.f, e - 14);
}

// out = alpha * acc * xs[m] * ws[n] + bias[n] + beta * out
template <typename Out>
__global__ void f16_gemm_epilogue_kernel(const float* acc, const float* xs, const float* ws, const Out* bias, Out* out, int64_t n,
                                         int64_t ldd, float alpha, float beta) {
    const int64_t m = blockIdx.y, c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    Out* o = out + m * ldd + c;
    float v = acc[m * n + c] * xs[m] * ws[c] * alpha;
    if (bias) v += float(bias[c]);
    if (beta != 0.f) v += beta * float(*o);
    *o = round_out<Out>(v);
}

// The shapes where the fp16 GEMM makes up for its conversions, as timed on an RTX 2060: not a modulation's few rows, nor
// the second half of a LoRA of rank 64 or less.
static bool fp16_gemm_pays(int64_t M, int64_t N, int64_t K) { return M >= 64 && K >= 128 && M * N * K >= (int64_t)1 << 27; }

// Scratch each of the three buffers (A's rows, W's rows, the sums) stays under
constexpr int64_t F16_GEMM_BYTES = 32 << 20;

// gpu_gemm of bf16 A and W (transb = 1). Out: the output's and bias's type.
template <typename Out>
static int gemm_bf16_as_f16(const bf16* A, int64_t lda, const bf16* W, int64_t ldw, Out* D, int64_t ldd, const Out* bias,
                            int64_t M, int64_t N, int64_t K, float alpha, float beta, cudaStream_t st) {
    // both splits in multiples of 8, for cuBLASLt's sake
    const int64_t cols = std::min(N, std::max<int64_t>(F16_GEMM_BYTES / (K * 2) / 8 * 8, 8));
    // and a grid's y, the epilogue's rows, ends at 65535
    const int64_t rows = std::min({M, std::max<int64_t>(std::min(F16_GEMM_BYTES / (K * 2), F16_GEMM_BYTES / (cols * 4)) / 8 * 8, 8), (int64_t)65528});
    auto up = [](int64_t b) { return (b + 255) / 256 * 256; };
    const int64_t na = up(rows * K * 2), nw = up(cols * K * 2), ns = up(rows * cols * 4), nx = up(rows * 4);
    char* p = (char*)scratch_alloc(na + nw + ns + nx + up(cols * 4), st);
    if (!p) return (int)cudaErrorMemoryAllocation;
    half *a = (half*)p, *w = (half*)(p + na);
    float *acc = (float*)(p + na + nw), *xs = (float*)(p + na + nw + ns), *ws = (float*)(p + na + nw + ns + nx);
    int r = 0;
    for (int64_t c = 0; c < N && !r; c += cols) {
        const int64_t n = std::min(cols, N - c);
        bf16_rows_to_f16_kernel<<<(unsigned)n, 256, 0, st>>>(W + c * ldw, ldw, w, ws, K);
        for (int64_t m = 0; m < M && !r; m += rows) {
            const int64_t h = std::min(rows, M - m);
            // A whole in scratch is converted once for every column chunk
            if (c == 0 || rows < M) bf16_rows_to_f16_kernel<<<(unsigned)h, 256, 0, st>>>(A + m * lda, lda, a, xs, K);
            r = gpu_gemm(a, K, w, K, acc, n, nullptr, h, n, K, 1, DT_F16, DT_F32, 1.f, 0.f, st);
            if (r) break;
            f16_gemm_epilogue_kernel<Out><<<dim3((unsigned)((n + 255) / 256), (unsigned)h), 256, 0, st>>>(
                acc, xs, ws, bias ? bias + c : nullptr, D + m * ldd + c, n, ldd, alpha, beta);
        }
    }
    scratch_free(p, st);
    return r ? r : (int)cudaGetLastError();
}

// Row-major D[M,N] = alpha * A[M,K] . op(B) (+ bias[N]) (+ beta * D)
//   transb = 1: B is [N,K] (a Linear weight), transb = 0: B is [K,N].
// A, B bf16, f16 or f32 (in_dt, fp32 is computed without TF32); D likewise (out_dt); bias in the output dtype.
GPU_API int gpu_gemm(const void* A, int64_t lda, const void* B, int64_t ldb, void* D, int64_t ldd, const void* bias,
                       int64_t M, int64_t N, int64_t K, int transb, int in_dt, int out_dt, float alpha, float beta,
                       void* stream) {
    if (!g_lt) return -100;
    if (g_fp16_shortcuts && in_dt == DT_BF16 && transb && fp16_gemm_pays(M, N, K)) {
        const bf16 *a = (const bf16*)A, *w = (const bf16*)B;
        cudaStream_t st = (cudaStream_t)stream;
        if (out_dt == DT_BF16) return gemm_bf16_as_f16(a, lda, w, ldb, (bf16*)D, ldd, (const bf16*)bias, M, N, K, alpha, beta, st);
        if (out_dt == DT_F32) return gemm_bf16_as_f16(a, lda, w, ldb, (float*)D, ldd, (const float*)bias, M, N, K, alpha, beta, st);
    }
    // Column-major view: D^T[N,M] = op(B)^T-ish[N,K] x A^T[K,M]
    PlanKey key{N, M, K, lda, ldb, ldd, transb, in_dt, out_dt, bias != nullptr, beta != 0.f, 0};
    Plan plan;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plans.find(key);
        if (it == g_plans.end()) {
            auto cuda_dt = [](int d) { return d == DT_F32 ? CUDA_R_32F : d == DT_F16 ? CUDA_R_16F : CUDA_R_16BF; };
            const cudaDataType_t dt = cuda_dt(out_dt);
            const cudaDataType_t it = cuda_dt(in_dt);
            cublasLtMatmulDescCreate(&plan.desc, in_dt == DT_F32 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F,
                                     CUDA_R_32F);
            cublasOperation_t ta = transb ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
            if (bias) {
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
                cudaDataType_t bdt = dt;
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
            }
            // "A" of the col-major problem is B; "B" is A.
            if (transb) cublasLtMatrixLayoutCreate(&plan.a, it, K, N, ldb);
            else cublasLtMatrixLayoutCreate(&plan.a, it, N, K, ldb);
            cublasLtMatrixLayoutCreate(&plan.b, it, K, M, lda);
            cublasLtMatrixLayoutCreate(&plan.c, dt, N, M, ldd);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_size, sizeof(g_ws_size));
            cublasLtMatmulHeuristicResult_t res[4];
            int got = 0;
            const cublasStatus_t s =
                cublasLtMatmulAlgoGetHeuristic(g_lt, plan.desc, plan.a, plan.b, plan.c, plan.c, pref, 4, res, &got);
            cublasLtMatmulPreferenceDestroy(pref);
            if (s != CUBLAS_STATUS_SUCCESS || got == 0) return -101;
            plan.algo = res[0].algo;
            g_plans.emplace(key, plan);
        } else {
            plan = it->second;
        }
    }
    if (bias) {
        const void* bp = bias;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
    }
    const cublasStatus_t s = cublasLtMatmul(g_lt, plan.desc, &alpha, B, plan.a, A, plan.b, &beta, D, plan.c, D, plan.c,
                                            &plan.algo, g_ws, g_ws_size, (cudaStream_t)stream);
    return s == CUBLAS_STATUS_SUCCESS ? 0 : -(int)s - 1000;
}

// ---------------------------------------------------------------------------------------------
// INT8 GEMM with fused dequant epilogue (vendored comfy-kitchen CUTLASS kernels)
// ---------------------------------------------------------------------------------------------
extern "C" bool launch_cutlass_int8_dequant(const void* A, const void* B, const void* xs, const void* ws,
                                            const void* bias, void* D, int64_t M, int64_t N, int64_t K,
                                            int out_dtype_code, cudaStream_t stream);
extern "C" bool launch_cutlass_int8_dequant_residual(const void* A, const void* B, const void* xs, const void* ws,
                                                     const void* bias, const void* rscale, const void* resid, void* D,
                                                     int64_t M, int64_t N, int64_t K, int out_dtype_code,
                                                     cudaStream_t stream);

// The epilogue of the int8 GEMM for one accumulator, as the CUTLASS visitor tree rounds it: acc * xs * ws + bias
// (a null bias is 0) rounded to the output, and with a residual that times rscale, plus resid, rounded again. Each
// product and sum is rounded on its own.
template <typename Out>
__device__ __forceinline__ Out int8_epilogue(int32_t acc, float x, float w, const Out* bias, const Out* rscale, Out resid) {
    const float t = __fmul_rn(__fmul_rn(float(acc), x), w);
    const Out b = round_out<Out>(__fadd_rn(t, bias ? float(*bias) : 0.f));
    if (!rscale) return b;
    return round_out<Out>(__fadd_rn(__fmul_rn(float(b), float(*rscale)), float(resid)));
}

// Below sm_80 CUTLASS's int8 kernel has no tensor-core code (csrc/vendor/cutlass_gemm_int8.cu is written for sm_80), so
// cuBLASLt multiplies to int32, the only output it takes from int8 on these GPUs through the tensor cores, and one more
// kernel does the epilogue. Load and store four adjacent columns at once, including the scales and the residual.
// A scalar version handles unaligned rows or pointers.
template <typename T, int Width>
struct alignas(sizeof(T) * Width) Columns {
    T v[Width];
};

template <typename Out, int Width>
__global__ void int8_dequant_kernel(const int32_t* acc, const float* xs, const float* ws, const Out* bias, const Out* rscale,
                                    const Out* resid, Out* out, int64_t n, int64_t ldd) {
    const int64_t m = blockIdx.y, c = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (c >= n) return;
    const int64_t i = m * n + c;
    using Vec = Columns<Out, Width>;
    const auto a = *reinterpret_cast<const Columns<int32_t, Width>*>(acc + i);
    const auto w = *reinterpret_cast<const Columns<float, Width>*>(ws + c);
    const Vec b = bias ? *reinterpret_cast<const Vec*>(bias + c) : Vec{};
    const Vec g = rscale ? *reinterpret_cast<const Vec*>(rscale + c) : Vec{};
    const Vec r = resid ? *reinterpret_cast<const Vec*>(resid + i) : Vec{};
    Vec result;
#pragma unroll
    for (int j = 0; j < Width; ++j)
        result.v[j] = int8_epilogue<Out>(a.v[j], xs[m], w.v[j], bias ? &b.v[j] : nullptr, rscale ? &g.v[j] : nullptr, r.v[j]);
    *reinterpret_cast<Vec*>(out + m * ldd + c) = result;
}

// The whole product, a thread to an output, for a shape cuBLASLt has no int8 kernel for.
template <typename Out>
__global__ void int8_gemm_small_kernel(const int8_t* A, const int8_t* W, const float* xs, const float* ws, const Out* bias,
                                       const Out* rscale, const Out* resid, Out* out, int64_t m, int64_t n, int64_t k,
                                       int64_t ldd) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    const int64_t r = i / n, c = i - r * n;
    int32_t acc = 0;
    const int8_t *a = A + r * k, *w = W + c * k;
    for (int64_t j = 0; j < k; ++j) acc += a[j] * w[j];
    out[r * ldd + c] = int8_epilogue<Out>(acc, xs[r], ws[c], bias ? bias + c : nullptr, rscale ? rscale + c : nullptr,
                                          resid ? resid[i] : Out(0.f));
}

// A [M,K] . W[N,K]^T to int32 [M,N] through cuBLASLt; false when it has no kernel for the shape.
static bool int8_gemm_int32(const int8_t* A, const int8_t* W, int32_t* out, int64_t M, int64_t N, int64_t K, cudaStream_t st) {
    // the codes are the dtype ones of the plans above, with values nothing else uses
    PlanKey key{N, M, K, K, K, N, 1, -8, -32, 0, 0, 0};
    Plan plan;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plans.find(key);
        if (it == g_plans.end()) {
            cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
            cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
            // "A" of the col-major problem is W, "B" is A
            cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8I, K, N, K);
            cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8I, K, M, K);
            cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32I, N, M, N);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_size, sizeof(g_ws_size));
            cublasLtMatmulHeuristicResult_t res[4];
            int got = 0;
            const cublasStatus_t s =
                cublasLtMatmulAlgoGetHeuristic(g_lt, plan.desc, plan.a, plan.b, plan.c, plan.c, pref, 4, res, &got);
            cublasLtMatmulPreferenceDestroy(pref);
            if (s != CUBLAS_STATUS_SUCCESS || got == 0) {
                cublasLtMatrixLayoutDestroy(plan.a);
                cublasLtMatrixLayoutDestroy(plan.b);
                cublasLtMatrixLayoutDestroy(plan.c);
                cublasLtMatmulDescDestroy(plan.desc);
                return false;
            }
            plan.algo = res[0].algo;
            g_plans.emplace(key, plan);
        } else {
            plan = it->second;
        }
    }
    const int32_t alpha = 1, beta = 0;
    return cublasLtMatmul(g_lt, plan.desc, &alpha, W, plan.a, A, plan.b, &beta, out, plan.c, out, plan.c, &plan.algo, g_ws,
                          g_ws_size, st) == CUBLAS_STATUS_SUCCESS;
}

// The most int32 accumulators int8_gemm_below_sm80 holds at once
constexpr int64_t INT8_ACC_BYTES = 32 << 20;

// gpu_int8_gemm (no rscale and resid) and gpu_int8_gemm_residual below sm_80, into rows of stride ldd
template <typename Out>
static int int8_gemm_below_sm80(const int8_t* A, const int8_t* W, const float* xs, const float* ws, const Out* bias,
                                const Out* rscale, const Out* resid, Out* D, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                cudaStream_t st) {
    // The accumulators are twice the size of a bf16 output, so they are held for some rows at a time: the products are
    // exact integers, the same however the rows are split.
    // Keep full chunks on tile boundaries (e.g. avoid 1365 + 1365 + 1365 + 1 rows for Anima QKV).
    const int64_t limit = std::min<int64_t>(65535, std::max<int64_t>(INT8_ACC_BYTES / (N * 4), 1));
    const int64_t rows = M <= limit ? M : limit >= 128 ? limit / 128 * 128 : limit;
    const uintptr_t outputs = (uintptr_t)bias | (uintptr_t)rscale | (uintptr_t)resid | (uintptr_t)D;
    const bool packed = N % 4 == 0 && ldd % 4 == 0 && (uintptr_t)ws % 16 == 0 && outputs % (sizeof(Out) * 4) == 0;
    // int32 takes the kernel's natural K; anything else goes through the small kernel
    int32_t* acc = K % 4 == 0 ? (int32_t*)scratch_alloc(rows * N * 4, st) : nullptr;
    if (K % 4 == 0 && !acc) return (int)cudaErrorMemoryAllocation;
    int64_t m = 0;
    for (; acc && m < M; m += rows) {
        const int64_t r = std::min(rows, M - m);
        if (!int8_gemm_int32(A + m * K, W, acc, r, N, K, st)) break;
        const Out* res = resid ? resid + m * N : nullptr;
        if (packed)
            int8_dequant_kernel<Out, 4><<<dim3((unsigned)((N + 1023) / 1024), (unsigned)r), 256, 0, st>>>(
                acc, xs + m, ws, bias, rscale, res, D + m * ldd, N, ldd);
        else
            int8_dequant_kernel<Out, 1><<<dim3((unsigned)((N + 255) / 256), (unsigned)r), 256, 0, st>>>(
                acc, xs + m, ws, bias, rscale, res, D + m * ldd, N, ldd);
    }
    scratch_free(acc, st);
    if (m < M) {
        const int64_t r = M - m;
        int8_gemm_small_kernel<Out><<<(unsigned)((r * N + 255) / 256), 256, 0, st>>>(A + m * K, W, xs + m, ws, bias, rscale,
                                                                                     resid ? resid + m * N : nullptr, D + m * ldd, r, N, K, ldd);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -200;
}

static int int8_gemm_below_sm80(const int8_t* A, const int8_t* W, const float* xs, const float* ws, const void* bias,
                                const void* rscale, const void* resid, void* D, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                int out_dt, cudaStream_t st) {
    switch (out_dt) {
        case DT_F32: return int8_gemm_below_sm80(A, W, xs, ws, (const float*)bias, (const float*)rscale, (const float*)resid, (float*)D, M, N, K, ldd, st);
        case DT_F16: return int8_gemm_below_sm80(A, W, xs, ws, (const half*)bias, (const half*)rscale, (const half*)resid, (half*)D, M, N, K, ldd, st);
        default: return int8_gemm_below_sm80(A, W, xs, ws, (const bf16*)bias, (const bf16*)rscale, (const bf16*)resid, (bf16*)D, M, N, K, ldd, st);
    }
}

// D[M,N] = (A[M,K] . W[N,K]^T) * xs[m] * ws[n] + bias[n]
GPU_API int gpu_int8_gemm(const int8_t* A, const int8_t* W, const float* xs, const float* ws, const void* bias,
                            void* D, int64_t M, int64_t N, int64_t K, int out_dt, void* stream) {
    if (M == 0 || N == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (device_cc() < 80) return K == 0 ? 0 : int8_gemm_below_sm80(A, W, xs, ws, bias, nullptr, nullptr, D, M, N, K, N, out_dt, st);
    if (!launch_cutlass_int8_dequant(A, W, xs, ws, bias, D, M, N, K, out_dt, st)) return -200;
    KCHECK();
    return 0;
}

// D[M,N] = resid[M,N] + rscale[n] * ((A . W^T) * xs[m] * ws[n] + bias[n])   (D may alias resid)
GPU_API int gpu_int8_gemm_residual(const int8_t* A, const int8_t* W, const float* xs, const float* ws,
                                     const void* bias, const void* rscale, const void* resid, void* D, int64_t M,
                                     int64_t N, int64_t K, int out_dt, void* stream) {
    if (M == 0 || N == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (device_cc() < 80) {
        // as the CUTLASS launcher: a zero K is left to the caller
        return K == 0 ? -201 : int8_gemm_below_sm80(A, W, xs, ws, bias, rscale, resid, D, M, N, K, N, out_dt, st);
    }
    if (!launch_cutlass_int8_dequant_residual(A, W, xs, ws, bias, rscale, resid, D, M, N, K, out_dt, st)) return -201;
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// conv2d NHWC bf16 (stride 1, 'same' padding), fp32 accumulate, bias broadcast via zero-stride C.
// ---------------------------------------------------------------------------------------------
namespace {

using LayoutNHWC = cutlass::layout::TensorNHWC;

// One stride 1, 'same' padded conv of `Conv`'s kernel, times alpha: x and w hold EA, the bias and the output EC.
template <typename Conv, typename EA, typename EC>
static int run_conv(const void* x, const void* w, const void* bias, void* out, int N, int H, int W, int C, int Cout, int R,
                    cudaStream_t stream, float alpha = 1.f) {
    const int pad = R / 2;
    cutlass::conv::Conv2dProblemSize problem(cutlass::Tensor4DCoord(N, H, W, C), cutlass::Tensor4DCoord(Cout, R, R, C),
                                             cutlass::Tensor4DCoord(pad, pad, pad, pad), cutlass::MatrixCoord(1, 1),
                                             cutlass::MatrixCoord(1, 1), cutlass::Tensor4DCoord(N, H, W, Cout),
                                             cutlass::conv::Mode::kCrossCorrelation, 1);
    using TensorRefA = cutlass::TensorRef<EA, LayoutNHWC>;
    using TensorRefC = cutlass::TensorRef<EC, LayoutNHWC>;
    TensorRefA a((EA*)x, LayoutNHWC::packed({N, H, W, C}));
    TensorRefA b((EA*)w, LayoutNHWC::packed({Cout, R, R, C}));
    TensorRefC d((EC*)out, LayoutNHWC::packed({N, H, W, Cout}));
    TensorRefC c((EC*)bias, LayoutNHWC(LayoutNHWC::Stride(0)));
    typename Conv::Arguments args{problem, a, b, bias ? c : d, d, {alpha, bias ? 1.f : 0.f}};
    Conv op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return -300;
    const size_t ws = op.get_workspace_size(args);
    void* wsp = nullptr;
    if (ws && cudaMallocAsync(&wsp, ws, stream) != cudaSuccess) return -301;
    cutlass::Status s = op.initialize(args, wsp, stream);
    if (s == cutlass::Status::kSuccess) s = op(stream);
    if (wsp) cudaFreeAsync(wsp, stream);
    return s == cutlass::Status::kSuccess ? 0 : -302;
}

// The same with the residual (`Conv`'s epilogue, EC [N, H, W, Cout]) added into the output.
template <typename Conv, typename EA, typename EC>
static int run_conv_residual(const void* x, const void* w, const void* bias, const void* resid, void* out, int N, int H,
                             int W, int C, int Cout, int R, cudaStream_t stream) {
    const int pad = R / 2;
    cutlass::conv::Conv2dProblemSize problem(cutlass::Tensor4DCoord(N, H, W, C), cutlass::Tensor4DCoord(Cout, R, R, C),
                                             cutlass::Tensor4DCoord(pad, pad, pad, pad), cutlass::MatrixCoord(1, 1),
                                             cutlass::MatrixCoord(1, 1), cutlass::Tensor4DCoord(N, H, W, Cout),
                                             cutlass::conv::Mode::kCrossCorrelation, 1);
    using TensorRefA = cutlass::TensorRef<EA, LayoutNHWC>;
    using TensorRefC = cutlass::TensorRef<EC, LayoutNHWC>;
    TensorRefA a((EA*)x, LayoutNHWC::packed({N, H, W, C}));
    TensorRefA b((EA*)w, LayoutNHWC::packed({Cout, R, R, C}));
    TensorRefC c((EC*)resid, LayoutNHWC::packed({N, H, W, Cout}));
    TensorRefC d((EC*)out, LayoutNHWC::packed({N, H, W, Cout}));
    typename Conv::Arguments args(problem, a, b, c, d, {}, cutlass::conv::SplitKMode::kSerial, const_cast<void*>(bias), nullptr, 0,
                                  Cout);
    Conv op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return -300;
    const size_t ws = op.get_workspace_size(args);
    void* wsp = nullptr;
    if (ws && cudaMallocAsync(&wsp, ws, stream) != cudaSuccess) return -301;
    cutlass::Status s = op.initialize(args, wsp, stream);
    if (s == cutlass::Status::kSuccess) s = op(stream);
    if (wsp) cudaFreeAsync(wsp, stream);
    return s == cutlass::Status::kSuccess ? 0 : -302;
}

template <int TBM, int TBN, int TBK, int WM, int WN, int Stages>
struct ConvFprop {
    using ElementA = cutlass::bfloat16_t;
    using ElementOut = cutlass::bfloat16_t;
    using Layout = LayoutNHWC;
    using Epilogue = cutlass::epilogue::thread::LinearCombination<ElementOut, 8, float, float>;
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
        ElementA, Layout, ElementA, Layout, ElementOut, Layout, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, cutlass::gemm::GemmShape<TBM, TBN, TBK>, cutlass::gemm::GemmShape<WM, WN, TBK>,
        cutlass::gemm::GemmShape<16, 8, 16>, Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        Stages, cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kOptimized,
        cutlass::conv::StrideSupport::kUnity>::Kernel;
    using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;

    static int run(const void* x, const void* w, const void* bias, void* out, int N, int H, int W, int C, int Cout,
                   int R, cudaStream_t stream) {
        return run_conv<Conv, ElementA, ElementOut>(x, w, bias, out, N, H, W, C, Cout, R, stream);
    }
};

// The epilogue of a conv whose output joins a residual: bf16(bf16(acc + bias) + residual), the conv's output rounded
// as the plain epilogue rounds it, then the residual added and rounded as gpu_add_gated_bf16 does.
template <int Count, int Scale = 1>
class ConvBiasResidual {
public:
    static bool const kIsSingleSource = true;
    using ElementOutput = cutlass::bfloat16_t;
    using ElementC = ElementOutput;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementVector = ElementOutput;
    static int const kElementsPerAccess = Count;
    static int const kCount = Count;
    using FragmentAccumulator = cutlass::Array<float, Count>;
    using FragmentCompute = cutlass::Array<float, Count>;
    using FragmentC = cutlass::Array<ElementOutput, Count>;
    using FragmentOutput = FragmentC;
    using ElementZ = ElementOutput;
    using ElementT = ElementOutput;
    using FragmentZ = FragmentC;
    using FragmentT = FragmentC;
    static bool const kIsHeavy = false;
    static bool const kStoreZ = true;
    static bool const kStoreT = false;
    struct Params {
        CUTLASS_HOST_DEVICE Params() {}
    };
    CUTLASS_HOST_DEVICE ConvBiasResidual(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}
    CUTLASS_HOST_DEVICE void operator()(FragmentOutput& z, FragmentOutput&, FragmentAccumulator const& ab, FragmentC const& resid,
                                        FragmentCompute const& bias) const {
        cutlass::NumericConverter<ElementOutput, float, cutlass::FloatRoundStyle::round_to_nearest> to_bf16;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Count; ++i) {
            const float conv = float(to_bf16(ab[i] * float(Scale) + bias[i]));
            z[i] = to_bf16(conv + float(resid[i]));
        }
    }
    CUTLASS_HOST_DEVICE void operator()(FragmentOutput&, FragmentOutput&, FragmentAccumulator const&, FragmentCompute const&) const {}
};

template <int TBM, int TBN, int TBK, int WM, int WN, int Stages>
struct ConvFpropResidual {
    using ElementA = cutlass::bfloat16_t;
    using Layout = LayoutNHWC;
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        ElementA, Layout, ElementA, Layout, ElementA, Layout, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TBM, TBN, TBK>, cutlass::gemm::GemmShape<WM, WN, TBK>, cutlass::gemm::GemmShape<16, 8, 16>,
        ConvBiasResidual<8>, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages, cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kUnity>::Kernel;
    using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;

    static int run(const void* x, const void* w, const void* bias, const void* resid, void* out, int N, int H, int W, int C,
                   int Cout, int R, cudaStream_t stream) {
        return run_conv_residual<Conv, ElementA, ElementA>(x, w, bias, resid, out, N, H, W, C, Cout, R, stream);
    }
};

// Below sm_80 the same two convolutions run in fp16, on CUTLASS's two-stage sm_75 kernel: Turing's tensor cores have
// no bf16. Its instruction is 16x8x8 and its tiles two stages deep. x and w are converted from bf16. x is stored divided
// by kConv75Scale and the float32 sums are multiplied by it: fp16 ends at 65504, which SDXL's VAE goes past, and this way
// x reaches 4 million. fp16 holds x exactly down to 2^-10, and below that to within 2^-19. The bias, the
// residual and the output stay bf16 as the kernel's C and D. (CUTLASS has these kernels for cutlass::half_t only, not
// for CUDA's half, which is why the types differ here.)
constexpr int kConv75Scale = 64;

template <int TBM, int TBN, int TBK, int WM, int WN>
struct ConvFprop75 {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
        cutlass::half_t, LayoutNHWC, cutlass::half_t, LayoutNHWC, cutlass::bfloat16_t, LayoutNHWC, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, cutlass::gemm::GemmShape<TBM, TBN, TBK>,
        cutlass::gemm::GemmShape<WM, WN, TBK>, cutlass::gemm::GemmShape<16, 8, 8>,
        cutlass::epilogue::thread::LinearCombination<cutlass::bfloat16_t, 8, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kUnity>::Kernel;
    using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

template <int TBM, int TBN, int TBK, int WM, int WN>
struct ConvFpropResidual75 {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        cutlass::half_t, LayoutNHWC, cutlass::half_t, LayoutNHWC, cutlass::bfloat16_t, LayoutNHWC, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, cutlass::gemm::GemmShape<TBM, TBN, TBK>,
        cutlass::gemm::GemmShape<WM, WN, TBK>, cutlass::gemm::GemmShape<16, 8, 8>, ConvBiasResidual<8, kConv75Scale>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kUnity>::Kernel;
    using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

// The widest tile that divides Cout, as gpu_conv2d picks it
template <bool Residual>
static int conv75(const cutlass::half_t* x, const cutlass::half_t* w, const void* bias, const void* resid, void* out, int N,
                  int H, int W, int C, int Cout, int R, cudaStream_t st) {
    using cutlass::bfloat16_t;
    using cutlass::half_t;
    if (Cout % 128 == 0) {
        if constexpr (Residual) return run_conv_residual<ConvFpropResidual75<128, 128, 32, 64, 64>::Conv, half_t, bfloat16_t>(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
        else return run_conv<ConvFprop75<128, 128, 32, 64, 64>::Conv, half_t, bfloat16_t>(x, w, bias, out, N, H, W, C, Cout, R, st, (float)kConv75Scale);
    } else if (Cout % 64 == 0) {
        if constexpr (Residual) return run_conv_residual<ConvFpropResidual75<128, 64, 32, 64, 32>::Conv, half_t, bfloat16_t>(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
        else return run_conv<ConvFprop75<128, 64, 32, 64, 32>::Conv, half_t, bfloat16_t>(x, w, bias, out, N, H, W, C, Cout, R, st, (float)kConv75Scale);
    }
    if constexpr (Residual) return run_conv_residual<ConvFpropResidual75<64, 32, 32, 32, 32>::Conv, half_t, bfloat16_t>(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
    else return run_conv<ConvFprop75<64, 32, 32, 32, 32>::Conv, half_t, bfloat16_t>(x, w, bias, out, N, H, W, C, Cout, R, st, (float)kConv75Scale);
}

static_assert(sizeof(cutlass::half_t) == sizeof(half), "fp16 is two bytes in both types");

// bf16 times `scale` to fp16, 8 elements a thread where both ends are 16-byte aligned, one otherwise
__global__ void bf16_to_f16_kernel(const __nv_bfloat16* in, half* out, int64_t n, float scale) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    const int64_t end = i + 8 < n ? i + 8 : n;
    if (end == i + 8 && (uintptr_t)(in + i) % 16 == 0 && (uintptr_t)(out + i) % 16 == 0) {
        const uint4 v = *reinterpret_cast<const uint4*>(in + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        __half2 h[4];
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b[j]);
            h[j] = __floats2half2_rn(f.x * scale, f.y * scale);
        }
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(h);
    } else {
        for (int64_t j = i; j < end; ++j) out[j] = __float2half_rn(__bfloat162float(in[j]) * scale);
    }
}

// gpu_conv2d (no resid) and gpu_conv2d_residual below sm_80: x and w as fp16 in scratch, then conv75. The scratch is
// as large as x, so it comes from the engine's allocator, which makes room for it.
static int conv_below_sm80(const void* x, const void* w, const void* bias, const void* resid, void* out, int N, int H, int W,
                           int C, int Cout, int R, cudaStream_t st) {
    const int64_t nx = (int64_t)N * H * W * C, nw = (int64_t)Cout * R * R * C;
    cutlass::half_t* scratch = (cutlass::half_t*)scratch_alloc((nx + nw) * 2, st);
    if (!scratch) return (int)cudaErrorMemoryAllocation;
    bf16_to_f16_kernel<<<(unsigned)((nx + 2047) / 2048), 256, 0, st>>>((const bf16*)x, (half*)scratch, nx, 1.f / kConv75Scale);
    bf16_to_f16_kernel<<<(unsigned)((nw + 2047) / 2048), 256, 0, st>>>((const bf16*)w, (half*)(scratch + nx), nw, 1.f);
    const cudaError_t e = cudaGetLastError();
    int r = (int)e;
    if (e == cudaSuccess) {
        r = resid ? conv75<true>(scratch, scratch + nx, bias, resid, out, N, H, W, C, Cout, R, st)
                  : conv75<false>(scratch, scratch + nx, bias, nullptr, out, N, H, W, C, Cout, R, st);
    }
    scratch_free(scratch, st);
    return r;
}

}  // namespace

ScratchAlloc g_scratch_alloc = nullptr;
ScratchFree g_scratch_free = nullptr;

// Rust's allocator for kernels' scratch (see common.cuh), in place of the driver's stream-ordered one
GPU_API void gpu_set_scratch_allocator(ScratchAlloc alloc, ScratchFree free) {
    g_scratch_alloc = alloc;
    g_scratch_free = free;
}

// x [N,H,W,C], w [Cout,R,R,C], bias [Cout] (nullable), out [N,H,W,Cout]; C and Cout multiples of 8.
GPU_API int gpu_conv2d(const void* x, const void* w, const void* bias, void* out, int N, int H, int W, int C,
                         int Cout, int R, void* stream) {
    if (C % 8 || Cout % 8) return -310;
    cudaStream_t st = (cudaStream_t)stream;
    if (device_cc() < 80) return conv_below_sm80(x, w, bias, nullptr, out, N, H, W, C, Cout, R, st);
    // The widest tile that divides Cout: a partial tile costs a whole one (a 128-wide tile on 192 channels did a
    // third more work). Every shape here reduces over K in the same order, so the output is the same bytes.
    int r;
    if (Cout % 128 == 0) r = ConvFprop<128, 128, 32, 64, 64, 4>::run(x, w, bias, out, N, H, W, C, Cout, R, st);
    else if (Cout % 64 == 0) r = ConvFprop<128, 64, 32, 64, 32, 4>::run(x, w, bias, out, N, H, W, C, Cout, R, st);
    else r = ConvFprop<64, 32, 32, 32, 32, 4>::run(x, w, bias, out, N, H, W, C, Cout, R, st);
    if (r) return r;
    KCHECK();
    return 0;
}

// gpu_conv2d then gpu_add_gated_bf16 of `resid` (no gate) in one pass: out = conv(x) + resid, rounded as those two
// round. bias is required; out must not alias resid or x.
GPU_API int gpu_conv2d_residual(const void* x, const void* w, const void* bias, const void* resid, void* out, int N, int H, int W,
                                  int C, int Cout, int R, void* stream) {
    if (C % 8 || Cout % 8) return -310;
    if (!bias) return -311;
    cudaStream_t st = (cudaStream_t)stream;
    if (device_cc() < 80) return conv_below_sm80(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
    int r;
    if (Cout % 128 == 0) r = ConvFpropResidual<128, 128, 32, 64, 64, 4>::run(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
    else if (Cout % 64 == 0) r = ConvFpropResidual<128, 64, 32, 64, 32, 4>::run(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
    else r = ConvFpropResidual<64, 32, 32, 32, 32, 4>::run(x, w, bias, resid, out, N, H, W, C, Cout, R, st);
    if (r) return r;
    KCHECK();
    return 0;
}
