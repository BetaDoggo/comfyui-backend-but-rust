// Shared device helpers for the CUDA backend.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>

typedef __nv_bfloat16 bf16;

#define GPU_API extern "C"

// dtype codes shared with Rust (src/cuda.rs)
enum DType { DT_F32 = 0, DT_F16 = 1, DT_BF16 = 2 };

__device__ __forceinline__ float ldf(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float ldf(const bf16* p, int64_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float ldf(const half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ void stf(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void stf(bf16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }
__device__ __forceinline__ void stf(half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }

// Round a float to the precision of T (emulates PyTorch materializing a T tensor).
template <typename T> __device__ __forceinline__ float rnd(float v);
template <> __device__ __forceinline__ float rnd<float>(float v) { return v; }
template <> __device__ __forceinline__ float rnd<bf16>(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <> __device__ __forceinline__ float rnd<half>(float v) { return __half2float(__float2half_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Block-wide reductions; `red` must hold >= 33 floats of shared memory.
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        t = warp_sum(t);
        if (lane == 0) red[32] = t;
    }
    __syncthreads();
    return red[32];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        // idle slots hold -inf, not 0: a 0 there would floor the max of an all-negative row (a softmax whose scores are
        // all below about -87 then underflows to 0/0)
        float t = lane < nw ? red[lane] : -INFINITY;
        t = warp_max(t);
        if (lane == 0) red[32] = t;
    }
    __syncthreads();
    return red[32];
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.f / (1.f + expf(-x)); }
// tanh that stays accurate near zero, as comfy-kitchen's quantizer computes it
__device__ __forceinline__ float stable_tanh(float x) {
    const float t = expm1f(-2.f * fabsf(x));
    return copysignf(-t / (t + 2.f), x);
}
// MOSS Image's soft-capped gated activation in one float expression
__device__ __forceinline__ float situ_f(float hidden, float gate) {
    return 4.f * stable_tanh(gate / 4.f) / (1.f + expf(-gate)) * (25.f * stable_tanh(hidden / 25.f));
}
__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// situ_f with hardware tanh and fast exponential and division (`--lossy`): about 2^-11 relative error, before int8
__device__ __forceinline__ float situ_fast_f(float hidden, float gate) {
    return __fdividef(4.f * tanh_approx(gate * 0.25f), 1.f + __expf(-gate)) * (25.f * tanh_approx(hidden * 0.04f));
}
__device__ __forceinline__ float gelu_f(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }
__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}

// Row of the regular Hadamard block H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
// dotted with (x0..x3); same left-to-right order as comfy-kitchen so results match bit-for-bit.
__device__ __forceinline__ float h4_row(int d, float x0, float x1, float x2, float x3) {
    switch (d) {
        case 0: return x0 + x1 + x2 - x3;
        case 1: return x0 + x1 - x2 + x3;
        case 2: return x0 - x1 + x2 + x3;
        default: return -x0 + x1 + x2 + x3;
    }
}

// In-place ConvRot rotation (normalized H256 = (1/16) H4^(x4)) of every 256-wide group of a
// shared-memory row of K floats. H256 is symmetric and orthogonal, so it is its own inverse.
__device__ __forceinline__ void fht256_rows_smem(float* row, int K) {
    const int nbf = K >> 2;  // butterflies of 4 per stage
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        const int s = 1 << (2 * stage);
        for (int b = threadIdx.x; b < nbf; b += blockDim.x) {
            const int g = b >> 6, r = b & 63;
            const int i0 = (g << 8) + (r / s) * (s << 2) + (r % s);
            const float x0 = row[i0], x1 = row[i0 + s], x2 = row[i0 + 2 * s], x3 = row[i0 + 3 * s];
            row[i0] = 0.5f * h4_row(0, x0, x1, x2, x3);
            row[i0 + s] = 0.5f * h4_row(1, x0, x1, x2, x3);
            row[i0 + 2 * s] = 0.5f * h4_row(2, x0, x1, x2, x3);
            row[i0 + 3 * s] = 0.5f * h4_row(3, x0, x1, x2, x3);
        }
        __syncthreads();
    }
}

#define KCHECK() do { cudaError_t e__ = cudaGetLastError(); if (e__ != cudaSuccess) return (int)e__; } while (0)

// The current device's compute capability times ten (75 for an RTX 20-series), cached per device; 0 when CUDA can't
// tell. Kernels written for newer GPUs than this one take another path on it.
inline int device_cc() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (!cached[dev]) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
                cached[dev] = major * 10 + minor;
    }
    return cached[dev];
}

// The most shared memory a block can have on the current device, cached per device: 64 KB on an RTX 20-series, more on
// newer GPUs. Asking cudaFuncSetAttribute for more is an error, even when the launch itself needs less.
inline int device_smem_max() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 48 * 1024;
    if (!cached[dev]) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return 48 * 1024;
        cached[dev] = n;
    }
    return cached[dev];
}

// Scratch a kernel needs around a call, from the engine's allocator where Rust has registered one
// (gpu_set_scratch_allocator): its buffers follow the run's VRAM policy, which frees model weights for them. Without
// one, a stream-ordered allocation of the driver's.
typedef void* (*ScratchAlloc)(int64_t bytes, cudaStream_t stream);
typedef void (*ScratchFree)(void* p);
extern ScratchAlloc g_scratch_alloc;
extern ScratchFree g_scratch_free;

// `bytes` on `st`, null when there is no memory
inline void* scratch_alloc(int64_t bytes, cudaStream_t st) {
    if (g_scratch_alloc) return g_scratch_alloc(bytes, st);
    void* p = nullptr;
    return cudaMallocAsync(&p, (size_t)bytes, st) == cudaSuccess ? p : nullptr;
}
inline void scratch_free(void* p, cudaStream_t st) {
    if (!p) return;
    if (g_scratch_free) g_scratch_free(p);
    else cudaFreeAsync(p, st);
}

// Whether this compilation has the kernels written for sm_80 and newer GPUs, whose instructions (bf16 matrix multiply,
// cp.async) Turing lacks: FlashAttention-2 and the units behind HAS_SM80 guards. A device pass has them for its own
// architecture. The host pass names their kernels, which only exist when some device pass of the build compiles them,
// so it goes by the newest architecture build.rs compiles for (CUDA_MAX_ARCH, 75 or 120 for instance): there a unit's
// launchers are its real ones. Without them the launchers refuse (-402).
#ifndef CUDA_MAX_ARCH
#define CUDA_MAX_ARCH 0
#endif
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
#define HAS_SM80 1
#else
#define HAS_SM80 0
#endif
#elif CUDA_MAX_ARCH >= 80
#define HAS_SM80 1
#else
#define HAS_SM80 0
#endif
