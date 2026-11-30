// Text generation: one row at a time through int8 ConvRot weights.
#include "common.cuh"

namespace {

// ---------------------------------------------------------------------------------------------
// out[n] (+)= s[n] * sum_k q[n, k] x[k] for one row x, already rotated (x @ ((q*s) H)^T == (x H) @ (q*s)^T): a warp per
// output, so each weight byte is read once. q and x 16-byte aligned.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) gemv_i8_kernel(const int8_t* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
                                                      float* out, int N, int K, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const int8_t* w = q + (int64_t)n * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(w + k));
        const float4* xp = reinterpret_cast<const float4*>(x + k);
        const unsigned c[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = __ldg(xp + i);
            acc += (float)(int8_t)c[i] * a.x + (float)(int8_t)(c[i] >> 8) * a.y + (float)(int8_t)(c[i] >> 16) * a.z +
                   (float)(int8_t)(c[i] >> 24) * a.w;
        }
    }
    acc = warp_sum(acc) * s[n];
    if (lane == 0) out[n] = accumulate ? out[n] + acc : acc;
}

}  // namespace

GPU_API int gpu_tg_gemv_i8(const int8_t* q, const float* s, const float* x, float* out, int N, int K, int accumulate, void* stream) {
    if (K % 16) return -1;
    gemv_i8_kernel<<<(N + 7) / 8, 256, 0, (cudaStream_t)stream>>>(q, s, x, out, N, K, accumulate);
    KCHECK();
    return 0;
}
