// The tensor cores' fp16 multiply as sm_75 has it, for the kernels written on it directly.
#pragma once
#include "common.cuh"

// D += A * B on the tensor cores: a 16x8 tile of f32, A 16x8 and B 8x8 in fp16, each a thread's fragments. Turing's
// fp16 multiply is 8 wide (the 16-wide one needs sm_80).
__device__ __forceinline__ void mma1688(float* d, const uint* a, uint b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
#else
    for (int i = 0; i < 4; ++i) d[i] += (float)a[i & 1] * (float)b;
#endif
}
