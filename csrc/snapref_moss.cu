// Kernels for SnapRef Moss (src/snapref_moss.rs): the reference keys turned along MOSS Image's f axis, and the read's
// gain per head. Rounding follows the node's PyTorch code, which runs in bf16 with float32 rotations.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// dst = src with the split-half RoPE pairs [pair0, pair0 + npairs) of every head turned by the angles in `cs`
// ([npairs][2], cos then sin, float32). Pair j of a head holds its values j and j + hd / 2. Each new value is rounded
// once from float32 products and their sum, unfused as torch computes a * c - b * s; every other value is copied.
// src and dst are bf16 [rows][heads * hd] with their own row strides.
// ---------------------------------------------------------------------------------------------
__global__ void rope_shift_kernel(const bf16* src, int64_t src_stride, bf16* dst, int64_t dst_stride, int64_t rows, int heads, int hd,
                                  int pair0, int npairs, const float* cs) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int width = heads * hd;
    if (i >= rows * width) return;
    const int64_t row = i / width;
    const int c = (int)(i % width), e = c % hd, half = hd / 2;
    const bf16* s = src + row * src_stride;
    bf16* d = dst + row * dst_stride;
    const int j = e < half ? e : e - half;
    if (j < pair0 || j >= pair0 + npairs) {
        d[c] = s[c];
        return;
    }
    const int base = c - e;
    const float a = __bfloat162float(s[base + j]), b = __bfloat162float(s[base + j + half]);
    const float co = cs[2 * (j - pair0)], si = cs[2 * (j - pair0) + 1];
    const float v = e < half ? __fsub_rn(__fmul_rn(a, co), __fmul_rn(b, si)) : __fadd_rn(__fmul_rn(a, si), __fmul_rn(b, co));
    d[c] = __float2bfloat16_rn(v);
}

GPU_API int gpu_rope_shift_bf16(const void* src, int64_t src_stride, void* dst, int64_t dst_stride, int64_t rows, int heads, int hd,
                                int pair0, int npairs, const float* cs, void* stream) {
    if (hd % 2 || pair0 < 0 || pair0 + npairs > hd / 2) return -1;
    const int64_t total = rows * heads * hd;
    if (total == 0) return 0;
    rope_shift_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)src, src_stride, (bf16*)dst, dst_stride,
        rows, heads, hd, pair0, npairs, cs);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// x = rnd(x * factor[head]), then x = rnd(x * extra) unless extra is 1: bf16 [rows][heads * hd] with a row stride,
// `factor` float32 [heads] already rounded to bf16, as torch multiplies by a bf16 tensor.
// ---------------------------------------------------------------------------------------------
__global__ void scale_heads_kernel(bf16* x, int64_t stride, int64_t rows, int heads, int hd, const float* factor, float extra) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int width = heads * hd;
    if (i >= rows * width) return;
    const int64_t row = i / width;
    const int c = (int)(i % width);
    bf16* p = x + row * stride + c;
    float v = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(*p), factor[c / hd])));
    if (extra != 1.f) v = __bfloat162float(__float2bfloat16_rn(__fmul_rn(v, extra)));
    *p = __float2bfloat16_rn(v);
}

GPU_API int gpu_scale_heads_bf16(void* x, int64_t stride, int64_t rows, int heads, int hd, const float* factor, float extra, void* stream) {
    const int64_t total = rows * heads * hd;
    if (total == 0) return 0;
    scale_heads_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)x, stride, rows, heads, hd, factor, extra);
    KCHECK();
    return 0;
}
