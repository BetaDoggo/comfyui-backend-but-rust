// Kernels for Refrain (src/refrain.rs): the reader that decides, per image token and attention head, how much of a
// repeated block's self-attention comes from the reference pictures. Rounding follows the node's PyTorch code: the
// logits are summed in float32, everything it multiplies into the attention output is bf16.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// out[h] = sum_j time[h][j] * mods[j] + role[h * roles + slot]: the part of the reader's logits every token shares.
// time float32 [heads][n], mods bf16 [n], role float32 [heads][roles]. One block per head.
// ---------------------------------------------------------------------------------------------
__global__ void refrain_reader_bias_kernel(const float* time, const bf16* mods, const float* role, int roles, int slot, int n, float* out) {
    __shared__ float red[33];
    const int h = blockIdx.x;
    float a = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) a += time[(int64_t)h * n + j] * __bfloat162float(mods[j]);
    a = block_sum(a, red);
    if (threadIdx.x == 0) out[h] = a + role[h * roles + slot];
}

GPU_API int gpu_refrain_reader_bias(const float* time, const void* mods, const float* role, int roles, int slot, int heads, int n,
                                    float* out, void* stream) {
    if (slot < 0 || slot >= roles) return -1;
    refrain_reader_bias_kernel<<<heads, 256, 0, (cudaStream_t)stream>>>(time, (const bf16*)mods, role, roles, slot, n, out);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// joint = joint + a * (joint - alone), a = tanh((logits[row][head] + bias[head]) / 2): the attention over the image's
// and the references' keys, moved away from (or, below 0, towards) the one over the image's keys alone. a = 0 leaves
// it as it is. joint and alone bf16 [rows][heads * hd], logits bf16 [rows][heads], bias float32 [heads].
// ---------------------------------------------------------------------------------------------
__global__ void refrain_read_kernel(bf16* joint, const bf16* alone, const bf16* logits, const float* bias, int64_t total, int heads, int hd) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int width = heads * hd;
    const int64_t row = i / width;
    const int h = (int)(i % width) / hd;
    const float a = __bfloat162float(__float2bfloat16_rn(tanhf((__bfloat162float(logits[row * heads + h]) + bias[h]) * 0.5f)));
    const float j = __bfloat162float(joint[i]);
    const float d = __bfloat162float(__float2bfloat16_rn(j - __bfloat162float(alone[i])));
    joint[i] = __float2bfloat16_rn(j + __bfloat162float(__float2bfloat16_rn(a * d)));
}

GPU_API int gpu_refrain_read(void* joint, const void* alone, const void* logits, const float* bias, int64_t rows, int heads, int hd,
                             void* stream) {
    const int64_t total = rows * heads * hd;
    if (total == 0) return 0;
    refrain_read_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((bf16*)joint, (const bf16*)alone,
        (const bf16*)logits, bias, total, heads, hd);
    KCHECK();
    return 0;
}
