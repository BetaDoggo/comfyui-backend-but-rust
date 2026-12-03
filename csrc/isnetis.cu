// Kernels for isnetis (src/isnetis.rs), the anime segmentation model SnapRef Moss masks its pictures with: ONNX
// Runtime's Conv, MaxPool and Resize on float32 NHWC maps of one image.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// Zero-padded im2col of an NHWC map for a K x K convolution with a stride and a dilation: out[(oy - y0) * OW + ox]
// [(ky * K + kx) * C + c] for output rows y0 .. y0 + rows.
// ---------------------------------------------------------------------------------------------
__global__ void im2col_nhwc_kernel(const float* in, int H, int W, int C, int K, int stride, int pad, int dil, int OW, int y0, int rows,
                                   float* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kc = (int64_t)K * K * C;
    if (i >= (int64_t)rows * OW * kc) return;
    const int64_t p = i / kc;
    const int r = (int)(i % kc);
    const int c = r % C, kk = r / C, kx = kk % K, ky = kk / K;
    const int ox = (int)(p % OW), oy = y0 + (int)(p / OW);
    const int y = oy * stride - pad + ky * dil, x = ox * stride - pad + kx * dil;
    out[i] = (y >= 0 && y < H && x >= 0 && x < W) ? in[((int64_t)y * W + x) * C + c] : 0.f;
}

GPU_API int gpu_im2col_nhwc(const float* in, int H, int W, int C, int K, int stride, int pad, int dil, int OW, int y0, int rows, float* out,
                            void* stream) {
    const int64_t total = (int64_t)rows * OW * K * K * C;
    if (total == 0) return 0;
    im2col_nhwc_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, H, W, C, K, stride, pad, dil, OW, y0, rows, out);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// 2 x 2 max pooling with stride 2 and ceil_mode: OH = ceil(H / 2), windows past the edge take their pixels inside.
// ---------------------------------------------------------------------------------------------
__global__ void maxpool2_kernel(const float* in, int H, int W, int C, float* out, int OH, int OW) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)OH * OW * C) return;
    const int c = (int)(i % C);
    const int64_t p = i / C;
    const int ox = (int)(p % OW), oy = (int)(p / OW);
    float m = -INFINITY;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const int y = 2 * oy + dy, x = 2 * ox + dx;
            if (y < H && x < W) m = fmaxf(m, in[((int64_t)y * W + x) * C + c]);
        }
    out[i] = m;
}

GPU_API int gpu_maxpool2_nhwc(const float* in, int H, int W, int C, float* out, void* stream) {
    const int OH = (H + 1) / 2, OW = (W + 1) / 2;
    const int64_t total = (int64_t)OH * OW * C;
    if (total == 0) return 0;
    maxpool2_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, H, W, C, out, OH, OW);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Bilinear resize with pytorch_half_pixel coordinates (align_corners false, no antialiasing), as ONNX Runtime's Resize:
// x_in = (x + 0.5) * W / OW - 0.5 (0 when OW is 1), clamped at 0, the right neighbour clamped at the edge, and the four
// pixels weighted as ONNX Runtime sums them.
// ---------------------------------------------------------------------------------------------
__global__ void resize_hp_kernel(const float* in, int H, int W, int C, float* out, int OH, int OW) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)OH * OW * C) return;
    const int c = (int)(i % C);
    const int64_t p = i / C;
    const int ox = (int)(p % OW), oy = (int)(p / OW);
    const float sy = (float)OH / (float)H, sx = (float)OW / (float)W;
    float fy = OH > 1 ? ((float)oy + 0.5f) / sy - 0.5f : 0.f;
    float fx = OW > 1 ? ((float)ox + 0.5f) / sx - 0.5f : 0.f;
    fy = fminf(fmaxf(fy, 0.f), (float)(H - 1));
    fx = fminf(fmaxf(fx, 0.f), (float)(W - 1));
    const int y1 = (int)fy, x1 = (int)fx;
    const int y2 = min(y1 + 1, H - 1), x2 = min(x1 + 1, W - 1);
    const float dy1 = fabsf(fy - (float)y1), dy2 = fabsf(fy - (float)y2);
    const float dx1 = fabsf(fx - (float)x1), dx2 = fabsf(fx - (float)x2);
    // ORT: when both neighbours are the same pixel its weights are 0.5 each
    const float wy1 = y1 == y2 ? 0.5f : dy2, wy2 = y1 == y2 ? 0.5f : dy1;
    const float wx1 = x1 == x2 ? 0.5f : dx2, wx2 = x1 == x2 ? 0.5f : dx1;
    const float a = in[((int64_t)y1 * W + x1) * C + c], b = in[((int64_t)y1 * W + x2) * C + c];
    const float d = in[((int64_t)y2 * W + x1) * C + c], e = in[((int64_t)y2 * W + x2) * C + c];
    out[i] = wx1 * wy1 * a + wx2 * wy1 * b + wx1 * wy2 * d + wx2 * wy2 * e;
}

GPU_API int gpu_resize_hp_nhwc(const float* in, int H, int W, int C, float* out, int OH, int OW, void* stream) {
    const int64_t total = (int64_t)OH * OW * C;
    if (total == 0) return 0;
    resize_hp_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(in, H, W, C, out, OH, OW);
    KCHECK();
    return 0;
}
