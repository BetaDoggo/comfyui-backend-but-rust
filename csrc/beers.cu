// Kernels for Beers-CPT (ernie-research's cheers_v2): the q/k/v of its diffusion heads' and vision tower's attention,
// the low head's 2x2 unmerge and the HiGate's mix. Rounding follows the model's own code, which runs in bf16.
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// One attention's q, k and v out of the packed projection `buf` (bf16 [L][(hq + 2 hk) d], strided): each head of q and
// k optionally RMS-normed over its d values (weights qw / kw, f32), then the first `rot` values of rows >= `first` turn
// by a split-half RoPE (pairs (i, i + rot / 2)) from `rope`, and every head is written zero-padded to `dp` values into
// q_out / k_out / v_out ([L][heads][dp]). v_out may be null. The rows are sequences of `period` rows, and `rope`
// ([period - first][rot / 2][2], cos then sin) holds the rows of one from its row `first` on: the rows before have none.
//
// eager = 1 rounds as eager bf16 PyTorch does in the heads (DiTAttention): the norm once, cos and sin to bf16, each
// product and the sum. eager = 0 is the vision tower's apply_rotary_pos_emb_vision, in f32 with one rounding.
// One warp per (row, head); the head goes through shared memory so a lane can read its pair's partner.
// ---------------------------------------------------------------------------------------------
__global__ void beers_qk_kernel(const bf16* buf, int64_t row_stride, int hq, int hk, int d, const float* qw, const float* kw,
                                float eps, const float* rope, int rot, int first, int period, int eager, bf16* q_out, bf16* k_out,
                                bf16* v_out, int dp, int L) {
    __shared__ float sh[8][128];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t warp = (int64_t)blockIdx.x * 8 + w;
    const int heads = hq + 2 * hk;
    if (warp >= (int64_t)L * heads) return;
    const int row = (int)(warp / heads), head = (int)(warp % heads);
    const bf16* src = buf + row * row_stride + (int64_t)head * d;
    bf16* dst;
    if (head < hq) dst = q_out + ((int64_t)row * hq + head) * dp;
    else if (head < hq + hk) dst = k_out + ((int64_t)row * hk + head - hq) * dp;
    else if (v_out) dst = v_out + ((int64_t)row * hk + head - hq - hk) * dp;
    else return;
    float* x = sh[w];
    for (int j = lane; j < d; j += 32) x[j] = __bfloat162float(src[j]);
    __syncwarp();
    const float* nw = head < hq ? qw : head < hq + hk ? kw : nullptr;
    if (nw) {
        float ss = 0.f;
        for (int j = lane; j < d; j += 32) ss += x[j] * x[j];
        const float inv = rsqrtf(warp_sum(ss) / (float)d + eps);
        __syncwarp();
        for (int j = lane; j < d; j += 32) x[j] = rnd<bf16>(nw[j] * (x[j] * inv));
        __syncwarp();
    }
    const int at = row % period;
    const bool turn = rope && head < hq + hk && at >= first;
    const int half_rot = rot / 2;
    for (int j = lane; j < dp; j += 32) {
        float v = j < d ? x[j] : 0.f;
        if (turn && j < rot) {
            const int i = j < half_rot ? j : j - half_rot;
            const float* r = rope + ((int64_t)(at - first) * half_rot + i) * 2;
            float c = r[0], s = r[1];
            // rotate_half: (-x2, x1)
            const float other = j < half_rot ? -x[j + half_rot] : x[j - half_rot];
            if (eager) {
                c = rnd<bf16>(c);
                s = rnd<bf16>(s);
                v = rnd<bf16>(rnd<bf16>(v * c) + rnd<bf16>(other * s));
            } else {
                v = v * c + other * s;
            }
        }
        dst[j] = __float2bfloat16_rn(v);
    }
}

GPU_API int gpu_beers_qk(const void* buf, int64_t row_stride, int hq, int hk, int d, const float* qw, const float* kw, float eps,
                         const float* rope, int rot, int first, int period, int eager, void* q_out, void* k_out, void* v_out, int dp,
                         int L, void* stream) {
    if (d > 128 || dp < d || dp > 128 || rot > d || rot % 2 || period < 1) return -1;
    const int64_t warps = (int64_t)L * (hq + 2 * hk);
    beers_qk_kernel<<<(unsigned)((warps + 7) / 8), 256, 0, (cudaStream_t)stream>>>(
        (const bf16*)buf, row_stride, hq, hk, d, qw, kw, eps, rope, rot, first, period, eager, (bf16*)q_out, (bf16*)k_out, (bf16*)v_out, dp, L);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// The low head's output to full-resolution rows: `in` [b][hc * wc][c * 4], each row (c, p1, p2), becomes `out`
// [b][(2 hc) * (2 wc)][c] in raster order, as `reshape(b, hc, wc, c, 2, 2).permute(0, 1, 4, 2, 5, 3)` does.
// ---------------------------------------------------------------------------------------------
__global__ void beers_unmerge_kernel(const bf16* in, bf16* out, int hc, int wc, int c, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ch = (int)(i % c);
    int64_t r = i / c;
    const int W = 2 * wc, H = 2 * hc;
    const int x = (int)(r % W), y = (int)((r / W) % H);
    const int64_t b = r / ((int64_t)H * W);
    const int64_t src_row = b * hc * wc + (y / 2) * wc + x / 2;
    out[i] = in[src_row * c * 4 + ch * 4 + (y % 2) * 2 + (x % 2)];
}

GPU_API int gpu_beers_unmerge(const void* in, void* out, int b, int hc, int wc, int c, void* stream) {
    const int64_t total = (int64_t)b * 4 * hc * wc * c;
    beers_unmerge_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const bf16*)in, (bf16*)out, hc, wc, c, total);
    KCHECK();
    return 0;
}

// ---------------------------------------------------------------------------------------------
// The end of HiGate.forward: layer_norm(low + gate * hi_info_norm(hi)), bf16 rows of K values, `gate` one value per row
// (gate_fc2's output, `gate_stride` apart). Each LayerNorm rounds once, as nn.LayerNorm does in bf16; the product and the sum round too.
// One block of 256 threads per row.
// ---------------------------------------------------------------------------------------------
__global__ void beers_gate_kernel(const bf16* low, const bf16* hi, const bf16* gate, int gate_stride, const float* w1,
                                  const float* b1, const float* w2, const float* b2, float eps, bf16* out, int K) {
    __shared__ float red[33];
    __shared__ float vals[2048];
    const int64_t m = blockIdx.x;
    const bf16* h = hi + m * K;
    float sum = 0.f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        const float v = __bfloat162float(h[c]);
        vals[c] = v;
        sum += v;
    }
    float mean = block_sum(sum, red) / (float)K;
    float ss = 0.f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) ss += (vals[c] - mean) * (vals[c] - mean);
    float rstd = rsqrtf(block_sum(ss, red) / (float)K + eps);
    const float g = __bfloat162float(gate[m * gate_stride]);
    const bf16* l = low + m * K;
    sum = 0.f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        const float y = rnd<bf16>((vals[c] - mean) * rstd * w1[c] + b1[c]);
        const float s = rnd<bf16>(__bfloat162float(l[c]) + rnd<bf16>(g * y));
        vals[c] = s;
        sum += s;
    }
    mean = block_sum(sum, red) / (float)K;
    ss = 0.f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) ss += (vals[c] - mean) * (vals[c] - mean);
    rstd = rsqrtf(block_sum(ss, red) / (float)K + eps);
    for (int c = threadIdx.x; c < K; c += blockDim.x) out[m * K + c] = __float2bfloat16_rn((vals[c] - mean) * rstd * w2[c] + b2[c]);
}

GPU_API int gpu_beers_gate(const void* low, const void* hi, const void* gate, int gate_stride, const float* w1, const float* b1,
                           const float* w2, const float* b2, float eps, void* out, int rows, int K, void* stream) {
    if (K > 2048) return -1;
    beers_gate_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16*)low, (const bf16*)hi, (const bf16*)gate, gate_stride, w1, b1, w2, b2, eps,
                                                              (bf16*)out, K);
    KCHECK();
    return 0;
}
