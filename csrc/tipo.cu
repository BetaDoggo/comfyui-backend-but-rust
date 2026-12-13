// TIPO v2.1 (KBlueLeaf/TIPO-v2.1-1B-A200M): one token at a time through its fp16 weights, in f32. A layer is six short
// launches: the normed row's q, k and v; QK-norm, RoPE and attention over the cached keys; the output projection added
// to the row; the router; the chosen experts' gate and up rows; their down rows, weighted, added to the row. Layer 0 is
// dense, and runs as an "expert" 2048 wide with no routed ones beside it.
#include "common.cuh"

namespace {

constexpr int kD = 768, kHQ = 12, kHK = 2, kHD = 64, kExperts = 64, kTop = 8, kExpertFF = 384, kMaxFF = 2048;
constexpr float kTheta = 100000.f;

// sum_k w[k] x[k] for one fp16 row of K (a multiple of 8), across a warp. x in shared memory.
__device__ __forceinline__ float row_dot(const half* __restrict__ w, const float* x, int K) {
    const int lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(w + k));
        const half2* h = reinterpret_cast<const half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            acc += f.x * x[k + 2 * i] + f.y * x[k + 2 * i + 1];
        }
    }
    return warp_sum(acc);
}

// x (K floats) into shared memory, RMS-normed by w when w isn't null.
__device__ __forceinline__ void load_row(const float* x, const half* w, float eps, int K, float* xs, float* red) {
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float v = x[k];
        xs[k] = v;
        ss += v * v;
    }
    if (w) {
        const float rstd = rsqrtf(block_sum(ss, red) / (float)K + eps);
        for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = xs[k] * rstd * __half2float(w[k]);
    }
    __syncthreads();
}

// out[n] (+)= W[n, :] . norm(x): a warp per row.
__global__ void __launch_bounds__(256) gemv_kernel(const half* __restrict__ W, const float* x, const half* norm, float eps, float* out, int N,
                                                   int K, int accumulate) {
    __shared__ float xs[kMaxFF];
    __shared__ float red[33];
    load_row(x, norm, eps, K, xs, red);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int n = blockIdx.x * 8 + warp; n < N; n += gridDim.x * 8) {
        const float v = row_dot(W + (int64_t)n * K, xs, K);
        if (lane == 0) out[n] = accumulate ? out[n] + v : v;
    }
}

// One query head per block, 128 threads: QK-norm and RoPE on this token's q and k, its k and v into the cache at pos (each
// of a group's six blocks writes the same values), then softmax(q k^T / 8) v over positions 0 to pos.
__global__ void __launch_bounds__(128) attn_kernel(const float* qkv, const half* qn, const half* kn, float eps, float* keys, float* values,
                                                   int pos, float* out) {
    extern __shared__ float scores[];
    __shared__ float q[kHD], k[kHD], red[33], part[kHD];
    const int h = blockIdx.x, g = h / (kHQ / kHK), t = threadIdx.x, lane = t & 31, warp = t >> 5;
    // threads 0-63 take q's dims, 64-127 k's
    const int dim = t & 63;
    const bool is_q = t < 64;
    const float raw = is_q ? qkv[h * kHD + dim] : qkv[kHQ * kHD + g * kHD + dim];
    const float ss = warp_sum(raw * raw);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    const float sum = is_q ? red[0] + red[1] : red[2] + red[3];
    const float normed = raw * rsqrtf(sum / (float)kHD + eps) * __half2float(is_q ? qn[dim] : kn[dim]);
    (is_q ? q : k)[dim] = normed;
    __syncthreads();
    // rotate_half: dims i and i + 32 turn together by pos * theta^(-2i/64)
    const int i = dim & 31;
    const float inv = 1.f / powf(kTheta, (float)(2 * i) / (float)kHD);
    const float angle = (float)pos * inv;
    const float c = cosf(angle), s = sinf(angle);
    const float* src = is_q ? q : k;
    const float roped = dim < 32 ? src[dim] * c - src[dim + 32] * s : src[dim] * c + src[dim - 32] * s;
    __syncthreads();
    (is_q ? q : k)[dim] = roped;
    float* krow = keys + ((int64_t)pos * kHK + g) * kHD;
    float* vrow = values + ((int64_t)pos * kHK + g) * kHD;
    if (!is_q) {
        krow[dim] = roped;
        vrow[dim] = qkv[kHQ * kHD + kHK * kHD + g * kHD + dim];
    }
    __syncthreads();
    // scores
    const int L = pos + 1;
    float m = -INFINITY;
    for (int j = t; j < L; j += blockDim.x) {
        const float* kr = j == pos ? k : keys + ((int64_t)j * kHK + g) * kHD;
        float a = 0.f;
#pragma unroll 16
        for (int d = 0; d < kHD; ++d) a += q[d] * kr[d];
        a *= 0.125f;
        scores[j] = a;
        m = fmaxf(m, a);
    }
    m = block_max(m, red);
    float total = 0.f;
    for (int j = t; j < L; j += blockDim.x) {
        const float e = expf(scores[j] - m);
        scores[j] = e;
        total += e;
    }
    total = block_sum(total, red);
    // each dim summed by two threads, over the even and the odd positions
    const int half_ = t >> 6;
    float acc = 0.f;
    for (int j = half_; j < L; j += 2) {
        const float v = j == pos ? qkv[kHQ * kHD + kHK * kHD + g * kHD + dim] : values[((int64_t)j * kHK + g) * kHD + dim];
        acc += scores[j] * v;
    }
    if (half_) part[dim] = acc;
    __syncthreads();
    if (!half_) out[h * kHD + dim] = (acc + part[dim]) / total;
}

// post_attention_layernorm into xn, then, where there is a router, its sigmoid scores and the eight experts with the
// highest score plus bias, and their unbiased scores over their sum. 256 threads, one block.
__global__ void __launch_bounds__(256) route_kernel(const float* x, const half* norm, float eps, const half* gate, const half* bias, float* xn,
                                                    int* chosen, float* weights) {
    __shared__ float xs[kD], red[33], score[kExperts];
    load_row(x, norm, eps, kD, xs, red);
    for (int k = threadIdx.x; k < kD; k += blockDim.x) xn[k] = xs[k];
    if (!gate) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = warp; e < kExperts; e += 8) {
        const float v = row_dot(gate + (int64_t)e * kD, xs, kD);
        if (lane == 0) score[e] = 1.f / (1.f + expf(-v));
    }
    __syncthreads();
    if (warp) return;
    float b[2], s[2];
    for (int i = 0; i < 2; ++i) {
        s[i] = score[lane + 32 * i];
        b[i] = s[i] + __half2float(bias[lane + 32 * i]);
    }
    float picked[kTop];
    int which[kTop];
    float sum = 0.f;
    for (int r = 0; r < kTop; ++r) {
        // the greatest biased score left, the lower expert on a tie
        float best = b[0] >= b[1] ? b[0] : b[1];
        int idx = b[0] >= b[1] ? lane : lane + 32;
        for (int o = 16; o; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        which[r] = idx;
        picked[r] = score[idx];
        sum += picked[r];
        if (idx == lane) b[0] = -INFINITY;
        if (idx == lane + 32) b[1] = -INFINITY;
    }
    if (lane < kTop) {
        chosen[lane] = which[lane];
        weights[lane] = picked[lane] / fmaxf(sum, 1e-9f);
    }
}

// silu(gate . xn) * (up . xn) for every row of the chosen experts (384 each) and then of the one always run (shared expert
// or dense MLP, `fw` rows): a warp per row.
__global__ void __launch_bounds__(256) up_kernel(const float* xn, const half* gate, const half* up, const int* chosen, int nchosen,
                                                 const half* fgate, const half* fup, int fw, float* hid) {
    __shared__ float xs[kD];
    for (int k = threadIdx.x; k < kD; k += blockDim.x) xs[k] = xn[k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rows = nchosen * kExpertFF + fw;
    for (int r = blockIdx.x * 8 + warp; r < rows; r += gridDim.x * 8) {
        const half *wg, *wu;
        if (r < nchosen * kExpertFF) {
            const int64_t e = chosen[r / kExpertFF];
            const int64_t at = (e * kExpertFF + r % kExpertFF) * kD;
            wg = gate + at;
            wu = up + at;
        } else {
            const int64_t at = (int64_t)(r - nchosen * kExpertFF) * kD;
            wg = fgate + at;
            wu = fup + at;
        }
        const float a = row_dot(wg, xs, kD), b = row_dot(wu, xs, kD);
        if (lane == 0) hid[r] = a / (1.f + expf(-a)) * b;
    }
}

// x[n] += sum over the chosen experts of weight * (down[n, :] . hid) + the always-run one's down[n, :] . hid.
__global__ void __launch_bounds__(256) down_kernel(const float* hid, const half* down, const int* chosen, const float* weights, int nchosen,
                                                   const half* fdown, int fw, float* x) {
    __shared__ float hs[kTop * kExpertFF + kMaxFF];
    const int rows = nchosen * kExpertFF + fw;
    for (int k = threadIdx.x; k < rows; k += blockDim.x) hs[k] = hid[k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int n = blockIdx.x * 8 + warp; n < kD; n += gridDim.x * 8) {
        float routed = 0.f;
        for (int j = 0; j < nchosen; ++j) {
            const int64_t e = chosen[j];
            routed += weights[j] * row_dot(down + (e * kD + n) * kExpertFF, hs + j * kExpertFF, kExpertFF);
        }
        const float always = row_dot(fdown + (int64_t)n * fw, hs + nchosen * kExpertFF, fw);
        if (lane == 0) x[n] += routed + always;
    }
}

__global__ void embed_kernel(const half* table, int id, float* x) {
    for (int k = threadIdx.x; k < kD; k += blockDim.x) x[k] = __half2float(table[(int64_t)id * kD + k]);
}

}  // namespace

GPU_API int gpu_tipo_embed(const half* table, int id, float* x, void* stream) {
    embed_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(table, id, x);
    KCHECK();
    return 0;
}

// out[n] (+)= W[n, :] . x, x RMS-normed by norm first unless it is null. K a multiple of 8, at most 2048.
GPU_API int gpu_tipo_gemv(const half* W, const float* x, const half* norm, float eps, float* out, int N, int K, int accumulate, void* stream) {
    if (K % 8 || K > kMaxFF) return -1;
    const int blocks = (N + 7) / 8 < 1024 ? (N + 7) / 8 : 1024;
    gemv_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(W, x, norm, eps, out, N, K, accumulate);
    KCHECK();
    return 0;
}

// qkv holds this token's q (768), k (128) and v (128); keys and values are [cap, 2, 64]; out gets the 768 attended values.
GPU_API int gpu_tipo_attn(const float* qkv, const half* qn, const half* kn, float eps, float* keys, float* values, int pos, float* out, void* stream) {
    const size_t smem = (size_t)(pos + 1) * sizeof(float);
    if (smem > 48 * 1024) return -1;
    attn_kernel<<<kHQ, 128, smem, (cudaStream_t)stream>>>(qkv, qn, kn, eps, keys, values, pos, out);
    KCHECK();
    return 0;
}

// gate and bias null: only the norm.
GPU_API int gpu_tipo_route(const float* x, const half* norm, float eps, const half* gate, const half* bias, float* xn, int* chosen, float* weights,
                           void* stream) {
    route_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(x, norm, eps, gate, bias, xn, chosen, weights);
    KCHECK();
    return 0;
}

// The feed-forward half of a layer: nchosen (0 or 8) routed experts and one always run, fw (384 or 2048) wide, added to x.
GPU_API int gpu_tipo_ffn(const float* xn, const half* gate, const half* up, const half* down, const int* chosen, const float* weights, int nchosen,
                         const half* fgate, const half* fup, const half* fdown, int fw, float* hid, float* x, void* stream) {
    if (nchosen < 0 || nchosen > kTop || fw % 8 || fw > kMaxFF) return -1;
    const int rows = nchosen * kExpertFF + fw;
    up_kernel<<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>(xn, gate, up, chosen, nchosen, fgate, fup, fw, hid);
    KCHECK();
    down_kernel<<<kD / 8, 256, 0, (cudaStream_t)stream>>>(hid, down, chosen, weights, nchosen, fdown, fw, x);
    KCHECK();
    return 0;
}
