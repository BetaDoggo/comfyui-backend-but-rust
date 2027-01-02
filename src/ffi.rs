//! Declarations of the C ABI exported by csrc/*.cu, plus checked wrappers.
#![allow(clippy::too_many_arguments)]

use crate::cuda::Stream;
use anyhow::{bail, Result};
use std::ffi::c_void;

pub type P = *const c_void;
pub type PM = *mut c_void;

pub const DT_F32: i32 = 0;
pub const DT_F16: i32 = 1;
pub const DT_BF16: i32 = 2;

pub const PRO_PLAIN: i32 = 0;
pub const PRO_RMS: i32 = 1;
pub const PRO_GATE: i32 = 2;
pub const PRO_SWIGLU: i32 = 3;
pub const PRO_LAYERNORM: i32 = 4;
pub const PRO_SILU: i32 = 5;
pub const PRO_GELU: i32 = 6;
pub const PRO_ADALN: i32 = 7;
pub const PRO_SITU: i32 = 8;
pub const PRO_LN_MOD: i32 = 9;
pub const PRO_LN_AFFINE: i32 = 10;
pub const PRO_GELU_TANH: i32 = 11;
pub const PRO_LN_AFFINE_SILU: i32 = 12;
/// `PRO_SITU` with hardware tanh and fast exponentials, `gpu_quant_rows` only (`--lossy`)
pub const PRO_SITU_FAST: i32 = 13;

extern "C" {
    pub fn gpu_blas_init(workspace: usize) -> i32;
    /// Large bf16 `gpu_gemm`s with `transb` in fp16 from now on (`--fp16-shortcuts`); -402 on a GPU it isn't for
    pub fn gpu_set_fp16_shortcuts(on: i32) -> i32;
    pub fn gpu_fp16_shortcuts_enabled() -> i32;
    pub fn gpu_gemm(a: P, lda: i64, b: P, ldb: i64, d: PM, ldd: i64, bias: P, m: i64, n: i64, k: i64, transb: i32,
        in_dt: i32, out_dt: i32, alpha: f32, beta: f32, s: PM) -> i32;
    pub fn gpu_rotate_rows_f32(prologue: i32, x: P, x_stride: i64, up_offset: i64, norm_w: P, eps: f32, out: PM,
        m: i32, k: i32, s: PM) -> i32;
    /// f32 [m,k] times an int8 [n,k] weight expanded to f32 in column tiles, plus beta times the output.
    pub fn gpu_dequant_gemm(x: P, w: P, scales: P, d: PM, m: i64, n: i64, k: i64, beta: f32, s: PM) -> i32;
    pub fn gpu_dequant_i8(q: P, s_: P, out: PM, n: i64, k: i64, s: PM) -> i32;
    pub fn gpu_int8_gemm(a: P, w: P, xs: P, ws: P, bias: P, d: PM, m: i64, n: i64, k: i64, out_dt: i32, s: PM) -> i32;
    pub fn gpu_int8_gemm_residual(a: P, w: P, xs: P, ws: P, bias: P, rscale: P, resid: P, d: PM, m: i64, n: i64,
        k: i64, out_dt: i32, s: PM) -> i32;
    pub fn gpu_conv2d(x: P, w: P, bias: P, out: PM, n: i32, h: i32, w_: i32, c: i32, cout: i32, r: i32, s: PM) -> i32;
    /// `gpu_conv2d` with `resid` added to its output (rounded as `gpu_add_gated_bf16` rounds); `out` aliases neither input.
    pub fn gpu_conv2d_residual(x: P, w: P, bias: P, resid: P, out: PM, n: i32, h: i32, w_: i32, c: i32, cout: i32, r: i32, s: PM) -> i32;
    pub fn gpu_flash_attn(q: P, k: P, v: P, o: PM, lse: PM, b: i32, sq: i32, sk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, variant: i32, s: PM) -> i32;
    /// `gpu_flash_attn` for heads `d` wide, 128, 64 or 256.
    pub fn gpu_flash_attn_d(q: P, k: P, v: P, o: PM, lse: PM, b: i32, sq: i32, sk: i32, h: i32, hk: i32, d: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, variant: i32, s: PM) -> i32;

    // block-sparse attention (csrc/sparse_attn.cu over comfy-kitchen's Sol-Attn)
    pub fn gpu_sol_attn_workspace(t: i32, h: i32, n_tok: i32) -> i64;
    pub fn gpu_sol_topk_workspace(t: i32, h: i32) -> i64;
    pub fn gpu_sol_topk_threshold(q: P, k: P, rs: i64, hs: i64, t: i32, h: i32, kk: i32, scale: f32, s0: i32, s1: i32,
        thr: PM, scratch: PM, s: PM) -> i32;
    pub fn gpu_sol_attn(q: P, k: P, v: P, out: PM, ws: PM, t: i32, h: i32, rs: i64, hs: i64, tau: f32, scale: f32, thr: P,
        s0: i32, s1: i32, q0: i32, q1: i32, n_tok: i32, s: PM) -> i32;
    // Sol³ sparse attention (csrc/sol3_attn.cu)
    pub fn gpu_sol3_workspace(t: i32, h: i32, hc: i32, int8: i32) -> i64;
    pub fn gpu_sol3_route_offsets(t: i32, h: i32, hc: i32, int8: i32, out: *mut i64) -> i32;
    pub fn gpu_sol3_attn(q: P, k: P, v: P, out: PM, ws: PM, t: i32, h: i32, hc: i32, rs: i64, hs: i64, ors: i64, prefix: i32,
        int8: i32, s: PM) -> i32;
    // Spark-H3 sparse attention (csrc/spark_attn.cu over the vendored Sol-Attn kernels with Spark-H3's patch)
    pub fn gpu_spark_aux_bytes(t: i32, h: i32) -> i64;
    pub fn gpu_spark_reblock_bytes(video: i32, hc: i32) -> i64;
    /// `level_at` is host memory, `n_levels + 1` entries; `samples` and `levels` are device memory.
    pub fn gpu_spark_reblock(q: P, k: P, rs: i64, hs: i64, video_start: i32, video: i32, h0: i32, hc: i32, samples: *const i32,
        n: i32, levels: *const i32, level_at: *const i32, n_levels: i32, eps: f32, scratch: PM, perm: *mut i32, s: PM) -> i32;
    pub fn gpu_spark_attn(q: P, k: P, v: P, out: PM, ws: PM, aux: PM, t: i32, h: i32, rs: i64, hs: i64, video_start: i32,
        video: i32, topk: i32, perm: *const i32, reweight: i32, s: PM) -> i32;

    /// 1 when this build (CUDA_ARCH 120 or 121) and GPU run `gpu_fp4_attn`.
    pub fn gpu_fp4_attn_supported() -> i32;
    pub fn gpu_fp4_gemm_supported() -> i32;
    /// d [m, n] (row stride ldd, bf16) = bf16(A . W^T * xs[m] * ws[n] + bias[n]) from NVFP4 A [m, k] and W [n, k] with
    /// their e4m3 block scales sfa and sfw (from `gpu_quant_rows_fp4`); with rscale, d = resid + rscale[n] * that, as
    /// `gpu_int8_gemm_residual`. n and k multiples of 128.
    pub fn gpu_fp4_gemm(a: P, sfa: P, xs: P, w: P, sfw: P, ws: P, bias: P, rscale: P, resid: P, d: PM, ldd: i64, m: i64,
        n: i64, k: i64, s: PM) -> i32;
    /// `gpu_quant_rows` (PLAIN, LAYERNORM or GELU on bf16; PLAIN on f32) writing NVFP4 for `gpu_fp4_gemm`: q [m, k/2],
    /// its block scales sf [k/128][sf_rows][8], scales [m]. `gpu_fp4_gemm` reads m rounded up to 128 rows of sf.
    pub fn gpu_quant_rows_fp4(dtype: i32, prologue: i32, x: P, x_stride: i64, norm_w: P, eps: f32, mod_scale: P,
        mod_shift: P, q: PM, sf: PM, scales: PM, m: i32, k: i32, sf_rows: i32, rotate: i32, s: PM) -> i32;
    /// `gpu_quant_rows_fp4` of plain bf16 rows each divided by `smooth` (bf16 [k]) column by column, unrotated: the
    /// activations of an SVDQuant NVFP4 linear. A null `sf` writes them as rotated int8 [m, k], for `gpu_h3_fp4_int8`.
    pub fn gpu_quant_rows_fp4_smooth(x: P, x_stride: i64, smooth: P, q: PM, sf: PM, scales: PM, m: i32, k: i32, sf_rows: i32, s: PM) -> i32;
    /// H3 AdaLN or SwiGLU, writing both the unsmoothed bf16 rows and their smoothed FP4 representation, or with a null
    /// `sf` the smoothed rows in rotated int8.
    pub fn gpu_h3_quant(pro: i32, x: P, scale: P, shift: P, eps: f32, smooth: P, activation: PM, q: PM, sf: PM, scales: PM,
        m: i32, k: i32, sf_rows: i32, s: PM) -> i32;
    /// H3 block-scaled FP4 product via tiled fp16 inputs and f32 accumulation.
    pub fn gpu_h3_fp4_f16(a: P, sfa: P, xs: P, w: P, sfw: P, ws: P, d: PM, ldd: i32, m: i32, n: i32, k: i32,
        scratch: PM, bytes: usize, s: PM) -> i32;
    /// The same product on sm_75 with rotated int8 rows, the weight and its bf16 low-rank pairs (up [n, 32] and down
    /// [32, k], and unless null rank 64 likewise, both for unsmoothed inputs) converted together to rotated int8 in
    /// `scratch`. Finds the int8 rows' scales [n] first unless `known`. -402 on other GPUs.
    pub fn gpu_h3_fp4_int8(a: P, xs: P, w: P, sfw: P, ws: P, smooth: P, up: P, down: P, adapter: P, adapter_down: P, scales: PM,
        known: i32, d: PM, m: i32, n: i32, k: i32, scratch: PM, bytes: usize, s: PM) -> i32;
    /// FP4 GEMM with bf16 corrections. mid holds [m,32] followed by [m,64] when adapter is non-null.
    /// up and adapter hold [n,32] and [n,64] respectively. Output is contiguous [m,n].
    pub fn gpu_h3_fp4_gemm(a: P, sfa: P, xs: P, w: P, sfw: P, ws: P, mid: P, up: P, adapter: P, d: PM,
        m: i32, n: i32, k: i32, s: PM) -> i32;
    pub fn gpu_fp4_attn_workspace(b: i32, h: i32, hk: i32, lq: i32, lk: i32) -> i64;
    /// `gpu_int8_attn` in NVFP4 (q, k, P and v), on sm_120a's FP4 tensor cores: a test option. bf16, head dim 128, rows
    /// and heads on 16 bytes.
    pub fn gpu_fp4_attn(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, s: PM) -> i32;
    /// `gpu_fp4_attn` with q and k taken through `gpu_qk_norm_rope(qw, kw, eps, rope, rope_mode 2)` in its quantizers;
    /// q and k in memory are left as they are. A null qw, kw or rope skips that part.
    pub fn gpu_fp4_attn_norm_rope(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, qw: P, kw: P, eps: f32, rope: P, s: PM) -> i32;
    pub fn gpu_int8_attn_workspace(b: i32, h: i32, hk: i32, lq: i32, lk: i32) -> i64;
    pub fn gpu_int8_attn(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, s: PM) -> i32;
    /// `gpu_int8_attn` with q and k taken through `gpu_qk_norm_rope` inside the quantizer, bit-identical to running it
    /// first. q and k in memory are left as they are. bf16, head dim 128.
    pub fn gpu_int8_attn_norm_rope(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, qw: P, kw: P, eps: f32, rope: P, rope_mode: i32, s: PM) -> i32;
    /// `gpu_int8_attn` over `lk` keys plus `sink` more whose keys and values are zero, counted in the denominator only
    /// (`--lossy`). A non-null `qw` normalizes q first, as `gpu_int8_attn_norm_rope` with a null `kw`.
    pub fn gpu_int8_attn_sink(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, sink: f32, qw: P, eps: f32, s: PM) -> i32;
    /// Contiguous bf16 Anima activations to int8 ConvRot, including optional LayerNorm or GELU.
    pub fn gpu_anima_quant(pro: i32, x: P, scale: P, shift: P, eps: f32, q: PM, scales: PM, rows: i32, width: i32, s: PM) -> i32;
    pub fn gpu_quant_rows(dtype: i32, prologue: i32, x: P, x_stride: i64, g: P, g_stride: i64, up_offset: i64,
        norm_w: P, eps: f32, mod_scale: P, mod_shift: P, q: PM, scales: PM, m: i32, k: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_prologue_rows(dtype: i32, prologue: i32, x: P, x_stride: i64, g: P, g_stride: i64, up_offset: i64,
        norm_w: P, eps: f32, mod_scale: P, mod_shift: P, out: PM, out_stride: i64, m: i32, k: i32, s: PM) -> i32;
    pub fn gpu_qk_norm_rope(dtype: i32, head_dim: i32, buf: PM, row_stride: i64, q_off: i32, k_off: i32, hq: i32,
        hk: i32, qw: P, kw: P, eps: f32, rope: P, rope_mode: i32, l: i32, s: PM) -> i32;
    /// The extremes of q and k over `l` more rows, into `ext` (int [2 h][128][2]), which `start` clears first.
    pub fn gpu_qk_extremes(buf: P, row_stride: i64, q_off: i32, k_off: i32, h: i32, qw: P, kw: P, eps: f32, rope: P, l: i32, ext: PM, start: i32,
        s: PM) -> i32;
    /// `gpu_qk_norm_rope` in bf16 and `rope_mode` 1 that keeps what attention needs of channels that spike, by `ext`.
    pub fn gpu_qk_norm_rope_spikes(buf: PM, row_stride: i64, q_off: i32, k_off: i32, h: i32, qw: P, kw: P, eps: f32, rope: P, l: i32, ext: P,
        scale: f32, s: PM) -> i32;
    pub fn gpu_attn_small(dtype: i32, q: P, q_stride: i64, k: P, v: P, kv_stride: i64, hq: i32, hk: i32, d: i32,
        lq: i32, lk: i32, out: PM, out_stride: i64, scale: f32, causal: i32, s: PM) -> i32;
    /// `gpu_attn_small` through its one-block-per-row kernel at any length, to check the tiled one
    pub fn gpu_attn_small_ref(dtype: i32, q: P, q_stride: i64, k: P, v: P, kv_stride: i64, hq: i32, hk: i32, d: i32,
        lq: i32, lk: i32, out: PM, out_stride: i64, scale: f32, causal: i32, s: PM) -> i32;
    /// `out[n] (+)= s[n] * q[n, ..] . x` for one row `x`, already rotated (csrc/textgen.cu).
    pub fn gpu_tg_gemv_i8(q: P, s_: P, x: P, out: PM, n: i32, k: i32, accumulate: i32, s: PM) -> i32;
    /// Whether the device and the model's widths suit `gpu_tg_token`.
    pub fn gpu_tg_can_token(d: i32, ff: i32) -> i32;
    /// A whole token's forward pass in one launch; `token` is a `textgen::Token`, read before this returns.
    pub fn gpu_tg_token(token: P, s: PM) -> i32;
    /// `rows` tokens (1 to 4) through `gpu_tg_token`'s pass at once, each row's scores as that kernel gives them.
    pub fn gpu_tg_rows(token: P, rows: i32, s: PM) -> i32;
    /// The same for Qwen3.5's layers; `token` is a `qwen35gen::Token`.
    pub fn gpu_tg35_token(token: P, s: PM) -> i32;
    // TIPO v2.1, one token at a time (csrc/tipo.cu)
    pub fn gpu_tipo_embed(table: P, id: i32, x: PM, s: PM) -> i32;
    /// `out[n] (+)= W[n, :] . x`, `x` RMS-normed by `norm` first unless it is null.
    pub fn gpu_tipo_gemv(w: P, x: P, norm: P, eps: f32, out: PM, n: i32, k: i32, accumulate: i32, s: PM) -> i32;
    pub fn gpu_tipo_attn(qkv: P, qn: P, kn: P, eps: f32, keys: PM, values: PM, pos: i32, out: PM, s: PM) -> i32;
    /// The norm into `xn`, then the router's choice, unless `gate` is null.
    pub fn gpu_tipo_route(x: P, norm: P, eps: f32, gate: P, bias: P, xn: PM, chosen: PM, weights: PM, s: PM) -> i32;
    pub fn gpu_tipo_ffn(xn: P, gate: P, up: P, down: P, chosen: P, weights: P, nchosen: i32, fgate: P, fup: P, fdown: P, fw: i32, hid: PM,
        x: PM, s: PM) -> i32;
    /// Attention of a few query rows over cached keys, `offset` as `gpu_attn_small`'s `causal`. Heads 128 wide
    /// (csrc/nemotron.cu).
    pub fn gpu_nm_attn_rows(q: P, q_stride: i64, k: P, v: P, kv_stride: i64, hq: i32, hk: i32, d: i32, lq: i32, lk: i32, out: PM,
        out_stride: i64, scale: f32, offset: i32, s: PM) -> i32;
    pub fn gpu_embed_dequant(q: P, s_: P, out: PM, m: i32, k: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_gelu_tanh_bf16(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_add_gated_bf16(x: PM, x_stride: i64, y: P, y_stride: i64, gate: P, rows: i32, cols: i32, s: PM) -> i32;
    pub fn gpu_add_vec_bf16(out: PM, a: P, b: P, b_is_f32: i32, n: i32, s: PM) -> i32;
    /// `gpu_add_vec_bf16` with bf16 `b` over `rows` rows of `a` into rows of `out`, strides in elements
    pub fn gpu_add_vec_rows_bf16(out: PM, out_stride: i64, a: P, a_stride: i64, b: P, rows: i32, n: i32, s: PM) -> i32;
    pub fn gpu_steer_record(x: P, rows: i32, cols: i32, sum: PM, norm: PM, s: PM) -> i32;
    pub fn gpu_steer_add(x: PM, rows: i32, cols: i32, dir: P, amount: f32, preserve: i32, s: PM) -> i32;
    pub fn gpu_zero_f32(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_colstats(x: P, rows: i32, cols: i32, stats: PM, s: PM) -> i32;
    pub fn gpu_adain(x: PM, rows: i32, cols: i32, tstats: P, trows: f32, rstats: P, rrows: f32, lambda: f32, s: PM) -> i32;
    pub fn gpu_steer_axpy(x: PM, xs: i64, a: P, b: P, ys: i64, rows: i32, cols: i32, alpha: f32, s: PM) -> i32;
    pub fn gpu_f32_to_bf16(inp: P, out: PM, n: i64, s: PM) -> i32;
    pub fn gpu_bf16_to_f32(inp: P, out: PM, n: i64, s: PM) -> i32;
    /// float8_e4m3fn bytes times `scale`, to f32.
    pub fn gpu_e4m3_to_f32(inp: P, out: PM, n: i64, scale: f32, s: PM) -> i32;
    /// f32 rows of stride `rs` holding h heads of d -> bf16 [n, h, dp], zero past d (flash attention at a head size it
    /// has no kernel for)
    pub fn gpu_pad_heads_bf16(inp: P, rs: i64, out: PM, n: i64, h: i32, d: i32, dp: i32, s: PM) -> i32;
    /// The inverse of `gpu_pad_heads_bf16`: bf16 [n, h, dp] -> the first d of each head as f32 rows of stride `rs`
    pub fn gpu_unpad_heads_bf16(inp: P, out: PM, rs: i64, n: i64, h: i32, d: i32, dp: i32, s: PM) -> i32;
    pub fn gpu_randn_threads() -> i32;
    pub fn gpu_lincomb(out: PM, n: i64, nx: i32, x: *const P, c: *const f32, s: PM) -> i32;
    pub fn gpu_unpatch_denoised(tok: P, tok_stride: i64, lat: P, den: PM, c: i32, h: i32, w: i32, p: i32, sigma: f32,
        s: PM) -> i32;
    pub fn gpu_layer_project(x: P, w: P, out: PM, l: i32, nl: i32, d: i32, s: PM) -> i32;
    pub fn gpu_patchify(lat: P, tok: PM, c: i32, h: i32, w: i32, p: i32, s: PM) -> i32;
    pub fn gpu_unpatch_euler(tok: P, tok_stride: i64, lat: PM, c: i32, h: i32, w: i32, p: i32, sigma: f32,
        sigma_next: f32, denoised: PM, s: PM) -> i32;
    pub fn gpu_vae_latent_in(lat: P, mean: P, std: P, out: PM, c: i32, hw: i32, s: PM) -> i32;
    pub fn gpu_l2norm_silu(x: P, out: PM, gamma: P, p: i64, c: i32, silu: i32, s: PM) -> i32;
    pub fn gpu_upsample2x(x: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    pub fn gpu_softmax_rows(s_: P, p: PM, rows: i32, n: i32, scale: f32, s: PM) -> i32;
    pub fn gpu_to_rgb8(x: P, cstride: i32, out: PM, p: i64, s: PM) -> i32;
    pub fn gpu_adaln_weight(w: P, sc: P, out: PM, n: i32, s: PM) -> i32;
    pub fn gpu_delta_conv(x: P, w: P, out: PM, l: i32, c: i32, s: PM) -> i32;
    /// One row of `gpu_delta_conv` after the three in `hist`, which move up by one.
    pub fn gpu_delta_conv_step(x: P, hist: PM, w: P, out: PM, c: i32, s: PM) -> i32;
    /// `state` (null for none) gets the recurrent state, which starts from it with `resume` and from zero otherwise.
    pub fn gpu_delta_rule(mix: PM, a: P, b: P, dt: P, alog: P, out: PM, l: i32, hv: i32, hk: i32, d: i32, state: PM, resume: i32,
        s: PM) -> i32;
    pub fn gpu_mul_silu(x: PM, z: P, n: i64, s: PM) -> i32;
    pub fn gpu_rope_rows(x: PM, stride: i64, rope: P, l: i32, h: i32, d: i32, s: PM) -> i32;
    pub fn gpu_gelu_f32(x: PM, n: i64, approximate: i32, s: PM) -> i32;
    pub fn gpu_take_odd(x: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    pub fn gpu_partial_rope(x: PM, stride: i64, w: P, eps: f32, rope: P, l: i32, h: i32, d: i32, pairs: i32, s: PM) -> i32;
    pub fn gpu_flux2_latent_in(lat: P, mean: P, std: P, out: PM, c: i32, h: i32, w: i32, s: PM) -> i32;
    pub fn gpu_convrot_dequant(dtype: i32, q: P, s_: P, out: PM, n: i64, k: i32, s: PM) -> i32;
    pub fn gpu_convrot_requant(dtype: i32, x: P, q: PM, s_: PM, n: i64, k: i32, seed: u64, s: PM) -> i32;
    /// SenseNova's q/k: two 64-wide RMS norms per 128-wide head, then RoPE over 64, 32 and 32 values from `rope`
    /// ([l][64][(cos, sin)]). In place, bf16 or f32.
    pub fn gpu_sn_qk(dtype: i32, buf: PM, row_stride: i64, q_off: i32, k_off: i32, hq: i32, hk: i32, qn: P, qn_hw: P, kn: P, kn_hw: P,
        eps: f32, rope: P, l: i32, s: PM) -> i32;
    /// Beers-CPT's q, k and v (csrc/beers.cu): per-head RMS norms, a split-half RoPE over the first `rot` values of
    /// each `period`-row sequence's rows from `first` on, heads zero-padded to `dp`.
    pub fn gpu_beers_qk(buf: P, row_stride: i64, hq: i32, hk: i32, d: i32, qw: P, kw: P, eps: f32, rope: P, rot: i32, first: i32, period: i32,
        eager: i32, q_out: PM, k_out: PM, v_out: PM, dp: i32, l: i32, s: PM) -> i32;
    pub fn gpu_beers_unmerge(inp: P, out: PM, b: i32, hc: i32, wc: i32, c: i32, s: PM) -> i32;
    pub fn gpu_beers_gate(low: P, hi: P, gate: P, gate_stride: i32, w1: P, b1: P, w2: P, b2: P, eps: f32, out: PM, rows: i32, k: i32, s: PM) -> i32;
    pub fn gpu_sn_gelu_rope2d(x: PM, gh: i32, gw: i32, c: i32, freqs: P, s: PM) -> i32;
    pub fn gpu_sn_space_to_depth2(x: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    pub fn gpu_sn_pixel_shuffle(inp: P, out: PM, h: i32, w: i32, c: i32, r: i32, s: PM) -> i32;
    pub fn gpu_sn_gelu(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_sn_denoise(y: P, x: P, den: PM, h: i32, w: i32, sigma: f32, denom: f32, s: PM) -> i32;
    pub fn gpu_lora_add(dtype: i32, w: PM, d: P, scale: f32, n: i64, s: PM) -> i32;
    pub fn gpu_w6_decode(q: P, s_rel: P, out: PM, n: i64, k: i32, g: i32, s: PM) -> i32;
    pub fn gpu_h3_qk_rope(x: PM, qw: P, kw: P, eps: f32, rope: P, rows: i32, s: PM) -> i32;
    pub fn gpu_h3_gated(x: PM, y: P, gates: P, sel: P, rows: i32, cols: i32, s: PM) -> i32;
    pub fn gpu_add_gated_rows_bf16(x: PM, y: P, gates: P, sel: P, rows: i32, cols: i32, s: PM) -> i32;
    /// `gpu_int8_attn_d` at head dim 64 over `b` windows of the rows `idx[b][lk]` of q, k and v, without a gather; with a
    /// rope table, q first goes through `gpu_rope_bf16` (no weight) in the quantizer. Bit-identical to the separate passes.
    pub fn gpu_int8_attn64_indexed(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, rs: i64, hs: i64, idx: P, rope: P, pairs: i32, eps: f32, scale: f32, s: PM) -> i32;
    /// `gpu_quant_rows` with `PRO_PLAIN` of the bf16 rows `x[idx[m]]`
    pub fn gpu_quant_rows_indexed(x: P, x_stride: i64, idx: P, q: PM, scales: PM, m: i32, k: i32, s: PM) -> i32;
    pub fn gpu_dwd_unpatch(out: P, h: i32, w: i32, bf: i32, clip: PM, frames: i32, f0: i32, mean: *const f32, sd: *const f32, s: PM) -> i32;
    pub fn gpu_int8_attn_f16(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, d: i32, q_bs: i64, q_rs: i64,
        q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64, o_hs: i64, scale: f32, s: PM) -> i32;
    // TripoSplat / Idol (csrc/triposplat.cu)
    pub fn gpu_ts_add_f16(x: PM, x_stride: i64, y: P, y_stride: i64, gate: P, rows: i64, cols: i32, s: PM) -> i32;
    pub fn gpu_ts_repo_qk(buf: PM, row_stride: i64, k_off: i32, delta: P, delta_stride: i64, freqs: P, qw: P, kw: P, eps: f32, l: i32,
        h: i32, do_k: i32, s: PM) -> i32;
    pub fn gpu_ts_silu_mul_f16(x: P, x_stride: i64, out: PM, out_stride: i64, rows: i64, cols: i32, s: PM) -> i32;
    pub fn gpu_int8_attn_workspace_d(b: i32, h: i32, hk: i32, lq: i32, lk: i32, d: i32) -> i64;
    pub fn gpu_int8_attn_d(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, d: i32, q_bs: i64, q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64,
        v_hs: i64, o_bs: i64, o_rs: i64, o_hs: i64, scale: f32, s: PM) -> i32;
    pub fn gpu_w6_requant(w: P, q: PM, s_rel: PM, s_channel: PM, n: i64, k: i32, seed: u64, s: PM) -> i32;
    pub fn gpu_h3_edit_gemm(x: P, w: P, scales: P, scale2: f32, pre: P, out: PM, m: i32, n: i32, k: i32, ldd: i32, beta: f32, s: PM) -> i32;
    pub fn gpu_h3_image_gemm(x: P, w: P, scales: P, scale2: P, out: PM, scratch: PM, m: i32, n: i32, k: i32, ldd: i32, s: PM) -> i32;
    pub fn gpu_h3_image_dequant(q: P, scales: P, scale2: P, out: PM, n: i32, k: i32, s: PM) -> i32;
    pub fn gpu_nvfp4_dequant(q: P, scales: P, scale2: f32, pre: P, out: PM, n: i64, k: i32, s: PM) -> i32;
    pub fn gpu_nvfp4_gemm(a: P, lda: i64, m: i32, k: i32, q: *const P, sc: *const P, pre: *const P, scale2: *const f32, n: *const i32, count: i32, out: PM, ldd: i64,
        beta: f32, ws: PM, ws_bytes: i64, s: PM) -> i32;
    pub fn gpu_rope_bf16(x: PM, stride: i64, hs: i64, w: P, eps: f32, rope: P, l: i32, h: i32, d: i32, pairs: i32, s: PM) -> i32;
    pub fn gpu_conv1d(x: P, w: P, bias: P, out: PM, b: i32, ci: i32, co: i32, t: i32, k: i32, stride: i32, dil: i32, pad: i32, s: PM) -> i32;
    pub fn gpu_snake(x: PM, alpha: P, b: i32, c: i32, t: i32, s: PM) -> i32;
    pub fn gpu_conv_t1d(x: P, w: P, bias: P, out: PM, b: i32, ci: i32, co: i32, t: i32, k: i32, u: i32, pad: i32, s: PM) -> i32;
    pub fn gpu_aa_snake(x: PM, alpha: P, beta: P, up: P, down: P, tmp: PM, b: i32, c: i32, t: i32, s: PM) -> i32;
    pub fn gpu_group_norm(x: P, out: PM, w: P, b: P, stats: PM, p: i64, c: i32, groups: i32, eps: f32, silu: i32, s: PM) -> i32;
    pub fn gpu_h3_im2col3(inp: P, h: i32, w: i32, c: i32, stride: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_h3_im2col3t(inp: P, h: i32, w: i32, c: i32, stride: i32, tstride: i32, to: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_h3_group_norm_f16(x: P, out: PM, w: P, b: P, p: i64, c: i32, g: i32, eps: f32, silu: i32, scratch: PM, s: PM) -> i32;

    // MAGI-2 (csrc/magi2.cu)
    pub fn gpu_magi2_w4_decode(q: P, rel: P, book: P, out: PM, n: i64, k: i64, s: PM) -> i32;
    /// `joined` trellis-coded weights [n, k] side by side as int8 [n, joined * k], and its rows' scales.
    pub fn gpu_magi2_trellis_decode(q: P, rel: P, row_scale: P, book: P, peak: f32, triplets: i32, out: PM, scales: PM, n: i64, k: i32, joined: i32,
        s: PM) -> i32;
    pub fn gpu_magi2_rms_f32(x: P, out: PM, rows: i32, k: i32, s: PM) -> i32;
    /// Turns the 24 logits of each row into its mixing weights in place, and mixes the branch's input with them.
    pub fn gpu_magi2_mhc_in(streams: P, logits: PM, out: PM, rows: i64, c: i32, s: PM) -> i32;
    pub fn gpu_magi2_mhc_out(streams: PM, weights: P, y: P, rows: i64, c: i32, s: PM) -> i32;
    pub fn gpu_magi2_qk(x: PM, stride: i64, qw: P, kw: P, rope: P, rows: i32, hq: i32, hk: i32, s: PM) -> i32;
    pub fn gpu_magi2_sink_gate(x: PM, lse: P, sinks: P, gate: P, rows: i64, heads: i32, s: PM) -> i32;
    pub fn gpu_magi2_swiglu7(x: P, mul: P, mul_stride: i32, out: PM, rows: i64, groups: i32, f: i32, s: PM) -> i32;
    pub fn gpu_magi2_route(x: P, stride: i64, w: P, bias: P, out: PM, rows: i32, k: i32, experts: i32, s: PM) -> i32;
    pub fn gpu_magi2_head_sum(part: P, sum: PM, out: PM, stride: i64, rows: i64, k: i32, first: i32, last: i32, s: PM) -> i32;
    pub fn gpu_magi2_add3(a: PM, b: P, c: P, n: i64, s: PM) -> i32;
    pub fn gpu_magi2_im2col(dt: i32, inp: P, frames: i32, h: i32, w: i32, c: i32, kt: i32, ks: i32, up: i32, to: i32, y0: i32, rows: i32, out: PM,
        s: PM) -> i32;
    pub fn gpu_magi2_pixel_norm(dt: i32, inp: P, out: PM, pixels: i64, c: i32, eps: f32, act: i32, s: PM) -> i32;
    pub fn gpu_magi2_add(dt: i32, x: PM, y: P, n: i64, s: PM) -> i32;
    pub fn gpu_magi2_snake(x: P, out: PM, alpha: P, beta: P, c: i32, t: i32, s: PM) -> i32;

    // LTX 2.5 (csrc/ltx.cu)
    /// Norm over each `span` and split-half RoPE of bf16 q or k rows, in place.
    pub fn gpu_ltx_qk(x: PM, stride: i64, w: P, eps: f32, freqs: P, pos: P, rows: i32, spans: i32, span: i32, d: i32, pad: i32, axes: i32, period: i32,
        round: i32, s: PM) -> i32;
    pub fn gpu_ltx_gate(x: PM, logits: P, rows: i64, heads: i32, d: i32, s: PM) -> i32;
    pub fn gpu_ltx_mod(x: P, scale: P, shift: P, out: PM, rows: i64, d: i32, s: PM) -> i32;
    pub fn gpu_nvfp4_int8(q: P, sf: P, scale2: f32, out: PM, scales: PM, n: i32, k: i32, s: PM) -> i32;
    pub fn gpu_ltx_gelu_mul(gate: P, up: P, out: PM, n: i64, s: PM) -> i32;
    pub fn gpu_ltx_add_scaled(x: PM, y: P, scale: f32, n: i64, s: PM) -> i32;
    pub fn gpu_ltx_pixel_norm(dt: i32, inp: P, out: PM, pixels: i64, c: i32, eps: f32, s: PM) -> i32;
    pub fn gpu_ltx_im2col3(dt: i32, f0: P, f1: P, f2: P, h: i32, w: i32, c: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_ltx_im2col_causal(dt: i32, inp: P, h: i32, w: i32, c: i32, up: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_ltx_unfold(dt: i32, inp: P, out: PM, h: i32, w: i32, c: i32, pt: i32, ps: i32, t: i32, s: PM) -> i32;
    pub fn gpu_ltx_fold(dt: i32, y0: P, y1: P, x0: P, x1: P, out: PM, h: i32, w: i32, cy: i32, cx: i32, pt: i32, ps: i32, s: PM) -> i32;

    // Trellis 2 / Pixal3D (csrc/trellis.cu and the LayerNorm prologues of kernels.cu)
    pub fn gpu_quant_rows_b(dtype: i32, prologue: i32, x: P, x_stride: i64, norm_w: P, norm_b: P, eps: f32, mod_scale: P,
        mod_shift: P, q: PM, scales: PM, m: i32, k: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_prologue_rows_b(dtype: i32, prologue: i32, x: P, x_stride: i64, norm_w: P, norm_b: P, eps: f32, mod_scale: P,
        mod_shift: P, out: PM, out_stride: i64, m: i32, k: i32, s: PM) -> i32;
    pub fn gpu_qk_rms_heads(buf: PM, row_stride: i64, q_off: i32, k_off: i32, hq: i32, hk: i32, qw: P, kw: P, eps: f32, rope: P,
        l: i32, s: PM) -> i32;
    pub fn gpu_voxel_hash(coords: P, n: i32, x: i32, y: i32, z: i32, keys: PM, vals: PM, cap: i32, s: PM) -> i32;
    pub fn gpu_voxel_neighbors(coords: P, n: i32, x: i32, y: i32, z: i32, keys: P, vals: P, cap: i32, out: PM, s: PM) -> i32;
    pub fn gpu_voxel_lookup(q: P, n: i32, x: i32, y: i32, z: i32, keys: P, vals: P, cap: i32, out: PM, s: PM) -> i32;
    pub fn gpu_sparse_gather(x: P, c: i32, nbr: P, r0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_gather_rows(x: P, bytes: i64, idx: P, n: i32, out: PM, s: PM) -> i32;
    pub fn gpu_scatter_rows(x: P, bytes: i64, idx: P, n: i32, out: PM, s: PM) -> i32;
    pub fn gpu_skip_add_f16(h: PM, skip: P, m: i64, cs: i32, rep: i32, s: PM) -> i32;
    pub fn gpu_add_f16(x: PM, y: P, n: i64, s: PM) -> i32;
    pub fn gpu_pixel_shuffle3d_f16(inp: P, out: PM, r: i32, c: i32, s: PM) -> i32;
    pub fn gpu_cast(in_dt: i32, out_dt: i32, inp: P, out: PM, n: i64, s: PM) -> i32;
    pub fn gpu_softmax_f32(x: PM, rows: i32, n: i32, scale: f32, s: PM) -> i32;
    pub fn gpu_scaled_add_f32(x: PM, y: P, sc: P, rows: i64, cols: i32, s: PM) -> i32;
    pub fn gpu_im2col3_reflect(inp: P, h: i32, w: i32, c: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_round_f16(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_group_norm_nhwc_f32(x: PM, p: i64, c: i32, g: i32, w: P, b: P, eps: f32, silu: i32, scratch: PM, s: PM) -> i32;
    pub fn gpu_avg_pool_nhwc_f32(inp: P, h: i32, w: i32, c: i32, f: i32, out: PM, s: PM) -> i32;
    pub fn gpu_naf_rope(x: PM, h: i32, w: i32, c: i32, periods: P, s: PM) -> i32;
    pub fn gpu_naf_attn(q: P, k: P, v: P, out: PM, hh: i32, ww: i32, h: i32, w: i32, dv: i32, s: PM) -> i32;
    pub fn gpu_grid_sample_bf16(map_dt: i32, map: P, h: i32, w: i32, c: i32, uv: P, n: i32, out: PM, out_stride: i64, col0: i32,
        s: PM) -> i32;

    // BiRefNet (csrc/birefnet.cu)
    pub fn gpu_im2col_zero(inp: P, h: i32, w: i32, c: i32, k: i32, pad: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_patchify_nhwc(inp: P, h: i32, w: i32, c: i32, p: i32, out: PM, s: PM) -> i32;
    pub fn gpu_deform_im2col(inp: P, om: P, h: i32, w: i32, c: i32, k: i32, pad: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_window_gather(x: P, h: i32, w: i32, c: i32, hp: i32, wp: i32, shift: i32, out: PM, s: PM) -> i32;
    pub fn gpu_window_scatter_add(x: PM, win_rows: P, h: i32, w: i32, c: i32, hp: i32, wp: i32, shift: i32, s: PM) -> i32;
    pub fn gpu_window_attn(qkv: P, table: P, out: PM, nw: i32, c: i32, heads: i32, hp: i32, wp: i32, shift: i32, s: PM) -> i32;
    pub fn gpu_patch_merge(x: P, h: i32, w: i32, c: i32, out: PM, s: PM) -> i32;
    pub fn gpu_split_patches(x: P, hf: i32, c: i32, p: i32, out: PM, s: PM) -> i32;
    pub fn gpu_resize_bilinear_ac(inp: P, h: i32, w: i32, c: i32, out: PM, ldo: i64, oh: i32, ow: i32, s: PM) -> i32;
    pub fn gpu_act_rows(x: PM, ld: i64, c: i32, rows: i64, mode: i32, s: PM) -> i32;
    pub fn gpu_mul_rows(x: PM, sc: P, c: i32, rows: i64, s: PM) -> i32;
    pub fn gpu_add_f32(x: PM, y: P, n: i64, s: PM) -> i32;
    pub fn gpu_bcast_rows(v: P, c: i32, out: PM, ld: i64, rows: i64, s: PM) -> i32;

    // Qwen Image 2.1 (csrc/qwen21.cu)
    pub fn gpu_dup_up(x: P, out: PM, h: i32, w: i32, cin: i32, cout: i32, ft: i32, s: PM) -> i32;
    pub fn gpu_avg_down(x: P, out: PM, h: i32, w: i32, cin: i32, cout: i32, ft: i32, fs: i32, s: PM) -> i32;
    pub fn gpu_to_rgba8(x: P, cstride: i32, out: PM, p: i64, s: PM) -> i32;
    pub fn gpu_attn_prefix(q: P, q_stride: i64, k: P, v: P, kv_stride: i64, h: i32, lq: i32, offset: i32, out: PM, out_stride: i64,
        scale: f32, s: PM) -> i32;
    pub fn gpu_tanh_bf16(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_scale_bf16(x: PM, n: i64, scale: f32, s: PM) -> i32;
    pub fn gpu_attn_merge(groups: *const MergeGroups, n: i32, out: PM, b: i32, sq: i32, h: i32, d: i32, s: PM) -> i32;
    // SnapRef Moss (csrc/snapref_moss.cu)
    /// `dst` = `src` with the split-half RoPE pairs `pair0..pair0 + npairs` of every head turned by `cs` ([npairs][(cos, sin)]).
    pub fn gpu_rope_shift_bf16(src: P, src_stride: i64, dst: PM, dst_stride: i64, rows: i64, heads: i32, hd: i32, pair0: i32, npairs: i32,
        cs: P, s: PM) -> i32;
    /// `x = rnd(x * factor[head])`, then `x = rnd(x * extra)` unless `extra` is 1 (`factor` f32 on the device).
    pub fn gpu_scale_heads_bf16(x: PM, stride: i64, rows: i64, heads: i32, hd: i32, factor: P, extra: f32, s: PM) -> i32;
    // Refrain (csrc/refrain.cu)
    /// `out[h] = time[h] . mods + role[h][slot]`: `time` f32 [heads][n], `mods` bf16 [n], `role` f32 [heads][roles].
    pub fn gpu_refrain_reader_bias(time: P, mods: P, role: P, roles: i32, slot: i32, heads: i32, n: i32, out: PM, s: PM) -> i32;
    /// `joint += tanh((logits[row][head] + bias[head]) / 2) * (joint - alone)`: bf16 [rows][heads * hd], `logits` bf16
    /// [rows][heads], `bias` f32 [heads].
    pub fn gpu_refrain_read(joint: PM, alone: P, logits: P, bias: P, rows: i64, heads: i32, hd: i32, s: PM) -> i32;
    pub fn gpu_im2col_nhwc(x: P, h: i32, w: i32, c: i32, k: i32, stride: i32, pad: i32, dil: i32, ow: i32, y0: i32, rows: i32,
        out: PM, s: PM) -> i32;
    pub fn gpu_maxpool2_nhwc(x: P, h: i32, w: i32, c: i32, out: PM, s: PM) -> i32;
    pub fn gpu_resize_hp_nhwc(x: P, h: i32, w: i32, c: i32, out: PM, oh: i32, ow: i32, s: PM) -> i32;
    /// Krea 2's attention token weights: `x[rows[r] * stride + c] *= factors[r]` in bf16 (`rows` i32, `factors` f32).
    pub fn gpu_scale_rows_bf16(x: PM, stride: i64, rows: P, factors: P, n: i32, cols: i32, s: PM) -> i32;
    /// `gpu_int8_attn` with `bias` (f32 [lk], every image's) added to each key's logits.
    pub fn gpu_int8_attn_key_bias_workspace(b: i32, h: i32, hk: i32, lq: i32, lk: i32) -> i64;
    pub fn gpu_int8_attn_key_bias(q: P, k: P, v: P, o: PM, ws: PM, b: i32, lq: i32, lk: i32, h: i32, hk: i32, q_bs: i64,
        q_rs: i64, q_hs: i64, k_bs: i64, k_rs: i64, k_hs: i64, v_bs: i64, v_rs: i64, v_hs: i64, o_bs: i64, o_rs: i64,
        o_hs: i64, scale: f32, bias: P, s: PM) -> i32;

    // SeedVR2 (csrc/seedvr.cu)
    pub fn gpu_seedvr_patch_in(x: P, cond: P, tok: PM, h: i32, w: i32, ld: i32, s: PM) -> i32;
    pub fn gpu_seedvr_unwindow(x: P, c: i32, src: P, offs: P, rows: i32, out: PM, s: PM) -> i32;
    pub fn gpu_seedvr_stack3(a: P, b: P, c: P, out: PM, px: i64, ch: i32, s: PM) -> i32;
    pub fn gpu_pixel_shuffle2_bf16(x: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;

    // RelayVSR (csrc/relayvsr.cu)
    /// Sliding-window attention, see [`WinArgs`]; `dtype` bf16 or f16, heads `hd` 64 or 128 wide.
    pub fn gpu_win_attn(dtype: i32, hd: i32, args: *const WinArgs, scale: f32, s: PM) -> i32;
    pub fn gpu_relay_rms(dtype: i32, x: P, x_rs: i64, out: PM, out_rs: i64, w: P, add: P, eps: f32, rows: i64, k: i32, groups: i32, s: PM) -> i32;
    pub fn gpu_relay_rope(dtype: i32, x: P, x_rs: i64, out: PM, out_rs: i64, heads: i32, hd: i32, rows: i64, h: i32, w: i32, tt: P, th: P, tw: P,
        pt: i32, ph: i32, s: PM) -> i32;
    pub fn gpu_relay_kv_quant(src: P, src_rs: i64, q: PM, sc: PM, rows: i64, heads: i32, s: PM) -> i32;
    pub fn gpu_relay_kv_dequant(q: P, sc: P, dst: PM, dst_rs: i64, rows: i64, heads: i32, s: PM) -> i32;
    pub fn gpu_relay_lq_unshuffle(src: P, h: i32, w: i32, c: i32, hp: i32, wp: i32, up: i32, r: i32, out: PM, s: PM) -> i32;
    pub fn gpu_relay_im2col3(dtype: i32, inp: P, h: i32, w: i32, c: i32, stride: i32, out: PM, ld: i32, s: PM) -> i32;
    pub fn gpu_relay_silu(dtype: i32, x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_relay_patchify(lat: P, c: i32, f: i32, f0: i32, nf: i32, lh: i32, lw: i32, out: PM, s: PM) -> i32;
    pub fn gpu_relay_embed_add(pe: P, lq: P, out: PM, n: i64, s: PM) -> i32;
    pub fn gpu_relay_unpatch_denoise(tok: P, ld: i32, x: P, den: PM, c: i32, f: i32, f0: i32, nf: i32, lh: i32, lw: i32, sigma: f32, s: PM) -> i32;
    pub fn gpu_relay_plane_rows(dtype: i32, lat: P, c: i32, f: i32, plane: i32, h: i32, w: i32, out: PM, s: PM) -> i32;
    pub fn gpu_relay_lr_frame(dtype: i32, src: P, h: i32, w: i32, c: i32, hp: i32, wp: i32, out_f: PM, out_t: PM, s: PM) -> i32;
    pub fn gpu_relay_flash_out(dtype: i32, res: P, lr: P, hp: i32, wp: i32, up: i32, detail: f32, out: PM, oh: i32, ow: i32, lw: i32, s: PM) -> i32;

    // SD 1.x and SDXL (csrc/sd.cu): fp16 UNet, float32 CLIP
    pub fn gpu_conv2d_f16(x: P, w: P, bias: P, out: PM, n: i32, h: i32, w_: i32, c: i32, cout: i32, r: i32, stride: i32, s: PM) -> i32;
    /// `gpu_conv2d_f16` at stride 1 with `resid` added as `gpu_sd_add` adds it; `out` aliases neither input.
    pub fn gpu_conv2d_f16_residual(x: P, w: P, bias: P, resid: P, out: PM, n: i32, h: i32, w_: i32, c: i32, cout: i32, r: i32, s: PM) -> i32;
    /// `add` (nullable, [n, c]) is added to `x` first, rounded to fp16; `sums` holds 16 * n * g + 16 bytes.
    pub fn gpu_sd_group_norm(x: P, add: P, out: PM, w: P, b: P, sums: PM, n: i32, p: i64, c: i32, g: i32, eps: f32, silu: i32, s: PM)
        -> i32;
    pub fn gpu_sd_layer_norm(dtype: i32, x: P, x_stride: i64, out: PM, out_stride: i64, w: P, b: P, m: i32, k: i32, eps: f32, s: PM) -> i32;
    pub fn gpu_sd_geglu(inp: P, out: PM, m: i64, i: i32, s: PM) -> i32;
    pub fn gpu_rrdb_activate(x: PM, skip: P, n: i64, s: PM) -> i32;
    pub fn gpu_sd_add(x: PM, y: P, n: i64, s: PM) -> i32;
    pub fn gpu_sd_upsample(x: P, out: PM, n: i32, h: i32, w: i32, oh: i32, ow: i32, c: i32, s: PM) -> i32;
    pub fn gpu_sd_add_emb(x: PM, emb: P, n: i32, p: i64, c: i32, s: PM) -> i32;
    pub fn gpu_sd_silu(x: PM, n: i64, s: PM) -> i32;
    pub fn gpu_sd_clip_act(x: PM, n: i64, mode: i32, s: PM) -> i32;
    pub fn gpu_sd_clip_embed(tok: P, pos: P, ids: P, out: PM, l: i32, d: i32, s: PM) -> i32;
    pub fn gpu_sd_unet_in(lat: P, out: PM, n: i32, c: i32, hw: i64, cs: i32, sigmas: P, s: PM) -> i32;
    pub fn gpu_sd_unet_out(y: P, x: P, out: PM, n: i32, c: i32, hw: i64, cs: i32, sigmas: P, v: i32, s: PM) -> i32;
    pub fn gpu_sd_pad_heads(src: P, stride: i64, dst: PM, l: i64, h: i32, d: i32, dp: i32, s: PM) -> i32;
    pub fn gpu_sd_unpad_heads(src: P, dst: PM, l: i64, h: i32, d: i32, dp: i32, s: PM) -> i32;
    pub fn gpu_sd_softmax(scores: P, p: PM, rows: i32, n: i32, scale: f32, s: PM) -> i32;
    pub fn gpu_sd_vae_in(lat: P, out: PM, c: i32, hw: i64, cs: i32, scale: f32, s: PM) -> i32;
    pub fn gpu_sd_quant_rows(x: P, x_stride: i64, q: PM, scales: PM, m: i32, k: i32, rotate: i32, s: PM) -> i32;
    /// `gpu_sd_quant_rows` of what `gpu_sd_layer_norm`, `gpu_sd_geglu`, `gpu_sd_unpad_heads` or `gpu_sd_group_norm` (without SiLU)
    /// would write, without writing it
    pub fn gpu_sd_ln_quant_rows(x: P, x_stride: i64, w: P, b: P, eps: f32, q: PM, scales: PM, m: i32, k: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_sd_geglu_quant_rows(inp: P, q: PM, scales: PM, m: i32, i: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_sd_unpad_quant_rows(src: P, q: PM, scales: PM, m: i32, h: i32, d: i32, dp: i32, rotate: i32, s: PM) -> i32;
    pub fn gpu_sd_group_norm_quant_rows(x: P, w: P, b: P, sums: PM, n: i32, p: i64, c: i32, g: i32, eps: f32, q: PM, scales: PM, rotate: i32,
        s: PM) -> i32;

    // Steppe and AyVAE (csrc/steppe.cu)
    pub fn gpu_steppe_window_attn(qkv: P, out: PM, qw: P, kw: P, bias: P, eps: f32, h: i32, w: i32, heads: i32, hh: i32, y0: i32,
        shifted: i32, s: PM) -> i32;
    pub fn gpu_steppe_ln(x: P, out: PM, w: P, b: P, ms: P, sh: P, eps: f32, hh: i32, ww: i32, d: i32, y0: i32, h: i32, shift: i32,
        mode: i32, s: PM) -> i32;
    pub fn gpu_steppe_add_band(x: PM, y: P, gate: P, hh: i32, ww: i32, d: i32, y0: i32, h: i32, shift: i32, s: PM) -> i32;
    pub fn gpu_steppe_dwconv3(x: P, w: P, b: P, out: PM, hin: i32, ww: i32, c: i32, top: i32, h: i32, act: i32, s: PM) -> i32;
    pub fn gpu_ayvae_mid_attn(qkv: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    pub fn gpu_ayvae_norm(x: P, out: PM, w: P, b: P, cy: P, cb: P, h: i32, ww: i32, c: i32, cell: i32, one: i32, silu: i32, s: PM) -> i32;
    pub fn gpu_ayvae_down(conv: P, x: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    pub fn gpu_ayvae_place(x: P, out: PM, h: i32, w: i32, c: i32, hp: i32, wp: i32, shift: i32, s: PM) -> i32;
    pub fn gpu_ayvae_add_placed(x: PM, y: P, h: i32, w: i32, c: i32, wp: i32, shift: i32, gain: f32, s: PM) -> i32;
}

/// Key planes one query plane of [`gpu_win_attn`] attends, at most.
pub const WIN_PLANES: usize = 4;

/// [`gpu_win_attn`]'s arguments (`WinArgs` in csrc/relayvsr.cu). Query plane `t` attends key plane `t + tk - tq` and the
/// `tw - 1` before it, each at `kb + p * k_ps` with one window (`n == 0`), or the `n` planes given, each with its own
/// window and strides, for one query plane. Strides are in elements; `scale_log2` is filled in by the launcher.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WinArgs {
    pub q: P,
    pub o: PM,
    pub q_rs: i64,
    pub q_ps: i64,
    pub o_rs: i64,
    pub o_ps: i64,
    pub k: [P; WIN_PLANES],
    pub v: [P; WIN_PLANES],
    pub krs: [i64; WIN_PLANES],
    pub vrs: [i64; WIN_PLANES],
    pub wh: [i32; WIN_PLANES],
    pub ww: [i32; WIN_PLANES],
    pub n: i32,
    pub kb: P,
    pub vb: P,
    pub k_ps: i64,
    pub v_ps: i64,
    pub uwh: i32,
    pub uww: i32,
    pub tk: i32,
    pub tq: i32,
    pub tw: i32,
    pub k_rs: i64,
    pub v_rs: i64,
    pub h: i32,
    pub w: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub clamp: i32,
    pub scale_log2: f32,
}

impl WinArgs {
    /// No planes yet, for a `h` x `w` grid.
    pub fn new(q: P, q_rs: i64, o: PM, o_rs: i64, h: usize, w: usize, heads: usize, kv_heads: usize, clamp: bool) -> Self {
        WinArgs {
            q, o, q_rs, q_ps: 0, o_rs, o_ps: 0,
            k: [null(); WIN_PLANES], v: [null(); WIN_PLANES], krs: [0; WIN_PLANES], vrs: [0; WIN_PLANES], wh: [0; WIN_PLANES], ww: [0; WIN_PLANES], n: 0,
            kb: null(), vb: null(), k_ps: 0, v_ps: 0, uwh: 0, uww: 0, tk: 0, tq: 1, tw: 1, k_rs: 0, v_rs: 0,
            h: h as i32, w: w as i32, heads: heads as i32, kv_heads: kv_heads as i32, clamp: clamp as i32, scale_log2: 0.0,
        }
    }

    /// One more explicit key plane.
    pub fn plane(mut self, k: P, krs: i64, v: P, vrs: i64, window: (usize, usize)) -> Self {
        let i = self.n as usize;
        assert!(i < WIN_PLANES, "at most {WIN_PLANES} key planes");
        self.k[i] = k;
        self.v[i] = v;
        self.krs[i] = krs;
        self.vrs[i] = vrs;
        self.wh[i] = window.0 as i32;
        self.ww[i] = window.1 as i32;
        self.n += 1;
        self
    }
}

/// Most key groups [`gpu_attn_merge`] takes.
pub const MERGE_GROUPS: usize = 9;

/// `gpu_attn_merge`'s groups: each one's attention output (bf16 [b, sq, h, d]), its log-sum-exp (f32 [b, h, sq]) and
/// the bias on its keys' logits.
#[repr(C)]
pub struct MergeGroups {
    pub o: [P; MERGE_GROUPS],
    pub lse: [P; MERGE_GROUPS],
    pub bias: [f32; MERGE_GROUPS],
}

/// Turn a launcher return code into an error naming the call.
pub fn ok(code: i32, what: &str) -> Result<()> {
    if code != 0 {
        if code > 0 {
            return Err(crate::cuda::error(code, format!("{what} failed: {}", crate::cuda::err_str(code))));
        }
        // what a launcher whose kernels need a newer GPU returns, on one it refuses to run on
        if code == -402 {
            bail!("{what} failed with code {code}: its kernels need an RTX 30-series or newer GPU (sm_80)");
        }
        bail!("{what} failed with code {code}");
    }
    Ok(())
}

macro_rules! k {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        $crate::ffi::ok(unsafe { $crate::ffi::$f($($a),*) }, stringify!($f))
    };
}
pub(crate) use k;

pub fn s(st: &Stream) -> PM {
    st.raw()
}

pub fn null() -> P {
    std::ptr::null()
}

/// Byte offset into a device pointer.
pub fn off(p: PM, bytes: usize) -> PM {
    unsafe { (p as *mut u8).add(bytes) as PM }
}

#[test]
fn only_cuda_allocation_failures_report_out_of_memory() {
    use crate::cuda::{is_out_of_memory, OOM};
    assert!(is_out_of_memory(&ok(OOM, "workspace").unwrap_err()));
    for code in [1, -300, -402] {
        assert!(!is_out_of_memory(&ok(code, "workspace").unwrap_err()));
    }
}
