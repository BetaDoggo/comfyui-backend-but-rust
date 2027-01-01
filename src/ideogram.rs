//! Ideogram 4.6: a single-stream DiT of the NextDiT / Lumina 2 kind over [text ; references ; image], conditioned on
//! 13 hidden states of Qwen3-VL 8B side by side (53248 features a token), 128-channel Flux 2 latents at /16. int8 ConvRot
//! blocks, bf16 activations like ComfyUI.
//!
//! Blocks are sandwich-normed like Ming-Image's: an RMSNorm before and another after each of the attention and the MLP,
//! the second one inside the gate. The modulation comes from the timestep alone, one 4F row a block. Heads are 256 wide,
//! and RoPE is Qwen3-VL's interleaved MRoPE over (t, h, w).
//!
//! The model is ComfyUI's as of Comfy-Org/ComfyUI#18322: its inputs and outputs are in ComfyUI's channel order
//! (`c * 4 + pi * 2 + pj`), its latents normalized with Ideogram's own statistics ([`SCALE`], [`SHIFT`]) on top of the
//! VAE's, and its output negated. The engine's latents are at the model's scale, so ComfyUI's are `(x - SHIFT) / SCALE`.

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, P, PM, PRO_LAYERNORM, PRO_PLAIN, PRO_RMS, PRO_SILU, PRO_SWIGLU};
use crate::offload::{plan, Layout, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Context as _, Result};
use half::bf16;
use std::collections::HashMap;

pub const F: usize = 4608;
pub const H: usize = 18;
const HD: usize = 256;
const QKV: usize = 3 * F;
const MLP: usize = 12288;
/// Latent channels at /16: 32 VAE channels in a 2x2 patch.
pub const CH: usize = 128;
/// A reference token: 4x4 cells of the /8 VAE latent, 2x2 of the /16 one.
const REF_CH: usize = 4 * CH;
const ADA: usize = 512;
/// Qwen3-VL 8B's width, and the hidden states the model reads side by side.
pub const TE_D: usize = 4096;
pub const TE_TAPS: usize = 13;
const LLM: usize = TE_D * TE_TAPS;
const EPS: f32 = 1e-5;
const LLM_EPS: f32 = 1e-6;
const THETA: f64 = 5_000_000.0;
/// MRoPE: pairs below 60 take h on every third from 1 and w on every third from 2, the rest t.
const MROPE_HW: usize = 60;
/// Image positions are offset so they never meet the text's.
const IMAGE_POSITION_OFFSET: u32 = 65536;
/// With references, the prompt's template loses its trailing `<|im_start|>assistant\n`: these tokens.
pub const ASSISTANT_PROMPT_TOKENS: usize = 3;
/// Sigmas whose modulation stays cached.
const MOD_CACHE: usize = 64;

/// The text encoder's taps: the number of layers run before each, as ComfyUI counts them (`IDEOGRAM4_TAP_LAYERS`).
pub const TAPS: [usize; TE_TAPS] = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36];

/// Ideogram 4.6's prompt template. A prompt that starts with `<|im_start|>` is taken as it is.
pub const TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Per channel of ComfyUI's Flux 2 latent: the model's latent is `flux2 * SCALE + SHIFT` (ComfyUI's `Ideogram46`).
pub const SCALE: [f32; CH] = [1.0997508, 1.0879266, 1.0847897, 1.0787898, 1.0409388, 1.0377033, 1.0472225, 1.0432754,
    0.99835718, 1.0045767, 0.99656679, 1.0007486, 0.98026808, 0.96844267, 0.96630165, 0.95786013,
    1.0550235, 1.0492188, 1.0486571, 1.0472407, 1.0270466, 1.009937, 1.0367877, 1.019348,
    1.1056394, 1.1004371, 1.1049393, 1.0999753, 1.081318, 1.081477, 1.0825678, 1.0799729,
    0.97559607, 0.97834218, 0.98870259, 0.9904078, 1.1537695, 1.1352384, 1.1456165, 1.1485253,
    1.122196, 1.1210519, 1.1239154, 1.1280181, 1.1047489, 1.0984595, 1.1084591, 1.104556,
    1.0763669, 1.0714101, 1.0719786, 1.0670734, 1.1507925, 1.1533179, 1.1513295, 1.1529035,
    1.0252348, 1.021846, 1.0239482, 1.0230915, 0.97807492, 0.98259656, 0.97734866, 0.9770959,
    1.0835666, 1.0822635, 1.0819719, 1.0816311, 1.0888263, 1.0826917, 1.0861879, 1.0855199,
    1.0928028, 1.0865344, 1.0921121, 1.0917141, 1.0035196, 0.99953866, 1.0064265, 1.0049836,
    1.0825116, 1.0762028, 1.0824502, 1.0755976, 1.0889732, 1.0940681, 1.0951063, 1.0896253,
    1.0891044, 1.0902681, 1.0881051, 1.089138, 1.1103998, 1.1063806, 1.1098268, 1.1069829,
    1.0523278, 1.0400512, 1.0566604, 1.0425203, 1.1457594, 1.1407889, 1.1401787, 1.1402621,
    1.0420462, 1.0378742, 1.0586632, 1.0498628, 1.0459853, 1.0473909, 1.0437312, 1.0449666,
    0.97833349, 0.98377942, 0.97795346, 0.97828927, 1.0354514, 1.0283534, 1.0330073, 1.0278732,
    1.0664949, 1.0651445, 1.0693036, 1.0663133, 1.0517942, 1.0504279, 1.0431164, 1.0401514];
pub const SHIFT: [f32; CH] = [-0.053351695, -0.059552484, -0.057423481, -0.060648232, -0.046543153, -0.049497806, -0.037066585, -0.036752428,
    -0.17101665, -0.16785292, -0.17228185, -0.16708816, -0.15741125, -0.1555729, -0.15066089, -0.14913243,
    0.082497359, 0.089308536, 0.077610366, 0.080634617, 0.10447923, 0.11294711, 0.080680553, 0.091880745,
    -0.026689291, -0.026830258, -0.030837626, -0.028528073, 0.065895903, 0.066805032, 0.059788671, 0.060079861,
    0.075806277, 0.075101855, 0.081409349, 0.083540813, 0.10769732, 0.101431, 0.11835852, 0.11781283,
    -0.010074688, -0.01605848, -0.0045449824, -0.0073686456, -0.017110593, -0.013883664, -0.01333995, -0.012520937,
    -0.06087967, -0.062934176, -0.058534095, -0.061045847, 0.051044211, 0.049115312, 0.046481986, 0.049958938,
    -0.17744182, -0.18066527, -0.17395891, -0.1791737, 0.10463463, 0.1099917, 0.09726692, 0.096549375,
    -0.24653694, -0.24722817, -0.23661023, -0.24279735, -0.0034748322, -0.00060156072, -0.0017669601, 0.0057117311,
    0.048732481, 0.046371067, 0.055231514, 0.049718989, 0.038282741, 0.038031581, 0.033510955, 0.037498385,
    0.085083714, 0.0814165, 0.084093512, 0.082934199, -0.015988886, -0.017991053, -0.011538958, -0.013104155,
    0.14944306, 0.14553683, 0.15419636, 0.15207424, -0.13986795, -0.13735646, -0.15575202, -0.15023613,
    0.059424614, 0.070419997, 0.055270466, 0.066260378, -0.082859313, -0.08483998, -0.090503809, -0.092090036,
    -0.0048727634, 0.0028873363, -0.027038762, -0.015874432, -0.15406139, -0.15027591, -0.15512416, -0.14999216,
    0.067705546, 0.063620461, 0.073422595, 0.071244098, 0.098291568, 0.097612492, 0.10337166, 0.10057332,
    0.17491868, 0.17682759, 0.17716946, 0.17831903, 0.028496772, 0.027506596, 0.017347699, 0.01660836];

/// ComfyUI's `Ideogram46.process_in`, on a Flux 2 latent [C][h][w] at the VAE's scale.
pub fn latent_in(lat: &mut [f32], hw: usize) {
    for (c, plane) in lat.chunks_exact_mut(hw).enumerate() {
        let (sc, sh) = (SCALE[c % CH], SHIFT[c % CH]);
        plane.iter_mut().for_each(|v| *v = sh + *v * sc);
    }
}

/// `process_out`: back to the VAE's scale.
pub fn latent_out(lat: &mut [f32], hw: usize) {
    for (c, plane) in lat.chunks_exact_mut(hw).enumerate() {
        let (sc, sh) = (SCALE[c % CH], SHIFT[c % CH]);
        plane.iter_mut().for_each(|v| *v = (*v - sh) / sc);
    }
}

/// True if `has` finds the keys of an Ideogram 4 diffusion model.
pub fn is_ideogram(has: impl Fn(&str) -> bool) -> bool {
    has("embed_image_indicator.weight") && has("llm_cond_proj.weight") && has("final_layer.linear.weight")
}

/// True for Ideogram 4.6, which reads reference latents; 4.0 has no reference projection.
pub fn is_46(has: impl Fn(&str) -> bool) -> bool {
    has("ref_latent_proj.weight") && has("reference_latent_indicator.weight")
}

/// The block projections, as the file names them after `layers.{i}.`; the MLP's gate and up side by side.
const PROJ: [(&str, &[&str]); 5] = [("qkv", &["attention.qkv"]), ("o", &["attention.o"]), ("gu", &["feed_forward.w1", "feed_forward.w3"]),
    ("d", &["feed_forward.w2"]), ("m", &["adaln_modulation"])];

/// True if the blocks hold int8 ConvRot weights with their row scales.
pub fn is_int8(st: &SafeTensors) -> bool {
    st.has("layers.0.attention.qkv.weight_scale") && st.info("layers.0.attention.qkv.weight").is_ok_and(|i| i.dtype == Dt::I8)
}

/// Ready a file for [`Dit::load`]: the block projections in int8 ConvRot, the rest in floats.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let names: Vec<String> =
        (0..n_blocks(st)).flat_map(|i| PROJ.iter().flat_map(move |(_, names)| names.iter().map(move |n| format!("layers.{i}.{n}")))).collect();
    crate::formats::int8_model(st, "ideogram", &names, s0)
}

pub fn n_blocks(st: &SafeTensors) -> usize {
    (0..).take_while(|i| st.has(&format!("layers.{i}.attention.qkv.weight"))).count()
}

/// Which blocks take int8 attention: those the checkpoint marks for it, as ComfyUI runs them, or every one when it marks
/// none. The published 4.6 file leaves seven out.
fn int8_blocks(st: &SafeTensors, n: usize) -> Vec<bool> {
    let marked: Vec<bool> = (0..n).map(|i| {
        let config = st.bytes(&format!("layers.{i}.attention.comfy_attention.config")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok());
        config.is_some_and(|c| c[0]["attention"] == "comfy_kitchen_int8" || c["attention"] == "comfy_kitchen_int8")
    }).collect();
    if marked.contains(&true) { marked } else { vec![true; n] }
}

extern "C" {
    fn gpu_ming_norm_add(x: PM, ldx: i64, y: P, ldy: i64, w: P, gate: P, eps: f32, rows: i32, k: i32, s: PM) -> i32;
}

macro_rules! mk {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        crate::ffi::ok(unsafe { $f($($a),*) }, stringify!($f))
    };
}

fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("layers.{i}.{x}");
    let mut l = Layout::new();
    for (key, names) in PROJ {
        let of = |suffix: &str| names.iter().map(|x| n(&format!("{x}.{suffix}"))).collect::<Vec<_>>();
        l.raw(st, &format!("w{key}"), &of("weight"))?;
        l.raw(st, &format!("s{key}"), &of("weight_scale"))?;
    }
    l.bf16(st, "bm", &[n("adaln_modulation.bias")])?;
    for (key, name) in [("n1", "attention_norm1"), ("n2", "attention_norm2"), ("f1", "ffn_norm1"), ("f2", "ffn_norm2"), ("qn", "attention.norm_q"),
        ("kn", "attention.norm_k")]
    {
        l.f32(st, key, &n(&format!("{name}.weight")), 0.0)?;
    }
    Ok(l)
}

/// The latent channel `c * 4 + pi * 2 + pj` of the model's token feature `pi * 64 + pj * 32 + c` (`_img_to_tokens`).
fn feature_of_channel(ch: usize) -> usize {
    let (c, pi, pj) = (ch / 4, (ch / 2) % 2, ch % 2);
    pi * 64 + pj * 32 + c
}

/// bf16 bytes of a [rows][cols] matrix whose columns are taken as `col(j)` gives them.
fn permute_cols(st: &SafeTensors, name: &str, col: impl Fn(usize) -> usize) -> Result<Vec<u8>> {
    let src = st.bf16_bytes(name)?;
    let &[rows, cols] = &st.info(name)?.shape[..] else { bail!("{name}: not a matrix") };
    let mut out = vec![0u8; src.len()];
    for r in 0..rows {
        let (s, d) = (&src[r * cols * 2..(r + 1) * cols * 2], &mut out[r * cols * 2..(r + 1) * cols * 2]);
        for j in 0..cols {
            let from = col(j);
            d[j * 2..j * 2 + 2].copy_from_slice(&s[from * 2..from * 2 + 2]);
        }
    }
    Ok(out)
}

/// bf16 bytes of rows (each `width` values) taken as `row(i)` gives them, negated.
fn negated_rows(st: &SafeTensors, name: &str, width: usize, row: impl Fn(usize) -> usize) -> Result<Vec<u8>> {
    let src = st.bf16_bytes(name)?;
    let rows = src.len() / 2 / width;
    let mut out = vec![0u8; src.len()];
    for i in 0..rows {
        let from = row(i);
        for j in 0..width {
            let v = u16::from_le_bytes([src[(from * width + j) * 2], src[(from * width + j) * 2 + 1]]) ^ 0x8000;
            out[(i * width + j) * 2..(i * width + j) * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

/// The text encoder's taps come tap-major (`tap * 4096 + h`); the model reads them hidden-major (`h * 13 + tap`).
fn model_feature(engine: usize) -> usize {
    (engine % TE_D) * TE_TAPS + engine / TE_D
}

/// The globals that aren't in the file's order, by their keys: ComfyUI's channel order in, and the negated output out, so the
/// engine's patchify and denoise apply as they are, and the text encoder's taps as they come.
const REORDERED: [(&str, &str); 5] = [("in_w", "input_proj.weight"), ("fl_w", "final_layer.linear.weight"), ("fl_b", "final_layer.linear.bias"),
    ("lp_w", "llm_cond_proj.weight"), ("ln_w", "llm_cond_norm.weight")];

fn reordered(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    match name {
        "input_proj.weight" => permute_cols(st, name, |ch| feature_of_channel(ch)),
        "final_layer.linear.weight" => negated_rows(st, name, F, feature_of_channel),
        "final_layer.linear.bias" => negated_rows(st, name, 1, feature_of_channel),
        "llm_cond_proj.weight" => permute_cols(st, name, model_feature),
        _ => {
            let norm = st.f32_vec(name, false)?;
            ensure!(norm.len() == LLM, "{name} has {} weights, not {LLM}", norm.len());
            Ok(f32_bytes(&(0..LLM).map(|e| norm[model_feature(e)]).collect::<Vec<_>>()))
        }
    }
}

/// What a [`Dit`] has of LoRAs: in the weights kept as the file has them, and in the [`REORDERED`] ones.
#[derive(Default)]
pub struct LoraState {
    stored: crate::lora::State,
    reordered: crate::lora::State,
}

pub fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("in_b", "input_proj.bias"), ("t0_w", "t_embedding.mlp_in.weight"), ("t0_b", "t_embedding.mlp_in.bias"),
        ("t2_w", "t_embedding.mlp_out.weight"), ("t2_b", "t_embedding.mlp_out.bias"), ("ap_w", "adaln_proj.weight"), ("ap_b", "adaln_proj.bias"),
        ("fm_w", "final_layer.adaln_modulation.weight"), ("fm_b", "final_layer.adaln_modulation.bias"), ("ind", "embed_image_indicator.weight"),
        ("lp_b", "llm_cond_proj.bias"), ("rp_w", "ref_latent_proj.weight"), ("rp_b", "ref_latent_proj.bias"),
        ("rind", "reference_latent_indicator.weight")]
    {
        g.bf16(st, key, &[name.to_string()])?;
    }
    for (key, name) in REORDERED {
        g.bytes(key, reordered(st, name)?);
    }
    g.bytes("zero", vec![0u8; F * 2]);
    Ok(g)
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens.
pub fn step_activation_bytes(l: usize) -> usize {
    let int8_attn = unsafe { crate::ffi::gpu_int8_attn_workspace_d(1, H as i32, H as i32, l as i32, l as i32, HD as i32) as usize };
    l * (F * 2 /*x*/ + F * 2 /*attn*/ + 2 * MLP * 2 + 8) + int8_attn.max(H * l * 4).max(l * MLP) + (128 << 20)
}

/// Activation footprint of encoding a prompt of `len` tokens' taps through the context projection.
pub fn context_bytes(len: usize) -> usize {
    len * (2 * LLM * 2 + F * 2) + (16 << 20)
}

/// A token's place in (t, h, w).
pub type Pos = [u32; 3];

/// The positions of `text` tokens, then of reference grids (`refs`, h x w tokens each), then of an h x w image.
pub fn positions(text: usize, refs: &[(usize, usize)], (h, w): (usize, usize)) -> Vec<Pos> {
    let mut p: Vec<Pos> = (0..text as u32).map(|i| [i; 3]).collect();
    let grid = |p: &mut Vec<Pos>, h: usize, w: usize, at: u32| {
        for y in 0..h as u32 {
            for x in 0..w as u32 {
                p.push([at, y + at, x + at]);
            }
        }
    };
    // Qwen-VL style: each reference starts one past the previous one's extent, the first right after the text
    let mut start = text as u32;
    for &(rh, rw) in refs {
        grid(&mut p, rh, rw, start);
        start += rh.max(rw) as u32 + 1;
    }
    grid(&mut p, h, w, IMAGE_POSITION_OFFSET);
    p
}

/// RoPE table [rows][128][(cos, sin)] of `pos`: split-half pairs, the angles in float32 as `precompute_freqs_cis` takes
/// them.
pub fn rope_table(pos: &[Pos]) -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2).map(|j| {
        let x = (2 * j) as f32 / HD as f32;
        1.0f32 / THETA.powf(x as f64) as f32
    }).collect();
    let axis = |j: usize| if j < MROPE_HW && j % 3 != 0 { j % 3 } else { 0 };
    let mut t = Vec::with_capacity(pos.len() * HD);
    for p in pos {
        for (j, f) in inv.iter().enumerate() {
            let a = (*f * p[axis(j)] as f32) as f64;
            t.push(a.cos() as f32);
            t.push(a.sin() as f32);
        }
    }
    t
}

/// `_sinusoidal_embedding` of `1e4 * t`, [sin, cos], in float32.
fn sinusoid(t: f32) -> Vec<f32> {
    let half = F / 2;
    let step = -((1e4f64).ln() / (half - 1) as f64) as f32;
    let x = 1e4f32 * t;
    let mut e = vec![0f32; F];
    for i in 0..half {
        let a = x * (i as f32 * step).exp();
        e[i] = (a as f64).sin() as f32;
        e[half + i] = (a as f64).cos() as f32;
    }
    e
}

/// One reference latent (f32 [128][h][w], model scale) as tokens: 2x2 cells of the latent each, padded circularly to even
/// sides, in the model's order (`_ref_to_tokens`): (row cell, pi, column cell, pj, c). Returns the tokens and their grid.
pub fn ref_tokens(lat: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let (gh, gw) = (h.div_ceil(2), w.div_ceil(2));
    let mut out = vec![0f32; gh * gw * REF_CH];
    for ty in 0..gh {
        for tx in 0..gw {
            let t = &mut out[(ty * gw + tx) * REF_CH..][..REF_CH];
            for rc in 0..2 {
                for cc in 0..2 {
                    let (y, x) = ((ty * 2 + rc) % h, (tx * 2 + cc) % w);
                    for ch in 0..CH {
                        let (c, pi, pj) = (ch / 4, (ch / 2) % 2, ch % 2);
                        t[rc * 256 + pi * 128 + cc * 64 + pj * 32 + c] = lat[(ch * h + y) * w + x];
                    }
                }
            }
        }
    }
    (out, gh, gw)
}

/// One prompt, projected: bf16 [len][F], with its indicators added.
pub struct Context {
    pub ctx: DevBuf,
    pub len: usize,
}

/// The references of a request, embedded: bf16 [rows][F], and each one's token grid.
pub struct Refs {
    pub emb: DevBuf,
    pub rows: usize,
    pub grids: Vec<(usize, usize)>,
}

/// Everything derived from sigma alone.
struct Mods {
    /// bf16 [blocks][4][F]: the attention's scale and gate (tanh), then the MLP's
    blocks: DevBuf,
    /// bf16 [F]: the final layer's scale, before its 1 +
    head: DevBuf,
    /// bf16 [ADA]: silu(adaln_proj(t)), which every modulation reads
    ada: DevBuf,
}

pub struct Dit {
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// Int8 attention on every block, whatever the checkpoint marks.
    pub override_attn: bool,
    int8_blocks: Vec<bool>,
    /// Ideogram 4.6, which reads references.
    pub refs: bool,
    mods: HashMap<u32, Mods>,
}

/// A step's activations.
struct Work {
    a8: DevBuf,
    asc: DevBuf,
    attn: DevBuf,
    gu: DevBuf,
}

impl Dit {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        if !is_int8(st) {
            bail!("only int8 ConvRot Ideogram blocks run here");
        }
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        drop(host);
        let n = n_blocks(st);
        let layouts = (0..n).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
        let p = plan(&layouts, block_budget, slots);
        let blocks = WeightSet::load("ideogram blocks", st, layouts, p, threads)?;
        Ok(Dit { globals, gl, blocks, attn_variant: 0, int8_attn: true, override_attn: false, int8_blocks: int8_blocks(st, n), refs: is_46(|k| st.has(k)),
            mods: HashMap::new() })
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// Everywhere this model keeps weights.
    pub fn stores(&mut self) -> Vec<crate::offload::Store<'_>> {
        vec![crate::offload::Store::Set(&mut self.blocks), crate::offload::Store::Buf(&self.globals, &self.gl)]
    }

    /// Make the weights hold `loras`, where the model came from `st`. Returns true if any changed.
    pub fn apply_loras(&mut self, st: &SafeTensors, state: &mut LoraState, loras: &[crate::lora::Lora], s0: &Stream) -> Result<bool> {
        use crate::lora::{apply_except, rebuild, Arch};
        let own = |t: &str| REORDERED.iter().any(|(_, name)| *name == t);
        let stored = apply_except(Arch::Ideogram, st, "", self.stores(), &mut state.stored, loras, &own, s0)?;
        let reordered = rebuild(Arch::Ideogram, st, "", &mut state.reordered, loras, &own, s0, |patches, changed| {
            let patched = patches.overlay(st, &|_| true, s0)?;
            for (key, name) in REORDERED.iter().filter(|(_, name)| changed.iter().any(|c| c == name)) {
                self.globals.upload(self.gl.off(key), &reordered(&patched, name)?, s0)?;
            }
            Ok(())
        })?;
        if stored || reordered {
            self.clear_mods();
        }
        Ok(stored || reordered)
    }

    /// Forget what was derived from the weights.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    /// Which blocks run int8 attention, when it's on: the checkpoint's marks.
    pub fn int8_marks(&self) -> &[bool] {
        &self.int8_blocks
    }

    /// bf16 linear with its bias inside the product.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: P, w: P, bias: P, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (ki, ni) = (kk as i64, n as i64);
        k!(gpu_gemm(a, ki, w, ki, out, ni, bias, rows as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
    }

    /// `rows` rows of `x` (bf16 [rows][F]) plus row `i` of the image indicator, then of the reference one.
    fn add_indicators(&self, x: PM, rows: usize, image: bool, reference: bool, st: &Stream) -> Result<()> {
        let (fi, m) = (F as i64, rows as i32);
        k!(gpu_add_gated_bf16(x, fi, off(self.g("ind"), image as usize * F * 2), 0, null(), m, F as i32, s(st)))?;
        if self.refs {
            k!(gpu_add_gated_bf16(x, fi, off(self.g("rind"), reference as usize * F * 2), 0, null(), m, F as i32, s(st)))?;
        }
        Ok(())
    }

    /// The text rows depend on the prompt alone: `cond` (f32 [len][13 * 4096], the encoder's taps side by side) through
    /// the context norm and projection, with the text's indicators.
    pub fn encode_context(&self, cond: &DevBuf, len: usize, st: &Stream) -> Result<Context> {
        ensure!(cond.size() >= len * LLM * 4, "the text encoder's output is narrower than {LLM} features");
        let c16 = DevBuf::alloc_async(len * LLM * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (len * LLM) as i64, s(st)))?;
        let n = DevBuf::alloc_async(len * LLM * 2, st)?;
        let ld = LLM as i64;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, c16.ptr(), ld, null(), 0, 0, self.g("ln_w"), LLM_EPS, null(), null(), n.ptr(), ld, len as i32, LLM as i32,
            s(st)))?;
        let ctx = DevBuf::alloc(len * F * 2)?;
        self.gemm(n.ptr(), self.g("lp_w"), self.g("lp_b"), ctx.ptr(), len, F, LLM, st)?;
        self.add_indicators(ctx.ptr(), len, false, false, st)?;
        Ok(Context { ctx, len })
    }

    /// Reference latents (f32 [128][h][w] each, model scale) as rows: their projection, with the references' indicators.
    pub fn encode_refs(&self, refs: &[(&[f32], usize, usize)], st: &Stream) -> Result<Refs> {
        ensure!(self.refs, "this Ideogram model reads no reference latents (4.6 does)");
        let mut tokens = Vec::new();
        let mut grids = Vec::new();
        for &(lat, h, w) in refs {
            ensure!(lat.len() == CH * h * w, "a reference latent of {} values for {CH}x{h}x{w}", lat.len());
            let (t, gh, gw) = ref_tokens(lat, h, w);
            tokens.extend(t);
            grids.push((gh, gw));
        }
        let rows = tokens.len() / REF_CH;
        let t = DevBuf::alloc_async(tokens.len() * 2, st)?;
        t.upload(0, &bf16_bytes(&tokens), st)?;
        let emb = DevBuf::alloc(rows.max(1) * F * 2)?;
        self.gemm(t.ptr(), self.g("rp_w"), self.g("rp_b"), emb.ptr(), rows, F, REF_CH, st)?;
        self.add_indicators(emb.ptr(), rows, false, true, st)?;
        Ok(Refs { emb, rows, grids })
    }

    /// The RoPE table of `text` text rows, `refs`' grids and an h x w image.
    pub fn rope(&self, text: usize, refs: &[(usize, usize)], h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        let t = rope_table(&positions(text, refs, (h, w)));
        let d = DevBuf::alloc_async(t.len() * 4, st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    fn attn_workspace(&self, batch: usize, l: usize) -> usize {
        let flash = H * batch * l * 4;
        if self.int8_attn {
            flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace_d(batch as i32, H as i32, H as i32, l as i32, l as i32, HD as i32) as usize })
        } else {
            flash
        }
    }

    fn work(&self, batch: usize, l: usize, st: &Stream) -> Result<Work> {
        // QKV is dead before gate/up, and attention runs between uses of the quantized input.
        const _: () = assert!(QKV <= 2 * MLP);
        let rows = batch * l;
        Ok(Work {
            a8: DevBuf::alloc_async((rows * MLP).max(self.attn_workspace(batch, l)), st)?,
            asc: DevBuf::alloc_async(rows * 4, st)?,
            attn: DevBuf::alloc_async(rows * F * 2, st)?,
            gu: DevBuf::alloc_async(rows * 2 * MLP * 2, st)?,
        })
    }

    /// Self attention of `batch` sequences of `l` rows, packed q, k, v from `q`, after per-head RMSNorm and RoPE of q and k.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: PM, out: PM, ws: PM, batch: usize, l: usize, int8: bool, (qn, kn, rope): (P, P, P), st: &Stream) -> Result<()> {
        let (kp, vp) = (off(q, F * 2), off(q, 2 * F * 2));
        let (hi, hs, sc, b, li, d) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32, l as i32, HD as i32);
        let (bs, rs, ob, or) = ((l * QKV) as i64, QKV as i64, (l * F) as i64, F as i64);
        for i in 0..batch {
            k!(gpu_qk_norm_rope(DT_BF16, d, off(q, i * l * QKV * 2), rs, 0, F as i32, hi, hi, qn, kn, EPS, rope, 2, li, s(st)))?;
        }
        if int8 {
            return k!(gpu_int8_attn_d(q, kp, vp, out, ws, b, li, li, hi, hi, d, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(st)));
        }
        k!(gpu_flash_attn_d(q, kp, vp, out, ws, b, li, li, hi, hi, d, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
    }

    /// One block over `batch` sequences of `l` rows of `x`, with its modulation (bf16 [4][F]).
    #[allow(clippy::too_many_arguments)]
    fn block(&self, base: PM, lay: &Layout, x: PM, batch: usize, l: usize, int8: bool, rope: P, md: PM, w: &Work, st: &Stream) -> Result<()> {
        let wp = |key: &str| off(base, lay.off(key));
        let rows = batch * l;
        let (fi, m, r) = (F as i64, rows as i32, rows as i64);
        let md = |j: usize| off(md, j * F * 2);
        let zero = self.g("zero") as P;
        let (a8, asc) = (w.a8.ptr(), w.asc.ptr());
        k!(gpu_quant_rows(DT_BF16, PRO_RMS, x, fi, null(), 0, 0, wp("n1"), EPS, md(0), zero, a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wqkv"), asc, wp("sqkv"), null(), w.gu.ptr(), r, QKV as i64, fi, DT_BF16, s(st)))?;
        self.attention(w.gu.ptr(), w.attn.ptr(), a8, batch, l, int8, (wp("qn"), wp("kn"), rope), st)?;
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, w.attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wo"), asc, wp("so"), null(), w.attn.ptr(), r, fi, fi, DT_BF16, s(st)))?;
        mk!(gpu_ming_norm_add(x, fi, w.attn.ptr(), fi, wp("n2"), md(1), EPS, m, F as i32, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_RMS, x, fi, null(), 0, 0, wp("f1"), EPS, md(2), zero, a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wgu"), asc, wp("sgu"), null(), w.gu.ptr(), r, (2 * MLP) as i64, fi, DT_BF16, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, w.gu.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8, asc, m, MLP as i32,
            1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wd"), asc, wp("sd"), null(), w.attn.ptr(), r, fi, MLP as i64, DT_BF16, s(st)))?;
        mk!(gpu_ming_norm_add(x, fi, w.attn.ptr(), fi, wp("f2"), md(3), EPS, m, F as i32, s(st)))
    }

    /// The timestep's embedding, adaln_input and the final layer's scale; the blocks fill in theirs as they come.
    fn time_mods(&self, sigma: f32, st: &Stream) -> Result<Mods> {
        let silu = |x: PM, n: usize, out: PM| -> Result<()> {
            k!(gpu_prologue_rows(DT_BF16, PRO_SILU, x, n as i64, null(), 0, 0, null(), 0.0, null(), null(), out, n as i64, 1, n as i32, s(st)))
        };
        // the model's time runs the other way
        let emb = DevBuf::alloc_async(F * 2, st)?;
        emb.upload(0, &bf16_bytes(&sinusoid(1.0 - sigma)), st)?;
        let (a, b) = (DevBuf::alloc_async(F * 2, st)?, DevBuf::alloc_async(F * 2, st)?);
        self.gemm(emb.ptr(), self.g("t0_w"), self.g("t0_b"), a.ptr(), 1, F, F, st)?;
        silu(a.ptr(), F, b.ptr())?;
        self.gemm(b.ptr(), self.g("t2_w"), self.g("t2_b"), a.ptr(), 1, F, F, st)?;
        self.gemm(a.ptr(), self.g("ap_w"), self.g("ap_b"), b.ptr(), 1, ADA, F, st)?;
        let ada = DevBuf::alloc(ADA * 2)?;
        silu(b.ptr(), ADA, ada.ptr())?;
        // the final layer reads silu(adaln_input)
        silu(ada.ptr(), ADA, a.ptr())?;
        let head = DevBuf::alloc(F * 2)?;
        self.gemm(a.ptr(), self.g("fm_w"), self.g("fm_b"), head.ptr(), 1, F, ADA, st)?;
        Ok(Mods { blocks: DevBuf::alloc(self.blocks.len() * 4 * F * 2)?, head, ada })
    }

    /// One model evaluation of `batch` latents (f32 [batch, 128, h, w], model scale) that share the prompt: writes the
    /// denoised ones to `den`. The sequence is the context's first `text` rows (all of them but the assistant turn's
    /// with references), `refs`' rows, then the image. `rope` is [`Self::rope`]'s for these.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, h: usize, w: usize, c: &Context, text: usize, refs: Option<&Refs>, rope: &DevBuf, sigma: f32,
        den: &DevBuf, st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        ensure!(text <= c.len, "{text} text rows of a {}-row context", c.len);
        let li = h * w;
        let nr = refs.map_or(0, |r| r.rows);
        let lc = text + nr;
        let l = lc + li;
        let plane = CH * li * 4;
        let row = F * 2;
        let cached = self.mods.remove(&sigma.to_bits());
        let hit = cached.is_some();
        if !hit && self.mods.len() >= MOD_CACHE {
            self.mods.clear();
        }
        let mods = match cached {
            Some(md) => md,
            None => self.time_mods(sigma, st)?,
        };
        // each sequence's [text ; references ; image]
        let x = DevBuf::alloc_async(batch * l * row, st)?;
        let tok = DevBuf::alloc_async(batch * li * CH * 2, st)?;
        for i in 0..batch {
            let (xi, ti) = (off(x.ptr(), i * l * row), off(tok.ptr(), i * li * CH * 2));
            crate::cuda::memcpy_d2d(xi, c.ctx.ptr(), text * row, st)?;
            if let Some(r) = refs {
                crate::cuda::memcpy_d2d(off(xi, text * row), r.emb.ptr(), r.rows * row, st)?;
            }
            k!(gpu_patchify(off(latent.ptr(), i * plane), ti, CH as i32, h as i32, w as i32, 1, s(st)))?;
            // cuBLAS picks its algorithm by the rows, so each image keeps its own GEMM and its result alone
            self.gemm(ti, self.g("in_w"), self.g("in_b"), off(xi, lc * row), li, F, CH, st)?;
            self.add_indicators(off(xi, lc * row), li, true, false, st)?;
        }
        if let Some(p) = probe.as_mut() {
            p("input", &x, l * row);
        }
        let work = self.work(batch, l, st)?;
        for b in 0..self.blocks.len() {
            let base = self.blocks.acquire(b, st)?;
            let lay = self.blocks.layouts[b].clone();
            let md = off(mods.blocks.ptr(), b * 4 * row);
            let int8 = self.int8_attn && (self.override_attn || self.int8_blocks[b]);
            if !hit {
                let wp = |key: &str| off(base, lay.off(key));
                k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, mods.ada.ptr(), ADA as i64, null(), 0, 0, null(), 0.0, null(), null(), work.a8.ptr(), work.asc.ptr(),
                    1, ADA as i32, 1, s(st)))?;
                k!(gpu_int8_gemm(work.a8.ptr(), wp("wm"), work.asc.ptr(), wp("sm"), wp("bm"), md, 1, 4 * F as i64, ADA as i64, DT_BF16, s(st)))?;
                k!(gpu_tanh_bf16(off(md, row), F as i64, s(st)))?;
                k!(gpu_tanh_bf16(off(md, 3 * row), F as i64, s(st)))?;
            }
            self.block(base, &lay, x.ptr(), batch, l, int8, rope.ptr(), md, &work, st)?;
            self.blocks.release(b, st)?;
            if let Some(p) = probe.as_mut() {
                p(&format!("layer{b}"), &x, l * row);
            }
        }
        let fi = F as i64;
        for i in 0..batch {
            let (ai, ti) = (off(work.attn.ptr(), i * li * row), off(tok.ptr(), i * li * CH * 2));
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), (i * l + lc) * row), fi, null(), 0, 0, null(), 1e-6, mods.head.ptr(), self.g("zero"),
                ai, fi, li as i32, F as i32, s(st)))?;
            self.gemm(ai, self.g("fl_w"), self.g("fl_b"), ti, li, CH, F, st)?;
            k!(gpu_unpatch_denoised(ti, CH as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane), CH as i32, h as i32, w as i32, 1, sigma,
                s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &tok, li * CH * 2);
        }
        self.mods.insert(sigma.to_bits(), mods);
        Ok(())
    }
}

/// Round `x` through bf16, as a bf16 tensor holds it.
#[allow(dead_code)]
fn rnd(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

/// The text encoder must be Qwen3-VL 8B, whose 36 layers the last tap needs.
pub fn check_encoder(d: usize) -> Result<()> {
    ensure!(d == TE_D, "Ideogram reads Qwen3-VL 8B's hidden states (4096 wide), not a {d}-wide encoder's");
    Ok(())
}

/// The token ids of a prompt: its text in [`TEMPLATE`], after a vision block for each of `images` pictures as ComfyUI's
/// Qwen3-VL tokenizer puts them, unless it brings its own turns (and then its own `<|image_pad|>` for each picture).
pub fn tokens(tok: &crate::tokenizer::Tokenizer, prompt: &str, images: usize) -> Result<Vec<u32>> {
    let text = if prompt.starts_with("<|im_start|>") {
        prompt.to_string()
    } else {
        TEMPLATE.replace("{}", &format!("{}{prompt}", crate::te::VISION_BLOCK.repeat(images)))
    };
    let ids = tok.encode(&crate::tokenizer::unescape(&text)).context("tokenizing the prompt")?;
    let pads = ids.iter().filter(|&&t| t == crate::te::IMAGE_PAD).count();
    if pads < images {
        return Err(crate::lora::Unsupported(format!("{images} prompt images on a prompt with its own turns and {pads} <|image_pad|> for them")).into());
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_images_go_before_the_prompt() {
        let tok = crate::tokenizer::Tokenizer::new().unwrap();
        assert_eq!(tokens(&tok, r"pine\(tree\)", 0).unwrap(), tokens(&tok, "pine(tree)", 0).unwrap());
        let plain = tokens(&tok, "a lighthouse", 0).unwrap();
        let ids = tokens(&tok, "a lighthouse", 2).unwrap();
        // "<|im_start|>user\n" is 3 tokens, then each picture's vision start, pad and end
        assert_eq!(&ids[3..9], &[151652, crate::te::IMAGE_PAD, 151653, 151652, crate::te::IMAGE_PAD, 151653]);
        assert_eq!([&plain[..3], &plain[3..]].concat(), [&ids[..3], &ids[9..]].concat());
        // a prompt with its own turns has to bring its own pads
        assert!(tokens(&tok, "<|im_start|>user\nx<|im_end|>\n", 1).is_err());
    }

    #[test]
    fn channels_map_to_tokens_as_comfy_does() {
        // channel c * 4 + pi * 2 + pj is feature pi * 64 + pj * 32 + c
        assert_eq!(feature_of_channel(0), 0);
        assert_eq!(feature_of_channel(1), 32);
        assert_eq!(feature_of_channel(2), 64);
        assert_eq!(feature_of_channel(4), 1);
        assert_eq!(feature_of_channel(127), 127);
        let mut seen = [false; CH];
        (0..CH).for_each(|c| seen[feature_of_channel(c)] = true);
        assert!(seen.iter().all(|s| *s));
        // tap-major engine features to hidden-major model ones
        assert_eq!(model_feature(0), 0);
        assert_eq!(model_feature(1), 13);
        assert_eq!(model_feature(TE_D), 1);
        assert_eq!(model_feature(12 * TE_D + 4095), 4095 * 13 + 12);
    }

    #[test]
    fn positions_follow_the_reference_code() {
        let p = positions(3, &[(2, 3), (1, 1)], (1, 2));
        assert_eq!(&p[..3], &[[0; 3], [1; 3], [2; 3]]);
        // the first reference starts at the text's length
        assert_eq!(p[3], [3, 3, 3]);
        assert_eq!(p[8], [3, 4, 5]);
        // the next one past it: 3 + max(2, 3) + 1
        assert_eq!(p[9], [7, 7, 7]);
        assert_eq!(p[10], [65536, 65536, 65536]);
        assert_eq!(p[11], [65536, 65536, 65537]);
    }

    #[test]
    fn mrope_interleaves_h_and_w_below_60() {
        let t = rope_table(&[[0, 1, 2]]);
        // pair 0 reads t = 0, pair 1 h = 1, pair 2 w = 2, pair 60 t again
        assert_eq!(t[0], 1.0);
        let inv1 = 1.0 / THETA.powf(2.0 / 256.0);
        assert!((t[2] - inv1.cos() as f32).abs() < 1e-6);
        let inv2 = 1.0 / THETA.powf(4.0 / 256.0);
        assert!((t[4] - (2.0 * inv2).cos() as f32).abs() < 1e-6);
        assert_eq!(t[120], 1.0);
        assert_eq!(t[122], 1.0);
    }

    #[test]
    fn reference_tokens_take_four_by_four_cells() {
        // a 3x2 latent pads circularly to 4x2: one column of tokens, two rows
        let (h, w) = (3, 2);
        let lat: Vec<f32> = (0..CH * h * w).map(|i| i as f32).collect();
        let (t, gh, gw) = ref_tokens(&lat, h, w);
        assert_eq!((gh, gw), (2, 1));
        // token 0, row cell 1, pi 0, column cell 1, pj 1, c 3: channel 3 * 4 + 1, at (1, 1)
        assert_eq!(t[256 + 64 + 32 + 3], lat[((3 * 4 + 1) * h + 1) * w + 1]);
        // token 1's second row of cells wraps to row 0
        assert_eq!(t[REF_CH + 256], lat[0]);
    }

    #[test]
    fn latent_scale_round_trips() {
        let mut v: Vec<f32> = (0..CH * 4).map(|i| i as f32 * 0.01 - 1.0).collect();
        let orig = v.clone();
        latent_in(&mut v, 4);
        assert!((v[0] - (SHIFT[0] + orig[0] * SCALE[0])).abs() < 1e-6);
        latent_out(&mut v, 4);
        assert!(v.iter().zip(&orig).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
