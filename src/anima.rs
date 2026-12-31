//! Anima: Cosmos Predict2 MiniTrainDIT with an LLM adapter that turns Qwen3 hidden states and T5 token ids into
//! cross-attention context. bf16 activations like ComfyUI. The blocks hold int8 ConvRot weights, from the file or
//! quantized at load ([`prepare`]), or bf16 weights as stored.

use crate::cuda::{self, DevBuf, Stream};
use crate::formats;
use crate::ffi::{k, null, off, s, MergeGroups, DT_BF16, MERGE_GROUPS, P, PM, PRO_GELU, PRO_LAYERNORM, PRO_PLAIN, PRO_RMS, PRO_SILU};
use crate::offload::{plan, Layout, Store, WeightSet};
use crate::refrain;
use crate::snapref::{self, Adapter, LoraStream, Mat, Module, RefKv, RefRead};
use crate::st::{Dt, SafeTensors};
use anyhow::{bail, Result};
use half::bf16;
use std::collections::HashMap;

const F: usize = 2048;
const H: usize = 16;
const HD: usize = 128;
const QKV: usize = 3 * F;
const KV: usize = 2 * F;
const MLP: usize = 8192;
const ADALN: usize = 256;
const MOD: usize = 3 * F;
pub const CTX: usize = 1024;
/// The blocks' width.
pub const WIDTH: usize = F;
const MIN_CTX: usize = 512;
const PATCH: usize = 2;
const CH: usize = 16;
const TOK: usize = CH * PATCH * PATCH;
const EPS: f32 = 1e-6;
// LLM adapter
const A_H: usize = 16;
const A_HD: usize = 64;
const A_MLP: usize = 4096;
const A_LAYERS: usize = 6;
const VOCAB: usize = 32128;
const A_THETA: f32 = 10000.0;
/// `rope_{h,w}_extrapolation_ratio` for 16-channel Cosmos models.
const ROPE_EXTRAPOLATION: f64 = 4.0;
/// Sigmas whose block modulation stays cached (1 MB each).
const MOD_CACHE: usize = 64;

pub struct Dit {
    prefix: String,
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    /// int8 ConvRot block weights; bf16 otherwise.
    int8: bool,
    /// int8 modulation weights; bf16 otherwise, which some int8 files keep ([`Format::Int8Bf16Mod`]).
    mod_int8: bool,
    /// The projections over the image's tokens in NVFP4 ([`prepare_fp4`]), a test option; the rest int8.
    fp4: bool,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// FP4 attention (`--attention fp4`), a test option: NVFP4 q, k, P and v on the FP4 tensor cores. Takes precedence
    /// over `int8_attn`.
    pub fp4_attn: bool,
    /// `--lossy`: int8 cross-attention reads only the prompt's own rows and counts the zero padding in the softmax
    /// denominator. Exact in the math, but the image isn't byte-identical to attending over the padding.
    pub lossy: bool,
    pub prof: crate::prof::Prof,
    /// bf16 [blocks][3][shift | scale | gate] by sigma bits: it depends on nothing else, and
    /// repeated schedules skip 250 small kernels per step.
    mods: HashMap<u32, DevBuf>,
    /// Activation steering (see [`crate::steer`]): the denoising step being evaluated, set by the pipeline before each
    /// evaluation, and whether it is the negative prompt's. Reference passes are never recorded or steered.
    pub step: Option<usize>,
    pub negative: bool,
    /// Records the positive prompt's block outputs.
    pub recorder: Option<crate::steer::Recorder>,
    /// Keeps some of the positive prompt's tokens whole.
    pub sampler: Option<crate::steer::TokenSampler>,
    /// Every steering applied, in order.
    pub steer: Vec<crate::steer::Steer>,
    /// Concept steering in cross-attention, see [`Concept`].
    pub concept: Option<Concept>,
    /// Blocks whose self-attention reads a target pass's reference keys (half-open); every block by default.
    pub ref_blocks: (usize, usize),
    /// Residual AdaIN towards a style reference, see [`AdaIn`].
    pub adain: Option<AdaIn>,
}

/// Residual AdaIN towards a style reference: after each chosen block, every channel of the target's tokens is moved
/// towards the reference's mean and standard deviation at the same block and sigma. Only per-channel statistics
/// cross over, so nothing positional (no object) can.
pub struct AdaIn {
    /// f32 [blocks][2][F]: column sums and sums of squares of the reference pass's block outputs
    pub stats: DevBuf,
    /// Reference tokens the sums are over.
    pub rows: usize,
    pub lambda: f32,
    /// Half-open range of blocks.
    pub blocks: (usize, usize),
    /// Reference passes fill `stats`.
    pub capture: bool,
    /// Target passes apply them (set per evaluation).
    pub active: bool,
}

/// Concept steering in cross-attention: each block's cross-attention output gains
/// `alpha * (attn(q, concept) - attn(q, null))`, the change the concept's prompt makes to what each image token reads
/// from the text. Both prompts are encoded once; their keys and values are the steering asset.
pub struct Concept {
    pub concept: Context,
    pub null: Context,
    pub alpha: f32,
    /// Half-open ranges of steps and blocks steered.
    pub steps: (usize, usize),
    pub blocks: (usize, usize),
}

/// One prompt, ready for the blocks.
pub struct Context {
    /// bf16 [len, 1024], adapter output padded to at least 512 rows
    pub ctx: DevBuf,
    /// bf16 [blocks][kv_rows][k | v], normalized: both are timestep independent, so each block's
    /// cross-attention projections run once per prompt instead of once per step
    kv: DevBuf,
    kv_rows: usize,
    pub len: usize,
    /// rows before the zero padding
    real: usize,
}

/// What a model evaluation runs besides the plain model: SnapRef's streams (see [`crate::snapref`]).
#[derive(Clone, Copy)]
pub enum Pass<'a> {
    Plain,
    /// A target evaluation: the adapter's "tgt" LoRA (SnapRef) and its mode, or none (a training-free style reference),
    /// and the references' keys and values when `read` is set. The mode's target branches run only when it is.
    Target { adapter: Option<(&'a Adapter, &'a str)>, read: Option<(&'a RefKv, &'a RefRead)> },
    /// A reference: its "ref" LoRA and the mode's reference branches, recording each block's self-attention k and v at
    /// row `row0` of `out` (if any).
    Reference { adapter: Option<(&'a Adapter, &'a str)>, out: Option<&'a RefKv>, row0: usize },
    /// Refrain: its visits in place of one run of each block, for the image or a picture.
    Refrain(RefrainPass<'a>),
}

/// An evaluation of a Refrain model (see [`crate::refrain`]).
#[derive(Clone, Copy)]
pub struct RefrainPass<'a> {
    pub loops: &'a refrain::Loops,
    pub first: &'a refrain::First,
    /// The image reads the pictures.
    pub read: Option<RefrainRead<'a>>,
    /// A picture: keep each visit's self-attention keys and values from this row on.
    pub out: Option<(&'a RefKv, usize)>,
}

/// How a Refrain evaluation reads the pictures, whose keys and values are by visit.
#[derive(Clone, Copy)]
pub struct RefrainRead<'a> {
    pub kv: &'a RefKv,
    /// Its `firsts` are slots of the 40-call schedule.
    pub read: &'a RefRead,
    /// The reader's column for the pictures' mode ([`refrain::reader_slot`]).
    pub reader_slot: usize,
    /// Two characters side by side, the first two pictures: the image's width in tokens, and which side reads which.
    pub placement: Option<(usize, refrain::Placement)>,
}

impl Pass<'_> {
    /// The adapter, the stream, and the mode whose branches run.
    fn lora(&self) -> Option<(&Adapter, LoraStream, Option<&str>)> {
        match *self {
            Pass::Plain | Pass::Refrain(_) => None,
            Pass::Target { adapter, read } => adapter.map(|(a, mode)| (a, LoraStream::Tgt, read.map(|_| mode))),
            Pass::Reference { adapter, .. } => adapter.map(|(a, mode)| (a, LoraStream::Ref, Some(mode))),
        }
    }
}

/// [`Dit::time`]'s embeddings of a timestep.
struct TimeEmb {
    /// bf16 [F], normalized
    tn: DevBuf,
    /// bf16 [3F], the AdaLN LoRA
    lora: DevBuf,
    /// silu(tn): int8 and its scale, or bf16 for bf16 modulations
    a8t: DevBuf,
    ast: DevBuf,
}

/// File prefix of the diffusion model's keys, if `st` looks like Anima.
pub fn key_prefix(has: impl Fn(&str) -> bool) -> Option<&'static str> {
    ["model.diffusion_model.", "net.", ""].into_iter().find(|p| has(&format!("{p}llm_adapter.blocks.0.cross_attn.q_proj.weight")))
}

fn prefix(st: &SafeTensors) -> Result<&'static str> {
    match key_prefix(|k| st.has(k)) {
        Some(p) => Ok(p),
        None => bail!("not an Anima model"),
    }
}

/// How the block projections are held, after [`prepare`] or [`prepare_fp4`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// int8 ConvRot with row scales
    Int8,
    /// [`Format::Int8`], but for the modulations (`adaln_modulation_*`), which are bf16 and run in it, as in ComfyUI
    Int8Bf16Mod,
    /// [`FP4_PROJ`] in NVFP4 and the rest int8 ConvRot, as [`prepare_fp4`] leaves them
    Fp4,
    Bf16,
}

/// The block projections, as the file names them after `blocks.{i}.`.
const PROJ: [&str; 16] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj",
    "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj", "adaln_modulation_self_attn.1", "adaln_modulation_self_attn.2",
    "adaln_modulation_cross_attn.1", "adaln_modulation_cross_attn.2", "adaln_modulation_mlp.1", "adaln_modulation_mlp.2", "mlp.layer1",
    "mlp.layer2"];

/// The block projections an FP4 load holds in NVFP4: every one over the image's tokens. The cross-attention k and v run
/// on the prompt's few rows, and the modulations on one row, so they stay int8.
const FP4_PROJ: [&str; 8] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj",
    "cross_attn.output_proj", "mlp.layer1", "mlp.layer2"];

/// How the block projections are held; `None` for anything [`prepare`] doesn't leave.
pub fn format(st: &SafeTensors) -> Result<Option<Format>> {
    let p = prefix(st)?;
    let nb = n_blocks(st)?;
    let is = |name: &str, dt: Dt, scaled: bool| st.info(name).is_ok_and(|t| t.dtype == dt) && st.has(&format!("{name}_scale")) == scaled;
    let all = |dt: Dt, scaled: bool| (0..nb).all(|i| PROJ.iter().all(|m| is(&format!("{p}blocks.{i}.{m}.weight"), dt, scaled)));
    let fp4 = || {
        (0..nb).all(|i| {
            PROJ.iter().all(|m| {
                let name = format!("{p}blocks.{i}.{m}.weight");
                if FP4_PROJ.contains(m) { is(&name, Dt::U8, true) && st.has(&format!("{name}_block_scale")) } else { is(&name, Dt::I8, true) }
            })
        })
    };
    let bf16_mod = || {
        (0..nb).all(|i| {
            PROJ.iter().all(|m| {
                let name = format!("{p}blocks.{i}.{m}.weight");
                if m.starts_with("adaln_modulation_") { is(&name, Dt::BF16, false) } else { is(&name, Dt::I8, true) }
            })
        })
    };
    Ok(if nb == 0 {
        None
    } else if all(Dt::I8, true) {
        Some(Format::Int8)
    } else if bf16_mod() {
        Some(Format::Int8Bf16Mod)
    } else if fp4() {
        Some(Format::Fp4)
    } else if all(Dt::BF16, false) {
        Some(Format::Bf16)
    } else {
        None
    })
}

/// Ready a file for [`Dit::load`]: the block projections in int8 ConvRot, or in bf16 without `int8_weights` if the file holds
/// floats, and the rest in floats. The modulations stay in bf16 when only they are floats, as in ComfyUI, and with
/// `bf16_mod`: Refrain's repeated visits have their own in bf16.
pub fn prepare(st: &mut SafeTensors, int8_weights: bool, bf16_mod: bool, s0: &Stream) -> Result<()> {
    let p = prefix(st)?;
    let (mods, others): (Vec<_>, Vec<_>) = (0..n_blocks(st)?).flat_map(|i| PROJ.map(|m| format!("{p}blocks.{i}.{m}")))
        .partition(|n| n.contains(".adaln_modulation_"));
    let names = [others.clone(), mods.clone()].concat();
    if !int8_weights {
        formats::blocks(st, "anima", &names, false, s0)?;
    } else {
        let floats = |names: &[String]| -> Result<bool> {
            Ok(names.iter().map(|n| formats::is_float(st, n)).collect::<Result<Vec<_>>>()?.into_iter().all(|f| f))
        };
        if bf16_mod || floats(&mods)? && !floats(&others)? {
            formats::to_int8(st, "anima", &others, s0)?;
            formats::to_bf16(st, "anima", &mods.iter().map(|n| format!("{n}.weight")).collect::<Vec<_>>(), s0)?;
        } else {
            formats::to_int8(st, "anima", &names, s0)?;
        }
    }
    globals_to_bf16(st, &names, s0)
}

/// What is outside the block projections `names` in floats, with the prompt adapter's table in bf16.
fn globals_to_bf16(st: &mut SafeTensors, names: &[String], s0: &Stream) -> Result<()> {
    formats::to_bf16(st, "anima", &[format!("{}llm_adapter.embed.weight", prefix(st)?)], s0)?;
    formats::rest_to_bf16(st, "anima", |_| true, names, s0)
}

/// Hold the block projections of a float file in RAM with [`FP4_PROJ`] in NVFP4 ([`crate::quantize::to_fp4`]) and the rest in
/// int8 ConvRot.
pub fn prepare_fp4(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let p = prefix(st)?;
    let nb = n_blocks(st)?;
    let names = |fp4: bool| -> Vec<String> {
        (0..nb).flat_map(|i| PROJ.iter().filter(|m| FP4_PROJ.contains(m) == fp4).map(move |m| format!("{p}blocks.{i}.{m}")).collect::<Vec<_>>())
            .collect()
    };
    let (fp4, int8) = (names(true), names(false));
    for n in &fp4 {
        if !formats::is_float(st, n)? {
            return Err(crate::lora::Unsupported("FP4 weights (--fp4-weights, or the server's --fp4-yolo) are quantized from a bf16 or fp8 \
                Anima file: load one, or turn FP4 off".into()).into());
        }
    }
    formats::to_int8(st, "anima", &int8, s0)?;
    formats::to_bf16(st, "anima", &fp4.iter().map(|n| format!("{n}.weight")).collect::<Vec<_>>(), s0)?;
    crate::quantize::to_fp4(st, "anima", &fp4, s0)?;
    globals_to_bf16(st, &[fp4, int8].concat(), s0)
}

pub fn block_layout(st: &SafeTensors, i: usize, int8: bool) -> Result<Layout> {
    let p = prefix(st)?;
    let n = |x: &str| format!("{p}blocks.{i}.{x}");
    let mut l = Layout::new();
    // these modules' weights one after another, and their row scales in int8; in NVFP4 each module's own, as `{w}#{j}`,
    // `{w}#{j}_sf` (block scales) and `{sc}#{j}`, since the block scales are stored by tiles of k
    let put = |l: &mut Layout, w: &str, sc: &str, modules: &[String]| -> Result<()> {
        let names = |what: &str| modules.iter().map(|m| format!("{m}.{what}")).collect::<Vec<_>>();
        if st.has(&format!("{}.weight_block_scale", modules[0])) {
            for (j, m) in modules.iter().enumerate() {
                l.raw(st, &format!("{w}#{j}"), &[format!("{m}.weight")])?;
                l.raw(st, &format!("{w}#{j}_sf"), &[format!("{m}.weight_block_scale")])?;
                l.raw(st, &format!("{sc}#{j}"), &[format!("{m}.weight_scale")])?;
            }
            Ok(())
        } else if int8 && st.has(&format!("{}.weight_scale", modules[0])) {
            l.raw(st, w, &names("weight"))?;
            l.raw(st, sc, &names("weight_scale"))
        } else {
            l.bf16(st, w, &names("weight"))
        }
    };
    for (key, a) in [("self", "self_attn"), ("cross", "cross_attn")] {
        let qkv = ["q_proj", "k_proj", "v_proj"].map(|x| n(&format!("{a}.{x}")));
        if key == "self" {
            put(&mut l, "w_self", "s_self", &qkv)?;
        } else {
            put(&mut l, "w_cq", "s_cq", &qkv[..1])?;
            put(&mut l, "w_ckv", "s_ckv", &qkv[1..])?;
        }
        put(&mut l, &format!("wo_{key}"), &format!("so_{key}"), &[n(&format!("{a}.output_proj"))])?;
        l.f32(st, &format!("qn_{key}"), &n(&format!("{a}.q_norm.weight")), 0.0)?;
        l.f32(st, &format!("kn_{key}"), &n(&format!("{a}.k_norm.weight")), 0.0)?;
    }
    // the three modulations (self attention, cross attention, MLP) one after another, so each layer is one GEMM
    for layer in 1..=2 {
        let modules = ["self_attn", "cross_attn", "mlp"].map(|a| n(&format!("adaln_modulation_{a}.{layer}")));
        put(&mut l, &format!("w_mod_{layer}"), &format!("s_mod_{layer}"), &modules)?;
    }
    put(&mut l, "w_l1", "s_l1", &[n("mlp.layer1")])?;
    put(&mut l, "w_l2", "s_l2", &[n("mlp.layer2")])?;
    Ok(l)
}

/// Everything outside the blocks (the LLM adapter too): small enough to always stay in VRAM.
pub fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let p = prefix(st)?;
    let n = |x: &str| format!("{p}{x}");
    let mut g = Layout::new();
    for (key, name) in [("x_w", "x_embedder.proj.1.weight"), ("t1", "t_embedder.1.linear_1.weight"), ("t2", "t_embedder.1.linear_2.weight"),
        ("fm1", "final_layer.adaln_modulation.1.weight"), ("fm2", "final_layer.adaln_modulation.2.weight"), ("fl", "final_layer.linear.weight"),
        ("a_out_w", "llm_adapter.out_proj.weight"), ("a_out_b", "llm_adapter.out_proj.bias")]
    {
        g.bf16(st, key, &[n(name)])?;
    }
    g.f32(st, "tn", &n("t_embedding_norm.weight"), 0.0)?;
    g.f32(st, "a_norm", &n("llm_adapter.norm.weight"), 0.0)?;
    for i in 0..A_LAYERS {
        let b = |x: &str| n(&format!("llm_adapter.blocks.{i}.{x}"));
        let key = |x: &str| format!("a{i}_{x}");
        for (norm, name) in [("ns", "norm_self_attn"), ("nc", "norm_cross_attn"), ("nm", "norm_mlp")] {
            g.f32(st, &key(norm), &b(&format!("{name}.weight")), 0.0)?;
        }
        g.bf16(st, &key("sqkv"), &[b("self_attn.q_proj.weight"), b("self_attn.k_proj.weight"), b("self_attn.v_proj.weight")])?;
        g.bf16(st, &key("so"), &[b("self_attn.o_proj.weight")])?;
        g.f32(st, &key("sqn"), &b("self_attn.q_norm.weight"), 0.0)?;
        g.f32(st, &key("skn"), &b("self_attn.k_norm.weight"), 0.0)?;
        g.bf16(st, &key("cq"), &[b("cross_attn.q_proj.weight")])?;
        g.bf16(st, &key("ckv"), &[b("cross_attn.k_proj.weight"), b("cross_attn.v_proj.weight")])?;
        g.bf16(st, &key("co"), &[b("cross_attn.o_proj.weight")])?;
        g.f32(st, &key("cqn"), &b("cross_attn.q_norm.weight"), 0.0)?;
        g.f32(st, &key("ckn"), &b("cross_attn.k_norm.weight"), 0.0)?;
        for (x, name) in [("m0w", "mlp.0.weight"), ("m0b", "mlp.0.bias"), ("m2w", "mlp.2.weight"), ("m2b", "mlp.2.bias")] {
            g.bf16(st, &key(x), &[b(name)])?;
        }
    }
    Ok(g)
}

pub fn n_blocks(st: &SafeTensors) -> Result<usize> {
    let p = prefix(st)?;
    Ok((0..).take_while(|i| st.has(&format!("{p}blocks.{i}.mlp.layer1.weight"))).count())
}

/// Rough activation footprint of one denoising step (bytes) for `l` image tokens.
pub fn step_activation_bytes(l: usize, int8: bool) -> usize {
    // The MLP reuses QKV storage. Attention scratch and projection inputs share a buffer too.
    let input = MLP * if int8 { 1 } else { 2 };
    let product = if int8 { 0 } else { F * 2 };
    l * (product + F * 2 /*x*/ + F * 2 /*attn*/ + MLP * 2 + input.max(4 * F * 2) + TOK * 2 + 8) + (128 << 20)
}

/// Rope table [L][64][(cos, sin)] for a ht x wt grid: 22 temporal, 21 height and 21 width pairs.
fn rope_table(ht: usize, wt: usize) -> Vec<f32> {
    rope_positions(ht, wt, 0.0, 0, 0)
}

/// [`rope_table`] for frame `t`, the grid's first row and column at `h0` and `w0` (SnapRef's reference).
fn rope_positions(ht: usize, wt: usize, t: f32, h0: i64, w0: i64) -> Vec<f32> {
    let (dim_h, dim_t) = (42usize, 44usize);
    let ntk = ROPE_EXTRAPOLATION.powf(dim_h as f64 / (dim_h - 2) as f64);
    let theta = (10000.0 * ntk) as f32;
    let spatial: Vec<f32> = (0..dim_h / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / dim_h as f32)).collect();
    // the temporal extrapolation ratio is 1
    let temporal: Vec<f32> = (0..dim_t / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / dim_t as f32)).collect();
    let mut table = Vec::with_capacity(ht * wt * HD);
    for y in 0..ht {
        for x in 0..wt {
            for f in &temporal {
                let a = t * f;
                table.extend_from_slice(&[a.cos(), a.sin()]);
            }
            for pos in [y as i64 + h0, x as i64 + w0] {
                for f in &spatial {
                    let a = pos as f32 * f;
                    table.extend_from_slice(&[a.cos(), a.sin()]);
                }
            }
        }
    }
    table
}

/// Adapter rope [rows][32][(cos, sin)].
fn adapter_rope(rows: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(rows * A_HD);
    for pos in 0..rows {
        for j in 0..A_HD / 2 {
            let inv = 1.0f32 / A_THETA.powf((2 * j) as f32 / A_HD as f32);
            let a = inv * pos as f32;
            // RotaryEmbedding returns these in the activation dtype
            t.extend_from_slice(&[bf16::from_f32(a.cos()).to_f32(), bf16::from_f32(a.sin()).to_f32()]);
        }
    }
    t
}

/// Cosmos `Timesteps`: cos first, then sin, timestep is sigma itself (multiplier 1).
fn timestep_embedding(sigma: f32) -> Vec<u8> {
    let half = F / 2;
    let neg_log = -(10000f64.ln()) as f32;
    let mut e = vec![0f32; F];
    for i in 0..half {
        let a = sigma * (neg_log * i as f32 / half as f32).exp();
        e[i] = a.cos();
        e[half + i] = a.sin();
    }
    e.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect()
}

impl Dit {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let (int8, mod_int8, fp4) = match format(st)? {
            Some(f) => (f != Format::Bf16, !matches!(f, Format::Bf16 | Format::Int8Bf16Mod), f == Format::Fp4),
            None => bail!("Anima blocks that are neither int8 ConvRot nor bf16"),
        };
        let layouts = (0..n_blocks(st)?).map(|i| block_layout(st, i, int8)).collect::<Result<Vec<_>>>()?;
        let p = plan(&layouts, block_budget, slots);
        let blocks = WeightSet::load("anima blocks", st, layouts, p, threads)?;
        Ok(Dit { prefix: prefix(st)?.to_string(), globals, gl, blocks, int8, mod_int8, fp4, attn_variant: 0, int8_attn: true, fp4_attn: false, lossy: false, mods: HashMap::new(), prof: crate::prof::Prof::new(),
            step: None, negative: false, recorder: None, sampler: None, steer: Vec::new(), concept: None, ref_blocks: (0, usize::MAX), adain: None })
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// Everywhere this model keeps weights.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Buf(&self.globals, &self.gl)]
    }

    /// The file's key prefix.
    pub fn prefix(&self) -> String {
        self.prefix.clone()
    }

    /// Whether the blocks hold int8 weights (FP4 ones too: their small projections are int8).
    pub fn is_int8(&self) -> bool {
        self.int8
    }

    /// Whether the blocks' projections over the image's tokens are NVFP4.
    pub fn is_fp4(&self) -> bool {
        self.fp4
    }

    /// Forget what was derived from the weights.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    /// LLM adapter: Qwen3 hidden states (f32 [lq, 1024]) + T5 ids -> bf16 [ids, 1024].
    fn adapter(&self, st_file: &SafeTensors, qwen: &DevBuf, lq: usize, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let l = ids.len();
        let (d, m, lqi) = (CTX as i64, l as i32, lq as i32);
        let table = st_file.bytes(&format!("{}llm_adapter.embed.weight", self.prefix))?;
        let mut emb = Vec::with_capacity(l * CTX * 2);
        for &t in ids {
            if t as usize >= VOCAB {
                bail!("T5 token {t} is out of range");
            }
            emb.extend_from_slice(&table[t as usize * CTX * 2..(t as usize + 1) * CTX * 2]);
        }
        let x = DevBuf::alloc_async(l * CTX * 2, st)?;
        x.upload(0, &emb, st)?;
        let cond = DevBuf::alloc_async(lq * CTX * 2, st)?;
        k!(gpu_f32_to_bf16(qwen.ptr(), cond.ptr(), (lq * CTX) as i64, s(st)))?;
        let rope = adapter_rope(l.max(lq));
        let rope_d = DevBuf::alloc_async(rope.len() * 4, st)?;
        rope_d.upload(0, &crate::st::f32_bytes(&rope), st)?;

        let h = DevBuf::alloc_async(l * A_MLP * 2, st)?;
        let y = DevBuf::alloc_async(l * A_MLP * 2, st)?;
        let attn = DevBuf::alloc_async(l * CTX * 2, st)?;
        let qkv = DevBuf::alloc_async(l * 3 * CTX * 2, st)?;
        let kv = DevBuf::alloc_async(lq * 2 * CTX * 2, st)?;
        let scale = 1.0 / (A_HD as f32).sqrt();
        let (ad, ah, xp) = (A_HD as i32, A_H as i32, x.ptr());
        let gemm = |a: PM, w: PM, bias: PM, out: PM, rows: usize, n: usize, kk: usize| -> Result<()> {
            k!(gpu_gemm(a, kk as i64, w, kk as i64, out, n as i64, bias, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16,
                1.0, 0.0, s(st)))
        };
        let nil = std::ptr::null_mut();
        for i in 0..A_LAYERS {
            let g = |x: &str| self.g(&format!("a{i}_{x}"));
            let rms = |key: &str| -> Result<()> {
                k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, d, null(), 0, 0, g(key), EPS, null(), null(), h.ptr(), d, m,
                    CTX as i32, s(st)))
            };
            // self attention
            rms("ns")?;
            gemm(h.ptr(), g("sqkv"), nil, qkv.ptr(), l, 3 * CTX, CTX)?;
            let q = qkv.ptr();
            k!(gpu_qk_norm_rope(DT_BF16, ad, q, (3 * CTX) as i64, 0, CTX as i32, ah, ah, g("sqn"), g("skn"), EPS,
                rope_d.ptr(), 2, m, s(st)))?;
            k!(gpu_attn_small(DT_BF16, q, (3 * CTX) as i64, off(q, CTX * 2), off(q, 2 * CTX * 2), (3 * CTX) as i64, ah, ah,
                ad, m, m, attn.ptr(), d, scale, 0, s(st)))?;
            gemm(attn.ptr(), g("so"), nil, y.ptr(), l, CTX, CTX)?;
            k!(gpu_add_gated_bf16(xp, d, y.ptr(), d, null(), m, CTX as i32, s(st)))?;
            // cross attention on the Qwen3 states
            rms("nc")?;
            gemm(h.ptr(), g("cq"), nil, qkv.ptr(), l, CTX, CTX)?;
            k!(gpu_qk_norm_rope(DT_BF16, ad, qkv.ptr(), d, 0, 0, ah, 0, g("cqn"), null(), EPS, rope_d.ptr(), 2, m, s(st)))?;
            gemm(cond.ptr(), g("ckv"), nil, kv.ptr(), lq, 2 * CTX, CTX)?;
            k!(gpu_qk_norm_rope(DT_BF16, ad, kv.ptr(), (2 * CTX) as i64, 0, 0, 0, ah, null(), g("ckn"), EPS, rope_d.ptr(), 2,
                lqi, s(st)))?;
            k!(gpu_attn_small(DT_BF16, qkv.ptr(), d, kv.ptr(), off(kv.ptr(), CTX * 2), (2 * CTX) as i64, ah, ah, ad, m, lqi,
                attn.ptr(), d, scale, 0, s(st)))?;
            gemm(attn.ptr(), g("co"), nil, y.ptr(), l, CTX, CTX)?;
            k!(gpu_add_gated_bf16(xp, d, y.ptr(), d, null(), m, CTX as i32, s(st)))?;
            // MLP
            rms("nm")?;
            gemm(h.ptr(), g("m0w"), g("m0b"), y.ptr(), l, A_MLP, CTX)?;
            k!(gpu_prologue_rows(DT_BF16, PRO_GELU, y.ptr(), A_MLP as i64, null(), 0, 0, null(), 0.0, null(), null(), h.ptr(),
                A_MLP as i64, m, A_MLP as i32, s(st)))?;
            gemm(h.ptr(), g("m2w"), g("m2b"), y.ptr(), l, CTX, A_MLP)?;
            k!(gpu_add_gated_bf16(xp, d, y.ptr(), d, null(), m, CTX as i32, s(st)))?;
        }
        gemm(xp, self.g("a_out_w"), self.g("a_out_b"), h.ptr(), l, CTX, CTX)?;
        let out = DevBuf::alloc_async(l * CTX * 2, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, h.ptr(), d, null(), 0, 0, self.g("a_norm"), EPS, null(), null(), out.ptr(), d,
            m, CTX as i32, s(st)))?;
        Ok(out)
    }

    /// Adapter output weighted by the T5 token weights and padded, plus every block's cross k and v.
    pub fn encode_context(&mut self, st_file: &SafeTensors, qwen: &DevBuf, lq: usize, ids: &[u32], weights: &[f32], st: &Stream)
        -> Result<Context> {
        let adapted = self.adapter(st_file, qwen, lq, ids, st)?;
        let mut host = vec![0u8; ids.len() * CTX * 2];
        adapted.download(0, &mut host, st)?;
        let len = ids.len().max(MIN_CTX);
        let mut padded = vec![0u8; len * CTX * 2];
        for (r, row) in host.chunks_exact(CTX * 2).enumerate() {
            for (o, v) in padded[r * CTX * 2..].chunks_exact_mut(2).zip(row.chunks_exact(2)) {
                let x = bf16::from_le_bytes([v[0], v[1]]).to_f32();
                o.copy_from_slice(&bf16::from_f32(x * weights[r]).to_le_bytes());
            }
        }
        let ctx = DevBuf::alloc_async(padded.len(), st)?;
        ctx.upload(0, &padded, st)?;

        let nb = self.blocks.len();
        // Zero padding projects to zero (no bias). Integer dot products don't depend on the row
        // count, so only project and cache the prompt itself. Keep the bf16 GEMM shape unchanged.
        let kv_rows = if self.int8 { ids.len().max(1) } else { len };
        let kv = DevBuf::alloc_async(nb * kv_rows * KV * 2, st)?;
        let a8 = DevBuf::alloc_async(kv_rows * CTX, st)?;
        let asc = DevBuf::alloc_async(kv_rows * 4, st)?;
        if self.int8 {
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, ctx.ptr(), CTX as i64, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(),
                asc.ptr(), kv_rows as i32, CTX as i32, 1, s(st)))?;
        }
        for b in 0..nb {
            let base = self.blocks.acquire(b, st)?;
            let lay = &self.blocks.layouts[b];
            let out = off(kv.ptr(), b * kv_rows * KV * 2);
            if self.int8 {
                k!(gpu_int8_gemm(a8.ptr(), off(base, lay.off("w_ckv")), asc.ptr(), off(base, lay.off("s_ckv")), null(), out,
                    kv_rows as i64, KV as i64, CTX as i64, DT_BF16, s(st)))?;
            } else {
                gemm(ctx.ptr(), off(base, lay.off("w_ckv")), out, kv_rows, KV, CTX, st)?;
            }
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, out, KV as i64, 0, 0, 0, H as i32, null(), off(base, lay.off("kn_cross")),
                EPS, null(), 0, kv_rows as i32, s(st)))?;
            self.blocks.release(b, st)?;
        }
        Ok(Context { ctx, kv, kv_rows, len, real: ids.len() })
    }

    pub fn rope(&self, ht: usize, wt: usize, st: &Stream) -> Result<DevBuf> {
        let rope = rope_table(ht, wt);
        let d = DevBuf::alloc_async(rope.len() * 4, st)?;
        d.upload(0, &crate::st::f32_bytes(&rope), st)?;
        Ok(d)
    }

    /// Cross-attention of `batch` images of `lq` rows each over block `b`'s keys and values of `c`. A non-null `qn`
    /// normalizes q inside int8 or FP4 attention (q in memory is left as it is); null takes q as normalized already.
    #[allow(clippy::too_many_arguments)]
    fn cross_attention(&self, buf: &DevBuf, c: &Context, b: usize, out: PM, ws: PM, batch: usize, lq: usize, qn: P, st: &Stream)
        -> Result<()> {
        let q = buf.ptr();
        let sink = self.lossy && self.int8() && c.real > 0 && c.real < c.len;
        let bytes = c.kv_rows * KV * 2;
        let kv = c.kv.at(b * bytes);
        // Restore the original sequence before quantization and softmax, including the anchor
        // selection on int8. Only --lossy counts padding in the denominator alone.
        let kv = if !sink && c.kv_rows < c.len {
            let start = batch * lq * F * 2;
            debug_assert!(start + c.len * KV * 2 <= buf.size());
            cuda::memcpy_d2d(buf.at(start), kv, bytes, st)?;
            k!(gpu_zero_f32(buf.at(start + bytes), ((c.len * KV * 2 - bytes) / 4) as i64, s(st)))?;
            buf.at(start)
        } else {
            kv
        };
        if self.fp4_attn {
            // every image at once: the FP4 quantizers take k and v's zero batch stride
            let (hi, hs, sc, ib, fi, kr) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), (lq * F) as i64, F as i64, KV as i64);
            return k!(gpu_fp4_attn_norm_rope(q, kv, off(kv, F * 2), out, ws, batch as i32, lq as i32, c.len as i32, hi, hi, ib, fi, hs,
                0, kr, hs, 0, kr, hs, ib, fi, hs, sc, qn, null(), EPS, null(), s(st)));
        }
        if !sink && qn.is_null() {
            return self.attention(q, kv, off(kv, F * 2), out, ws, batch, lq, c.len, F, KV, true, st);
        }
        // Every image reads the same prompt. Flatten only whole 128-row query tiles so
        // quantization groups never cross image boundaries. Leave sink attention unchanged.
        let (batch, lq) = if !sink && lq % 128 == 0 { (1, batch * lq) } else { (batch, lq) };
        let (hi, hs, sc, ib, fi) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), (lq * F) as i64, F as i64);
        for i in 0..batch {
            let at = i * lq * F * 2;
            if sink {
                k!(gpu_int8_attn_sink(off(q, at), kv, off(kv, F * 2), off(out, at), ws, 1, lq as i32, c.real as i32, hi, hi, ib, fi, hs,
                    0, KV as i64, hs, 0, KV as i64, hs, ib, fi, hs, sc, (c.len - c.real) as f32, qn, EPS, s(st)))?;
            } else {
                k!(gpu_int8_attn_norm_rope(off(q, at), kv, off(kv, F * 2), off(out, at), ws, 1, lq as i32, c.len as i32, hi, hi, ib, fi,
                    hs, 0, KV as i64, hs, 0, KV as i64, hs, ib, fi, hs, sc, qn, null(), EPS, null(), 0, s(st)))?;
            }
        }
        Ok(())
    }

    /// Int8 attention, and not FP4.
    fn int8(&self) -> bool {
        self.int8_attn && !self.fp4_attn
    }

    /// Attention of `batch` images of `lq` rows each. `shared_kv`: every image reads the same keys and values.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: PM, kp: PM, vp: PM, out: PM, ws: PM, batch: usize, lq: usize, lk: usize, q_row: usize, kv_row: usize,
        shared_kv: bool, st: &Stream) -> Result<()> {
        let (hi, hs, sc, b) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32);
        let (qb, qr, kr) = ((lq * q_row) as i64, q_row as i64, kv_row as i64);
        let kb = if shared_kv { 0 } else { (lk * kv_row) as i64 };
        let (ob, or) = ((lq * F) as i64, F as i64);
        if self.int8() && shared_kv && batch > 1 {
            // its quantizer takes no zero stride; the prompt's keys are few, so each image goes alone
            for i in 0..batch {
                self.attention(off(q, i * lq * q_row * 2), kp, vp, off(out, i * lq * F * 2), ws, 1, lq, lk, q_row, kv_row, true, st)?;
            }
            return Ok(());
        }
        if self.fp4_attn {
            k!(gpu_fp4_attn(q, kp, vp, out, ws, b, lq as i32, lk as i32, hi, hi, qb, qr, hs, kb, kr, hs, kb, kr, hs, ob, or, hs,
                sc, s(st)))
        } else if self.int8_attn {
            k!(gpu_int8_attn(q, kp, vp, out, ws, b, lq as i32, lk as i32, hi, hi, qb, qr, hs, kb, kr, hs, kb, kr, hs, ob, or, hs,
                sc, s(st)))
        } else {
            k!(gpu_flash_attn(q, kp, vp, out, ws, b, lq as i32, lk as i32, hi, hi, qb, qr, hs, kb, kr, hs, kb, kr, hs, ob, or, hs,
                sc, self.attn_variant, s(st)))
        }
    }

    /// The timestep embedding at `sigma`: its normalized form (plus `add`, SnapRef's mode embedding), the AdaLN LoRA,
    /// and silu of the former for the modulation MLPs, quantized for int8 ones.
    fn time(&self, sigma: f32, add: Option<PM>, st: &Stream) -> Result<TimeEmb> {
        let fi = F as i64;
        // t_emb = norm(sinusoid); adaln_lora = linear_2(silu(linear_1(sinusoid)))
        let emb = DevBuf::alloc_async(F * 2, st)?;
        emb.upload(0, &timestep_embedding(sigma), st)?;
        let t1 = DevBuf::alloc_async(F * 2, st)?;
        let t2 = DevBuf::alloc_async(F * 2, st)?;
        let lora = DevBuf::alloc_async(MOD * 2, st)?;
        let tn = DevBuf::alloc_async(F * 2, st)?;
        k!(gpu_gemm(emb.ptr(), fi, self.g("t1"), fi, t1.ptr(), fi, null(), 1, fi, fi, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_prologue_rows(DT_BF16, PRO_SILU, t1.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), t2.ptr(), fi, 1,
            F as i32, s(st)))?;
        k!(gpu_gemm(t2.ptr(), fi, self.g("t2"), fi, lora.ptr(), MOD as i64, null(), 1, MOD as i64, fi, 1, DT_BF16, DT_BF16, 1.0, 0.0,
            s(st)))?;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, emb.ptr(), fi, null(), 0, 0, self.g("tn"), EPS, null(), null(), tn.ptr(), fi, 1,
            F as i32, s(st)))?;
        if let Some(e) = add {
            k!(gpu_add_vec_bf16(tn.ptr(), tn.ptr(), e, 0, F as i32, s(st)))?;
        }
        // silu(t_emb) enters all 84 modulation MLPs, so it is made (and quantized) once
        let a8t = DevBuf::alloc_async(F * if self.mod_int8 { 1 } else { 2 }, st)?;
        let ast = DevBuf::alloc_async(4, st)?;
        if self.mod_int8 {
            k!(gpu_quant_rows(DT_BF16, PRO_SILU, tn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8t.ptr(), ast.ptr(), 1,
                F as i32, 1, s(st)))?;
        } else {
            k!(gpu_prologue_rows(DT_BF16, PRO_SILU, tn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8t.ptr(), fi, 1, F as i32,
                s(st)))?;
        }
        Ok(TimeEmb { tn, lora, a8t, ast })
    }

    /// Patch embedding of `batch` latents (f32 [batch, 16, h, w]): bf16 [batch * l, F] tokens, and the token buffer
    /// the final layer reuses.
    fn embed(&self, latent: &DevBuf, batch: usize, h: usize, w: usize, st: &Stream) -> Result<(DevBuf, DevBuf)> {
        let l = (h / PATCH) * (w / PATCH);
        let (rows, plane, fi) = (batch * l, CH * h * w * 4, F as i64);
        // the 17th channel is an all-zero padding mask, so its columns are skipped
        let x = DevBuf::alloc_async(rows * F * 2, st)?;
        let tok = DevBuf::alloc_async(rows * TOK * 2, st)?;
        // cuBLAS picks its algorithm by the rows, so each image keeps its own GEMMs and its result alone
        for i in 0..batch {
            let ti = off(tok.ptr(), i * l * TOK * 2);
            k!(gpu_patchify(off(latent.ptr(), i * plane), ti, CH as i32, h as i32, w as i32, PATCH as i32, s(st)))?;
            k!(gpu_gemm(ti, TOK as i64, self.g("x_w"), (TOK + 4) as i64, off(x.ptr(), i * l * F * 2), fi, null(), l as i64, fi, TOK as i64, 1,
                DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        }
        Ok((x, tok))
    }

    /// One model evaluation of `batch` latents (f32 [batch, 16, H, W]) that share the prompt: writes the denoised ones
    /// to `den`. `pass` adds SnapRef's target stream.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, h: usize, w: usize, c: &Context, rope: &DevBuf, sigma: f32, den: &DevBuf,
        st: &Stream, pass: &Pass, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        if h % PATCH != 0 || w % PATCH != 0 {
            bail!("latent size must be even");
        }
        if matches!(pass, Pass::Reference { .. } | Pass::Refrain(RefrainPass { out: Some(_), .. })) {
            bail!("a reference pass goes through encode_reference");
        }
        let l = (h / PATCH) * (w / PATCH);
        let rows = batch * l;
        let plane = CH * h * w * 4;
        let (fi, m, nil) = (F as i64, rows as i32, std::ptr::null_mut());
        self.prof.mark("start", st)?;
        let t = self.time(sigma, None, st)?;
        let (x, tok) = self.embed(latent, batch, h, w, st)?;
        self.prof.mark("embed", st)?;
        if let Some(p) = probe.as_mut() {
            p("x_embedder_out", &x, rows * F * 2);
        }
        self.blocks(&x, batch, l, c, rope.ptr(), &t, Some(sigma), pass, st, &mut probe)?;

        // final layer: (1 + scale) * norm(x) + shift -> linear
        let xp = x.ptr();
        let normed = DevBuf::alloc_async(rows * F * 2, st)?;
        let ts = DevBuf::alloc_async(F * 2, st)?;
        let a256 = DevBuf::alloc_async(ADALN * 2, st)?;
        let fm = DevBuf::alloc_async(2 * F * 2, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_SILU, t.tn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), ts.ptr(), fi, 1, F as i32,
            s(st)))?;
        k!(gpu_gemm(ts.ptr(), fi, self.g("fm1"), fi, a256.ptr(), ADALN as i64, nil, 1, ADALN as i64, fi, 1, DT_BF16, DT_BF16, 1.0, 0.0,
            s(st)))?;
        k!(gpu_gemm(a256.ptr(), ADALN as i64, self.g("fm2"), ADALN as i64, fm.ptr(), (2 * F) as i64, nil, 1, (2 * F) as i64,
            ADALN as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_add_vec_bf16(fm.ptr(), fm.ptr(), t.lora.ptr(), 0, (2 * F) as i32, s(st)))?;
        k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, xp, fi, null(), 0, 0, null(), EPS, off(fm.ptr(), F * 2), fm.ptr(), normed.ptr(), fi,
            m, F as i32, s(st)))?;
        for i in 0..batch {
            k!(gpu_gemm(off(normed.ptr(), i * l * F * 2), fi, self.g("fl"), fi, off(tok.ptr(), i * l * TOK * 2), TOK as i64, nil, l as i64,
                TOK as i64, fi, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final_tokens", &tok, rows * TOK * 2);
        }
        for i in 0..batch {
            k!(gpu_unpatch_denoised(off(tok.ptr(), i * l * TOK * 2), TOK as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane),
                CH as i32, h as i32, w as i32, PATCH as i32, sigma, s(st)))?;
        }
        self.prof.mark("head", st)?;
        self.prof.report("step", st)?;
        Ok(())
    }

    /// SnapRef's reference stream for one reference (f32 [16, h, w] latent at model scale): sigma 0, the adapter's
    /// "ref" LoRA and `mode`'s embedding, RoPE frame `ref_t` centred on a target of `target` latent pixels, prompted
    /// by `c` (the caption). Every block's self-attention k and v go to `out` from row `row0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reference(&mut self, latent: &DevBuf, h: usize, w: usize, target: (usize, usize), c: &Context, adapter: &Adapter,
        mode: &str, out: &RefKv, row0: usize, st: &Stream) -> Result<()> {
        if h % PATCH != 0 || w % PATCH != 0 {
            bail!("reference latent size must be even");
        }
        let (ht, wt) = (h / PATCH, w / PATCH);
        if row0 + ht * wt > out.rows || out.row_bytes != KV * 2 {
            bail!("reference keys don't fit their cache");
        }
        let (h0, w0) = snapref::offset(target, (ht, wt));
        let table = rope_positions(ht, wt, adapter.ref_t, h0, w0);
        let rope = DevBuf::alloc_async(table.len() * 4, st)?;
        rope.upload(0, &crate::st::f32_bytes(&table), st)?;
        adapter.check_mode(mode)?;
        let t = self.time(0.0, adapter.mode_embed(mode, F)?, st)?;
        let (x, _) = self.embed(latent, 1, h, w, st)?;
        self.blocks(&x, 1, ht * wt, c, rope.ptr(), &t, None, &Pass::Reference { adapter: Some((adapter, mode)), out: Some(out), row0 }, st,
            &mut None)
    }

    /// [`Self::encode_reference`] on a Refrain model, for a picture of `role`: every visit's keys and values go to
    /// `pass.out`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_refrain_reference(&mut self, latent: &DevBuf, h: usize, w: usize, target: (usize, usize), c: &Context, role: &str,
        pass: RefrainPass, st: &Stream) -> Result<()> {
        if h % PATCH != 0 || w % PATCH != 0 {
            bail!("reference latent size must be even");
        }
        let (ht, wt) = (h / PATCH, w / PATCH);
        if pass.out.is_none_or(|(out, row0)| row0 + ht * wt > out.rows || out.row_bytes != KV * 2) {
            bail!("reference keys don't fit their cache");
        }
        let (h0, w0) = snapref::offset(target, (ht, wt));
        let table = rope_positions(ht, wt, refrain::REF_T, h0, w0);
        let rope = DevBuf::alloc_async(table.len() * 4, st)?;
        rope.upload(0, &crate::st::f32_bytes(&table), st)?;
        let t = self.time(0.0, Some(pass.loops.mode_embed(role)?), st)?;
        let (x, _) = self.embed(latent, 1, h, w, st)?;
        self.blocks(&x, 1, ht * wt, c, rope.ptr(), &t, None, &Pass::Refrain(pass), st, &mut None)
    }

    /// A training-free style reference: `latent` (f32 [16, h, w], already noised to `sigma`) through the plain model at
    /// `sigma`, prompted by `c`, as RoPE frame `frame` centred on a target of `target` latent pixels. Every block's
    /// self-attention k and v go to `out` from row 0, if given (for shared attention).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_style_reference(&mut self, latent: &DevBuf, h: usize, w: usize, target: (usize, usize), sigma: f32, frame: f32,
        c: &Context, out: Option<&RefKv>, st: &Stream) -> Result<()> {
        if h % PATCH != 0 || w % PATCH != 0 {
            bail!("reference latent size must be even");
        }
        let (ht, wt) = (h / PATCH, w / PATCH);
        if out.is_some_and(|out| ht * wt > out.rows || out.row_bytes != KV * 2) {
            bail!("reference keys don't fit their cache");
        }
        let (h0, w0) = snapref::offset(target, (ht, wt));
        let table = rope_positions(ht, wt, frame, h0, w0);
        let rope = DevBuf::alloc_async(table.len() * 4, st)?;
        rope.upload(0, &crate::st::f32_bytes(&table), st)?;
        let t = self.time(sigma, None, st)?;
        let (x, _) = self.embed(latent, 1, h, w, st)?;
        self.blocks(&x, 1, ht * wt, c, rope.ptr(), &t, Some(sigma), &Pass::Reference { adapter: None, out, row0: 0 }, st, &mut None)
    }

    /// The transformer blocks over `x` (bf16 [batch * l, F] tokens), in place. `sigma` keys the modulation cache; the
    /// reference stream (`None`) computes its own. A reference pass stops once the last block's keys are recorded.
    #[allow(clippy::too_many_arguments)]
    fn blocks(&mut self, x: &DevBuf, batch: usize, l: usize, c: &Context, rope: PM, t: &TimeEmb, sigma: Option<f32>, pass: &Pass,
        st: &Stream, probe: &mut Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        let rows = batch * l;
        let (fi, m) = (F as i64, rows as i32);
        let lora = pass.lora();
        let refr = match pass {
            Pass::Refrain(r) => Some(*r),
            _ => None,
        };
        let read = match pass {
            Pass::Target { read: Some((kv, r)), .. } => Some((*kv, *r)),
            Pass::Refrain(RefrainPass { read: Some(r), .. }) => Some((r.kv, r.read)),
            _ => None,
        };
        // a pass over a reference, and where its keys and values go
        let is_ref = matches!(pass, Pass::Reference { .. } | Pass::Refrain(RefrainPass { out: Some(_), .. }));
        let record = match pass {
            Pass::Reference { out, row0, .. } => out.map(|out| (out, *row0)),
            Pass::Refrain(r) => r.out,
            _ => None,
        };
        // The blocks in the order they run, each with its place in the depth, from which a late reference is read.
        // Refrain runs some of them again.
        let visits: Vec<(usize, usize)> = match refr {
            Some(r) => r.loops.visits.iter().map(|v| (v.block, v.slot)).collect(),
            None => (0..self.blocks.len()).map(|b| (b, b)).collect(),
        };
        let nv = visits.len();
        if refr.is_some() && self.mod_int8 {
            bail!("Refrain's modulations run in bf16");
        }

        // int8 blocks quantize each projection's input to a8; bf16 ones write it to a8 in bf16 and project into y; FP4 ones
        // write its e2m1 values to a8 and their block scales to sf, by tiles of 128 rows
        let (int8, fp4) = (self.int8, self.fp4);
        if fp4 && (lora.is_some() || refr.is_some()) {
            return Err(crate::lora::Unsupported("SnapRef's LoRAs on Anima's FP4 weights".into()).into());
        }
        let rpad = rows.div_ceil(128) * 128;
        let sf = DevBuf::alloc_async(if fp4 { rpad * MLP / 16 } else { 0 }, st)?;
        let y = DevBuf::alloc_async(if int8 { 0 } else { rows * F * 2 }, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let attn = DevBuf::alloc_async(rows * F * 2, st)?;
        // All attention reads finish on this stream before the MLP writes its hidden rows.
        // Cross-attention uses the space after Q for one short prompt's padded KV, including
        // concept and null prompts. Only very small images need more space than the MLP.
        let cross = rows * F + MIN_CTX * KV;
        let hid = DevBuf::alloc_async((rows * MLP.max(QKV)).max(cross) * 2, st)?;
        let a8y = DevBuf::alloc_async(3 * ADALN, st)?;
        let asy = DevBuf::alloc_async(3 * 4, st)?;
        let y256 = DevBuf::alloc_async(3 * ADALN * 2, st)?;
        let y3 = DevBuf::alloc_async(3 * 3 * MOD * 2, st)?;
        let cached = sigma.and_then(|sg| self.mods.remove(&sg.to_bits()));
        let hit = cached.is_some();
        if sigma.is_some() && !hit && self.mods.len() >= MOD_CACHE {
            self.mods.clear();
        }
        let modv = match cached {
            Some(m) => m,
            None if sigma.is_some() => DevBuf::alloc(nv * 3 * MOD * 2)?,
            None => DevBuf::alloc_async(nv * 3 * MOD * 2, st)?,
        };

        // SnapRef's LoRAs: their bf16 inputs, rank-wide intermediates and deltas
        let lora_rank = match (lora, refr) {
            (Some((a, ..)), _) => Some(a.max_rank),
            (_, Some(r)) => Some(r.first.max_rank.max(r.loops.max_rank)),
            _ => None,
        };
        let lora_bufs = match lora_rank {
            Some(rank) => {
                let wide = if is_ref { MLP } else { QKV };
                Some((DevBuf::alloc_async(rows * wide * 2, st)?, DevBuf::alloc_async(rows * 3 * rank.max(1) * 2, st)?,
                    DevBuf::alloc_async(rows * wide * 2, st)?, DevBuf::alloc_async(rows * F * 2, st)?))
            }
            None => None,
        };
        // the references' keys: prepended in a copy of each image's (plain), or a group of their own each (biased); a
        // block reads only the references it reaches (Mix's style pictures start late)
        let placement = refr.and_then(|r| r.read).and_then(|r| r.placement);
        if placement.is_some() && read.is_some_and(|(kv, _)| kv.sizes.len() < 2) {
            bail!("Refrain's placement needs two character pictures");
        }
        let cat = match read {
            Some((kv, r)) if r.plain() => Some(DevBuf::alloc_async(batch * (kv.rows + l) * KV * 2, st)?),
            _ => None,
        };
        let merge = match read {
            Some((kv, r)) if !r.plain() => {
                let depth = visits.iter().map(|v| v.1 + 1).max().unwrap_or(0);
                // a side of a split image reads around the other side's picture, which can part a group in two
                let n = if placement.is_some() { kv.sizes.len() } else { r.most_groups(&kv.sizes, depth) } + 1;
                if n > MERGE_GROUPS {
                    bail!("SnapRef: {} references of different strengths (at most {})", n - 1, MERGE_GROUPS - 1);
                }
                Some((DevBuf::alloc_async(n * rows * F * 2, st)?, DevBuf::alloc_async(n * batch * H * l * 4, st)?))
            }
            _ => None,
        };

        // flash attention only needs a softmax scratch; int8 and FP4 attention quantize q, k and v into it
        // every key count a block's self-attention can see: its own, and its own after each block's references
        let mut lk_self = vec![l];
        if let (Some((kv, r)), Some(_)) = (read, &cat) {
            lk_self.extend(visits.iter().map(|&(_, at)| l + r.groups(&kv.sizes, at).iter().map(|g| g.1).sum::<usize>()));
        }
        let ws_bytes = if self.fp4_attn {
            let need = |lk: usize| unsafe { crate::ffi::gpu_fp4_attn_workspace(batch as i32, H as i32, H as i32, l as i32, lk as i32) } as usize;
            lk_self.iter().map(|&lk| need(lk)).max().unwrap_or(0).max(need(c.len))
                .max(self.concept.as_ref().map_or(0, |cc| need(cc.concept.len.max(cc.null.len))))
        } else if self.int8_attn {
            unsafe {
                let b = batch as i32;
                lk_self.iter().map(|&lk| crate::ffi::gpu_int8_attn_workspace(b, H as i32, H as i32, l as i32, lk as i32)).max().unwrap_or(0)
                    .max(crate::ffi::gpu_int8_attn_workspace(b, H as i32, H as i32, l as i32, c.len as i32))
                    .max(self.concept.as_ref().map_or(0, |cc| crate::ffi::gpu_int8_attn_workspace(b, H as i32, H as i32, l as i32,
                        cc.concept.len.max(cc.null.len) as i32))) as usize
            }
        } else {
            H * rows * 4
        };
        // Each projection consumes its input before attention starts. The next input
        // is quantized only after attention has finished using its workspace.
        let input_bytes = rows * MLP * if int8 { 1 } else { 2 };
        let a8 = DevBuf::alloc_async(ws_bytes.max(input_bytes), st)?;
        let ws = &a8;
        // concept steering's two cross-attention reads
        let concept_rows = if self.concept.is_some() && sigma.is_some() { rows } else { 1 };
        let (cpt, nul) = (DevBuf::alloc_async(concept_rows * F * 2, st)?, DevBuf::alloc_async(concept_rows * F * 2, st)?);
        let xp = x.ptr();
        let q = hid.ptr();
        // Refrain: a visit's own modulation input, and its reader's shared logits; a split image's q, one side at a time,
        // and that side's output
        let vis = DevBuf::alloc_async(if refr.is_some() { F * 2 } else { 1 }, st)?;
        let shared = DevBuf::alloc_async(H * 4, st)?;
        let side_rows = if placement.is_some() { l } else { 0 };
        let (qs, os) = (DevBuf::alloc_async((side_rows * QKV * 2).max(1), st)?, DevBuf::alloc_async((side_rows * F * 2).max(1), st)?);

        // a bf16 projection of every image's rows: cuBLAS picks its algorithm by the rows, so each keeps its own GEMM
        let float_proj = |a: PM, w: PM, out: PM, n: usize, kk: usize| -> Result<()> {
            for i in 0..batch {
                gemm(off(a, i * l * kk * 2), w, off(out, i * l * n * 2), l, n, kk, st)?;
            }
            Ok(())
        };

        let mut base: PM = std::ptr::null_mut();
        for (i, &(b, at)) in visits.iter().enumerate() {
            if i > 0 && b < visits[i - 1].0 {
                self.blocks.seek(b)?;
            }
            // a block that runs again right away is held until its last run
            if i == 0 || b != visits[i - 1].0 {
                base = self.blocks.acquire(b, st)?;
            }
            let held = visits.get(i + 1).is_some_and(|v| v.0 == b);
            self.prof.mark("stream", st)?;
            let lay = self.blocks.layouts[b].clone();
            let wp = |key: &str| off(base, lay.off(key));
            let bm = off(modv.ptr(), i * 3 * MOD * 2);
            // silu(t_emb), with a visit's depth code added after the silu, as Refrain adds it
            let reader = refr.filter(|r| r.read.is_some()).and_then(|r| r.loops.reader(i));
            let ta = match refr.and_then(|r| r.loops.code(i)) {
                Some(code) if !hit || reader.is_some() => {
                    k!(gpu_add_vec_bf16(vis.ptr(), t.a8t.ptr(), code, 1, F as i32, s(st)))?;
                    vis.ptr()
                }
                _ => t.a8t.ptr(),
            };
            if !hit {
                // The three modulations at once: their first layers as one GEMM, its output quantized as three rows, the
                // second layers as one GEMM of those rows, of which row j keeps its own third, then the LoRA term. Each
                // int8 value is computed as three separate chains compute it.
                if self.mod_int8 {
                    k!(gpu_int8_gemm(t.a8t.ptr(), wp("w_mod_1"), t.ast.ptr(), wp("s_mod_1"), null(), y256.ptr(), 1, (3 * ADALN) as i64, fi,
                        DT_BF16, s(st)))?;
                    k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, y256.ptr(), ADALN as i64, null(), 0, 0, null(), 0.0, null(), null(), a8y.ptr(),
                        asy.ptr(), 3, ADALN as i32, 1, s(st)))?;
                    k!(gpu_int8_gemm(a8y.ptr(), wp("w_mod_2"), asy.ptr(), wp("s_mod_2"), null(), y3.ptr(), 3, (3 * MOD) as i64, ADALN as i64,
                        DT_BF16, s(st)))?;
                } else {
                    gemm(ta, wp("w_mod_1"), y256.ptr(), 1, 3 * ADALN, F, st)?;
                    let second = refr.and_then(|r| r.loops.modulation(i)).unwrap_or_else(|| wp("w_mod_2"));
                    gemm(y256.ptr(), second, y3.ptr(), 3, 3 * MOD, ADALN, st)?;
                }
                k!(gpu_add_vec_rows_bf16(bm, MOD as i64, y3.ptr(), (4 * MOD) as i64, t.lora.ptr(), 3, MOD as i32, s(st)))?;
                if let Some((gates, rows)) = refr.and_then(|r| r.loops.gates(i)) {
                    k!(gpu_scale_rows_bf16(off(bm, 2 * F * 2), MOD as i64, rows as P as *const _, gates as P as *const _, 3, F as i32, s(st)))?;
                }
            }
            let shift = |j: usize| off(bm, j * MOD * 2);
            let scale = |j: usize| off(bm, (j * MOD + F) * 2);
            let gate = |j: usize| off(bm, (j * MOD + 2 * F) * 2);
            let mat = |module: Module| -> Option<(&DevBuf, &Mat)> {
                match refr {
                    Some(r) => r.loops.mat(r.first, i, module),
                    None => lora.and_then(|(a, stream, mode)| a.mat(stream, b, module, mode).map(|mm| (a.buf(), mm))),
                }
            };
            let lb = lora_bufs.as_ref().map(|(xn, lt, dl, yb)| (xn.ptr(), lt.ptr(), dl.ptr(), yb.ptr()));
            // layer norm j's modulated output, as the projections' bf16 input
            let normed = |j: usize, out: PM| -> Result<()> {
                k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, xp, fi, null(), 0, 0, null(), EPS, scale(j), shift(j), out, fi, m, F as i32,
                    s(st)))
            };
            // layer norm j's modulated output in a8, and a projection of it
            let in_norm = |j: usize| -> Result<()> {
                if !int8 {
                    return normed(j, a8.ptr());
                }
                if fp4 {
                    return k!(gpu_quant_rows_fp4(DT_BF16, PRO_LAYERNORM, xp, fi, null(), EPS, scale(j), shift(j), a8.ptr(), sf.ptr(),
                        asc.ptr(), m, F as i32, rpad as i32, 1, s(st)));
                }
                k!(gpu_anima_quant(PRO_LAYERNORM, xp, scale(j), shift(j), EPS, a8.ptr(), asc.ptr(), m, F as i32, s(st)))
            };
            let in_proj = |w: &str, sc: &str, out: PM, n: usize| -> Result<()> {
                if !int8 {
                    return float_proj(a8.ptr(), wp(w), out, n, F);
                }
                if fp4 {
                    // each module its own GEMM into its columns: q, k and v are F wide each
                    let parts = if w == "w_self" { 3 } else { 1 };
                    for j in 0..parts {
                        let (wj, sj) = (format!("{w}#{j}"), format!("{sc}#{j}"));
                        k!(gpu_fp4_gemm(a8.ptr(), sf.ptr(), asc.ptr(), wp(&wj), wp(&format!("{wj}_sf")), wp(&sj), null(), null(), null(),
                            off(out, j * (n / parts) * 2), n as i64, rows as i64, (n / parts) as i64, fi, s(st)))?;
                    }
                    return Ok(());
                }
                k!(gpu_int8_gemm(a8.ptr(), wp(w), asc.ptr(), wp(sc), null(), out, rows as i64, n as i64, fi, DT_BF16, s(st)))
            };
            // an output projection: gate * (W a + lora(a)) added to x, a being `pro` of the input
            let out_proj = |module: Module, w: &str, sc: &str, j: usize, pro: i32, input: PM, width: usize| -> Result<()> {
                let wi = width as i64;
                // a in bf16, written to `to` unless it is the input
                let activated = |to: PM| -> Result<PM> {
                    if pro == PRO_PLAIN {
                        return Ok(input);
                    }
                    k!(gpu_prologue_rows(DT_BF16, pro, input, wi, null(), 0, 0, null(), 0.0, null(), null(), to, wi, m, width as i32, s(st)))?;
                    Ok(to)
                };
                let lora = mat(module).zip(lb);
                if fp4 {
                    k!(gpu_quant_rows_fp4(DT_BF16, pro, input, wi, null(), 0.0, null(), null(), a8.ptr(), sf.ptr(), asc.ptr(), m,
                        width as i32, rpad as i32, 1, s(st)))?;
                    let (w0, s0) = (format!("{w}#0"), format!("{sc}#0"));
                    return k!(gpu_fp4_gemm(a8.ptr(), sf.ptr(), asc.ptr(), wp(&w0), wp(&format!("{w0}_sf")), wp(&s0), null(), gate(j), xp,
                        xp, fi, rows as i64, fi, wi, s(st)));
                }
                if int8 {
                    k!(gpu_anima_quant(pro, input, null(), null(), 0.0, a8.ptr(), asc.ptr(), m, width as i32, s(st)))?;
                    let Some(((a, mm), (xn, lt, dl, yb))) = lora else {
                        return k!(gpu_int8_gemm_residual(a8.ptr(), wp(w), asc.ptr(), wp(sc), null(), gate(j), xp, xp, rows as i64, fi, wi,
                            DT_BF16, s(st)));
                    };
                    k!(gpu_int8_gemm(a8.ptr(), wp(w), asc.ptr(), wp(sc), null(), yb, rows as i64, fi, wi, DT_BF16, s(st)))?;
                    lora_delta(a, mm, activated(xn)?, width, rows, lt, dl, F, st)?;
                    k!(gpu_add_gated_bf16(yb, fi, dl, fi, null(), m, F as i32, s(st)))?;
                    return k!(gpu_add_gated_bf16(xp, fi, yb, fi, gate(j), m, F as i32, s(st)));
                }
                // x + gate * (a @ W^T), each rounded to bf16 as torch does
                let act = activated(a8.ptr())?;
                float_proj(act, wp(w), y.ptr(), F, width)?;
                if let Some(((a, mm), (_, lt, dl, _))) = lora {
                    lora_delta(a, mm, act, width, rows, lt, dl, F, st)?;
                    k!(gpu_add_gated_bf16(y.ptr(), fi, dl, fi, null(), m, F as i32, s(st)))?;
                }
                k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, gate(j), m, F as i32, s(st)))
            };

            // self attention
            self.prof.mark("mod", st)?;
            in_norm(0)?;
            self.prof.mark("quant", st)?;
            in_proj("w_self", "s_self", q, QKV)?;
            if let (Some((a, mm)), Some((xn, lt, dl, _))) = (mat(Module::SelfQkv), lb) {
                normed(0, xn)?;
                lora_delta(a, mm, xn, F, rows, lt, dl, QKV, st)?;
                k!(gpu_add_gated_bf16(q, QKV as i64, dl, QKV as i64, null(), m, QKV as i32, s(st)))?;
            }
            self.prof.mark("gemm qkv", st)?;
            let read_here = read.filter(|_| (self.ref_blocks.0..self.ref_blocks.1).contains(&b))
                .map(|(kv, r)| (kv, r, r.groups(&kv.sizes, at))).filter(|(.., g)| !g.is_empty());
            // plain int8 and FP4 attention normalize q and k in their quantizers; recording and reading references need them
            // in memory
            let fused = (self.int8() || self.fp4_attn) && read_here.is_none() && record.is_none();
            // the RoPE table is one image's
            for i in 0..if fused { 0 } else { batch } {
                k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(q, i * l * QKV * 2), QKV as i64, 0, F as i32, H as i32, H as i32, wp("qn_self"),
                    wp("kn_self"), EPS, rope, 2, l as i32, s(st)))?;
            }
            self.prof.mark("rope", st)?;
            if let Some((out, row0)) = record {
                cuda::memcpy_2d_d2d(off(out.block(i), row0 * KV * 2), KV * 2, off(q, F * 2), QKV * 2, KV * 2, rows, st)?;
                out.store(i, row0, rows, st)?;
                // AdaIN's capture needs the last block's output too
                if i + 1 == nv && !self.adain.as_ref().is_some_and(|ad| ad.capture) {
                    // nothing after the last block's keys reaches them
                    self.blocks.release(b, st)?;
                    break;
                }
            }
            // the references' rows for this visit
            let keys = match &read_here {
                Some((kv, ..)) => kv.load(i, st)?,
                None => std::ptr::null_mut(),
            };
            // Refrain's reader: how much of this visit's attention comes from the pictures, per token and head, from the
            // attention's own input. Its logits stay in the LoRAs' rank-wide buffer, which no LoRA uses before the
            // output projection.
            let reads = match (&reader, &read_here, lb) {
                (Some(rd), Some(_), Some((xn, lt, dl, yb))) => {
                    normed(0, xn)?;
                    k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, xn, fi, null(), 0, 0, null(), 1e-5, null(), null(), dl, fi, m, F as i32, s(st)))?;
                    gemm(dl, rd.location, lt, rows, H, F, st)?;
                    let slot = refr.and_then(|r| r.read).map_or(0, |r| r.reader_slot) as i32;
                    k!(gpu_refrain_reader_bias(rd.time, ta, rd.role, refrain::READER_ROLES as i32, slot, H as i32, F as i32, shared.ptr(), s(st)))?;
                    Some((lt, yb))
                }
                _ => None,
            };
            let split = placement.zip(read_here.as_ref()).and_then(|((width, p), (kv, r, _))| p.cut(at, width).map(|cut| (width, cut, p, *kv, *r)));
            match (&read_here, &cat, &merge) {
                _ if split.is_some() => {
                    // Two characters side by side: each side's queries read its own character and every style picture, and
                    // the whole image. A side is copied out, attended on its own, and its output copied back.
                    let (width, cut, p, kv, r) = split.unwrap();
                    let height = l / width;
                    let (hi, hs, sc) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt());
                    let (qr, kr, or) = (QKV as i64, KV as i64, F as i64);
                    for im in 0..batch {
                        let own = off(q, im * l * QKV * 2);
                        let out = off(attn.ptr(), im * l * F * 2);
                        for (side, (start, stop)) in [(0, cut), (cut, width)].into_iter().enumerate() {
                            let (cols, other) = (stop - start, 1 - p.character(side));
                            let lq = height * cols;
                            let groups = r.groups_where(&kv.sizes, at, |j| j != other);
                            cuda::memcpy_2d_d2d(qs.ptr(), cols * QKV * 2, off(own, start * QKV * 2), width * QKV * 2, cols * QKV * 2, height, st)?;
                            if let Some(cat) = &cat {
                                let read_rows: usize = groups.iter().map(|g| g.1).sum();
                                let mut to = 0;
                                for &(first, size, _) in &groups {
                                    cuda::memcpy_d2d(off(cat.ptr(), to * KV * 2), off(keys, first * KV * 2), size * KV * 2, st)?;
                                    to += size;
                                }
                                cuda::memcpy_2d_d2d(off(cat.ptr(), read_rows * KV * 2), KV * 2, off(own, F * 2), QKV * 2, KV * 2, l, st)?;
                                self.attention(qs.ptr(), cat.ptr(), off(cat.ptr(), F * 2), os.ptr(), ws.ptr(), 1, lq, read_rows + l, QKV, KV,
                                    false, st)?;
                            } else if let Some((outs, lses)) = &merge {
                                let mut mg = MergeGroups { o: [null(); MERGE_GROUPS], lse: [null(); MERGE_GROUPS], bias: [0.0; MERGE_GROUPS] };
                                // the image's own keys, then the pictures'
                                let parts = std::iter::once((off(own, F * 2), off(own, KV * 2), l, qr, 0.0))
                                    .chain(groups.iter().map(|&(first, size, bias)| {
                                        let kp = off(keys, first * KV * 2);
                                        (kp, off(kp, F * 2), size, kr, bias)
                                    }));
                                for (g, (kp, vp, lk, row, bias)) in parts.enumerate() {
                                    let (o, lse) = (off(outs.ptr(), g * lq * F * 2), off(lses.ptr(), g * H * lq * 4));
                                    k!(gpu_flash_attn(qs.ptr(), kp, vp, o, lse, 1, lq as i32, lk as i32, hi, hi, 0, qr, hs, 0, row, hs, 0, row, hs,
                                        0, or, hs, sc, self.attn_variant, s(st)))?;
                                    (mg.o[g], mg.lse[g], mg.bias[g]) = (o as P, lse as P, bias);
                                }
                                k!(gpu_attn_merge(&mg, (groups.len() + 1) as i32, os.ptr(), 1, lq as i32, hi, HD as i32, s(st)))?;
                            }
                            cuda::memcpy_2d_d2d(off(out, start * F * 2), width * F * 2, os.ptr(), cols * F * 2, cols * F * 2, height, st)?;
                        }
                    }
                }
                (Some((_, _, groups)), Some(cat), _) => {
                    let read_rows: usize = groups.iter().map(|g| g.1).sum();
                    let lk = read_rows + l;
                    for i in 0..batch {
                        let dst = off(cat.ptr(), i * lk * KV * 2);
                        let mut at = 0;
                        for &(start, size, _) in groups {
                            cuda::memcpy_d2d(off(dst, at * KV * 2), off(keys, start * KV * 2), size * KV * 2, st)?;
                            at += size;
                        }
                        cuda::memcpy_2d_d2d(off(dst, read_rows * KV * 2), KV * 2, off(q, (i * l * QKV + F) * 2), QKV * 2, KV * 2, l, st)?;
                    }
                    self.attention(q, cat.ptr(), off(cat.ptr(), F * 2), attn.ptr(), ws.ptr(), batch, l, lk, QKV, KV, false, st)?;
                }
                (Some((_, _, groups)), None, Some((outs, lses))) => {
                    let (hi, hs, sc, bi) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32);
                    let (qb, qr) = ((l * QKV) as i64, QKV as i64);
                    let (ob, or) = ((l * F) as i64, F as i64);
                    let o = |g: usize| off(outs.ptr(), g * rows * F * 2);
                    let lse = |g: usize| off(lses.ptr(), g * batch * H * l * 4);
                    let mut mg = MergeGroups { o: [null(); MERGE_GROUPS], lse: [null(); MERGE_GROUPS], bias: [0.0; MERGE_GROUPS] };
                    // the image's own keys
                    k!(gpu_flash_attn(q, off(q, F * 2), off(q, KV * 2), o(0), lse(0), bi, l as i32, l as i32, hi, hi, qb, qr,
                        hs, qb, qr, hs, qb, qr, hs, ob, or, hs, sc, self.attn_variant, s(st)))?;
                    (mg.o[0], mg.lse[0]) = (o(0) as P, lse(0) as P);
                    for (g, &(start, size, bias)) in groups.iter().enumerate() {
                        let kr = off(keys, start * KV * 2);
                        let kvr = KV as i64;
                        k!(gpu_flash_attn(q, kr, off(kr, F * 2), o(g + 1), lse(g + 1), bi, l as i32, size as i32, hi, hi, qb, qr, hs, 0,
                            kvr, hs, 0, kvr, hs, ob, or, hs, sc, self.attn_variant, s(st)))?;
                        (mg.o[g + 1], mg.lse[g + 1], mg.bias[g + 1]) = (o(g + 1) as P, lse(g + 1) as P, bias);
                    }
                    k!(gpu_attn_merge(&mg, (groups.len() + 1) as i32, attn.ptr(), bi, l as i32, hi, HD as i32, s(st)))?;
                }
                _ if fused => {
                    let (hi, hs, sc, bi) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32);
                    let (qb, qr, ob, or) = ((l * QKV) as i64, QKV as i64, (l * F) as i64, F as i64);
                    if self.fp4_attn {
                        k!(gpu_fp4_attn_norm_rope(q, off(q, F * 2), off(q, KV * 2), attn.ptr(), ws.ptr(), bi, l as i32, l as i32, hi, hi, qb,
                            qr, hs, qb, qr, hs, qb, qr, hs, ob, or, hs, sc, wp("qn_self"), wp("kn_self"), EPS, rope, s(st)))?;
                    } else {
                        k!(gpu_int8_attn_norm_rope(q, off(q, F * 2), off(q, KV * 2), attn.ptr(), ws.ptr(), bi, l as i32, l as i32, hi, hi, qb,
                            qr, hs, qb, qr, hs, qb, qr, hs, ob, or, hs, sc, wp("qn_self"), wp("kn_self"), EPS, rope, 2, s(st)))?;
                    }
                }
                _ => self.attention(q, off(q, F * 2), off(q, KV * 2), attn.ptr(), ws.ptr(), batch, l, l, QKV, QKV, false, st)?,
            }
            if let Some((logits, alone)) = reads {
                self.attention(q, off(q, F * 2), off(q, KV * 2), alone, ws.ptr(), batch, l, l, QKV, QKV, false, st)?;
                k!(gpu_refrain_read(attn.ptr(), alone, logits, shared.ptr(), rows as i64, H as i32, HD as i32, s(st)))?;
            }
            self.prof.mark("self attn", st)?;
            if b == 0 {
                if let Some(p) = probe.as_mut() {
                    p("block0_self_attn_raw", &attn, rows * F * 2);
                }
            }
            out_proj(Module::SelfOut, "wo_self", "so_self", 0, PRO_PLAIN, attn.ptr(), F)?;
            self.prof.mark("out proj", st)?;

            // cross attention, k and v come from the per-prompt cache
            in_norm(1)?;
            self.prof.mark("quant", st)?;
            in_proj("w_cq", "s_cq", q, F)?;
            self.prof.mark("gemm cq", st)?;
            if let (Some((a, mm)), Some((xn, lt, dl, _))) = (mat(Module::CrossQ), lb) {
                normed(1, xn)?;
                lora_delta(a, mm, xn, F, rows, lt, dl, F, st)?;
                k!(gpu_add_gated_bf16(q, fi, dl, fi, null(), m, F as i32, s(st)))?;
            }
            // concept steering reads the normalized q again; otherwise int8 and FP4 attention normalize it in their quantizers
            let steer = match (&self.concept, self.step, sigma, is_ref) {
                (Some(cc), Some(step), Some(_), false) => (cc.steps.0..cc.steps.1).contains(&step) && (cc.blocks.0..cc.blocks.1).contains(&b),
                _ => false,
            };
            if (self.int8() || self.fp4_attn) && !steer {
                self.prof.mark("rope", st)?;
                self.cross_attention(&hid, c, b, attn.ptr(), ws.ptr(), batch, l, wp("qn_cross"), st)?;
            } else {
                k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, fi, 0, 0, H as i32, 0, wp("qn_cross"), null(), EPS, null(), 0, m, s(st)))?;
                self.prof.mark("rope", st)?;
                self.cross_attention(&hid, c, b, attn.ptr(), ws.ptr(), batch, l, null(), st)?;
            }
            if let (Some(cc), Some(step), Some(_), false) = (&self.concept, self.step, sigma, is_ref) {
                if (cc.steps.0..cc.steps.1).contains(&step) && (cc.blocks.0..cc.blocks.1).contains(&b) {
                    // the concept's keys and values against the null prompt's, read by the same queries
                    let read = |ctx: &Context, out: PM| -> Result<()> { self.cross_attention(&hid, ctx, b, out, ws.ptr(), batch, l, null(), st) };
                    read(&cc.concept, cpt.ptr())?;
                    read(&cc.null, nul.ptr())?;
                    k!(gpu_steer_axpy(attn.ptr(), fi, cpt.ptr(), nul.ptr(), fi, m, F as i32, cc.alpha, s(st)))?;
                }
            }
            self.prof.mark("cross attn", st)?;
            out_proj(Module::CrossOut, "wo_cross", "so_cross", 1, PRO_PLAIN, attn.ptr(), F)?;
            self.prof.mark("out proj", st)?;

            // MLP
            in_norm(2)?;
            self.prof.mark("quant", st)?;
            in_proj("w_l1", "s_l1", hid.ptr(), MLP)?;
            self.prof.mark("gemm mlp1", st)?;
            if let (Some((a, mm)), Some((xn, lt, dl, _))) = (mat(Module::Mlp1), lb) {
                normed(2, xn)?;
                lora_delta(a, mm, xn, F, rows, lt, dl, MLP, st)?;
                k!(gpu_add_gated_bf16(hid.ptr(), MLP as i64, dl, MLP as i64, null(), m, MLP as i32, s(st)))?;
            }
            out_proj(Module::Mlp2, "w_l2", "s_l2", 2, PRO_GELU, hid.ptr(), MLP)?;
            self.prof.mark("mlp2", st)?;
            if !held {
                self.blocks.release(b, st)?;
            }
            if let (Some(step), Some(_), false) = (self.step, sigma, is_ref) {
                if !self.negative {
                    if let Some(r) = self.recorder.as_mut() {
                        r.record(step, b, xp, rows, st)?;
                    }
                    if let Some(t) = self.sampler.as_mut() {
                        t.record(step, b, xp, batch, l, st)?;
                    }
                }
                for sv in &self.steer {
                    sv.apply(step, b, xp, rows, st)?;
                }
            }
            if let Some(ad) = self.adain.as_ref().filter(|ad| (ad.blocks.0..ad.blocks.1).contains(&b)) {
                let fi32 = F as i32;
                match pass {
                    Pass::Reference { .. } if ad.capture => {
                        let at = ad.stats.at(b * 2 * F * 4);
                        k!(gpu_zero_f32(at, (2 * F) as i64, s(st)))?;
                        k!(gpu_colstats(xp, rows as i32, fi32, at, s(st)))?;
                    }
                    Pass::Reference { .. } => {}
                    _ if ad.active && !self.negative && sigma.is_some() && ad.lambda != 0.0 => {
                        let ts = DevBuf::alloc_async(2 * F * 4, st)?;
                        for i in 0..batch {
                            let xi = off(xp, i * l * F * 2);
                            k!(gpu_zero_f32(ts.ptr(), (2 * F) as i64, s(st)))?;
                            k!(gpu_colstats(xi, l as i32, fi32, ts.ptr(), s(st)))?;
                            k!(gpu_adain(xi, l as i32, fi32, ts.ptr(), l as f32, ad.stats.at(b * 2 * F * 4), ad.rows as f32, ad.lambda,
                                s(st)))?;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(p) = probe.as_mut() {
                p(&format!("block{i}"), x, rows * F * 2);
            }
        }
        if let Some(sg) = sigma {
            self.mods.insert(sg.to_bits(), modv);
        }
        Ok(())
    }
}

/// A bf16 block's projection; none has a bias.
fn gemm(a: PM, w: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
    k!(gpu_gemm(a, kk as i64, w, kk as i64, out, n as i64, null(), rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
}

/// A projection's LoRA delta: `up(down(x)) * scale` into `out` (bf16, row stride `ldo`), each part into its own
/// columns. `x` is bf16 [rows, k] with row stride `ldx`; `tmp` takes [rows, parts * rank].
#[allow(clippy::too_many_arguments)]
fn lora_delta(a: &DevBuf, mm: &Mat, x: PM, ldx: usize, rows: usize, tmp: PM, out: PM, ldo: usize, st: &Stream) -> Result<()> {
    let (r, pr) = (mm.rank, mm.parts * mm.rank);
    k!(gpu_gemm(x, ldx as i64, a.at(mm.down), mm.k as i64, tmp, pr as i64, null(), rows as i64, pr as i64, mm.k as i64, 1, DT_BF16,
        DT_BF16, 1.0, 0.0, s(st)))?;
    for p in 0..mm.parts {
        k!(gpu_gemm(off(tmp, p * r * 2), pr as i64, a.at(mm.up[p]), r as i64, off(out, p * mm.n * 2), ldo as i64, null(), rows as i64,
            mm.n as i64, r as i64, 1, DT_BF16, DT_BF16, mm.scale, 0.0, s(st)))?;
    }
    Ok(())
}

/// Activation memory SnapRef adds to a target step of `l` tokens per image next to `ref_rows` reference tokens: the
/// LoRA scratch of rank `rank`, and the keys prepended (or their groups' outputs, `groups` of them).
pub fn snapref_step_bytes(l: usize, ref_rows: usize, groups: usize, rank: usize) -> usize {
    l * (QKV * 2 * 2 + F * 2 + 3 * rank * 2) + (ref_rows + l) * KV * 2 * 2 + (groups + 1) * l * (F * 2 + H * 4)
}

/// Activation memory of SnapRef's reference stream over `l` reference tokens with a LoRA scratch of rank `rank`, the
/// keys it keeps aside.
pub fn reference_bytes(l: usize, rank: usize, int8: bool) -> usize {
    step_activation_bytes(l, int8) + l * (MLP * 2 * 2 + F * 2 + 3 * rank * 2)
}

/// Bytes of the keys and values kept for `rows` reference tokens in a model of `blocks` blocks.
pub fn ref_kv_bytes(blocks: usize, rows: usize) -> usize {
    blocks * rows * KV * 2
}

/// Bytes of one reference row of [`RefKv`].
pub const REF_ROW_BYTES: usize = KV * 2;

#[cfg(test)]
mod tests {
    use super::*;

    /// Two blocks whose projections have the types `dt` gives, without row scales for bf16 ones.
    fn file(dt: impl Fn(usize, &str) -> Dt) -> SafeTensors {
        let mut tensors = vec![("net.llm_adapter.blocks.0.cross_attn.q_proj.weight".to_string(), Dt::BF16, vec![1, 1]),
            ("net.llm_adapter.embed.weight".to_string(), Dt::BF16, vec![1, 1])];
        for i in 0..2 {
            for m in PROJ {
                let d = dt(i, m);
                tensors.push((format!("net.blocks.{i}.{m}.weight"), d, vec![1, 256]));
                if d == Dt::I8 {
                    tensors.push((format!("net.blocks.{i}.{m}.weight_scale"), Dt::F32, vec![1]));
                }
            }
        }
        let mut st = SafeTensors::default();
        st.add_memory(tensors, |_, _, _| Ok(())).unwrap();
        st
    }

    fn is_mod(m: &str) -> bool {
        m.starts_with("adaln_modulation_")
    }

    #[test]
    fn formats_of_whole_files() {
        assert_eq!(format(&file(|_, _| Dt::I8)).unwrap(), Some(Format::Int8));
        assert_eq!(format(&file(|_, _| Dt::BF16)).unwrap(), Some(Format::Bf16));
        assert_eq!(format(&file(|_, m| if is_mod(m) { Dt::BF16 } else { Dt::I8 })).unwrap(), Some(Format::Int8Bf16Mod));
        assert_eq!(format(&file(|i, _| if i == 0 { Dt::F32 } else { Dt::I8 })).unwrap(), None);
    }

    fn prepared(dt: impl Fn(usize, &str) -> Dt, int8_weights: bool, bf16_mod: bool) -> Result<Option<Format>> {
        let mut st = file(dt);
        prepare(&mut st, int8_weights, bf16_mod, &Stream::new()?)?;
        format(&st)
    }

    #[test]
    fn float_blocks_among_int8_ones_are_quantized() {
        // block 0 in floats, and every modulation, which then stay bf16
        for float in [Dt::BF16, Dt::F16, Dt::F8] {
            let mods = |i: usize, m: &str| if i == 0 || is_mod(m) { float } else { Dt::I8 };
            assert_eq!(prepared(mods, true, false).unwrap(), Some(Format::Int8Bf16Mod));
        }
        let first = |i: usize, _: &str| if i == 0 { Dt::BF16 } else { Dt::I8 };
        assert_eq!(prepared(first, true, false).unwrap(), Some(Format::Int8));
        assert!(prepared(first, false, false).unwrap_err().is::<crate::lora::Unsupported>());
    }

    #[test]
    fn float_files_run_in_int8_or_bf16() {
        for float in [Dt::BF16, Dt::F32, Dt::F8] {
            assert_eq!(prepared(|_, _| float, true, false).unwrap(), Some(Format::Int8));
            assert_eq!(prepared(|_, _| float, true, true).unwrap(), Some(Format::Int8Bf16Mod));
            assert_eq!(prepared(|_, _| float, false, false).unwrap(), Some(Format::Bf16));
        }
        assert_eq!(prepared(|_, _| Dt::I8, false, false).unwrap(), Some(Format::Int8));
    }
}
