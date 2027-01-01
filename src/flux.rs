//! The FLUX.1 and FLUX.2 diffusion models (int8 ConvRot blocks, bf16 activations as ComfyUI has them), told apart by their
//! tensors: FLUX.1 dev and schnell, FLUX.1 Kontext (dev's shape, trained on reference latents), and FLUX.2 klein and dev.
//!
//! The sequence is [text ; image ; references]. Double blocks attend over all of it but give the text and the images their
//! own weights; single blocks have one set, and compute the attention and the MLP from one projection into one another.
//! FLUX.1 has a modulation in every block from a vector of the timestep, the guidance and CLIP's pooled output; FLUX.2 has
//! three modulations that all blocks share, no biases and a gated MLP.
//!
//! The modulations only depend on that vector, so each step's are computed once, as the blocks stream by, and kept.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, DT_BF16, P, PM, PRO_GELU_TANH, PRO_LAYERNORM, PRO_PLAIN, PRO_RMS, PRO_SILU, PRO_SWIGLU};
use crate::lora::Unsupported;
use crate::offload::{Layout, Plan, Store, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::sync::Arc;

const HD: usize = 128;
const TDIM: usize = 256;
const EPS: f32 = 1e-6;
/// torch's default for an RMSNorm without one, which the q and k norms are.
const QK_EPS: f32 = f32::EPSILON;
/// CLIP-L's pooled output.
pub const POOLED: usize = 768;
/// Steps whose modulation stays cached.
const MOD_CACHE: usize = 32;
/// ComfyUI's guidance where a prompt sets none.
pub const GUIDANCE: f32 = 3.5;

/// Chroma: the modulation vectors its network makes at once, and the values in each one's input.
const VECTORS: usize = 344;
const VECTOR_IN: usize = 64;

/// FLUX.2's modulations, which all its blocks share, each a unit of its own: FLUX.2 dev's take 1.1 GB together.
const SHARED: [&str; 3] = ["double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation"];

/// What tells the models apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub flux2: bool,
    /// The width: 3072, or 4096 (klein 9B) and 6144 (FLUX.2 dev)
    pub f: usize,
    pub double: usize,
    pub single: usize,
    /// The text encoder's width
    pub context: usize,
    pub guidance: bool,
    /// Takes CLIP's pooled output
    pub vector: bool,
    /// Chroma: the layers and the width of the network that makes every block's modulation from the time, which FLUX.1's
    /// blocks each make from their own weights. None elsewhere.
    pub guide: Option<(usize, usize)>,
}

impl Config {
    fn heads(&self) -> usize {
        self.f / HD
    }

    /// The latent's channels; a FLUX.1 token is a 2x2 patch of them, a FLUX.2 one a pixel.
    pub fn ch(&self) -> usize {
        if self.flux2 { 128 } else { 16 }
    }

    pub fn patch(&self) -> usize {
        if self.flux2 { 1 } else { 2 }
    }

    fn tok(&self) -> usize {
        self.ch() * self.patch() * self.patch()
    }

    /// The MLP's width, and that of the projection before its activation.
    fn mlp(&self) -> (usize, usize) {
        if self.flux2 { (3 * self.f, 6 * self.f) } else { (4 * self.f, 4 * self.f) }
    }

    /// Whether each block has weights for its modulation, as in FLUX.1.
    fn own_mods(&self) -> bool {
        !self.flux2 && self.guide.is_none()
    }

    /// The units before the blocks, which only make modulations: FLUX.2's three, or a unit for each of Chroma's layers and one
    /// for its projection, so that none is larger than a block.
    fn first(&self) -> usize {
        self.guide.map_or(if self.flux2 { SHARED.len() } else { 0 }, |(layers, _)| layers + 1)
    }

    fn axes(&self) -> (&'static [usize], f64) {
        if self.flux2 { (&[32, 32, 32, 32], 2000.0) } else { (&[16, 56, 56], 10000.0) }
    }

    /// Read from the shapes `shape` gives; `Ok(None)` for another architecture, an error for a variant that doesn't run.
    pub fn detect(shape: impl Fn(&str) -> Option<Vec<usize>>) -> Result<Option<Config>> {
        let has = |k: &str| shape(k).is_some();
        let norm = |k: &str| ["weight", "scale"].iter().any(|x| has(&format!("{k}.{x}")));
        if !norm("double_blocks.0.img_attn.norm.key_norm") {
            return Ok(None);
        }
        let refuse = |what: &str| Err(Unsupported(format!("{what} (FLUX.1, Kontext, Chroma and FLUX.2 run here)")).into());
        if has("nerf_image_embedder.embedder.0.weight") || has("nerf_blocks.0.param_generator.weight") {
            return refuse("Chroma Radiance, which makes pixels");
        }
        let (Some(img), Some(txt)) = (shape("img_in.weight"), shape("txt_in.weight")) else { return Ok(None) };
        let (&[f, tok], &[_, context]) = (&img[..], &txt[..]) else { return Ok(None) };
        if has("double_blocks.0.img_mlp.gate_proj.weight") || norm("txt_norm") {
            return refuse("Ovis-Image");
        }
        let count = |p: &str, x: &str| (0..).take_while(|i| has(&format!("{p}.{i}.{x}.weight"))).count();
        let guide = shape("distilled_guidance_layer.in_proj.weight").and_then(|s| Some((count("distilled_guidance_layer.layers", "in_layer"), *s.first()?)));
        let c = Config {
            flux2: has("double_stream_modulation_img.lin.weight"),
            f,
            double: count("double_blocks", "img_attn.qkv"),
            single: count("single_blocks", "linear1"),
            context,
            guidance: has("guidance_in.in_layer.weight"),
            vector: has("vector_in.in_layer.weight"),
            guide,
        };
        if guide.is_some_and(|(layers, _)| layers == 0 || c.single * 3 + c.double * 12 + 2 != VECTORS) {
            return refuse("a Chroma model of this shape");
        }
        if !c.flux2 && !c.vector && guide.is_none() {
            return refuse("LongCat-Image");
        }
        if tok != c.tok() {
            return refuse("a FLUX model with extra input channels (Fill, Canny, Depth and other concatenated-image variants)");
        }
        if f == 0 || f % 256 != 0 || c.double == 0 || c.single == 0 {
            return refuse("a FLUX model of this shape");
        }
        Ok(Some(c))
    }

    pub fn of(st: &SafeTensors) -> Result<Option<Config>> {
        Self::detect(|k| st.info(k).ok().map(|i| i.shape.clone()))
    }
}

/// RAM left beside a model converted into it, for its text encoder's pass and the system.
const RAM_LEFT: u64 = 4 << 30;

/// Ready a file for [`Dit::load`]: the blocks' projections in int8 ConvRot, the rest in floats. Blocks that don't fit in RAM
/// that way, as FLUX.2 dev's 31 GB mostly don't, are converted as they are read.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let double: Vec<String> = ["img", "txt"].iter().flat_map(|x| ["attn.qkv", "attn.proj", "mlp.0", "mlp.2", "mod.lin"].map(|p| format!("{x}_{p}"))).collect();
    let double: Vec<&str> = double.iter().map(String::as_str).collect();
    let mut names = crate::formats::layers(st, "double_blocks.", &double);
    names.extend(crate::formats::layers(st, "single_blocks.", &["linear1", "linear2", "modulation.lin"]));
    let room = crate::offload::available_ram().map_or(u64::MAX, |free| free.saturating_sub(RAM_LEFT));
    crate::formats::int8_model_within(st, "flux", &names, room, s0)
}

/// A q or k norm's weight, whichever way the file names it.
fn norm_name(st: &SafeTensors, stem: &str) -> String {
    let scale = format!("{stem}.scale");
    if st.has(&scale) { scale } else { format!("{stem}.weight") }
}

/// An int8 projection: its weight, scales and, in FLUX.1, bias, as `w{key}`, `s{key}` and `b{key}`.
fn projection(l: &mut Layout, st: &SafeTensors, key: &str, name: &str) -> Result<()> {
    l.raw(st, &format!("w{key}"), &[format!("{name}.weight")])?;
    l.raw(st, &format!("s{key}"), &[format!("{name}.weight_scale")])?;
    let bias = format!("{name}.bias");
    if st.has(&bias) {
        l.bf16(st, &format!("b{key}"), &[bias])?;
    }
    Ok(())
}

/// A block's own modulation, whose product is in float32.
fn modulation(l: &mut Layout, st: &SafeTensors, key: &str, name: &str) -> Result<()> {
    l.raw(st, &format!("w{key}"), &[format!("{name}.weight")])?;
    l.raw(st, &format!("s{key}"), &[format!("{name}.weight_scale")])?;
    l.f32(st, &format!("b{key}"), &format!("{name}.bias"), 0.0)
}

fn double_layout(st: &SafeTensors, c: &Config, i: usize) -> Result<Layout> {
    let mut l = Layout::new();
    for x in ["img", "txt"] {
        let n = |k: &str| format!("double_blocks.{i}.{x}_{k}");
        for (key, name) in [("qkv", "attn.qkv"), ("o", "attn.proj"), ("u", "mlp.0"), ("d", "mlp.2")] {
            projection(&mut l, st, &format!("{key}.{x}"), &n(name))?;
        }
        l.f32(st, &format!("qn.{x}"), &norm_name(st, &n("attn.norm.query_norm")), 0.0)?;
        l.f32(st, &format!("kn.{x}"), &norm_name(st, &n("attn.norm.key_norm")), 0.0)?;
        if c.own_mods() {
            modulation(&mut l, st, &format!("m.{x}"), &n("mod.lin"))?;
        }
    }
    Ok(l)
}

fn single_layout(st: &SafeTensors, c: &Config, i: usize) -> Result<Layout> {
    let mut l = Layout::new();
    let n = |k: &str| format!("single_blocks.{i}.{k}");
    projection(&mut l, st, "1", &n("linear1"))?;
    projection(&mut l, st, "2", &n("linear2"))?;
    l.f32(st, "qn", &norm_name(st, &n("norm.query_norm")), 0.0)?;
    l.f32(st, "kn", &norm_name(st, &n("norm.key_norm")), 0.0)?;
    if c.own_mods() {
        modulation(&mut l, st, "m", &n("modulation.lin"))?;
    }
    Ok(l)
}

/// A unit of Chroma's modulation network: layer `i`, or the projection after the last of them.
fn guide_layout(st: &SafeTensors, i: usize, layers: usize) -> Result<Layout> {
    let mut l = Layout::new();
    let mut linear = |key: &str, name: &str| -> Result<()> {
        l.bf16(st, &format!("w{key}"), &[format!("distilled_guidance_layer.{name}.weight")])?;
        l.bf16(st, &format!("b{key}"), &[format!("distilled_guidance_layer.{name}.bias")])
    };
    if i == layers {
        linear("out", "out_proj")?;
        return Ok(l);
    }
    if i == 0 {
        linear("in", "in_proj")?;
    }
    linear("u", &format!("layers.{i}.in_layer"))?;
    linear("d", &format!("layers.{i}.out_layer"))?;
    l.f32(st, "n", &norm_name(st, &format!("distilled_guidance_layer.norms.{i}")), 0.0)?;
    Ok(l)
}

fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for n in ["img_in", "txt_in", "time_in.in_layer", "time_in.out_layer", "guidance_in.in_layer", "guidance_in.out_layer", "vector_in.in_layer",
        "vector_in.out_layer", "final_layer.adaLN_modulation.1", "final_layer.linear"]
    {
        for x in ["weight", "bias"] {
            let name = format!("{n}.{x}");
            if st.has(&name) {
                g.bf16(st, &name, &[name.clone()])?;
            }
        }
    }
    Ok(g)
}

pub fn globals_bytes(st: &SafeTensors) -> Result<usize> {
    Ok(globals_layout(st)?.size)
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens.
pub fn step_activation_bytes(c: &Config, l: usize) -> usize {
    let (mlp, up) = c.mlp();
    let row = 3 * c.f + up;
    l * (c.f * 2 /*x*/ + row * 2 /*projection*/ + (c.f + mlp) * 3 /*its activation, and int8*/ + 8) + 2 * l * 2 * c.f * 2 /*int8 attention*/ + (128 << 20)
}

/// One prompt: its text rows after `txt_in`, bf16 [len, F], and CLIP's pooled output, bf16 [768].
pub struct Context {
    pub txt: DevBuf,
    pub len: usize,
    pub pooled: Option<DevBuf>,
    /// Distinguishes prompts in the modulation cache.
    id: u64,
}

/// Reference latents as tokens.
pub struct Refs {
    /// bf16 [rows, F]
    emb: DevBuf,
    pub rows: usize,
    /// Each token's place: (index, row, column)
    at: Vec<[usize; 3]>,
}

/// Where ComfyUI puts reference latents (`reference_latents_method`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefMethod {
    /// On index 1, one beside or below the other: FLUX.1's own
    Offset,
    /// Each on an index of its own: FLUX.2's
    Index,
    /// On the image's index, past its corner
    Uxo,
}

/// One step's modulations, bf16: a double block's image [6][F] then text [6][F], a single block's [3][F]; FLUX.2 has one of
/// each for all its blocks.
struct Mods {
    double: DevBuf,
    single: DevBuf,
    /// [2][F]: the final layer's shift and scale
    head: DevBuf,
    /// f32 [F]: silu(vec), rotated for the int8 modulations (bf16 and as it is on FLUX.2, and the rows between two layers of its
    /// network on Chroma); until every block's is there
    vec: Option<DevBuf>,
}

pub struct Dit {
    pub c: Config,
    globals: DevBuf,
    gl: Layout,
    /// FLUX.2's shared modulations or Chroma's network for them, then the double blocks and the single ones.
    pub blocks: WeightSet,
    pub attn_variant: i32,
    pub int8_attn: bool,
    mods: HashMap<(u32, u32, u64), Mods>,
    next_id: u64,
    prof: std::cell::RefCell<crate::prof::Prof>,
}

/// Rows of the sequence that a stream's weights take.
struct Rows {
    from: usize,
    n: usize,
}

struct Work {
    a8: DevBuf,
    asc: DevBuf,
    /// The projection: q, k, v and, in a single block, the MLP's
    wide: DevBuf,
    /// The attention's output, with the MLP's activation beside it in a single block
    cat: DevBuf,
    ws: DevBuf,
}

/// ComfyUI's `timestep_embedding` of `t` in `dim` values.
fn embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let args: Vec<f32> = (0..half).map(|i| 1000.0 * t * (-(10000f64.ln()) as f32 * i as f32 / half as f32).exp()).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect()
}

/// RoPE rows [64][(cos, sin)] of tokens at `positions`, one coordinate an axis.
pub fn rope_table<const N: usize>(positions: impl Iterator<Item = [f64; N]>, axes: &[usize], theta: f64) -> Vec<f32> {
    let omegas: Vec<Vec<f64>> = axes.iter().map(|&d| (0..d / 2).map(|i| 1.0 / theta.powf(2.0 * i as f64 / d as f64)).collect()).collect();
    let mut t = Vec::new();
    for pos in positions {
        for (om, p) in omegas.iter().zip(pos) {
            for o in om {
                t.push((p * o).cos() as f32);
                t.push((p * o).sin() as f32);
            }
        }
    }
    t
}

/// Tokens a side of `n` latent pixels makes, the last one padded.
fn tokens(n: usize, p: usize) -> usize {
    n.div_ceil(p)
}

/// The places of references of latent sizes `shapes` (height, width) around an image of `h` x `w` tokens: index, first row
/// and first column of each (`Flux._forward`).
fn places(shapes: &[(usize, usize)], (h, w): (usize, usize), p: usize, flux2: bool, method: RefMethod) -> Vec<[usize; 3]> {
    let (mut hh, mut ww) = (0, 0);
    shapes.iter().enumerate().map(|(i, &(rh, rw))| {
        let (index, y, x) = match method {
            RefMethod::Index => ((i + 1) * if flux2 { 10 } else { 1 }, 0, 0),
            RefMethod::Uxo => {
                let at = (h * p + hh, w * p + ww);
                hh += rh;
                ww += rw;
                (0, at.0, at.1)
            }
            RefMethod::Offset => {
                let (y, x) = if rh + hh > rw + ww { (0, ww) } else { (hh, 0) };
                hh = hh.max(rh + y);
                ww = ww.max(rw + x);
                (1, y, x)
            }
        };
        [index, (y + p / 2) / p, (x + p / 2) / p]
    }).collect()
}

/// `latent` [ch, h, w] with its sides padded to a multiple of `p` by wrapping round, as `pad_to_patch_size` does.
fn wrap_pad(latent: &[f32], ch: usize, h: usize, w: usize, p: usize) -> (Vec<f32>, usize, usize) {
    let (ph, pw) = (h.next_multiple_of(p), w.next_multiple_of(p));
    let mut out = Vec::with_capacity(ch * ph * pw);
    for c in 0..ch {
        for y in 0..ph {
            for x in 0..pw {
                out.push(latent[(c * h + y % h) * w + x % w]);
            }
        }
    }
    (out, ph, pw)
}

impl Dit {
    pub fn load(st: &Arc<SafeTensors>, threads: usize, s0: &Stream) -> Result<Self> {
        let Some(c) = Config::of(st)? else { bail!("not a FLUX.1, Chroma or FLUX.2 diffusion model") };
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let mut layouts = Vec::new();
        if c.flux2 {
            for name in SHARED {
                let mut l = Layout::new();
                l.bf16(st, "m", &[format!("{name}.lin.weight")])?;
                layouts.push(l);
            }
        }
        if let Some((layers, _)) = c.guide {
            for i in 0..=layers {
                layouts.push(guide_layout(st, i, layers)?);
            }
        }
        for i in 0..c.double {
            layouts.push(double_layout(st, &c, i)?);
        }
        for i in 0..c.single {
            layouts.push(single_layout(st, &c, i)?);
        }
        crate::offload::check_staging("this diffusion model", &layouts)?;
        // read from the file's mapping or the converted weights as they are: a second copy of 12 GB wouldn't fit in RAM
        let blocks = WeightSet::lazy("flux blocks", st.clone(), layouts, Plan { resident: 0, slots: 2 }, threads)?;
        Ok(Dit { c, globals, gl, blocks, attn_variant: 0, int8_attn: true, mods: HashMap::new(), next_id: 0, prof: crate::prof::Prof::new().into() })
    }

    /// Everywhere this model keeps weights, to patch them in place.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget what was derived from the weights. A [`Context`] is too, and is its holder's to drop.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    /// A tensor of the globals, null for a bias the model doesn't have.
    fn g(&self, key: &str) -> PM {
        if self.gl.has(key) { self.globals.at(self.gl.off(key)) } else { std::ptr::null_mut() }
    }

    fn mark(&self, stage: &'static str, st: &Stream) -> Result<()> {
        self.prof.borrow_mut().mark(stage, st)
    }

    /// The global linear layer `name` over `rows` rows, bf16.
    fn linear(&self, name: &str, a: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (ki, ni) = (kk as i64, n as i64);
        k!(gpu_gemm(a, ki, self.g(&format!("{name}.weight")), ki, out, ni, self.g(&format!("{name}.bias")), rows as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0,
            0.0, s(st)))
    }

    /// `MLPEmbedder` of a bf16 [n] vector into bf16 [F].
    fn embedder(&self, name: &str, x: PM, n: usize, st: &Stream) -> Result<DevBuf> {
        let f = self.c.f;
        let (a, b) = (DevBuf::alloc_async(f * 2, st)?, DevBuf::alloc_async(f * 2, st)?);
        self.linear(&format!("{name}.in_layer"), x, a.ptr(), 1, f, n, st)?;
        silu(a.ptr(), b.ptr(), f, st)?;
        self.linear(&format!("{name}.out_layer"), b.ptr(), a.ptr(), 1, f, f, st)?;
        Ok(a)
    }

    /// A prompt from its text encoder's hidden states, f32 [len, context], and CLIP's pooled output.
    pub fn encode_context(&mut self, cond: &DevBuf, len: usize, pooled: Option<&[f32]>, st: &Stream) -> Result<Context> {
        let (f, cw) = (self.c.f, self.c.context);
        ensure!(len > 0 && cond.size() >= len * cw * 4, "a conditioning of {len} rows in {} bytes", cond.size());
        let c16 = DevBuf::alloc_async(len * cw * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (len * cw) as i64, s(st)))?;
        let txt = DevBuf::alloc(len * f * 2)?;
        self.linear("txt_in", c16.ptr(), txt.ptr(), len, f, cw, st)?;
        let pooled = match pooled {
            Some(v) if self.c.vector => {
                ensure!(v.len() == POOLED, "a pooled output of {} values", v.len());
                let b = DevBuf::alloc(POOLED * 2)?;
                b.upload(0, &bf16_bytes(v), st)?;
                Some(b)
            }
            _ => None,
        };
        self.next_id += 1;
        Ok(Context { txt, len, pooled, id: self.next_id })
    }

    /// Embed reference latents, each (f32 [ch, h, w], h, w) at model scale, for an image of `h` x `w` latent pixels.
    pub fn encode_refs(&self, refs: &[(&[f32], usize, usize)], (h, w): (usize, usize), method: RefMethod, st: &Stream) -> Result<Refs> {
        let (f, p, ch) = (self.c.f, self.c.patch(), self.c.ch());
        let shapes: Vec<(usize, usize)> = refs.iter().map(|r| (r.1, r.2)).collect();
        let places = places(&shapes, (tokens(h, p), tokens(w, p)), p, self.c.flux2, method);
        let rows: usize = shapes.iter().map(|&(h, w)| tokens(h, p) * tokens(w, p)).sum();
        let emb = DevBuf::alloc(rows.max(1) * f * 2)?;
        let mut at = Vec::with_capacity(rows);
        for (&(latent, rh, rw), &[index, y0, x0]) in refs.iter().zip(&places) {
            ensure!(rh > 0 && rw > 0 && latent.len() == ch * rh * rw, "a reference latent of {} values for {ch}x{rh}x{rw}", latent.len());
            let (padded, ph, pw) = wrap_pad(latent, ch, rh, rw, p);
            let lat = DevBuf::alloc_async(padded.len() * 4, st)?;
            lat.upload(0, &f32_bytes(&padded), st)?;
            self.embed_image(lat.ptr(), off(emb.ptr(), at.len() * f * 2), ph, pw, st)?;
            for y in 0..ph / p {
                at.extend((0..pw / p).map(|x| [index, y0 + y, x0 + x]));
            }
        }
        Ok(Refs { emb, rows, at })
    }

    /// The RoPE table of a sequence of `text` rows, an image of `h` x `w` latent pixels and `refs`.
    pub fn rope(&self, text: usize, (h, w): (usize, usize), refs: Option<&Refs>, st: &Stream) -> Result<DevBuf> {
        let p = self.c.patch();
        let (axes, theta) = self.c.axes();
        let image = (0..tokens(h, p)).flat_map(|y| (0..tokens(w, p)).map(move |x| [0, y, x]));
        // FLUX.1's text is all at the origin, FLUX.2's counts along its fourth axis
        let text = (0..text).map(|i| [0.0, 0.0, 0.0, if self.c.flux2 { i as f64 } else { 0.0 }]);
        let refs = refs.map_or(&[][..], |r| &r.at).iter().copied();
        let t = rope_table(text.chain(image.chain(refs).map(|[i, y, x]| [i as f64, y as f64, x as f64, 0.0])), axes, theta);
        let d = DevBuf::alloc_async(t.len() * 4, st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    /// Patchify an f32 [ch, h, w] latent and embed its tokens into bf16 [tokens, F].
    fn embed_image(&self, latent: PM, out: PM, h: usize, w: usize, st: &Stream) -> Result<()> {
        let (p, tok) = (self.c.patch(), self.c.tok());
        let li = (h / p) * (w / p);
        let t = DevBuf::alloc_async(li * tok * 2, st)?;
        k!(gpu_patchify(latent, t.ptr(), self.c.ch() as i32, h as i32, w as i32, p as i32, s(st)))?;
        self.linear("img_in", t.ptr(), out, li, self.c.f, tok, st)
    }

    fn work(&self, l: usize, st: &Stream) -> Result<Work> {
        let (f, h) = (self.c.f, self.c.heads() as i32);
        let (mlp, up) = self.c.mlp();
        // flash attention only needs a softmax scratch; int8 attention quantizes q, k and v into it
        let flash = h as usize * l * 4;
        let ws = if self.int8_attn { flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace(1, h, h, l as i32, l as i32) as usize }) } else { flash };
        Ok(Work {
            a8: DevBuf::alloc_async(l * (f + mlp), st)?,
            asc: DevBuf::alloc_async(l * 4, st)?,
            wide: DevBuf::alloc_async(l * (3 * f + up) * 2, st)?,
            cat: DevBuf::alloc_async(l * (f + mlp) * 2, st)?,
            ws: DevBuf::alloc_async(ws, st)?,
        })
    }

    /// Everything a step's modulations need but the blocks' own weights.
    fn begin_mods(&self, sigma: f32, guidance: f32, c: &Context, st: &Stream) -> Result<Mods> {
        let f = self.c.f;
        if self.c.guide.is_some() {
            // a row for each vector: the time, the guidance and the vector's number
            let head: Vec<f32> = [embedding(sigma, 16), embedding(guidance, 16)].concat();
            let rows: Vec<f32> = (0..VECTORS).flat_map(|i| head.iter().copied().chain(embedding(i as f32, 32))).collect();
            let x = DevBuf::alloc_async(VECTORS * VECTOR_IN * 2, st)?;
            x.upload(0, &bf16_bytes(&rows), st)?;
            return Ok(Mods { double: DevBuf::alloc(self.c.double * 12 * f * 2)?, single: DevBuf::alloc(self.c.single * 3 * f * 2)?,
                head: DevBuf::alloc(2 * f * 2)?, vec: Some(x) });
        }
        let time = |t: f32| -> Result<DevBuf> {
            let emb = DevBuf::alloc_async(TDIM * 2, st)?;
            emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(t)), st)?;
            Ok(emb)
        };
        let vec = self.embedder("time_in", time(sigma)?.ptr(), TDIM, st)?;
        let add = |b: DevBuf| k!(gpu_add_vec_bf16(vec.ptr(), vec.ptr(), b.ptr(), 0, f as i32, s(st)));
        if self.c.guidance {
            add(self.embedder("guidance_in", time(guidance)?.ptr(), TDIM, st)?)?;
        }
        if self.c.vector {
            let pooled = match &c.pooled {
                Some(p) => self.embedder("vector_in", p.ptr(), POOLED, st)?,
                None => {
                    let zero = DevBuf::alloc_async(POOLED * 2, st)?;
                    zero.upload(0, &[0u8; POOLED * 2], st)?;
                    self.embedder("vector_in", zero.ptr(), POOLED, st)?
                }
            };
            add(pooled)?;
        }
        let act = DevBuf::alloc_async(f * 2, st)?;
        silu(vec.ptr(), act.ptr(), f, st)?;
        let head = DevBuf::alloc(2 * f * 2)?;
        self.linear("final_layer.adaLN_modulation.1", act.ptr(), head.ptr(), 1, 2 * f, f, st)?;
        let (nd, ns) = if self.c.flux2 { (1, 1) } else { (self.c.double, self.c.single) };
        let (double, single) = (DevBuf::alloc(nd * 12 * f * 2)?, DevBuf::alloc(ns * 3 * f * 2)?);
        let v = if self.c.flux2 {
            act
        } else {
            let (x, r) = (DevBuf::alloc_async(f * 4, st)?, DevBuf::alloc_async(f * 4, st)?);
            k!(gpu_bf16_to_f32(act.ptr(), x.ptr(), f as i64, s(st)))?;
            k!(gpu_rotate_rows_f32(PRO_PLAIN, x.ptr(), f as i64, 0, null(), 0.0, r.ptr(), 1, f as i32, s(st)))?;
            r
        };
        Ok(Mods { double, single, head, vec: Some(v) })
    }

    /// Unit `u` of Chroma's modulation network, in bf16: a layer updates the rows in `mods.vec`, the projection makes the
    /// modulations of them.
    fn guide(&self, base: PM, lay: &Layout, u: usize, (layers, d): (usize, usize), mods: &mut Mods, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let Some(x) = &mods.vec else { return Ok(()) };
        let linear = |key: &str, a: PM, n: usize, kk: usize| -> Result<DevBuf> {
            let (ki, ni) = (kk as i64, n as i64);
            let out = DevBuf::alloc_async(VECTORS * n * 2, st)?;
            k!(gpu_gemm(a, ki, at(base, lay, "w", key), ki, out.ptr(), ni, at(base, lay, "b", key), VECTORS as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
            Ok(out)
        };
        if u == layers {
            // the single blocks' rows, the image's of the double blocks, the text's, the final layer's
            let out = linear("out", x.ptr(), f, d)?;
            let (row, nd, ns) = (f * 2, self.c.double, self.c.single);
            memcpy_d2d(mods.single.ptr(), out.ptr(), ns * 3 * row, st)?;
            for i in 0..nd {
                memcpy_d2d(mods.double.at(i * 12 * row), out.at((ns * 3 + i * 6) * row), 6 * row, st)?;
                memcpy_d2d(mods.double.at((i * 12 + 6) * row), out.at((ns * 3 + (nd + i) * 6) * row), 6 * row, st)?;
            }
            return memcpy_d2d(mods.head.ptr(), out.at((VECTORS - 2) * row), 2 * row, st);
        }
        let first = if u == 0 { Some(linear("in", x.ptr(), d, VECTOR_IN)?) } else { None };
        let x = first.as_ref().unwrap_or(x);
        let n = DevBuf::alloc_async(VECTORS * d * 2, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, x.ptr(), d as i64, null(), 0, 0, at(base, lay, "", "n"), QK_EPS, null(), null(), n.ptr(), d as i64, VECTORS as i32,
            d as i32, s(st)))?;
        let up = linear("u", n.ptr(), d, d)?;
        silu(up.ptr(), n.ptr(), VECTORS * d, st)?;
        let down = linear("d", n.ptr(), d, d)?;
        k!(gpu_add_vec_bf16(x.ptr(), x.ptr(), down.ptr(), 0, (VECTORS * d) as i32, s(st)))?;
        if let Some(x) = first {
            mods.vec = Some(x);
        }
        Ok(())
    }

    /// One block's modulation of `n` vectors into bf16 `out`: the int8 weight `m` at `base`, in float32.
    fn block_mods(&self, vec: &DevBuf, (w, sc, b): (PM, PM, PM), n: usize, out: PM, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let d = DevBuf::alloc_async(n * f * 4, st)?;
        k!(gpu_dequant_gemm(vec.ptr(), w, sc, d.ptr(), 1, (n * f) as i64, f as i64, 0.0, s(st)))?;
        k!(gpu_add_f32(d.ptr(), b, (n * f) as i64, s(st)))?;
        k!(gpu_f32_to_bf16(d.ptr(), out, (n * f) as i64, s(st)))
    }

    /// Quantize `rows` rows of `x`, layer-normed and modulated by `m` (shift, scale, gate).
    fn quant_norm(&self, x: PM, m: PM, rows: usize, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        k!(gpu_quant_rows(DT_BF16, PRO_LAYERNORM, x, f as i64, null(), 0, 0, null(), EPS, off(m, f * 2), m, w.a8.ptr(), w.asc.ptr(), rows as i32,
            f as i32, 1, s(st)))
    }

    /// The attention of `l` rows, q, k and v packed in `wide` with rows `stride` apart, into `w.cat` with rows `out` apart.
    /// `norm` is the q and k norms and the RoPE table where they aren't applied yet.
    fn attention(&self, l: usize, stride: usize, out: usize, norm: Option<(P, P, P)>, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let (q, kp, vp) = (w.wide.ptr(), w.wide.at(f * 2), w.wide.at(2 * f * 2));
        let (hi, hs, sc, li) = (self.c.heads() as i32, HD as i64, 1.0 / (HD as f32).sqrt(), l as i32);
        let (bs, rs, ob, or) = ((l * stride) as i64, stride as i64, (l * out) as i64, out as i64);
        if let (true, Some((qn, kn, rope))) = (self.int8_attn, norm) {
            return k!(gpu_int8_attn_norm_rope(q, kp, vp, w.cat.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, qn,
                kn, QK_EPS, rope, 1, s(st)));
        }
        if let Some((qn, kn, rope)) = norm {
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, rs, 0, f as i32, hi, hi, qn, kn, QK_EPS, rope, 1, li, s(st)))?;
        }
        if self.int8_attn {
            return k!(gpu_int8_attn(q, kp, vp, w.cat.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(st)));
        }
        k!(gpu_flash_attn(q, kp, vp, w.cat.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
    }

    /// `x += gate * (a . w + b)` over `rows` rows, quantized in `w`.
    #[allow(clippy::too_many_arguments)]
    fn project(&self, base: PM, lay: &Layout, key: &str, x: PM, gate: PM, rows: usize, kk: usize, w: &Work, st: &Stream) -> Result<()> {
        k!(gpu_int8_gemm_residual(w.a8.ptr(), at(base, lay, "w", key), w.asc.ptr(), at(base, lay, "s", key), at(base, lay, "b", key), gate, x, x, rows as i64,
            self.c.f as i64, kk as i64, DT_BF16, s(st)))
    }

    /// A double block over the sequence `x`, `mods` its image and text modulations.
    fn double(&self, base: PM, lay: &Layout, x: PM, streams: &[(&str, Rows, PM); 2], l: usize, rope: P, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let fi = f as i64;
        let (mlp, up) = self.c.mlp();
        for (name, r, m) in streams {
            let key = |k: &str| format!("{k}.{name}");
            let q = off(w.wide.ptr(), r.from * 3 * f * 2);
            self.quant_norm(off(x, r.from * f * 2), *m, r.n, w, st)?;
            k!(gpu_int8_gemm(w.a8.ptr(), at(base, lay, "w", &key("qkv")), w.asc.ptr(), at(base, lay, "s", &key("qkv")), at(base, lay, "b", &key("qkv")), q,
                r.n as i64, 3 * fi, fi, DT_BF16, s(st)))?;
            let h = self.c.heads() as i32;
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, 3 * fi, 0, f as i32, h, h, at(base, lay, "", &key("qn")), at(base, lay, "", &key("kn")), QK_EPS,
                off(rope as PM, r.from * HD * 4), 1, r.n as i32, s(st)))?;
        }
        self.mark("qkv", st)?;
        self.attention(l, 3 * f, f, None, w, st)?;
        self.mark("attention", st)?;
        for (name, r, m) in streams {
            let key = |k: &str| format!("{k}.{name}");
            let (xs, rows, md) = (off(x, r.from * f * 2), r.n as i32, |j: usize| off(*m, j * f * 2));
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, w.cat.at(r.from * f * 2), fi, null(), 0, 0, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(), rows,
                f as i32, 1, s(st)))?;
            self.project(base, lay, &key("o"), xs, md(2), r.n, f, w, st)?;
            self.quant_norm(xs, md(3), r.n, w, st)?;
            k!(gpu_int8_gemm(w.a8.ptr(), at(base, lay, "w", &key("u")), w.asc.ptr(), at(base, lay, "s", &key("u")), at(base, lay, "b", &key("u")),
                w.wide.ptr(), r.n as i64, up as i64, fi, DT_BF16, s(st)))?;
            let act = if self.c.flux2 { PRO_SWIGLU } else { PRO_GELU_TANH };
            k!(gpu_quant_rows(DT_BF16, act, w.wide.ptr(), up as i64, null(), 0, mlp as i64, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(), rows,
                mlp as i32, 1, s(st)))?;
            self.project(base, lay, &key("d"), xs, md(5), r.n, mlp, w, st)?;
        }
        self.mark("mlp", st)
    }

    /// A single block over the sequence `x`.
    fn single(&self, base: PM, lay: &Layout, x: PM, m: PM, l: usize, rope: P, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let (mlp, up) = self.c.mlp();
        let (row, cat, li) = (3 * f + up, f + mlp, l as i32);
        self.quant_norm(x, m, l, w, st)?;
        k!(gpu_int8_gemm(w.a8.ptr(), at(base, lay, "w", "1"), w.asc.ptr(), at(base, lay, "s", "1"), at(base, lay, "b", "1"), w.wide.ptr(), l as i64, row as i64,
            f as i64, DT_BF16, s(st)))?;
        self.mark("single in", st)?;
        self.attention(l, row, cat, Some((at(base, lay, "", "qn"), at(base, lay, "", "kn"), rope)), w, st)?;
        self.mark("attention", st)?;
        let (from, to) = (w.wide.at(3 * f * 2), w.cat.at(f * 2));
        if self.c.flux2 {
            k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, from, row as i64, null(), 0, mlp as i64, null(), 0.0, null(), null(), to, cat as i64, li, mlp as i32,
                s(st)))?;
        } else {
            k!(gpu_prologue_rows_b(DT_BF16, PRO_GELU_TANH, from, row as i64, null(), null(), 0.0, null(), null(), to, cat as i64, li, mlp as i32, s(st)))?;
        }
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, w.cat.ptr(), cat as i64, null(), 0, 0, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(), li, cat as i32, 1,
            s(st)))?;
        self.project(base, lay, "2", x, off(m, 2 * f * 2), l, cat, w, st)?;
        self.mark("single out", st)
    }

    /// One model evaluation of `batch` latents (f32 [batch, ch, h, w]) that share the prompt and its references: writes the
    /// denoised ones to `den`. `rope` is [`Self::rope`]'s for them.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, (h, w): (usize, usize), c: &Context, refs: Option<&Refs>, rope: &DevBuf, sigma: f32,
        guidance: f32, den: &DevBuf, st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        let (f, p, ch, tok) = (self.c.f, self.c.patch(), self.c.ch(), self.c.tok());
        ensure!(h % p == 0 && w % p == 0, "a {w}x{h} latent for patches of {p}");
        let (li, lr) = ((h / p) * (w / p), refs.map_or(0, |r| r.rows));
        let l = c.len + li + lr;
        let (row, plane) = (f * 2, ch * h * w * 4);
        let guidance = if self.c.guidance { guidance } else { 0.0 };
        let key = (sigma.to_bits(), guidance.to_bits(), if self.c.vector { c.id } else { 0 });
        let mut mods = match self.mods.remove(&key) {
            Some(m) => m,
            None => {
                if self.mods.len() >= MOD_CACHE {
                    self.mods.clear();
                }
                self.begin_mods(sigma, guidance, c, st)?
            }
        };
        self.mark("start", st)?;
        let x = DevBuf::alloc_async(batch * l * row, st)?;
        for i in 0..batch {
            let xi = off(x.ptr(), i * l * row);
            memcpy_d2d(xi, c.txt.ptr(), c.len * row, st)?;
            self.embed_image(off(latent.ptr(), i * plane), off(xi, c.len * row), h, w, st)?;
            if let Some(r) = refs {
                memcpy_d2d(off(xi, (c.len + li) * row), r.emb.ptr(), lr * row, st)?;
            }
        }
        if let Some(p) = probe.as_mut() {
            p("input", &x, l * row);
        }
        let work = self.work(l, st)?;
        let first = self.c.first();
        for u in 0..self.blocks.len() {
            // the legacy ring streams every unit in turn, needed or not
            if u < first && mods.vec.is_none() && crate::comfy_memory::enabled() {
                continue;
            }
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            if let (true, Some(guide)) = (u < first, self.c.guide) {
                self.guide(base, &lay, u, guide, &mut mods, st)?;
                if u + 1 == first {
                    mods.vec = None;
                }
            } else if u < first {
                if let Some(v) = &mods.vec {
                    let (out, n) = [(mods.double.ptr(), 6), (mods.double.at(6 * row), 6), (mods.single.ptr(), 3)][u];
                    k!(gpu_gemm(v.ptr(), f as i64, at(base, &lay, "", "m"), f as i64, out, (n * f) as i64, null(), 1, (n * f) as i64, f as i64, 1, DT_BF16,
                        DT_BF16, 1.0, 0.0, s(st)))?;
                }
            } else if u < first + self.c.double {
                let i = if self.c.flux2 { 0 } else { u - first };
                let (mi, mt) = (mods.double.at(i * 12 * row), mods.double.at((i * 12 + 6) * row));
                if let (Some(v), false) = (&mods.vec, self.c.flux2) {
                    for (name, out) in [("m.img", mi), ("m.txt", mt)] {
                        self.block_mods(v, (at(base, &lay, "w", name), at(base, &lay, "s", name), at(base, &lay, "b", name)), 6, out, st)?;
                    }
                }
                for b in 0..batch {
                    let streams = [("txt", Rows { from: 0, n: c.len }, mt), ("img", Rows { from: c.len, n: li + lr }, mi)];
                    self.double(base, &lay, off(x.ptr(), b * l * row), &streams, l, rope.ptr(), &work, st)?;
                }
                if let Some(p) = probe.as_mut() {
                    p(&format!("double{}", u - first), &x, l * row);
                }
            } else {
                let i = u - first - self.c.double;
                let m = mods.single.at(if self.c.flux2 { 0 } else { i * 3 * row });
                if let (Some(v), false) = (&mods.vec, self.c.flux2) {
                    self.block_mods(v, (at(base, &lay, "w", "m"), at(base, &lay, "s", "m"), at(base, &lay, "b", "m")), 3, m, st)?;
                }
                for b in 0..batch {
                    self.single(base, &lay, off(x.ptr(), b * l * row), m, l, rope.ptr(), &work, st)?;
                }
                if let Some(p) = probe.as_mut() {
                    p(&format!("single{i}"), &x, l * row);
                }
            }
            self.blocks.release(u, st)?;
        }
        mods.vec = None;
        let t = DevBuf::alloc_async(li * tok * 2, st)?;
        for i in 0..batch {
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), (i * l + c.len) * row), f as i64, null(), 0, 0, null(), EPS, mods.head.at(row),
                mods.head.ptr(), work.cat.ptr(), f as i64, li as i32, f as i32, s(st)))?;
            self.linear("final_layer.linear", work.cat.ptr(), t.ptr(), li, tok, f, st)?;
            // an Euler step to where it started: the latent stays, and the denoised one is written beside it
            k!(gpu_unpatch_euler(t.ptr(), tok as i64, off(latent.ptr(), i * plane), ch as i32, h as i32, w as i32, p as i32, sigma, sigma,
                off(den.ptr(), i * plane), s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &t, li * tok * 2);
        }
        self.mark("final", st)?;
        self.prof.borrow_mut().report("FLUX step", st)?;
        self.mods.insert(key, mods);
        Ok(())
    }
}

/// The entry `{part}{key}` of a unit at `base`, null for a bias the model doesn't have.
fn at(base: PM, lay: &Layout, part: &str, key: &str) -> PM {
    let name = format!("{part}{key}");
    if part == "b" && !lay.has(&name) { std::ptr::null_mut() } else { off(base, lay.off(&name)) }
}

/// silu of a bf16 [n] vector.
pub(crate) fn silu(x: PM, out: PM, n: usize, st: &Stream) -> Result<()> {
    k!(gpu_prologue_rows(DT_BF16, PRO_SILU, x, n as i64, null(), 0, 0, null(), 0.0, null(), null(), out, n as i64, 1, n as i32, s(st)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_go_where_comfy_puts_them() {
        // two landscape pictures stack, two portrait ones stand side by side
        assert_eq!(places(&[(64, 128), (64, 128)], (64, 64), 2, false, RefMethod::Offset), [[1, 0, 0], [1, 32, 0]]);
        assert_eq!(places(&[(128, 64), (128, 64)], (64, 64), 2, false, RefMethod::Offset), [[1, 0, 0], [1, 0, 32]]);
        assert_eq!(places(&[(64, 64), (32, 32)], (64, 64), 1, true, RefMethod::Index), [[10, 0, 0], [20, 0, 0]]);
        assert_eq!(places(&[(64, 64), (32, 32)], (32, 48), 2, false, RefMethod::Uxo), [[0, 32, 48], [0, 64, 80]]);
    }

    #[test]
    fn odd_references_wrap_round() {
        let (v, h, w) = wrap_pad(&[1.0, 2.0, 3.0], 1, 1, 3, 2);
        assert_eq!((h, w), (2, 4));
        assert_eq!(v, [1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn detects_the_variants() {
        let detect = |keys: &[(&str, &[usize])]| Config::detect(|k| keys.iter().find(|(n, _)| *n == k).map(|(_, s)| s.to_vec()));
        let base = |tok: usize, ctx: usize| vec![("double_blocks.0.img_attn.norm.key_norm.scale", vec![128]), ("img_in.weight", vec![3072, tok]),
            ("txt_in.weight", vec![3072, ctx]), ("double_blocks.0.img_attn.qkv.weight", vec![9216, 3072]), ("single_blocks.0.linear1.weight", vec![1, 1])];
        let with = |b: Vec<(&'static str, Vec<usize>)>, more: &[&'static str]| -> Result<Option<Config>> {
            let all: Vec<_> = b.into_iter().chain(more.iter().map(|m| (*m, vec![1]))).collect();
            detect(&all.iter().map(|(k, v)| (*k, &v[..])).collect::<Vec<_>>())
        };
        let dev = with(base(64, 4096), &["vector_in.in_layer.weight", "guidance_in.in_layer.weight"]).unwrap().unwrap();
        assert!(!dev.flux2 && dev.guidance && dev.vector);
        assert!(!with(base(64, 4096), &["vector_in.in_layer.weight"]).unwrap().unwrap().guidance);
        let klein = with(base(128, 7680), &["double_stream_modulation_img.lin.weight"]).unwrap().unwrap();
        assert!(klein.flux2 && klein.context == 7680);
        assert_eq!((klein.first(), klein.own_mods(), dev.first()), (3, false, 0));
        // Chroma has no weights for a block's own modulation
        let mut chroma = vec![("distilled_guidance_layer.in_proj.weight", vec![5120, 64]), ("distilled_guidance_layer.layers.0.in_layer.weight", vec![1])];
        let names: Vec<String> = (0..19).map(|i| format!("double_blocks.{i}.img_attn.qkv.weight")).chain((0..38).map(|i| format!("single_blocks.{i}.linear1.weight"))).collect();
        chroma.extend(names.iter().map(|n| (n.as_str(), vec![1])));
        chroma.extend(base(64, 4096));
        let c = detect(&chroma.iter().map(|(k, v)| (*k, &v[..])).collect::<Vec<_>>()).unwrap().unwrap();
        assert_eq!((c.guide, c.first(), c.own_mods()), (Some((1, 5120)), 2, false));
        chroma.push(("nerf_image_embedder.embedder.0.weight", vec![1]));
        assert!(detect(&chroma.iter().map(|(k, v)| (*k, &v[..])).collect::<Vec<_>>()).is_err());
        // Fill and LongCat-Image are refused, and other models aren't FLUX
        assert!(with(base(384, 4096), &["vector_in.in_layer.weight"]).is_err());
        assert!(with(base(64, 3584), &[]).is_err());
        assert!(detect(&[("img_in.weight", &[3072, 64])]).unwrap().is_none());
    }
}
