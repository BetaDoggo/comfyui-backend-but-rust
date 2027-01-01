//! Qwen-Image's diffusion model (int8 ConvRot blocks, bf16 activations as ComfyUI has them): Qwen-Image, which makes pictures
//! from text, and Qwen-Image-Edit, which has the same tensors and reads reference latents.
//!
//! The sequence is [text ; image ; references]. Every block attends over all of it and gives the text and the images their
//! own weights and modulations. Edit 2511 also modulates the references as at time 0, in the image's weights, whatever the
//! step's time; its file says so with an empty `__index_timestep_zero__`.
//!
//! The modulations only depend on the time, so each step's are computed once, as the blocks stream by, and kept.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, DT_BF16, P, PM, PRO_GELU_TANH, PRO_LAYERNORM, PRO_PLAIN, PRO_RMS};
use crate::flux::{rope_table, silu};
use crate::lora::Unsupported;
use crate::offload::{Layout, Plan, Store, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::sync::Arc;

pub const F: usize = 3072;
const HD: usize = 128;
const H: usize = F / HD;
const MLP: usize = 4 * F;
/// The latent's channels; a token is a 2x2 patch of them.
pub const CH: usize = 16;
pub const PATCH: usize = 2;
const TOK: usize = CH * PATCH * PATCH;
/// The text encoder's width
pub const CONTEXT: usize = 3584;
const TDIM: usize = 256;
const EPS: f32 = 1e-6;
const AXES: [usize; 3] = [16, 56, 56];
const THETA: f64 = 10000.0;
/// Modulation rows of a stream: shift, scale and gate of the attention, then of the MLP.
const MODS: usize = 6;
/// Times whose modulation stays cached, 4 MB each.
const MOD_CACHE: usize = 32;
/// Present, and empty, in Edit 2511.
const TIMESTEP_ZERO: &str = "__index_timestep_zero__";

/// A block's int8 projections: the names after `transformer_blocks.{i}.` of the layers that make one, for each stream.
const PROJECTIONS: [(&str, [&[&str]; 2]); 4] = [
    ("qkv", [&["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], &["attn.to_q", "attn.to_k", "attn.to_v"]]),
    ("o", [&["attn.to_add_out"], &["attn.to_out.0"]]),
    ("u", [&["txt_mlp.net.0.proj"], &["img_mlp.net.0.proj"]]),
    ("d", [&["txt_mlp.net.2"], &["img_mlp.net.2"]]),
];
const STREAMS: [&str; 2] = ["txt", "img"];
const NORMS: [[&str; 2]; 2] = [["attn.norm_added_q", "attn.norm_added_k"], ["attn.norm_q", "attn.norm_k"]];

/// Where ComfyUI puts reference latents (`reference_latents_method`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefMethod {
    /// Each on an index of its own
    Index,
    /// The same, modulated as at time 0: Edit 2511's own
    IndexTimestepZero,
    /// On index 1, one beside or below the other
    Offset,
}

/// What a file's tensors say of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub blocks: usize,
    /// How it takes references unless a prompt says otherwise
    pub method: RefMethod,
}

impl Config {
    /// Read from the shapes `shape` gives; `Ok(None)` for another architecture, an error for a variant that doesn't run.
    pub fn detect(shape: impl Fn(&str) -> Option<Vec<usize>>) -> Result<Option<Config>> {
        let has = |k: &str| shape(k).is_some();
        if !has("txt_norm.weight") || !has("transformer_blocks.0.attn.norm_added_q.weight") || !has("transformer_blocks.0.img_mod.1.weight") {
            return Ok(None);
        }
        let refuse = |what: &str| Err(Unsupported(format!("{what} (Qwen-Image and Qwen-Image-Edit run here)")).into());
        if has("controlnet_blocks.0.weight") || has("controlnet_x_embedder.weight") {
            return refuse("a Qwen-Image ControlNet");
        }
        if has("time_text_embed.addition_t_embedding.weight") {
            return refuse("Qwen-Image-Layered");
        }
        if shape("img_in.weight") != Some(vec![F, TOK]) || shape("txt_norm.weight") != Some(vec![CONTEXT]) || shape("proj_out.weight") != Some(vec![TOK, F]) {
            return refuse("a Qwen-Image model of this shape");
        }
        let blocks = (0..).take_while(|i| has(&format!("transformer_blocks.{i}.img_mod.1.weight"))).count();
        Ok(Some(Config { blocks, method: if has(TIMESTEP_ZERO) { RefMethod::IndexTimestepZero } else { RefMethod::Index } }))
    }

    pub fn of(st: &SafeTensors) -> Result<Option<Config>> {
        Self::detect(|k| st.info(k).ok().map(|i| i.shape.clone()))
    }
}

/// Ready a file for [`Dit::load`]: the blocks' projections in int8 ConvRot, the rest in floats.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let of: Vec<&str> = PROJECTIONS.iter().flat_map(|(_, x)| x.iter().flat_map(|n| n.iter().copied())).chain(["txt_mod.1", "img_mod.1"]).collect();
    let names = crate::formats::layers(st, "transformer_blocks.", &of);
    crate::formats::int8_model(st, "qwen-image", &names, s0)
}

/// Each stream's projections as `w{key}.{stream}`, `s{key}.{stream}` and `b{key}.{stream}`, q, k and v in one; its
/// modulation as key `m`, whose product is in float32; and its q and k norms.
fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let mut l = Layout::new();
    let n = |k: &str, part: &str| format!("transformer_blocks.{i}.{k}.{part}");
    for (x, stream) in STREAMS.iter().enumerate() {
        for (key, of) in PROJECTIONS {
            let all = |part: &str| of[x].iter().map(|k| n(k, part)).collect::<Vec<_>>();
            l.raw(st, &format!("w{key}.{stream}"), &all("weight"))?;
            l.raw(st, &format!("s{key}.{stream}"), &all("weight_scale"))?;
            l.bf16(st, &format!("b{key}.{stream}"), &all("bias"))?;
        }
        let m = format!("{stream}_mod.1");
        l.raw(st, &format!("wm.{stream}"), &[n(&m, "weight")])?;
        l.raw(st, &format!("sm.{stream}"), &[n(&m, "weight_scale")])?;
        l.f32(st, &format!("bm.{stream}"), &n(&m, "bias"), 0.0)?;
        l.f32(st, &format!("qn.{stream}"), &n(NORMS[x][0], "weight"), 0.0)?;
        l.f32(st, &format!("kn.{stream}"), &n(NORMS[x][1], "weight"), 0.0)?;
    }
    Ok(l)
}

fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for n in ["img_in", "txt_in", "time_text_embed.timestep_embedder.linear_1", "time_text_embed.timestep_embedder.linear_2", "norm_out.linear", "proj_out"] {
        for x in ["weight", "bias"] {
            let name = format!("{n}.{x}");
            g.bf16(st, &name, &[name.clone()])?;
        }
    }
    g.f32(st, "txt_norm.weight", "txt_norm.weight", 0.0)?;
    Ok(g)
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens.
pub fn step_activation_bytes(l: usize) -> usize {
    l * (F * 2 /*x*/ + MLP * 2 /*the widest projection*/ + F * 2 /*the attention's output*/ + MLP + 4 /*int8*/) + 2 * l * 2 * F * 2 /*int8 attention*/ + (128 << 20)
}

/// One prompt: its text rows after `txt_in`, bf16 [len, F].
pub struct Context {
    txt: DevBuf,
    pub len: usize,
}

/// Reference latents as tokens.
pub struct Refs {
    /// bf16 [rows, F]
    emb: DevBuf,
    pub rows: usize,
    /// Each token's place: (index, row, column)
    at: Vec<[i64; 3]>,
    method: RefMethod,
}

/// One time's modulations.
struct Mods {
    /// bf16 [blocks][text, image][MODS][F]
    blocks: DevBuf,
    /// bf16 [2][F]: the final layer's scale and shift
    head: DevBuf,
    /// f32 [F]: silu(temb), rotated for the int8 modulations; until every block's is there
    vec: Option<DevBuf>,
}

impl Mods {
    /// Block `i`'s rows for stream `x` of [`STREAMS`].
    fn of(&self, i: usize, x: usize) -> PM {
        self.blocks.at((i * 2 + x) * MODS * F * 2)
    }
}

pub struct Dit {
    pub c: Config,
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// By the time's bits
    mods: HashMap<u32, Mods>,
    prof: std::cell::RefCell<crate::prof::Prof>,
}

/// Rows of the sequence under one modulation, in the weights of stream `stream`.
struct Rows {
    stream: usize,
    from: usize,
    n: usize,
    mods: PM,
}

struct Work {
    a8: DevBuf,
    asc: DevBuf,
    /// The projection: q, k and v, or the MLP's
    wide: DevBuf,
    /// The attention's output
    out: DevBuf,
    /// The largest and smallest q and k of each head and channel (`gpu_qk_extremes`)
    ext: DevBuf,
    ws: DevBuf,
}

/// Tokens a side of `n` latent pixels makes, the last one padded.
fn tokens(n: usize) -> usize {
    n.div_ceil(PATCH)
}

/// The places of a latent of `h` x `w` pixels on `index`, moved by `(y, x)` tokens: counted from its middle (`process_img`).
fn places(index: usize, (h, w): (usize, usize), (y0, x0): (usize, usize)) -> impl Iterator<Item = [i64; 3]> {
    let (h, w) = (tokens(h) as i64, tokens(w) as i64);
    (0..h).flat_map(move |y| (0..w).map(move |x| [index as i64, y0 as i64 + y - h / 2, x0 as i64 + x - w / 2]))
}

/// The index and the offset in tokens of each reference of latent sizes `shapes` (height, width).
fn offsets(shapes: &[(usize, usize)], method: RefMethod) -> Vec<(usize, (usize, usize))> {
    let (mut hh, mut ww) = (0, 0);
    shapes.iter().enumerate().map(|(i, &(h, w))| {
        if method != RefMethod::Offset {
            return (i + 1, (0, 0));
        }
        let (y, x) = if h + hh > w + ww { (0, ww) } else { (hh, 0) };
        hh = hh.max(h + y);
        ww = ww.max(w + x);
        (1, (tokens(y), tokens(x)))
    }).collect()
}

/// The first text token's place on every axis, past the image's half side.
fn text_start((h, w): (usize, usize)) -> usize {
    (tokens(h) / 2).max(tokens(w) / 2)
}

/// `latent` [CH, h, w] with odd sides padded by wrapping round, as `pad_to_patch_size` does.
fn wrap_pad(latent: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let (ph, pw) = (h.next_multiple_of(PATCH), w.next_multiple_of(PATCH));
    let mut out = Vec::with_capacity(CH * ph * pw);
    for c in 0..CH {
        for y in 0..ph {
            out.extend((0..pw).map(|x| latent[(c * h + y % h) * w + x % w]));
        }
    }
    (out, ph, pw)
}

impl Dit {
    pub fn load(st: &Arc<SafeTensors>, threads: usize, s0: &Stream) -> Result<Self> {
        let Some(c) = Config::of(st)? else { bail!("not a Qwen-Image diffusion model") };
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let layouts = (0..c.blocks).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
        // read from the file's mapping as they are: a second copy of 20 GB wouldn't fit in RAM
        let blocks = WeightSet::lazy("qwen-image blocks", st.clone(), layouts, Plan { resident: 0, slots: 2 }, threads)?;
        Ok(Dit { c, globals, gl, blocks, attn_variant: 0, int8_attn: true, mods: HashMap::new(), prof: crate::prof::Prof::new().into() })
    }

    /// Every weight, for LoRAs.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget the modulations, after their weights changed.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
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

    /// A prompt from its text encoder's hidden states, f32 [len, CONTEXT].
    pub fn encode_context(&self, cond: &DevBuf, len: usize, st: &Stream) -> Result<Context> {
        ensure!(len > 0 && cond.size() >= len * CONTEXT * 4, "a conditioning of {len} rows in {} bytes", cond.size());
        let (c16, normed) = (DevBuf::alloc_async(len * CONTEXT * 2, st)?, DevBuf::alloc_async(len * CONTEXT * 2, st)?);
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (len * CONTEXT) as i64, s(st)))?;
        let wide = CONTEXT as i64;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, c16.ptr(), wide, null(), 0, 0, self.g("txt_norm.weight"), EPS, null(), null(), normed.ptr(), wide, len as i32,
            CONTEXT as i32, s(st)))?;
        let txt = DevBuf::alloc(len * F * 2)?;
        self.linear("txt_in", normed.ptr(), txt.ptr(), len, F, CONTEXT, st)?;
        Ok(Context { txt, len })
    }

    /// Embed reference latents, each (f32 [CH, h, w], h, w) at model scale.
    pub fn encode_refs(&self, refs: &[(&[f32], usize, usize)], method: RefMethod, st: &Stream) -> Result<Refs> {
        let shapes: Vec<(usize, usize)> = refs.iter().map(|r| (r.1, r.2)).collect();
        let rows: usize = shapes.iter().map(|&(h, w)| tokens(h) * tokens(w)).sum();
        let emb = DevBuf::alloc(rows.max(1) * F * 2)?;
        let mut at = Vec::with_capacity(rows);
        for (&(latent, h, w), (index, moved)) in refs.iter().zip(offsets(&shapes, method)) {
            ensure!(h > 0 && w > 0 && latent.len() == CH * h * w, "a reference latent of {} values for {CH}x{h}x{w}", latent.len());
            let (padded, ph, pw) = wrap_pad(latent, h, w);
            let lat = DevBuf::alloc_async(padded.len() * 4, st)?;
            lat.upload(0, &f32_bytes(&padded), st)?;
            self.embed_image(lat.ptr(), off(emb.ptr(), at.len() * F * 2), ph, pw, st)?;
            at.extend(places(index, (h, w), moved));
        }
        Ok(Refs { emb, rows, at, method })
    }

    /// The RoPE table of a sequence of `text` rows, an image of `size` (height, width) latent pixels and `refs`.
    pub fn rope(&self, text: usize, size: (usize, usize), refs: Option<&Refs>, st: &Stream) -> Result<DevBuf> {
        let first = text_start(size);
        let text = (first..first + text).map(|i| [i as i64; 3]);
        let refs = refs.map_or(&[][..], |r| &r.at).iter().copied();
        let t = rope_table(text.chain(places(0, size, (0, 0))).chain(refs).map(|p| p.map(|v| v as f64)), &AXES, THETA);
        let d = DevBuf::alloc_async(t.len() * 4, st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    /// Patchify an f32 [CH, h, w] latent and embed its tokens into bf16 [tokens, F].
    fn embed_image(&self, latent: PM, out: PM, h: usize, w: usize, st: &Stream) -> Result<()> {
        let li = (h / PATCH) * (w / PATCH);
        let t = DevBuf::alloc_async(li * TOK * 2, st)?;
        k!(gpu_patchify(latent, t.ptr(), CH as i32, h as i32, w as i32, PATCH as i32, s(st)))?;
        self.linear("img_in", t.ptr(), out, li, F, TOK, st)
    }

    fn work(&self, l: usize, st: &Stream) -> Result<Work> {
        let h = H as i32;
        // flash attention only needs a softmax scratch; int8 attention quantizes q, k and v into it
        let flash = H * l * 4;
        let ws = if self.int8_attn { flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace(1, h, h, l as i32, l as i32) as usize }) } else { flash };
        Ok(Work {
            a8: DevBuf::alloc_async(l * MLP, st)?,
            asc: DevBuf::alloc_async(l * 4, st)?,
            wide: DevBuf::alloc_async(l * MLP * 2, st)?,
            out: DevBuf::alloc_async(l * F * 2, st)?,
            ext: DevBuf::alloc_async(2 * H * HD * 2 * 4, st)?,
            ws: DevBuf::alloc_async(ws, st)?,
        })
    }

    /// Everything the modulations of time `t` need but the blocks' own weights.
    fn begin_mods(&self, t: f32, st: &Stream) -> Result<Mods> {
        let emb = DevBuf::alloc_async(TDIM * 2, st)?;
        emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(t)), st)?;
        let (a, b) = (DevBuf::alloc_async(F * 2, st)?, DevBuf::alloc_async(F * 2, st)?);
        self.linear("time_text_embed.timestep_embedder.linear_1", emb.ptr(), a.ptr(), 1, F, TDIM, st)?;
        silu(a.ptr(), b.ptr(), F, st)?;
        self.linear("time_text_embed.timestep_embedder.linear_2", b.ptr(), a.ptr(), 1, F, F, st)?;
        silu(a.ptr(), b.ptr(), F, st)?;
        let head = DevBuf::alloc(2 * F * 2)?;
        self.linear("norm_out.linear", b.ptr(), head.ptr(), 1, 2 * F, F, st)?;
        let (x, r) = (DevBuf::alloc_async(F * 4, st)?, DevBuf::alloc(F * 4)?);
        k!(gpu_bf16_to_f32(b.ptr(), x.ptr(), F as i64, s(st)))?;
        k!(gpu_rotate_rows_f32(PRO_PLAIN, x.ptr(), F as i64, 0, null(), 0.0, r.ptr(), 1, F as i32, s(st)))?;
        Ok(Mods { blocks: DevBuf::alloc(self.c.blocks * 2 * MODS * F * 2)?, head, vec: Some(r) })
    }

    /// Block `i`'s modulations for a time whose aren't all there: the int8 weights at `base`, in float32.
    fn block_mods(&self, base: PM, lay: &Layout, i: usize, m: &Mods, st: &Stream) -> Result<()> {
        let Some(vec) = &m.vec else { return Ok(()) };
        let n = (MODS * F) as i64;
        let d = DevBuf::alloc_async(MODS * F * 4, st)?;
        for (x, stream) in STREAMS.iter().enumerate() {
            let w = |part: &str| at(base, lay, part, "m", stream);
            k!(gpu_dequant_gemm(vec.ptr(), w("w"), w("s"), d.ptr(), 1, n, F as i64, 0.0, s(st)))?;
            k!(gpu_add_f32(d.ptr(), w("b"), n, s(st)))?;
            k!(gpu_f32_to_bf16(d.ptr(), m.of(i, x), n, s(st)))?;
        }
        Ok(())
    }

    /// Quantize the rows of `x` in `parts`, each layer-normed and modulated by its own rows `m` (shift, scale) on.
    fn quant_norm(&self, x: PM, parts: &[Rows], m: usize, w: &Work, st: &Stream) -> Result<()> {
        let first = parts[0].from;
        for r in parts {
            let md = |j: usize| off(r.mods, (m + j) * F * 2);
            let to = r.from - first;
            k!(gpu_quant_rows(DT_BF16, PRO_LAYERNORM, off(x, r.from * F * 2), F as i64, null(), 0, 0, null(), EPS, md(1), md(0), w.a8.at(to * F),
                w.asc.at(to * 4), r.n as i32, F as i32, 1, s(st)))?;
        }
        Ok(())
    }

    /// `x += gate * (a . w + b)` over the rows in `parts`, `kk` wide and quantized in `w`, `gate` each part's row `m`.
    #[allow(clippy::too_many_arguments)]
    fn project(&self, base: PM, lay: &Layout, key: &str, x: PM, parts: &[Rows], m: usize, kk: usize, w: &Work, st: &Stream) -> Result<()> {
        let first = parts[0].from;
        for r in parts {
            let (to, xs, e) = (r.from - first, off(x, r.from * F * 2), |part: &str| at(base, lay, part, key, STREAMS[r.stream]));
            k!(gpu_int8_gemm_residual(w.a8.at(to * kk), e("w"), w.asc.at(to * 4), e("s"), e("b"), off(r.mods, m * F * 2), xs, xs, r.n as i64, F as i64, kk as i64,
                DT_BF16, s(st)))?;
        }
        Ok(())
    }

    /// The attention of `l` rows, q, k and v packed in `w.wide`, into `w.out`.
    fn attention(&self, l: usize, w: &Work, st: &Stream) -> Result<()> {
        let (q, kp, vp) = (w.wide.ptr(), w.wide.at(F * 2), w.wide.at(2 * F * 2));
        let (hi, hs, sc, li) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), l as i32);
        let (bs, rs, ob, or) = ((l * 3 * F) as i64, 3 * F as i64, (l * F) as i64, F as i64);
        if self.int8_attn {
            return k!(gpu_int8_attn(q, kp, vp, w.out.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(st)));
        }
        k!(gpu_flash_attn(q, kp, vp, w.out.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
    }

    /// A block over the sequence `x` of `l` rows, which each stream has a part or more of.
    fn block(&self, base: PM, lay: &Layout, x: PM, streams: &[Vec<Rows>; 2], l: usize, rope: P, w: &Work, st: &Stream) -> Result<()> {
        let fi = F as i64;
        for (parts, stream) in streams.iter().zip(STREAMS) {
            let (from, n) = (parts[0].from, parts.iter().map(|r| r.n).sum::<usize>());
            let q = w.wide.at(from * 3 * F * 2);
            self.quant_norm(x, parts, 0, w, st)?;
            let e = |part: &str| at(base, lay, part, "qkv", stream);
            k!(gpu_int8_gemm(w.a8.ptr(), e("w"), w.asc.ptr(), e("s"), e("b"), q, n as i64, 3 * fi, fi, DT_BF16, s(st)))?;
            k!(gpu_qk_extremes(q, 3 * fi, 0, F as i32, H as i32, at(base, lay, "", "qn", stream), at(base, lay, "", "kn", stream), EPS, off(rope as PM, from * HD * 4),
                n as i32, w.ext.ptr(), (stream == STREAMS[0]) as i32, s(st)))?;
        }
        // the extremes are the whole sequence's, so this waits for both streams
        for (parts, stream) in streams.iter().zip(STREAMS) {
            let (from, n) = (parts[0].from, parts.iter().map(|r| r.n).sum::<usize>());
            k!(gpu_qk_norm_rope_spikes(w.wide.at(from * 3 * F * 2), 3 * fi, 0, F as i32, H as i32, at(base, lay, "", "qn", stream), at(base, lay, "", "kn", stream), EPS,
                off(rope as PM, from * HD * 4), n as i32, w.ext.ptr(), 1.0 / (HD as f32).sqrt(), s(st)))?;
        }
        self.mark("qkv", st)?;
        self.attention(l, w, st)?;
        self.mark("attention", st)?;
        for (parts, stream) in streams.iter().zip(STREAMS) {
            let (from, n) = (parts[0].from, parts.iter().map(|r| r.n).sum::<usize>());
            let quant = |pro: i32, a: PM, kk: usize| {
                k!(gpu_quant_rows(DT_BF16, pro, a, kk as i64, null(), 0, 0, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(), n as i32, kk as i32, 1,
                    s(st)))
            };
            quant(PRO_PLAIN, w.out.at(from * F * 2), F)?;
            self.project(base, lay, "o", x, parts, 2, F, w, st)?;
            self.quant_norm(x, parts, 3, w, st)?;
            let e = |part: &str| at(base, lay, part, "u", stream);
            k!(gpu_int8_gemm(w.a8.ptr(), e("w"), w.asc.ptr(), e("s"), e("b"), w.wide.ptr(), n as i64, MLP as i64, fi, DT_BF16, s(st)))?;
            quant(PRO_GELU_TANH, w.wide.ptr(), MLP)?;
            self.project(base, lay, "d", x, parts, 5, MLP, w, st)?;
        }
        self.mark("mlp", st)
    }

    /// The cached modulations of time `t`, taken out of the cache, or new ones for the blocks to fill in.
    fn take_mods(&mut self, t: f32, st: &Stream) -> Result<Mods> {
        match self.mods.remove(&t.to_bits()) {
            Some(m) => Ok(m),
            None => {
                if self.mods.len() >= MOD_CACHE {
                    self.mods.clear();
                }
                self.begin_mods(t, st)
            }
        }
    }

    /// One model evaluation of `batch` latents (f32 [batch, CH, h, w]) that share the prompt and its references: writes the
    /// denoised ones to `den`. `rope` is [`Self::rope`]'s for them.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, (h, w): (usize, usize), c: &Context, refs: Option<&Refs>, rope: &DevBuf, sigma: f32,
        den: &DevBuf, st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        ensure!(h % PATCH == 0 && w % PATCH == 0, "a {w}x{h} latent for patches of {PATCH}");
        let (li, lr) = ((h / PATCH) * (w / PATCH), refs.map_or(0, |r| r.rows));
        let l = c.len + li + lr;
        let (row, plane) = (F * 2, CH * h * w * 4);
        let mut mods = self.take_mods(sigma, st)?;
        // the references' own time, unless the step's is the same
        let mut zero = match refs {
            Some(r) if r.method == RefMethod::IndexTimestepZero && sigma.to_bits() != 0 => Some(self.take_mods(0.0, st)?),
            _ => None,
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
        for u in 0..self.blocks.len() {
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            self.block_mods(base, &lay, u, &mods, st)?;
            let image = |from: usize, n: usize, m: &Mods| Rows { stream: 1, from, n, mods: m.of(u, 1) };
            let images = match &zero {
                Some(z) => {
                    self.block_mods(base, &lay, u, z, st)?;
                    vec![image(c.len, li, &mods), image(c.len + li, lr, z)]
                }
                None => vec![image(c.len, li + lr, &mods)],
            };
            let streams = [vec![Rows { stream: 0, from: 0, n: c.len, mods: mods.of(u, 0) }], images];
            for b in 0..batch {
                self.block(base, &lay, off(x.ptr(), b * l * row), &streams, l, rope.ptr(), &work, st)?;
            }
            if let Some(p) = probe.as_mut() {
                p(&format!("block{u}"), &x, l * row);
            }
            self.blocks.release(u, st)?;
        }
        mods.vec = None;
        if let Some(mut z) = zero.take() {
            z.vec = None;
            self.mods.insert(0, z);
        }
        let t = DevBuf::alloc_async(li * TOK * 2, st)?;
        for i in 0..batch {
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), (i * l + c.len) * row), F as i64, null(), 0, 0, null(), EPS, mods.head.ptr(), mods.head.at(row),
                work.out.ptr(), F as i64, li as i32, F as i32, s(st)))?;
            self.linear("proj_out", work.out.ptr(), t.ptr(), li, TOK, F, st)?;
            // an Euler step to where it started: the latent stays, and the denoised one is written beside it
            k!(gpu_unpatch_euler(t.ptr(), TOK as i64, off(latent.ptr(), i * plane), CH as i32, h as i32, w as i32, PATCH as i32, sigma, sigma,
                off(den.ptr(), i * plane), s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &t, li * TOK * 2);
        }
        self.mark("final", st)?;
        self.prof.borrow_mut().report("Qwen-Image step", st)?;
        self.mods.insert(sigma.to_bits(), mods);
        Ok(())
    }
}

/// The entry `{part}{key}.{stream}` of a block at `base`.
fn at(base: PM, lay: &Layout, part: &str, key: &str, stream: &str) -> PM {
    off(base, lay.off(&format!("{part}{key}.{stream}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes(more: &[(&'static str, &[usize])]) -> HashMap<&'static str, Vec<usize>> {
        let base: [(&str, &[usize]); 7] = [("txt_norm.weight", &[3584]), ("img_in.weight", &[3072, 64]), ("proj_out.weight", &[64, 3072]),
            ("transformer_blocks.0.attn.norm_added_q.weight", &[128]), ("transformer_blocks.0.img_mod.1.weight", &[18432, 3072]),
            ("transformer_blocks.1.img_mod.1.weight", &[18432, 3072]), ("transformer_blocks.3.img_mod.1.weight", &[18432, 3072])];
        base.iter().chain(more).map(|(k, v)| (*k, v.to_vec())).collect()
    }

    #[test]
    fn detects_the_variants() {
        let detect = |more: &[(&'static str, &[usize])]| {
            let s = shapes(more);
            Config::detect(|k| s.get(k).cloned())
        };
        assert_eq!(detect(&[]).unwrap(), Some(Config { blocks: 2, method: RefMethod::Index }));
        assert_eq!(detect(&[("__index_timestep_zero__", &[0])]).unwrap().unwrap().method, RefMethod::IndexTimestepZero);
        for refused in ["time_text_embed.addition_t_embedding.weight", "controlnet_blocks.0.weight"] {
            let err = detect(&[(refused, &[2, 3072])]).unwrap_err();
            assert!(err.is::<Unsupported>(), "{err:#}");
        }
        assert!(detect(&[("img_in.weight", &[3072, 128])]).is_err());
        assert_eq!(Config::detect(|k| (k == "txt_norm.weight").then(|| vec![3584])).unwrap(), None);
    }

    #[test]
    fn places_count_from_the_middle() {
        let p: Vec<_> = places(0, (4, 6), (0, 0)).collect();
        assert_eq!((p[0], p[5]), ([0, -1, -1], [0, 0, 1]));
        // an odd side has its last token padded
        assert_eq!(places(2, (3, 2), (0, 0)).collect::<Vec<_>>(), [[2, -1, 0], [2, 0, 0]]);
        assert_eq!((text_start((128, 64)), text_start((64, 128)), text_start((3, 2))), (32, 32, 1));
    }

    #[test]
    fn references_go_where_comfy_puts_them() {
        let wide = [(64, 128), (64, 128)];
        assert_eq!(offsets(&wide, RefMethod::Index), [(1, (0, 0)), (2, (0, 0))]);
        assert_eq!(offsets(&wide, RefMethod::IndexTimestepZero), offsets(&wide, RefMethod::Index));
        // two landscape pictures stack, two portrait ones stand side by side
        assert_eq!(offsets(&wide, RefMethod::Offset), [(1, (0, 0)), (1, (32, 0))]);
        assert_eq!(offsets(&[(128, 64), (128, 64)], RefMethod::Offset), [(1, (0, 0)), (1, (0, 32))]);
    }

    #[test]
    fn odd_references_wrap_round() {
        let latent: Vec<f32> = (0..CH * 3).map(|v| v as f32).collect();
        let (v, h, w) = wrap_pad(&latent, 1, 3);
        assert_eq!((h, w, v.len()), (2, 4, CH * 8));
        assert_eq!(v[..8], [0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0]);
        assert_eq!(v[8], 3.0);
    }
}
