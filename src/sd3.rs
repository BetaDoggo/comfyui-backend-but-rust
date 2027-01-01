//! Stable Diffusion 3.5 Medium's diffusion model, and SD 3 Medium's (int8 ConvRot blocks, bf16 activations), from ComfyUI's
//! `mmdit.py`.
//!
//! The sequence is [text ; image], without RoPE: the image's places are a learned table, cropped around its centre to the
//! image's size and added to the patches. Each block attends over all of it but gives the text and the image their own
//! weights, and 3.5's first blocks run a second attention over the image alone, from the same normed rows with a modulation of
//! its own. 3.5 norms q and k, 3 doesn't. The last block's text only gives keys and values, and is dropped.
//!
//! A block's modulations depend on the timestep and CLIP's pooled outputs alone, so each step's are computed once, as the
//! blocks stream by, and kept.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, DT_BF16, PM, PRO_GELU_TANH, PRO_LAYERNORM, PRO_PLAIN};
use crate::flux::silu;
use crate::lora::Unsupported;
use crate::offload::{Layout, Plan, Store, WeightSet};
use crate::st::{bf16_bytes, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::sync::Arc;

pub const CH: usize = 16;
pub const PATCH: usize = 2;
const TOK: usize = CH * PATCH * PATCH;
const HD: usize = 64;
const TDIM: usize = 256;
const EPS: f32 = 1e-6;
/// The text rows' width.
pub const CONTEXT: usize = 4096;
/// CLIP-L's pooled output, then CLIP-G's.
pub const POOLED: usize = 768 + 1280;
/// Evaluations whose modulation stays cached: both sides of a prompt with CFG, for some dozens of steps.
const MOD_CACHE: usize = 128;
/// Modulation rows kept for a block: the image's shift, scale and gate of the attention, of the MLP and of the second
/// attention, then the text's of the first two.
const ROWS: usize = 9 + 6;

const MARK: &str = "joint_blocks.0.context_block.attn.qkv.weight";
const PARTS: [&str; 7] = ["attn.qkv", "attn.proj", "attn2.qkv", "attn2.proj", "mlp.fc1", "mlp.fc2", "adaLN_modulation.1"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The width, 64 a block: 1536
    pub f: usize,
    pub blocks: usize,
    /// The position table's side, in patches
    pub grid: usize,
}

impl Config {
    fn heads(&self) -> usize {
        self.f / HD
    }

    /// Read from the shapes `shape` gives; `Ok(None)` for another architecture, an error for a variant that doesn't run.
    pub fn detect(shape: impl Fn(&str) -> Option<Vec<usize>>) -> Result<Option<Config>> {
        if shape(MARK).is_none() {
            return Ok(None);
        }
        let refuse = |what: &str| Err(Unsupported(format!("{what} (SD 3.5 Medium and SD 3 Medium run here)")).into());
        let Some(&[f, ch, p, _]) = shape("x_embedder.proj.weight").as_deref() else { return refuse("an SD 3 model without its patch embedding") };
        if ch != CH || p != PATCH {
            return refuse("an SD 3 model with extra input channels");
        }
        if f == 2432 {
            // its rows aren't a whole number of the kernels' rotation groups
            return refuse("SD 3.5 Large, whose 2432 wide layers don't divide into int8 ConvRot's groups of 256");
        }
        if shape("context_processor.layers.0.attn.qkv.weight").is_some() {
            return refuse("an SD 3 model with a context processor");
        }
        let blocks = (0..).take_while(|i| shape(&format!("joint_blocks.{i}.x_block.attn.qkv.weight")).is_some()).count();
        let places = shape("pos_embed").filter(|s| s.len() == 3 && s[2] == f).map_or(0, |s| s[1]);
        let grid = places.isqrt();
        let fits = |k: &str, want: &[usize]| shape(k).is_some_and(|s| s == want);
        if f == 0 || f % 256 != 0 || blocks * HD != f || grid == 0 || grid * grid != places || !fits("context_embedder.weight", &[f, CONTEXT])
            || !fits("y_embedder.mlp.0.weight", &[f, POOLED]) || !fits("final_layer.linear.weight", &[TOK, f]) {
            return refuse("an SD 3 model of this shape");
        }
        Ok(Some(Config { f, blocks, grid }))
    }

    /// The side of the largest image the position table covers, in pixels.
    pub fn max_side(&self) -> usize {
        self.grid * PATCH * 8
    }
}

/// Ready a file for [`Dit::load`]: the blocks' layers in int8 ConvRot, the rest in floats.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let of: Vec<String> = ["x_block", "context_block"].iter().flat_map(|b| PARTS.map(|p| format!("{b}.{p}"))).collect();
    let of: Vec<&str> = of.iter().map(String::as_str).collect();
    let names = crate::formats::layers(st, "joint_blocks.", &of);
    crate::formats::int8_model(st, "sd3", &names, s0)
}

/// A block: its int8 layers as `w{key}.{stream}`, `s{key}.{stream}` and `b{key}.{stream}`, and the q and k norms of 3.5.
/// SD 3's blocks have no second attention, and the last block's text has neither projection nor MLP.
fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let mut l = Layout::new();
    for (x, block) in [("img", "x_block"), ("txt", "context_block")] {
        let n = |k: &str| format!("joint_blocks.{i}.{block}.{k}");
        for (key, name) in ["qkv", "o", "qkv2", "o2", "u", "d", "m"].iter().zip(PARTS) {
            let name = n(name);
            if !st.has(&format!("{name}.weight")) {
                continue;
            }
            l.raw(st, &format!("w{key}.{x}"), &[format!("{name}.weight")])?;
            l.raw(st, &format!("s{key}.{x}"), &[format!("{name}.weight_scale")])?;
            if *key == "m" {
                // a modulation's product is in float32
                l.f32(st, &format!("b{key}.{x}"), &format!("{name}.bias"), 0.0)?;
            } else {
                l.bf16(st, &format!("b{key}.{x}"), &[format!("{name}.bias")])?;
            }
        }
        for (key, name) in [("qn", "attn.ln_q"), ("kn", "attn.ln_k"), ("qn2", "attn2.ln_q"), ("kn2", "attn2.ln_k")] {
            let name = n(&format!("{name}.weight"));
            if st.has(&name) {
                l.f32(st, &format!("{key}.{x}"), &name, 0.0)?;
            }
        }
    }
    Ok(l)
}

fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for n in ["x_embedder.proj", "context_embedder", "t_embedder.mlp.0", "t_embedder.mlp.2", "y_embedder.mlp.0", "y_embedder.mlp.2",
        "final_layer.adaLN_modulation.1", "final_layer.linear"]
    {
        for x in ["weight", "bias"] {
            let name = format!("{n}.{x}");
            // the patch embedding's [F, 16, 2, 2] convolution is a linear layer over patches laid out as `gpu_patchify` does
            g.bf16(st, &name, &[name.clone()])?;
        }
    }
    Ok(g)
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens.
pub fn step_activation_bytes(c: &Config, l: usize) -> usize {
    // the sequence, its projection, both attentions' outputs and the places in bf16, int8 inputs, and int8 attention
    l * c.f * (2 + 8 + 4 + 2 + 4 + 3) + l * 64 + (128 << 20)
}

/// The table's rows for an image of `h` x `w` patches, around the table's centre.
fn crop(grid: usize, h: usize, w: usize) -> impl Iterator<Item = usize> {
    let (top, left) = ((grid - h) / 2, (grid - w) / 2);
    (0..h).map(move |y| (top + y) * grid + left)
}

/// One prompt: its text rows after `context_embedder`, bf16 [len, F], and the CLIPs' pooled outputs, bf16 [2048].
pub struct Context {
    pub txt: DevBuf,
    pub len: usize,
    pooled: DevBuf,
    /// Distinguishes prompts in the modulation cache.
    id: u64,
}

struct Mods {
    /// bf16 [blocks][[`ROWS`]][F]
    blocks: DevBuf,
    /// [2][F]: the final layer's shift and scale
    head: DevBuf,
    /// f32 [F]: silu(vec), rotated for the int8 modulations; until every block's is there
    vec: Option<DevBuf>,
}

struct Work {
    a8: DevBuf,
    asc: DevBuf,
    /// q, k and v, or the MLP's rows
    wide: DevBuf,
    /// The attention's output
    cat: DevBuf,
    /// The second attention's, over the image
    cat2: DevBuf,
    ws: DevBuf,
}

/// Rows of the sequence that a stream's weights take.
struct Rows {
    from: usize,
    n: usize,
}

pub struct Dit {
    pub c: Config,
    st: Arc<SafeTensors>,
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    pub attn_variant: i32,
    pub int8_attn: bool,
    mods: HashMap<(u32, u64), Mods>,
    next_id: u64,
    prof: std::cell::RefCell<crate::prof::Prof>,
}

impl Dit {
    pub fn load(st: &Arc<SafeTensors>, threads: usize, s0: &Stream) -> Result<Self> {
        let Some(c) = Config::detect(|k| st.info(k).ok().map(|i| i.shape.clone()))? else { bail!("not an SD 3 diffusion model") };
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let layouts = (0..c.blocks).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
        let blocks = WeightSet::lazy("sd3 blocks", st.clone(), layouts, Plan { resident: 0, slots: 2 }, threads)?;
        Ok(Dit { c, st: st.clone(), globals, gl, blocks, attn_variant: 0, int8_attn: true, mods: HashMap::new(), next_id: 0, prof: crate::prof::Prof::new().into() })
    }

    /// Everywhere this model keeps weights, to patch them in place. The table of places isn't one: it is read from the file.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget what was derived from the weights. A [`Context`] is too, and is its holder's to drop.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    fn mark(&self, stage: &'static str, st: &Stream) -> Result<()> {
        self.prof.borrow_mut().mark(stage, st)
    }

    /// The global linear layer `name` over `rows` rows, bf16.
    fn linear(&self, name: &str, a: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (ki, ni) = (kk as i64, n as i64);
        let g = |x: &str| self.globals.at(self.gl.off(&format!("{name}.{x}")));
        k!(gpu_gemm(a, ki, g("weight"), ki, out, ni, g("bias"), rows as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
    }

    /// `TimestepEmbedder`'s and `VectorEmbedder`'s MLP of a bf16 [n] vector into bf16 [F].
    fn embedder(&self, name: &str, x: PM, n: usize, st: &Stream) -> Result<DevBuf> {
        let f = self.c.f;
        let (a, b) = (DevBuf::alloc_async(f * 2, st)?, DevBuf::alloc_async(f * 2, st)?);
        self.linear(&format!("{name}.mlp.0"), x, a.ptr(), 1, f, n, st)?;
        silu(a.ptr(), b.ptr(), f, st)?;
        self.linear(&format!("{name}.mlp.2"), b.ptr(), a.ptr(), 1, f, f, st)?;
        Ok(a)
    }

    /// A prompt from its text encoders' rows, f32 [len, 4096], and the CLIPs' pooled outputs.
    pub fn encode_context(&mut self, cond: &DevBuf, len: usize, pooled: &[f32], st: &Stream) -> Result<Context> {
        ensure!(len > 0 && cond.size() >= len * CONTEXT * 4, "a conditioning of {len} rows in {} bytes", cond.size());
        ensure!(pooled.len() == POOLED, "a pooled output of {} values", pooled.len());
        let c16 = DevBuf::alloc_async(len * CONTEXT * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (len * CONTEXT) as i64, s(st)))?;
        let txt = DevBuf::alloc(len * self.c.f * 2)?;
        self.linear("context_embedder", c16.ptr(), txt.ptr(), len, self.c.f, CONTEXT, st)?;
        let p = DevBuf::alloc(POOLED * 2)?;
        p.upload(0, &bf16_bytes(pooled), st)?;
        self.next_id += 1;
        Ok(Context { txt, len, pooled: p, id: self.next_id })
    }

    /// The places of an image of `h` x `w` latent pixels, bf16 [tokens, F] (`cropped_pos_embed`). The table is large, 450 MB on
    /// 3.5, so only these rows are read.
    pub fn places(&self, (h, w): (usize, usize), st: &Stream) -> Result<DevBuf> {
        let (ph, pw, grid) = (h / PATCH, w / PATCH, self.c.grid);
        if ph > grid || pw > grid {
            return Err(Unsupported(format!("images over {0}x{0} on this model", self.c.max_side())).into());
        }
        let info = self.st.info("pos_embed")?;
        let table = self.st.bytes("pos_embed")?;
        let row = table.len() / (grid * grid);
        let mut host = Vec::with_capacity(ph * pw * self.c.f * 2);
        for at in crop(grid, ph, pw) {
            let part = &table[at * row..(at + pw) * row];
            use crate::st::Dt;
            let wide: Vec<f32> = match info.dtype {
                Dt::BF16 => {
                    host.extend_from_slice(part);
                    continue;
                }
                Dt::F16 => part.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
                Dt::F32 => part.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                other => bail!("pos_embed in {other:?}"),
            };
            host.extend_from_slice(&bf16_bytes(&wide));
        }
        let d = DevBuf::alloc_async(host.len(), st)?;
        d.upload(0, &host, st)?;
        Ok(d)
    }

    fn work(&self, l: usize, li: usize, st: &Stream) -> Result<Work> {
        let (f, h) = (self.c.f, self.c.heads() as i32);
        // flash attention only needs a softmax scratch; int8 attention quantizes q, k and v into it
        let flash = h as usize * l * 4;
        let ws = if self.int8_attn { flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace_d(1, h, h, l as i32, l as i32, HD as i32) as usize }) } else { flash };
        Ok(Work {
            a8: DevBuf::alloc_async(l * 4 * f, st)?,
            asc: DevBuf::alloc_async(l * 4, st)?,
            wide: DevBuf::alloc_async(l * 4 * f * 2, st)?,
            cat: DevBuf::alloc_async(l * f * 2, st)?,
            cat2: DevBuf::alloc_async(li * f * 2, st)?,
            ws: DevBuf::alloc_async(ws, st)?,
        })
    }

    /// Everything a step's modulations need but the blocks' own weights.
    fn begin_mods(&self, sigma: f32, c: &Context, st: &Stream) -> Result<Mods> {
        let f = self.c.f;
        let emb = DevBuf::alloc_async(TDIM * 2, st)?;
        // ModelSamplingDiscreteFlow's timestep: 1000 sigma
        emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(sigma)), st)?;
        let vec = self.embedder("t_embedder", emb.ptr(), TDIM, st)?;
        let y = self.embedder("y_embedder", c.pooled.ptr(), POOLED, st)?;
        k!(gpu_add_vec_bf16(vec.ptr(), vec.ptr(), y.ptr(), 0, f as i32, s(st)))?;
        let act = DevBuf::alloc_async(f * 2, st)?;
        silu(vec.ptr(), act.ptr(), f, st)?;
        let head = DevBuf::alloc(2 * f * 2)?;
        self.linear("final_layer.adaLN_modulation.1", act.ptr(), head.ptr(), 1, 2 * f, f, st)?;
        let (x, r) = (DevBuf::alloc_async(f * 4, st)?, DevBuf::alloc_async(f * 4, st)?);
        k!(gpu_bf16_to_f32(act.ptr(), x.ptr(), f as i64, s(st)))?;
        k!(gpu_rotate_rows_f32(PRO_PLAIN, x.ptr(), f as i64, 0, null(), 0.0, r.ptr(), 1, f as i32, s(st)))?;
        Ok(Mods { blocks: DevBuf::alloc(self.c.blocks * ROWS * f * 2)?, head, vec: Some(r) })
    }

    /// A stream's modulation in a block, into bf16 `out`: the int8 weight times `vec`, in float32.
    fn block_mods(&self, base: PM, lay: &Layout, stream: &str, vec: &DevBuf, out: PM, st: &Stream) -> Result<()> {
        let w = format!("wm.{stream}");
        let n = lay.size_of(&w);
        let f = self.c.f;
        ensure!(n % (f * f) == 0 && n <= if stream == "img" { 9 } else { 6 } * f * f, "a modulation of {n} weights");
        let n = n / f;
        let d = DevBuf::alloc_async(n * 4, st)?;
        k!(gpu_dequant_gemm(vec.ptr(), at(base, lay, &w), at(base, lay, &format!("sm.{stream}")), d.ptr(), 1, n as i64, f as i64, 0.0, s(st)))?;
        k!(gpu_add_f32(d.ptr(), at(base, lay, &format!("bm.{stream}")), n as i64, s(st)))?;
        k!(gpu_f32_to_bf16(d.ptr(), out, n as i64, s(st)))
    }

    /// Quantize `rows` rows of `x`, layer-normed and modulated by `m` (shift, scale).
    fn quant_norm(&self, x: PM, m: PM, rows: usize, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        k!(gpu_quant_rows(DT_BF16, PRO_LAYERNORM, x, f as i64, null(), 0, 0, null(), EPS, off(m, f * 2), m, w.a8.ptr(), w.asc.ptr(), rows as i32,
            f as i32, 1, s(st)))
    }

    /// q, k and v of `rows` rows of `x` into `out` [rows, 3F], normed where the model norms them. `n` is "" for the joint
    /// attention and "2" for the image's own.
    #[allow(clippy::too_many_arguments)]
    fn qkv(&self, base: PM, lay: &Layout, n: &str, stream: &str, x: PM, m: PM, out: PM, rows: usize, w: &Work, st: &Stream) -> Result<()> {
        let (f, h) = (self.c.f, self.c.heads() as i32);
        let fi = f as i64;
        let key = |k: &str| at(base, lay, &format!("{k}{n}.{stream}"));
        self.quant_norm(x, m, rows, w, st)?;
        k!(gpu_int8_gemm(w.a8.ptr(), key("wqkv"), w.asc.ptr(), key("sqkv"), key("bqkv"), out, rows as i64, 3 * fi, fi, DT_BF16, s(st)))?;
        if lay.has(&format!("qn{n}.{stream}")) {
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, out, 3 * fi, 0, f as i32, h, h, key("qn"), key("kn"), EPS, null(), 0, rows as i32, s(st)))?;
        }
        Ok(())
    }

    /// The attention of the `l` rows of q, k and v in `w.wide`, into `out` [l, F].
    fn attention(&self, l: usize, out: PM, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let (q, kp, vp) = (w.wide.ptr(), w.wide.at(f * 2), w.wide.at(2 * f * 2));
        let (h, d, hs, sc, li) = (self.c.heads() as i32, HD as i32, HD as i64, 1.0 / (HD as f32).sqrt(), l as i32);
        let (bs, rs, ob, or) = ((l * 3 * f) as i64, 3 * f as i64, (l * f) as i64, f as i64);
        if self.int8_attn {
            return k!(gpu_int8_attn_d(q, kp, vp, out, w.ws.ptr(), 1, li, li, h, h, d, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(st)));
        }
        k!(gpu_flash_attn_d(q, kp, vp, out, w.ws.ptr(), 1, li, li, h, h, d, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
    }

    /// `x += gate * (a . w + b)` over `rows` rows, quantized in `w`.
    #[allow(clippy::too_many_arguments)]
    fn project(&self, base: PM, lay: &Layout, key: &str, x: PM, gate: PM, rows: usize, kk: usize, w: &Work, st: &Stream) -> Result<()> {
        let part = |p: &str| at(base, lay, &format!("{p}{key}"));
        k!(gpu_int8_gemm_residual(w.a8.ptr(), part("w"), w.asc.ptr(), part("s"), part("b"), gate, x, x, rows as i64, self.c.f as i64, kk as i64, DT_BF16,
            s(st)))
    }

    /// An attention's output `a` of `rows` rows through its projection, onto `x`.
    #[allow(clippy::too_many_arguments)]
    fn attended(&self, base: PM, lay: &Layout, key: &str, a: PM, x: PM, gate: PM, rows: usize, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, a, f as i64, null(), 0, 0, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(), rows as i32, f as i32, 1,
            s(st)))?;
        self.project(base, lay, key, x, gate, rows, f, w, st)
    }

    /// A block over the sequence `x` of `text` and `li` image rows, `m` its [`ROWS`] modulations.
    #[allow(clippy::too_many_arguments)]
    fn block(&self, base: PM, lay: &Layout, x: PM, m: PM, text: usize, li: usize, w: &Work, st: &Stream) -> Result<()> {
        let f = self.c.f;
        let fi = f as i64;
        let row = f * 2;
        let image = off(x, text * row);
        let second = lay.has("wqkv2.img");
        if second {
            // both attentions read the block's input, so this one runs before either changes it
            self.qkv(base, lay, "2", "img", image, off(m, 6 * row), w.wide.ptr(), li, w, st)?;
            self.attention(li, w.cat2.ptr(), w, st)?;
        }
        self.mark("image attention", st)?;
        let streams = [("txt", Rows { from: 0, n: text }, off(m, 9 * row)), ("img", Rows { from: text, n: li }, m)];
        for (name, r, m) in &streams {
            self.qkv(base, lay, "", name, off(x, r.from * row), *m, w.wide.at(r.from * 3 * row), r.n, w, st)?;
        }
        self.mark("qkv", st)?;
        self.attention(text + li, w.cat.ptr(), w, st)?;
        self.mark("attention", st)?;
        for (name, r, m) in &streams {
            if !lay.has(&format!("wo.{name}")) {
                continue;
            }
            let (xs, md) = (off(x, r.from * row), |j: usize| off(*m, j * row));
            self.attended(base, lay, &format!("o.{name}"), w.cat.at(r.from * row), xs, md(2), r.n, w, st)?;
            if second && *name == "img" {
                self.attended(base, lay, "o2.img", w.cat2.ptr(), xs, md(8), r.n, w, st)?;
            }
            self.quant_norm(xs, md(3), r.n, w, st)?;
            let part = |p: &str| at(base, lay, &format!("{p}u.{name}"));
            k!(gpu_int8_gemm(w.a8.ptr(), part("w"), w.asc.ptr(), part("s"), part("b"), w.wide.ptr(), r.n as i64, 4 * fi, fi, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_GELU_TANH, w.wide.ptr(), 4 * fi, null(), 0, 4 * fi, null(), 0.0, null(), null(), w.a8.ptr(), w.asc.ptr(),
                r.n as i32, 4 * f as i32, 1, s(st)))?;
            self.project(base, lay, &format!("d.{name}"), xs, md(5), r.n, 4 * f, w, st)?;
        }
        self.mark("mlp", st)
    }

    /// One model evaluation of `batch` latents (f32 [batch, 16, h, w]) that share the prompt: writes the denoised ones to
    /// `den`. `places` is [`Self::places`]'s for them.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, (h, w): (usize, usize), c: &Context, places: &DevBuf, sigma: f32, den: &DevBuf, st: &Stream,
        mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        let f = self.c.f;
        ensure!(h % PATCH == 0 && w % PATCH == 0, "a {w}x{h} latent for patches of {PATCH}");
        let li = (h / PATCH) * (w / PATCH);
        let l = c.len + li;
        let (row, plane) = (f * 2, CH * h * w * 4);
        ensure!(places.size() >= li * row, "the places of another size");
        let key = (sigma.to_bits(), c.id);
        let mut mods = match self.mods.remove(&key) {
            Some(m) => m,
            None => {
                if self.mods.len() >= MOD_CACHE {
                    self.mods.clear();
                }
                self.begin_mods(sigma, c, st)?
            }
        };
        self.mark("start", st)?;
        let x = DevBuf::alloc_async(batch * l * row, st)?;
        let tok = DevBuf::alloc_async(li * TOK * 2, st)?;
        for i in 0..batch {
            let xi = off(x.ptr(), i * l * row);
            let image = off(xi, c.len * row);
            memcpy_d2d(xi, c.txt.ptr(), c.len * row, st)?;
            k!(gpu_patchify(off(latent.ptr(), i * plane), tok.ptr(), CH as i32, h as i32, w as i32, PATCH as i32, s(st)))?;
            self.linear("x_embedder.proj", tok.ptr(), image, li, f, TOK, st)?;
            k!(gpu_add_vec_bf16(image, image, places.ptr(), 0, (li * f) as i32, s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("input", &x, l * row);
        }
        let work = self.work(l, li, st)?;
        for u in 0..self.blocks.len() {
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            let m = mods.blocks.at(u * ROWS * row);
            if let Some(v) = &mods.vec {
                self.block_mods(base, &lay, "img", v, m, st)?;
                self.block_mods(base, &lay, "txt", v, off(m, 9 * row), st)?;
            }
            for b in 0..batch {
                self.block(base, &lay, off(x.ptr(), b * l * row), m, c.len, li, &work, st)?;
            }
            if let Some(p) = probe.as_mut() {
                p(&format!("block{u}"), &x, l * row);
            }
            self.blocks.release(u, st)?;
        }
        mods.vec = None;
        for i in 0..batch {
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), (i * l + c.len) * row), f as i64, null(), 0, 0, null(), EPS, mods.head.at(row),
                mods.head.ptr(), work.cat.ptr(), f as i64, li as i32, f as i32, s(st)))?;
            self.linear("final_layer.linear", work.cat.ptr(), tok.ptr(), li, TOK, f, st)?;
            // the patches come out with their channels last, unlike the ones that went in
            k!(gpu_unpatch_denoised(tok.ptr(), TOK as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane), CH as i32, h as i32, w as i32,
                PATCH as i32, sigma, s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &tok, li * TOK * 2);
        }
        self.mark("final", st)?;
        self.prof.borrow_mut().report("SD 3 step", st)?;
        self.mods.insert(key, mods);
        Ok(())
    }
}

/// The entry `key` of a block at `base`.
fn at(base: PM, lay: &Layout, key: &str) -> PM {
    off(base, lay.off(key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn medium(f: usize, blocks: usize, grid: usize) -> Vec<(String, Vec<usize>)> {
        let mut t = vec![(MARK.to_string(), vec![3 * f, f]), ("x_embedder.proj.weight".into(), vec![f, 16, 2, 2]), ("pos_embed".into(), vec![1, grid * grid, f]),
            ("context_embedder.weight".into(), vec![f, 4096]), ("y_embedder.mlp.0.weight".into(), vec![f, 2048]), ("final_layer.linear.weight".into(), vec![64, f])];
        t.extend((0..blocks).map(|i| (format!("joint_blocks.{i}.x_block.attn.qkv.weight"), vec![3 * f, f])));
        t
    }

    fn detect(t: &[(String, Vec<usize>)]) -> Result<Option<Config>> {
        Config::detect(|k| t.iter().find(|(n, _)| n == k).map(|(_, s)| s.clone()))
    }

    #[test]
    fn detects_the_variants() {
        let c = detect(&medium(1536, 24, 384)).unwrap().unwrap();
        assert_eq!((c, c.max_side()), (Config { f: 1536, blocks: 24, grid: 384 }, 6144));
        assert_eq!(detect(&medium(1536, 24, 192)).unwrap().unwrap().grid, 192);
        // 3.5 Large, a context processor, inpainting channels and a cut model are refused; others aren't SD 3
        assert!(detect(&medium(2432, 38, 192)).unwrap_err().downcast_ref::<Unsupported>().is_some());
        let mut t = medium(1536, 24, 384);
        t.push(("context_processor.layers.0.attn.qkv.weight".into(), vec![1]));
        assert!(detect(&t).is_err());
        let mut t = medium(1536, 24, 384);
        t[1].1[1] = 33;
        assert!(detect(&t).is_err());
        assert!(detect(&medium(1536, 23, 384)).is_err());
        assert!(detect(&medium(1536, 24, 384)[1..]).unwrap().is_none());
    }

    #[test]
    fn places_are_cropped_around_the_centre() {
        // as cropped_pos_embed: (6 - 3) // 2 rows down, (6 - 2) // 2 across
        assert_eq!(crop(6, 3, 2).collect::<Vec<_>>(), [8, 14, 20]);
        assert_eq!(crop(4, 4, 4).collect::<Vec<_>>(), [0, 4, 8, 12]);
    }
}
