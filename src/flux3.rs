//! The FLUX.3 Image diffusion model (int8 ConvRot blocks, bf16 activations as ComfyUI has them).
//!
//! Every block is one kind: attention and a gated MLP side by side from one normed input, behind one gate. The image, the
//! references and the text first go through blocks of their own, each attending to itself alone, then the joint blocks run
//! over [image ; references ; text], each part still under its own modulation. References and text stay at time 0, so their
//! own blocks run once per prompt, unless the model is a flow map: that one also reads the time its step jumps to, in every
//! modulation.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, DT_BF16, P, PM, PRO_LAYERNORM, PRO_PLAIN, PRO_SWIGLU};
use crate::flux::{rope_table, silu};
use crate::offload::{Layout, Plan, Store, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::sync::Arc;

const HD: usize = 128;
const TDIM: usize = 256;
const EPS: f32 = 1e-6;
pub const CH: usize = 128;
/// Width of the text encoder's eight taps.
pub const CONTEXT: usize = 8 * 2560;
const THETA: f64 = 10000.0;
const AXES: [usize; 4] = [32; 4];
/// Rows and columns are this far apart.
const GRID: f64 = 0.5;
const MOD_CACHE: usize = 32;
/// The modulations, in the order of their unit: the three parts' own blocks', then the joint blocks'.
const MODS: [&str; 6] = ["early_stream_modulations.image", "early_stream_modulations.image_cond", "early_stream_modulations.txt",
    "single_stream_modulations.image", "single_stream_modulations.image_cond", "single_stream_modulations.txt"];

/// True if a file with the tensors `has` finds is a FLUX.3 diffusion model.
pub fn is_flux3(has: impl Fn(&str) -> bool) -> bool {
    has("content_mode_blocks.image.0.attn_out.weight") && has("single_stream_modulations.txt.lin.weight")
}

const PARTS: [&str; 4] = ["content_mode_blocks.image.", "content_mode_blocks.image_cond.", "txt_mode_blocks.", "single_blocks."];

/// Ready a file for [`Dit::load`]: the blocks' projections in int8 ConvRot, the rest in floats.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let proj = ["qkv", "q_proj", "k_proj", "v_proj", "mlp_in", "attn_out", "mlp_out"];
    let names: Vec<String> = PARTS.iter().flat_map(|p| crate::formats::layers(st, p, &proj)).collect();
    crate::formats::int8_model(st, "flux3", &names, s0)
}

fn count(st: &SafeTensors, pre: &str) -> usize {
    (0..).take_while(|i| st.has(&format!("{pre}{i}.attn_out.weight"))).count()
}

fn block_layout(st: &SafeTensors, pre: &str) -> Result<Layout> {
    let mut l = Layout::new();
    // q, k, v and the MLP's projection run as one product, whether the file has them fused or apart
    let mut input: Vec<String> = if st.has(&format!("{pre}.qkv.weight")) { vec!["qkv".into()] } else { ["q", "k", "v"].map(|x| format!("{x}_proj")).to_vec() };
    input.push("mlp_in".into());
    for (key, names) in [("in", input), ("o", vec!["attn_out".to_string()]), ("d", vec!["mlp_out".to_string()])] {
        let of = |suffix: &str| names.iter().map(|x| format!("{pre}.{x}.{suffix}")).collect::<Vec<_>>();
        l.raw(st, &format!("w{key}"), &of("weight"))?;
        l.raw(st, &format!("s{key}"), &of("weight_scale"))?;
    }
    for (key, name) in [("qn", "query_norm"), ("kn", "key_norm")] {
        let scale = format!("{pre}.norm.{name}.scale");
        l.f32(st, key, &if st.has(&scale) { scale } else { format!("{pre}.norm.{name}.weight") }, 0.0)?;
    }
    Ok(l)
}

fn globals_layout(st: &SafeTensors, f: usize) -> Result<Layout> {
    let mut g = Layout::new();
    for n in ["emb_in.image", "emb_in.image_cond", "txt_in", "time_in.in_layer", "time_in.out_layer", "ref_time_in.in_layer", "ref_time_in.out_layer",
        "final_layer.image.adaLN_modulation.1", "final_layer.image.linear"]
    {
        let name = format!("{n}.weight");
        if n.starts_with("ref_time_in") && !st.has(&name) {
            continue;
        }
        g.bf16(st, n, &[name])?;
    }
    g.bytes("ones", bf16_bytes(&vec![1.0; f]));
    Ok(g)
}

pub fn globals_bytes(st: &SafeTensors) -> Result<usize> {
    Ok(globals_layout(st, st.info("txt_in.weight")?.shape[0])?.size)
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens of a model `f` wide.
pub fn step_activation_bytes(f: usize, l: usize) -> usize {
    l * (f * 2 /*x*/ + 9 * f * 2 /*projection*/ + 2 * f * 2 /*attention, sum*/ + 3 * f /*int8*/ + 8) + 2 * l * 2 * f * 2 /*int8 attention*/ + (128 << 20)
}

/// One prompt with its references.
pub struct Context {
    /// bf16 [rows, F]: the references then the text, embedded, and through their own blocks unless the model is a flow map
    rows: DevBuf,
    /// References' rows
    pub refs: usize,
    pub text: usize,
    /// Each reference's rows and columns
    grids: Vec<(usize, usize)>,
}

/// One pair of times' modulations, bf16 [3][F] (shift, scale, gate) for each of [`MODS`].
struct Mods {
    all: DevBuf,
    /// [2][F]: the final layer's shift and scale
    head: DevBuf,
}

pub struct Dit {
    pub f: usize,
    globals: DevBuf,
    gl: Layout,
    /// The modulations, the image's own blocks and the joint ones.
    pub blocks: WeightSet,
    /// The modulations again, then the references' own blocks and the text's.
    early: WeightSet,
    /// The image's own blocks, the references' and the text's
    depth: [usize; 3],
    pub flow_map: bool,
    pub attn_variant: i32,
    pub int8_attn: bool,
    mods: HashMap<(u32, u32), Mods>,
    prof: std::cell::RefCell<crate::prof::Prof>,
}

struct Work {
    a8: DevBuf,
    asc: DevBuf,
    /// q, k, v and the MLP's projection
    wide: DevBuf,
    attn: DevBuf,
    /// The two branches' sum
    out: DevBuf,
    ws: DevBuf,
}

/// Rows under one modulation, bf16 [3][F]: shift, scale, gate.
type Span = (usize, usize, PM);

impl Dit {
    pub fn load(st: &Arc<SafeTensors>, threads: usize, s0: &Stream) -> Result<Self> {
        ensure!(is_flux3(|k| st.has(k)), "not a FLUX.3 diffusion model");
        let (f, context) = match st.info("txt_in.weight")?.shape[..] {
            [f, c] => (f, c),
            _ => bail!("txt_in isn't a matrix"),
        };
        ensure!(f > 0 && f % 256 == 0 && context == CONTEXT, "a FLUX.3 model {f} wide over {context} wide text");
        ensure!(st.info("emb_in.image.weight")?.shape == [f, CH], "a FLUX.3 model with other than {CH} latent channels");
        let gl = globals_layout(st, f)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let mut mods = Layout::new();
        for m in MODS {
            mods.bf16(st, m, &[format!("{m}.lin.weight")])?;
        }
        let n = PARTS.map(|p| count(st, p));
        let units = |part: usize| (0..n[part]).map(|i| block_layout(st, &format!("{}{i}", PARTS[part]))).collect::<Result<Vec<_>>>();
        let main = [vec![mods.clone()], units(0)?, units(3)?].concat();
        let own = [vec![mods], units(1)?, units(2)?].concat();
        let blocks = WeightSet::lazy("flux3 blocks", st.clone(), main, Plan { resident: 0, slots: 2 }, threads)?;
        let early = WeightSet::lazy("flux3 text blocks", st.clone(), own, Plan { resident: 0, slots: 1 }, threads)?;
        early.once_per_prompt();
        Ok(Dit { f, globals, flow_map: gl.has("ref_time_in.in_layer"), gl, blocks, early, depth: [n[0], n[1], n[2]], attn_variant: 0, int8_attn: true,
            mods: HashMap::new(), prof: crate::prof::Prof::new().into() })
    }

    /// Everywhere this model keeps weights, to patch them in place. The modulations are in both sets.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Set(&mut self.early), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget what was derived from the weights. A [`Context`] is too, and is its holder's to drop.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    fn gemm(&self, a: PM, w: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (ki, ni) = (kk as i64, n as i64);
        k!(gpu_gemm(a, ki, w, ki, out, ni, null(), rows as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
    }

    /// silu of the vector of `time`, and of the time `target` the step jumps to on a flow map.
    fn vector(&self, time: f32, target: f32, st: &Stream) -> Result<DevBuf> {
        let f = self.f;
        let embed = |name: &str, t: f32| -> Result<DevBuf> {
            let emb = DevBuf::alloc_async(TDIM * 2, st)?;
            emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(bf16_time(t))), st)?;
            let (a, b) = (DevBuf::alloc_async(f * 2, st)?, DevBuf::alloc_async(f * 2, st)?);
            self.gemm(emb.ptr(), self.g(&format!("{name}.in_layer")), a.ptr(), 1, f, TDIM, st)?;
            silu(a.ptr(), b.ptr(), f, st)?;
            self.gemm(b.ptr(), self.g(&format!("{name}.out_layer")), a.ptr(), 1, f, f, st)?;
            Ok(a)
        };
        let v = embed("time_in", time)?;
        if self.flow_map {
            let t = embed("ref_time_in", target)?;
            k!(gpu_add_vec_bf16(v.ptr(), v.ptr(), t.ptr(), 0, f as i32, s(st)))?;
        }
        let out = DevBuf::alloc_async(f * 2, st)?;
        silu(v.ptr(), out.ptr(), f, st)?;
        Ok(out)
    }

    /// The modulations at `sigma` from the weights at `base`: the image's at that time, the others' at 0.
    fn modulate(&self, base: PM, lay: &Layout, sigma: f32, target: f32, st: &Stream) -> Result<Mods> {
        let f = self.f;
        let (img, zero) = (self.vector(sigma, target, st)?, self.vector(0.0, target, st)?);
        let all = DevBuf::alloc(MODS.len() * 3 * f * 2)?;
        for (i, m) in MODS.iter().enumerate() {
            let v = if m.ends_with(".image") { &img } else { &zero };
            self.gemm(v.ptr(), off(base, lay.off(m)), all.at(i * 3 * f * 2), 1, 3 * f, f, st)?;
        }
        let head = DevBuf::alloc(2 * f * 2)?;
        self.gemm(img.ptr(), self.g("final_layer.image.adaLN_modulation.1"), head.ptr(), 1, 2 * f, f, st)?;
        Ok(Mods { all, head })
    }

    fn work(&self, l: usize, st: &Stream) -> Result<Work> {
        let (f, h) = (self.f, (self.f / HD) as i32);
        let flash = h as usize * l * 4;
        let ws = if self.int8_attn { flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace(1, h, h, l as i32, l as i32) as usize }) } else { flash };
        Ok(Work {
            a8: DevBuf::alloc_async(l * 3 * f, st)?,
            asc: DevBuf::alloc_async(l * 4, st)?,
            wide: DevBuf::alloc_async(l * 9 * f * 2, st)?,
            attn: DevBuf::alloc_async(l * f * 2, st)?,
            out: DevBuf::alloc_async(l * f * 2, st)?,
            ws: DevBuf::alloc_async(ws, st)?,
        })
    }

    fn block(&self, base: PM, lay: &Layout, x: PM, l: usize, spans: &[Span], rope: P, w: &Work, st: &Stream) -> Result<()> {
        let f = self.f;
        let (fi, row, li) = (f as i64, 9 * f, l as i32);
        let wp = |key: &str| off(base, lay.off(key));
        let (a8, asc) = (w.a8.ptr(), w.asc.ptr());
        for &(from, n, m) in spans {
            k!(gpu_quant_rows(DT_BF16, PRO_LAYERNORM, off(x, from * f * 2), fi, null(), 0, 0, null(), EPS, off(m, f * 2), m, off(a8, from * f), off(asc, from * 4),
                n as i32, f as i32, 1, s(st)))?;
        }
        k!(gpu_int8_gemm(a8, wp("win"), asc, wp("sin"), null(), w.wide.ptr(), l as i64, row as i64, fi, DT_BF16, s(st)))?;
        self.prof.borrow_mut().mark("in", st)?;
        let (q, kp, vp) = (w.wide.ptr(), w.wide.at(f * 2), w.wide.at(2 * f * 2));
        let (hi, hs, sc) = ((f / HD) as i32, HD as i64, 1.0 / (HD as f32).sqrt());
        let (bs, rs, ob) = ((l * row) as i64, row as i64, (l * f) as i64);
        if self.int8_attn {
            k!(gpu_int8_attn_norm_rope(q, kp, vp, w.attn.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, fi, hs, sc, wp("qn"),
                wp("kn"), EPS, rope, 1, s(st)))?;
        } else {
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, rs, 0, f as i32, hi, hi, wp("qn"), wp("kn"), EPS, rope, 1, li, s(st)))?;
            k!(gpu_flash_attn(q, kp, vp, w.attn.ptr(), w.ws.ptr(), 1, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, fi, hs, sc, self.attn_variant,
                s(st)))?;
        }
        self.prof.borrow_mut().mark("attention", st)?;
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, w.attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8, asc, li, f as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wo"), asc, wp("so"), null(), w.out.ptr(), l as i64, fi, fi, DT_BF16, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, w.wide.at(3 * f * 2), rs, null(), 0, 3 * fi, null(), 0.0, null(), null(), a8, asc, li, 3 * f as i32, 1, s(st)))?;
        k!(gpu_int8_gemm_residual(a8, wp("wd"), asc, wp("sd"), null(), self.g("ones"), w.out.ptr(), w.out.ptr(), l as i64, fi, 3 * fi, DT_BF16, s(st)))?;
        for &(from, n, m) in spans {
            k!(gpu_add_gated_bf16(off(x, from * f * 2), fi, w.out.at(from * f * 2), fi, off(m, 2 * f * 2), n as i32, f as i32, s(st)))?;
        }
        self.prof.borrow_mut().mark("out", st)
    }

    /// Embed a prompt from its text encoder's taps, f32 [len, [`CONTEXT`]], and its reference latents, each (f32 [128, h, w],
    /// h, w) at model scale.
    pub fn encode_context(&mut self, cond: &DevBuf, len: usize, refs: &[(&[f32], usize, usize)], st: &Stream) -> Result<Context> {
        let f = self.f;
        ensure!(len > 0 && cond.size() >= len * CONTEXT * 4, "a conditioning of {len} rows in {} bytes", cond.size());
        let nr: usize = refs.iter().map(|r| r.1 * r.2).sum();
        let rows = DevBuf::alloc((nr + len) * f * 2)?;
        let mut at = 0;
        for &(latent, h, w) in refs {
            ensure!(latent.len() == CH * h * w, "a reference latent of {} values for {CH}x{h}x{w}", latent.len());
            let lat = DevBuf::alloc_async(latent.len() * 4, st)?;
            lat.upload(0, &f32_bytes(latent), st)?;
            self.embed_image(lat.ptr(), "emb_in.image_cond", rows.at(at * f * 2), h, w, st)?;
            at += h * w;
        }
        let c16 = DevBuf::alloc_async(len * CONTEXT * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (len * CONTEXT) as i64, s(st)))?;
        self.gemm(c16.ptr(), self.g("txt_in"), rows.at(nr * f * 2), len, f, CONTEXT, st)?;
        let c = Context { rows, refs: nr, text: len, grids: refs.iter().map(|r| (r.1, r.2)).collect() };
        if !self.flow_map {
            self.own_blocks(c.rows.ptr(), &c, 0.0, st)?;
        }
        Ok(c)
    }

    /// The references and the text of `c`, at `x`, through their own blocks.
    fn own_blocks(&mut self, x: PM, c: &Context, target: f32, st: &Stream) -> Result<()> {
        let f = self.f;
        let base = self.early.acquire(0, st)?;
        let lay = self.early.layouts[0].clone();
        let mods = self.modulate(base, &lay, 0.0, target, st)?;
        self.early.release(0, st)?;
        let [_, nr, nt] = self.depth;
        let parts = [(1, nr, 0, c.refs, self.table(ref_positions(&c.grids), st)?), (1 + nr, nt, c.refs, c.text, self.table(text_positions(c.text), st)?)];
        for (i, (first, n, from, rows, rope)) in parts.iter().enumerate() {
            // the legacy ring streams the references' blocks even without any
            if *rows == 0 && crate::comfy_memory::enabled() {
                continue;
            }
            let w = self.work((*rows).max(1), st)?;
            for u in *first..first + n {
                let base = self.early.acquire(u, st)?;
                let lay = self.early.layouts[u].clone();
                if *rows > 0 {
                    self.block(base, &lay, off(x, from * f * 2), *rows, &[(0, *rows, mods.all.at((1 + i) * 3 * f * 2))], rope.ptr(), &w, st)?;
                }
                self.early.release(u, st)?;
            }
        }
        Ok(())
    }

    fn table(&self, positions: Vec<[f64; 4]>, st: &Stream) -> Result<DevBuf> {
        let t = rope_table(positions.into_iter(), &AXES, THETA);
        let d = DevBuf::alloc_async((t.len() * 4).max(4), st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    /// The RoPE table of the joint sequence of an `h` x `w` image and `c`.
    pub fn rope(&self, (h, w): (usize, usize), c: &Context, st: &Stream) -> Result<DevBuf> {
        self.table([grid(h, w, 0.0), ref_positions(&c.grids), text_positions(c.text)].concat(), st)
    }

    fn embed_image(&self, latent: PM, name: &str, out: PM, h: usize, w: usize, st: &Stream) -> Result<()> {
        let t = DevBuf::alloc_async(h * w * CH * 2, st)?;
        k!(gpu_patchify(latent, t.ptr(), CH as i32, h as i32, w as i32, 1, s(st)))?;
        self.gemm(t.ptr(), self.g(name), out, h * w, self.f, CH, st)
    }

    /// One model evaluation of `batch` latents (f32 [batch, 128, h, w]) that share the prompt: writes the denoised ones to
    /// `den`. `target` is the schedule's next sigma, which only a flow map reads; `rope` is [`Self::rope`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, (h, w): (usize, usize), c: &Context, rope: &DevBuf, sigma: f32, target: f32, den: &DevBuf,
        st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        let f = self.f;
        let li = h * w;
        let after = c.refs + c.text;
        let l = li + after;
        let (row, plane) = (f * 2, CH * li * 4);
        let target = if self.flow_map { target } else { 0.0 };
        let redone = if self.flow_map {
            let b = DevBuf::alloc_async(after * row, st)?;
            memcpy_d2d(b.ptr(), c.rows.ptr(), after * row, st)?;
            self.own_blocks(b.ptr(), c, target, st)?;
            Some(b)
        } else {
            None
        };
        let states = redone.as_ref().unwrap_or(&c.rows);
        self.prof.borrow_mut().mark("start", st)?;
        let x = DevBuf::alloc_async(batch * l * row, st)?;
        for i in 0..batch {
            let xi = off(x.ptr(), i * l * row);
            self.embed_image(off(latent.ptr(), i * plane), "emb_in.image", xi, h, w, st)?;
            memcpy_d2d(off(xi, li * row), states.ptr(), after * row, st)?;
        }
        let key = (sigma.to_bits(), target.to_bits());
        if self.mods.len() >= MOD_CACHE {
            self.mods.clear();
        }
        let mut mods = self.mods.remove(&key);
        let work = self.work(l, st)?;
        for u in 0..self.blocks.len() {
            // the legacy ring streams every unit in turn, needed or not
            if u == 0 && mods.is_some() && crate::comfy_memory::enabled() {
                continue;
            }
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            if u == 0 {
                if mods.is_none() {
                    mods = Some(self.modulate(base, &lay, sigma, target, st)?);
                }
            } else {
                let m = |i: usize| mods.as_ref().unwrap().all.at(i * 3 * row);
                for b in 0..batch {
                    let xb = off(x.ptr(), b * l * row);
                    if u <= self.depth[0] {
                        self.block(base, &lay, xb, li, &[(0, li, m(0))], rope.ptr(), &work, st)?;
                    } else {
                        let spans = [(0, li, m(3)), (li, c.refs, m(4)), (li + c.refs, c.text, m(5))];
                        let spans: Vec<Span> = spans.into_iter().filter(|s| s.1 > 0).collect();
                        self.block(base, &lay, xb, l, &spans, rope.ptr(), &work, st)?;
                    }
                }
                if let Some(p) = probe.as_mut() {
                    p(&format!("block{}", u - 1), &x, l * row);
                }
            }
            self.blocks.release(u, st)?;
        }
        let mods = mods.unwrap();
        let t = DevBuf::alloc_async(li * CH * 2, st)?;
        for i in 0..batch {
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), i * l * row), f as i64, null(), 0, 0, null(), EPS, mods.head.at(row), mods.head.ptr(),
                work.attn.ptr(), f as i64, li as i32, f as i32, s(st)))?;
            self.gemm(work.attn.ptr(), self.g("final_layer.image.linear"), t.ptr(), li, CH, f, st)?;
            k!(gpu_unpatch_denoised(t.ptr(), CH as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane), CH as i32, h as i32, w as i32, 1, sigma,
                s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &t, li * CH * 2);
        }
        self.prof.borrow_mut().mark("final", st)?;
        self.prof.borrow_mut().report("FLUX.3 step", st)?;
        self.mods.insert(key, mods);
        Ok(())
    }
}

/// `time` as the reference embeds it, in the compute dtype: rounded to bf16, and again times 1000.
fn bf16_time(time: f32) -> f32 {
    use half::bf16;
    bf16::from_f32(1000.0 * bf16::from_f32(time).to_f32()).to_f32() / 1000.0
}

/// An image's places: (0, row, column, `index`).
fn grid(h: usize, w: usize, index: f64) -> Vec<[f64; 4]> {
    (0..h).flat_map(|y| (0..w).map(move |x| [0.0, y as f64 * GRID, x as f64 * GRID, index])).collect()
}

/// References count down from -1 on the last axis, where the text counts up from 0.
fn ref_positions(grids: &[(usize, usize)]) -> Vec<[f64; 4]> {
    grids.iter().enumerate().flat_map(|(i, &(h, w))| grid(h, w, -1.0 - i as f64)).collect()
}

fn text_positions(len: usize) -> Vec<[f64; 4]> {
    (0..len).map(|i| [0.0, 0.0, 0.0, i as f64]).collect()
}
