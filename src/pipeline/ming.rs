//! Ming-Image: its diffusion model, its Ling text encoder, its RGBA VAE and the prompts encoded through them.

use super::{crop, distinct, nothing_for, regions, remember, run_batches, touch, upload, Side, PLAIN};
use super::{Cond, Dump, FamilyState, Generator, Kind, Prompt, Reference, Sampling, SharedTe, Stats, Step, CONTEXTS};
use crate::cuda::{self, DevBuf, Stream};
use crate::{formats, lora, ming, mingte, offload, st, vae};
use crate::tiled::{Passes, Tiles};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The context's rows for planning: the connector's, and a long prompt's.
const TEXT: usize = mingte::QUERIES + 400;
/// Latents are at /8.
const SCALE: usize = 8;

pub struct MingRequest {
    /// The positive's conditioning entries, each its own model evaluation while it is active.
    pub positive: Vec<Cond>,
    /// Only encoded when the sampling uses it.
    pub negative: Vec<Cond>,
    pub width: usize,
    pub height: usize,
    /// Its `images` are sampled together.
    pub sampling: Sampling,
    /// The images' noise, one after another.
    pub noise: Vec<f32>,
}

struct Model {
    path: PathBuf,
    dit: ming::Dit,
    st: st::SafeTensors,
    lora: lora::State,
}

/// A prompt's tokens and the factor on its connector rows.
type Key = (Vec<u32>, f32);

#[derive(Default)]
pub(super) struct Ming {
    model: Option<Model>,
    te: Option<(PathBuf, mingte::TextEncoder)>,
    vae: Option<(PathBuf, vae::Vae)>,
    /// Latest encoded tokens, most recent last.
    contexts: Vec<(Key, ming::Context)>,
}

impl FamilyState for Ming {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        if lora::apply(lora::Arch::ZImage, &m.st, "", m.dit.stores(), &mut m.lora, loras, st)? {
            m.dit.clear_mods();
            self.clear_prompts();
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, _: Option<&mut SharedTe>, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        if self.te.is_none() {
            return nothing_for(loras, "text encoder");
        }
        // a loader gives the file to both models, and one for the diffusion model alone has nothing for this one
        for l in loras {
            if lora::names_text_encoder(&l.path)? {
                return Err(lora::Unsupported(format!("LoRAs on Ming-Image's text encoder ({})", lora::file_label(&l.path))).into());
            }
        }
        Ok(())
    }

    fn clear_prompts(&mut self) {
        self.contexts.clear();
    }

    fn set_int8_attention(&mut self, on: bool) {
        if let Some(m) = &mut self.model {
            m.dit.int8_attn = on;
        }
    }

    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        self.model.as_mut().map(|m| (&mut m.dit.blocks, &m.st))
    }

    fn idle(&mut self) -> Result<()> {
        if let Some(m) = &mut self.model {
            m.dit.blocks.set_resident(0, 1, &m.st)?;
        }
        Ok(())
    }
}

/// One image's activations in a denoising step.
fn step_need(width: usize, height: usize) -> usize {
    let p = SCALE * ming::PATCH;
    ming::step_activation_bytes((height / p) * (width / p) + TEXT)
}

/// Peak activation memory of `images` sampled together (denoising step or VAE decode, whichever is larger).
fn need(width: usize, height: usize, images: usize) -> usize {
    (images * step_need(width, height)).max(vae::Vae::activation_bytes(height / SCALE, width / SCALE))
}

impl Ming {
    fn key(&self, prompt: &Prompt) -> Result<Key> {
        let te = &self.te.as_ref().context("no text encoder loaded")?.1;
        let [segments] = prompt.chunks.as_slice() else {
            return Err(lora::Unsupported("<break> in a Ming-Image prompt".into()).into());
        };
        if segments.iter().any(|(_, w)| *w != 1.0) {
            return Err(lora::Unsupported("prompt weights on Ming-Image".into()).into());
        }
        let pieces: Vec<&str> = segments.iter().map(|(t, _)| t.as_str()).collect();
        Ok((te.tokens(&pieces)?, prompt.scale))
    }

    /// Move the context of `key` to the end of the cache, encoding it if needed, and keep at most `keep` contexts.
    fn context(&mut self, key: &Key, keep: usize, st: &Stream, dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(k, _)| k == key) {
            return Ok(());
        }
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        let te = &mut self.te.as_mut().context("no text encoder loaded")?.1;
        let t0 = Instant::now();
        let (ids, scale) = key;
        let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
        let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
            let mut v = vec![0u8; bytes];
            b.download(0, &mut v, st).unwrap();
            probes.push((name.to_string(), v));
        };
        let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
        let cond = te.encode(ids, st, probe_ref)?;
        mingte::scale_cap(&cond, *scale, st)?;
        let ctx = m.dit.encode_context(&cond, st)?;
        st.sync()?;
        eprintln!("text: {} tokens in {:.0} ms", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = dump {
            let mut put = |name: &str, b: &DevBuf, dt: &str, width: usize| -> Result<()> {
                let mut v = vec![0u8; b.size()];
                b.download(0, &mut v, st)?;
                let rows = v.len() / width / if dt == "F32" { 4 } else { 2 };
                d.insert(name.into(), (dt.into(), vec![rows, width], v));
                Ok(())
            };
            put("cap", &cond.cap, "F32", mingte::CAP)?;
            put("direct", &cond.direct, "F32", mingte::DIRECT)?;
            put("context", &ctx.ctx, "BF16", ming::F)?;
            for (name, v) in probes {
                d.insert(name, ("F32".into(), vec![v.len() / 4], v));
            }
            d.insert("ids".into(), ("I64".into(), vec![ids.len()], ids.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect()));
        }
        remember(&mut self.contexts, (key.clone(), ctx), keep);
        Ok(())
    }

    /// Encode every key a run needs; they all stay cached for it.
    fn contexts_for(&mut self, keys: &[&Key], st: &Stream, mut dump: Option<&mut Dump>) -> Result<()> {
        let keep = CONTEXTS.max(distinct(keys));
        while self.contexts.len() > keep {
            self.contexts.remove(0);
        }
        for (i, key) in keys.iter().enumerate() {
            self.context(key, keep, st, if i == 0 { dump.as_deref_mut() } else { None })?;
        }
        Ok(())
    }
}

impl super::Family {
    fn ming(&mut self) -> Option<&mut Ming> {
        match self {
            super::Family::Ming(f) => Some(f),
            _ => None,
        }
    }
}

impl Generator {
    /// Load a Ming-Image diffusion model unless `path` is loaded.
    pub fn ensure_ming(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Ming)?;
        let env = &self.env;
        let f = self.family.ming().context("Ming-Image not entered")?;
        if f.model.as_ref().is_some_and(|m| m.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        let t0 = Instant::now();
        let mut dst = st::SafeTensors::open(path)?;
        ensure!(ming::is_ming(|k| dst.info(k).ok().and_then(|i| i.shape.first().copied())), "{} is not a Ming-Image diffusion model", path.display());
        formats::at(path, ming::prepare(&mut dst, &env.st))?;
        let globals = ming::globals_layout(&dst)?.size;
        let free = cuda::device_free()?;
        let budget = free.saturating_sub(env.reserve + globals + need(env.max_width, env.max_height, 1));
        let mut dit = ming::Dit::load(&dst, budget, env.slots, env.threads, &env.st)?;
        dit.attn_variant = env.attn_variant;
        dit.int8_attn = env.int8_attn;
        dit.override_attn = env.override_attn;
        eprintln!("Ming-Image ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some(Model { path: path.to_path_buf(), dit, st: dst, lora: lora::State::default() });
        Ok(())
    }

    /// Load Ming-Image's text encoder unless `path` is loaded; it streams from the file.
    pub fn ensure_ming_te(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Ming)?;
        let env = &self.env;
        let f = self.family.ming().context("Ming-Image not entered")?;
        if f.te.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.te = None;
        let t0 = Instant::now();
        f.te = Some((path.to_path_buf(), mingte::TextEncoder::load(path, env.threads)?));
        eprintln!("text encoder ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Load Ming-Image's RGBA VAE unless `path` is loaded.
    pub fn ensure_ming_vae(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Ming)?;
        let st = &self.env.st;
        let f = self.family.ming().context("Ming-Image not entered")?;
        if f.vae.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        f.vae = None;
        let t0 = Instant::now();
        let v = vae::Vae::load(path, st)?;
        ensure!(v.channels == 4, "{}: an RGB VAE, not Ming-Image's", path.display());
        f.vae = Some((path.to_path_buf(), v));
        eprintln!("VAE ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Ming-Image latents, sampled as ComfyUI's KSampler does.
    pub fn sample_ming(&mut self, r: &MingRequest, mut progress: impl FnMut(Step) -> bool, mut dump: Option<&mut Dump>) -> Result<(Vec<f32>, Stats)> {
        let env = &self.env;
        env.check_size(r.width, r.height)?;
        let (lh, lw) = (r.height / SCALE, r.width / SCALE);
        let images = r.sampling.images;
        let n = images * ming::CH * lh * lw;
        if r.noise.len() != n {
            bail!("noise has {} values, expected {n}", r.noise.len());
        }
        let f = self.family.ming().context("no diffusion model loaded")?;
        let together = {
            let m = f.model.as_mut().context("no diffusion model loaded")?;
            let together = env.batch_fit(&m.dit.blocks, images, 0, step_need(r.width, r.height))?;
            env.plan(&mut m.dit.blocks, &m.st, need(r.width, r.height, together))?;
            together
        };
        let st = &env.st;
        let mut stats = Stats::default();
        let t0 = Instant::now();
        let guided = r.sampling.uses_negative();
        if r.positive.is_empty() || (guided && r.negative.is_empty()) {
            bail!("a prompt without conditioning entries");
        }
        let pos_keys = r.positive.iter().map(|c| f.key(&c.prompt)).collect::<Result<Vec<_>>>()?;
        let neg_keys = if guided { r.negative.iter().map(|c| f.key(&c.prompt)).collect::<Result<Vec<_>>>()? } else { Vec::new() };
        f.contexts_for(&pos_keys.iter().chain(&neg_keys).collect::<Vec<_>>(), st, dump.as_deref_mut())?;
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        let m = f.model.as_mut().unwrap();
        let contexts = &f.contexts;
        let find = |p: &Key| contexts.iter().find(|(k, _)| k == p).map(|(_, c)| c).unwrap();
        let pos: Vec<&ming::Context> = pos_keys.iter().map(find).collect();
        let neg: Vec<&ming::Context> = neg_keys.iter().map(find).collect();
        // the rope tables by context length
        let mut ropes: Vec<(usize, DevBuf)> = Vec::new();
        for c in pos.iter().chain(&neg) {
            if !ropes.iter().any(|(len, _)| *len == c.len) {
                ropes.push((c.len, m.dit.rope(c.len, lh / ming::PATCH, lw / ming::PATCH, st)?));
            }
        }
        let rope_of = |c: &ming::Context| &ropes.iter().find(|(len, _)| *len == c.len).unwrap().1;
        let copied0 = m.dit.blocks.copied_bytes;
        let mut model = |x: &DevBuf, out: &DevBuf, sigma: f32, side: Side, eval: usize, k: usize| -> Result<()> {
            if side.negative {
                let c = neg[side.entry];
                return m.dit.predict(x, k, lh, lw, c, rope_of(c), sigma, out, st, None);
            }
            let c = pos[side.entry];
            if eval > 0 {
                env.relieve(&mut m.dit.blocks, &m.st, k * step_need(r.width, r.height))?;
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            {
                let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                    if eval == 0 && side.entry == 0 && matches!(name, "x_embedder" | "noise_refiner" | "mods" | "layer0" | "layer15" | "layer29" | "final") {
                        let mut v = vec![0u8; bytes];
                        b.download(0, &mut v, st).unwrap();
                        probes.push((format!("dit_{name}"), v));
                    }
                };
                let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
                m.dit.predict(x, k, lh, lw, c, rope_of(c), sigma, out, st, probe_ref)?;
            }
            if let Some(dm) = dump.as_deref_mut() {
                for (name, v) in probes {
                    dm.insert(name, ("BF16".into(), vec![v.len() / 2], v));
                }
            }
            Ok(())
        };
        let neg_regions = if guided { regions(&r.negative) } else { PLAIN.to_vec() };
        let latent = run_batches(&r.sampling, &r.noise, [&regions(&r.positive), &neg_regions], together, st, &mut stats, &mut model, &mut progress)?;
        stats.streamed_gb = (m.dit.blocks.copied_bytes - copied0) as f64 / 1e9;
        eprintln!("{:.2} GB streamed over PCIe", stats.streamed_gb);
        if let Some(dm) = dump {
            dm.insert("samples".into(), ("F32".into(), vec![ming::CH, lh, lw], st::f32_bytes(&latent[..ming::CH * lh * lw]).to_vec()));
        }
        Ok((latent, stats))
    }

    /// Decode a host Ming-Image latent ([16, H/8, W/8] f32) to RGBA8 pixels.
    pub fn decode_ming(&mut self, latent: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Vec<u8>> {
        let (lh, lw) = (height / SCALE, width / SCALE);
        if latent.len() != ming::CH * lh * lw {
            bail!("latent has {} values, expected {}", latent.len(), ming::CH * lh * lw);
        }
        self.vae_decode(tiles, Passes::One, (latent, ming::CH, lh, lw), (SCALE, 4), vae::Vae::activation_bytes,
            |g, z, h, w| g.family.ming().and_then(|f| f.vae.as_ref()).context("no VAE loaded")?.1.decode(&upload(z, &g.env.st)?, h, w, &g.env.st))
    }

    /// Encode RGBA f32 [height, width, 4], 0 to 1, with the RGBA VAE into a Ming-Image latent ([16, H/8, W/8] f32). Pixels
    /// past a multiple of 8 are cropped evenly from each side, as ComfyUI's VAE does.
    pub fn encode_ming(&mut self, rgba: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Reference> {
        let (cropped, cw, ch) = crop(rgba, width, height, 4, SCALE)?;
        let t0 = Instant::now();
        let latent = self.vae_encode(tiles, Passes::One, (&cropped, 4, ch, cw), (SCALE, ming::CH), vae::Vae::activation_bytes,
            |g, px, h, w| g.family.ming().and_then(|f| f.vae.as_ref()).context("no VAE loaded")?.1.encode(px, h, w, &g.env.st))?;
        eprintln!("VAE encode {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(Reference { latent, height: ch / SCALE, width: cw / SCALE })
    }
}
