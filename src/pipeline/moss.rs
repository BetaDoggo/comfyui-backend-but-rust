//! MOSS Image: its diffusion model, its Qwen3.5 text encoder, the Flux 2 VAE and the prompts encoded through them.

use super::{regions, Side, crop, distinct, nothing_for, remember, run_batches, scale_rows, touch, upload, PLAIN};
use super::{Cond, Dump, FamilyState, Generator, Kind, Prompt, Reference, Sampling, SharedTe, SkipLayers, Stats, Step, TokenKey, CONTEXTS};
use crate::cuda::{self, DevBuf, Stream};
use crate::{ffi, flux2vae, lora, moss, moss_tard, offload, qwen35, snapref_moss, st, tokenizer};
use anyhow::{bail, Context, Result};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// MOSS Image latents are at /16 and the VAE's latent has no text budget; 300 tokens is a long prompt.
const MOSS_TEXT: usize = 300;

pub struct MossRequest {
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
    /// SnapRef Moss's pictures of a character, if any.
    pub snapref: Option<SnapRefMossRequest>,
    /// `SkipLayerGuidanceDiTSimple`: blocks the negative's evaluations leave out.
    pub skip_layers: Option<SkipLayers>,
    pub tard: moss_tard::Options,
}

/// The SnapRef Moss nodes' settings (see [`crate::snapref_moss`]).
#[derive(Clone)]
pub struct SnapRefMossRequest {
    /// Its weight file.
    pub adapter: PathBuf,
    /// Each picture's latent at model scale, encoded on its own.
    pub references: Vec<Reference>,
    /// The tokens of each picture whose keys are read, None for all.
    pub keep: Vec<Option<Vec<u32>>>,
    /// Each picture's weight against the others, above 0.
    pub weights: Vec<f32>,
    /// The read's gain, 1 as trained.
    pub strength: f32,
    /// 1 - Fidelity: above 0, the negative reads too, its result times this.
    pub uncond_share: f32,
}

/// What the cached reference keys depend on, hashed.
fn ref_key(r: &SnapRefMossRequest, int8_attn: bool, lossy: bool) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    r.adapter.hash(&mut h);
    r.keep.hash(&mut h);
    (int8_attn, lossy).hash(&mut h);
    for x in &r.references {
        (x.height, x.width).hash(&mut h);
        x.latent.iter().for_each(|v| v.to_bits().hash(&mut h));
    }
    h.finish()
}

struct Model {
    path: PathBuf,
    dit: moss::Dit,
    st: st::SafeTensors,
    lora: lora::State,
    engrams: Option<moss_tard::Table>,
}

struct EngramFile {
    path: PathBuf,
    file: st::SafeTensors,
    table: moss_tard::Table,
}

#[derive(Clone, PartialEq)]
struct MossKey {
    tokens: TokenKey,
    artists: Vec<Option<moss_tard::Prefix>>,
    prefix_scale: f32,
}

/// The text encoder, with its file and tokenizer.
pub(super) struct Te {
    pub path: PathBuf,
    pub enc: qwen35::TextEncoder,
    pub tok: tokenizer::Tokenizer,
}

#[derive(Default)]
pub(super) struct Moss {
    model: Option<Model>,
    pub(super) te: Option<Te>,
    /// Latest encoded tokens, most recent last.
    contexts: Vec<(MossKey, moss::Context)>,
    external_engrams: Option<EngramFile>,
    /// SnapRef Moss's weights, loaded by the first request that uses them.
    snapref: Option<snapref_moss::Adapter>,
    /// The references' keys and values, by [`ref_key`]: made with the model's weights as they are, LoRAs included.
    ref_kv: Option<(u64, snapref_moss::RefKv)>,
}

impl FamilyState for Moss {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        if lora::apply(lora::Arch::Moss, &m.st, "", m.dit.stores(), &mut m.lora, loras, st)? {
            m.dit.clear_mods();
            self.clear_prompts();
            self.ref_kv = None;
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, _: Option<&mut SharedTe>, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(te) = &mut self.te else { return nothing_for(loras, "text encoder") };
        if te.enc.apply_loras(loras, st)? {
            self.clear_prompts();
        }
        Ok(())
    }

    fn clear_prompts(&mut self) {
        self.contexts.clear();
    }

    fn set_int8_attention(&mut self, on: bool) {
        if let Some(m) = &mut self.model {
            if m.dit.int8_attn != on {
                m.dit.int8_attn = on;
                self.ref_kv = None;
                self.clear_prompts();
            }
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
    moss::step_activation_bytes((height / 16) * (width / 16) + MOSS_TEXT)
}

/// Peak activation memory of `images` sampled together (denoising step or VAE decode, whichever is larger).
fn moss_need(width: usize, height: usize, images: usize) -> usize {
    (images * step_need(width, height)).max(flux2vae::Vae::activation_bytes(height / 16, width / 16))
}

/// Token ids and per-token factors of a MOSS Image chunk: SwarmTextEncodeAdvanced tokenizes each
/// segment apart and puts them inside the template.
pub fn moss_tokens(t: &tokenizer::Tokenizer, segments: &[(String, f32)]) -> Result<(Vec<u32>, Vec<f32>)> {
    let (head, tail) = qwen35::TEMPLATE.split_once("{}").context("template")?;
    let mut ids = t.encode(head)?;
    let mut factors = vec![1.0; ids.len()];
    for (text, weight) in segments {
        ids.extend(t.encode(text)?);
        factors.resize(ids.len(), *weight);
    }
    ids.extend(t.encode(tail)?);
    factors.resize(ids.len(), 1.0);
    Ok((ids, factors))
}

impl Moss {
    fn set_engram_file(&mut self, path: Option<&Path>) -> Result<()> {
        if self.external_engrams.as_ref().map(|e| e.path.as_path()) != path {
            self.external_engrams = path.map(|p| -> Result<_> {
                let file = st::SafeTensors::open(p)?;
                let table = moss_tard::Table::load(&file, true)?.context("MOSS-TARD engram table")?;
                Ok(EngramFile { path: p.to_owned(), file, table })
            }).transpose()?;
            self.clear_prompts();
        }
        Ok(())
    }

    /// The cleaned text tokens and resolved artist rows together identify the cached context.
    fn key(&self, prompt: &Prompt, options: &moss_tard::Options) -> Result<MossKey> {
        let t = &self.te.as_ref().context("no text encoder loaded")?.tok;
        let table = self.external_engrams.as_ref().map(|e| &e.table)
            .or_else(|| self.model.as_ref().and_then(|m| m.engrams.as_ref()));
        let mut tokens = Vec::new();
        let mut artists = Vec::new();
        for segments in &prompt.chunks {
            let resolved = table.filter(|_| options.strength != 0.0).map(|table| table.resolve(segments, options));
            let (text, prefix) = resolved.as_ref().map_or((segments.as_slice(), None), |(text, prefix)| {
                (text.as_slice(), (!prefix.artists.is_empty()).then(|| prefix.clone()))
            });
            let (ids, mut factors) = moss_tokens(t, text)?;
            factors.iter_mut().for_each(|f| *f *= prompt.scale);
            tokens.push((ids, factors));
            artists.push(prefix);
        }
        Ok(MossKey { tokens, artists, prefix_scale: prompt.scale })
    }

    /// Move the context of `key` to the end of the cache, encoding it if needed, and keep at most `keep` contexts.
    /// `dump` sees the first chunk.
    fn context(&mut self, key: &MossKey, keep: usize, st: &Stream, mut dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(p, _)| p == key) {
            return Ok(());
        }
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        let te = &mut self.te.as_mut().context("no text encoder loaded")?.enc;
        let t0 = Instant::now();
        let table = self.external_engrams.as_ref().map(|e| (&e.table, &e.file))
            .or_else(|| m.engrams.as_ref().map(|t| (t, &m.st)));
        let prefixes = key.tokens.iter().zip(&key.artists).map(|((ids, _), artists)| {
            match (table, artists) {
                (Some((table, file)), Some(artists)) => table.vectors(file, artists, ids.len(), key.prefix_scale),
                _ => Ok((Vec::new(), Vec::new())),
            }
        }).collect::<Result<Vec<_>>>()?;
        let total = key.tokens.iter().zip(&prefixes).map(|((ids, _), (_, bias))| ids.len() + bias.len()).sum::<usize>();
        let mut key_bias = Vec::with_capacity(total);
        let hidden = DevBuf::alloc_async(total * qwen35::D * 4, st)?;
        let mut at = 0;
        for (chunk, ((ids, factors), (prefix, bias))) in key.tokens.iter().zip(&prefixes).enumerate() {
            if !prefix.is_empty() {
                hidden.upload(at * qwen35::D * 4, &st::f32_bytes(prefix), st)?;
                at += bias.len();
                key_bias.extend_from_slice(bias);
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                let mut v = vec![0u8; bytes];
                b.download(0, &mut v, st).unwrap();
                probes.push((name.to_string(), v));
            };
            let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if chunk == 0 && dump.is_some() { Some(&mut probe) } else { None };
            let h = te.encode(ids, st, probe_ref)?;
            scale_rows(&h, qwen35::D, factors, st)?;
            cuda::memcpy_d2d(ffi::off(hidden.ptr(), at * qwen35::D * 4), h.ptr(), ids.len() * qwen35::D * 4, st)?;
            at += ids.len();
            key_bias.resize(at, 0.0);
            st.sync()?;
            if let (0, Some(d)) = (chunk, dump.as_deref_mut()) {
                d.insert("ids".into(), ("I64".into(), vec![ids.len()], ids.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect()));
                for (name, v) in probes {
                    d.insert(name, ("F32".into(), vec![ids.len(), qwen35::D], v));
                }
            }
        }
        if !m.dit.int8_attn && key_bias.iter().any(|b| b.abs() > 1e-6) {
            return Err(lora::Unsupported("MOSS-TARD artist attention bias requires int8 attention".into()).into());
        }
        let ctx = m.dit.encode_context(&hidden, total, key_bias, st)?;
        st.sync()?;
        eprintln!("text: {total} tokens in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = dump {
            let mut b = vec![0u8; hidden.size()];
            hidden.download(0, &mut b, st)?;
            if ctx.key_bias.iter().any(|b| b.abs() > 1e-6) {
                d.insert("context_attention_bias".into(), ("F32".into(), vec![total], st::f32_bytes(&ctx.key_bias)));
            }
            d.insert("cond".into(), ("F32".into(), vec![total, qwen35::D], b));
            let mut b = vec![0u8; ctx.ctx.size()];
            ctx.ctx.download(0, &mut b, st)?;
            d.insert("text_embedder_out".into(), ("BF16".into(), vec![total, 3072], b));
        }
        remember(&mut self.contexts, (key.clone(), ctx), keep);
        Ok(())
    }

    /// Encode every key a run needs. They all stay cached for the run: the cache keeps at least as many as there are,
    /// and drops back to [`CONTEXTS`] on the next run that needs fewer.
    fn contexts_for(&mut self, keys: &[&MossKey], st: &Stream, mut dump: Option<&mut Dump>) -> Result<()> {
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

impl Moss {
    /// SnapRef Moss's references' keys and values, through the cache: loads the adapter first.
    fn prepare_snapref(&mut self, r: &SnapRefMossRequest, env: &super::Env) -> Result<()> {
        let st = &env.st;
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        if self.snapref.as_ref().is_none_or(|a| a.path != r.adapter) {
            self.snapref = None;
            self.ref_kv = None;
            let t0 = Instant::now();
            self.snapref = Some(snapref_moss::Adapter::load(&r.adapter, m.dit.blocks.len(), moss::H, moss::F, st)?);
            eprintln!("SnapRef Moss adapter ready in {:.1}s", t0.elapsed().as_secs_f64());
        }
        let key = ref_key(r, m.dit.int8_attn, m.dit.lossy);
        if self.ref_kv.as_ref().is_some_and(|(k, _)| *k == key) {
            return Ok(());
        }
        self.ref_kv = None;
        let t0 = Instant::now();
        let tokens: Vec<usize> = r.references.iter().map(|x| x.height * x.width).collect();
        let sizes: Vec<usize> = r.keep.iter().zip(&tokens).map(|(k, n)| k.as_ref().map_or(*n, |k| k.len())).collect();
        let most = tokens.iter().copied().max().unwrap_or(0);
        let nb = m.dit.blocks.len();
        let adapter = self.snapref.as_ref().unwrap();
        env.plan(&mut m.dit.blocks, &m.st, moss::reference_bytes(most, adapter.max_rank) + nb * sizes.iter().sum::<usize>() * moss::REF_ROW_BYTES)?;
        let kv = snapref_moss::RefKv::alloc(nb, sizes.clone(), moss::REF_ROW_BYTES)?;
        let mut row0 = 0;
        for ((x, keep), rows) in r.references.iter().zip(&r.keep).zip(&sizes) {
            m.dit.encode_reference(adapter, &x.latent, x.height, x.width, keep.as_deref(), &kv, row0, st)?;
            row0 += rows;
        }
        st.sync()?;
        eprintln!("SnapRef Moss: {} reference(s), {} keys of {} tokens in {:.0} ms", sizes.len(), kv.rows, tokens.iter().sum::<usize>(),
            t0.elapsed().as_secs_f64() * 1e3);
        self.ref_kv = Some((key, kv));
        Ok(())
    }
}

impl super::Family {
    fn moss(&mut self) -> Option<&mut Moss> {
        match self {
            super::Family::Moss(f) => Some(f),
            _ => None,
        }
    }
}

impl Generator {
    /// Whether the loaded MOSS checkpoint has its own artist engrams.
    pub fn moss_has_engrams(&mut self) -> bool {
        self.family.moss().and_then(|f| f.model.as_ref()).is_some_and(|m| m.engrams.is_some())
    }

    /// Load a MOSS Image diffusion model unless `path` is loaded.
    pub fn ensure_moss(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Moss)?;
        let env = &self.env;
        let f = self.family.moss().context("MOSS Image not entered")?;
        if f.model.as_ref().is_some_and(|m| m.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        f.ref_kv = None;
        let t0 = Instant::now();
        let mut dst = st::SafeTensors::open(path)?;
        let engrams = moss_tard::Table::load(&dst, false)?;
        if !moss::is_int8(&dst) {
            if !moss::is_bf16(&dst) {
                return Err(lora::Unsupported(format!("{}: MOSS Image blocks that are neither int8 ConvRot nor bf16",
                    path.display())).into());
            }
            if env.int8_weights {
                moss::quantize_blocks(&mut dst, &env.st)?;
            }
        }
        let globals = moss::globals_layout(&dst)?.size;
        let free = cuda::device_free()?;
        let budget = free.saturating_sub(env.reserve + globals + moss_need(env.max_width, env.max_height, 1));
        let mut dit = moss::Dit::load(&dst, budget, env.slots, env.threads, &env.st)?;
        dit.attn_variant = env.attn_variant;
        dit.int8_attn = env.int8_attn;
        dit.lossy = env.lossy;
        eprintln!("MOSS Image ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some(Model { path: path.to_path_buf(), dit, st: dst, lora: lora::State::default(), engrams });
        Ok(())
    }

    /// Load MOSS Image's Qwen3.5 text encoder unless `path` is loaded; streamed from pinned RAM,
    /// since it doesn't fit in VRAM with the blocks on most cards.
    pub fn ensure_qwen35(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Moss)?;
        let env = &self.env;
        let f = self.family.moss().context("MOSS Image not entered")?;
        // one that has written text stays this family's
        let wrote = self.te35.take().filter(|t| t.path == path);
        if f.te.as_ref().is_some_and(|t| t.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.te = wrote;
        if f.te.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        let size = qwen35::weight_bytes(&st::SafeTensors::open(path)?)?;
        let keep = env.reserve + moss_need(env.max_width, env.max_height, 1);
        let budget = if cuda::device_free()? >= size + keep { size } else { 0 };
        let enc = qwen35::TextEncoder::load(path, budget, env.threads, &env.st)?;
        f.te = Some(Te { path: path.to_path_buf(), enc, tok: tokenizer::Tokenizer::qwen35()? });
        eprintln!("text encoder ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Load the Flux 2 VAE (MOSS Image's and Ideogram 4.6's) unless `path` is loaded.
    pub fn ensure_flux2_vae(&mut self, path: &Path) -> Result<()> {
        if self.flux2_vae.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        self.flux2_vae = None;
        let t0 = Instant::now();
        self.flux2_vae = Some((path.to_path_buf(), flux2vae::Vae::load(path, &self.env.st)?));
        eprintln!("VAE ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// MOSS Image latents, sampled as ComfyUI's KSampler does.
    pub fn sample_moss(&mut self, r: &MossRequest, mut progress: impl FnMut(Step) -> bool, mut dump: Option<&mut Dump>)
        -> Result<(Vec<f32>, Stats)> {
        let env = &self.env;
        env.check_size(r.width, r.height)?;
        let (lh, lw) = (r.height / 16, r.width / 16);
        let images = r.sampling.images;
        let n = images * moss::CH * lh * lw;
        if r.noise.len() != n {
            bail!("noise has {} values, expected {n}", r.noise.len());
        }
        let f = self.family.moss().context("no diffusion model loaded")?;
        if !(0.0..=2.5).contains(&r.tard.strength) || !(0.5..=1.0).contains(&r.tard.threshold) {
            bail!("MOSS-TARD strength must be 0 to 2.5 and the fuzzy threshold must be 0.5 to 1");
        }
        f.set_engram_file(r.tard.table.as_deref())?;
        if let Some(sl) = &r.skip_layers {
            let nb = f.model.as_ref().context("no diffusion model loaded")?.dit.blocks.len();
            if let Some(b) = sl.blocks.iter().find(|b| **b >= nb) {
                bail!("skip-layer guidance: MOSS Image has blocks 0 to {}, not {b}", nb - 1);
            }
        }
        // SnapRef Moss: the references' keys first, then the read's activations beside each image's
        let mut snap_need = 0;
        if let Some(sr) = &r.snapref {
            let n = sr.references.len();
            if n == 0 || n > snapref_moss::MAX_REFERENCES || sr.keep.len() != n || sr.weights.len() != n {
                bail!("SnapRef Moss needs 1 to {} pictures, each with its kept tokens and a weight", snapref_moss::MAX_REFERENCES);
            }
            if sr.weights.iter().any(|w| !(*w > 0.0 && w.is_finite())) || !sr.strength.is_finite() || !(0.0..=1.0).contains(&sr.uncond_share) {
                bail!("SnapRef Moss: weights above 0, a finite strength and a fidelity from 0 to 1");
            }
            f.prepare_snapref(sr, env)?;
            let (Some(ad), Some((_, kv))) = (&f.snapref, &f.ref_kv) else { bail!("SnapRef Moss's references weren't encoded") };
            snap_need = moss::read_bytes(1, lh * lw, kv.rows, snapref_moss::groups(&kv.sizes, &sr.weights).len(), ad.max_rank);
            if let Some(d) = dump.as_deref_mut() {
                // the first reference's latent as ref_latent, the others' as ref_latent_<i>
                for (i, x) in sr.references.iter().enumerate() {
                    let name = if i == 0 { "ref_latent".to_string() } else { format!("ref_latent_{i}") };
                    d.insert(name, ("F32".into(), vec![moss::CH, x.height, x.width], st::f32_bytes(&x.latent)));
                }
                for (i, k) in sr.keep.iter().enumerate() {
                    if let Some(k) = k {
                        let name = if i == 0 { "ref_keep".to_string() } else { format!("ref_keep_{i}") };
                        d.insert(name, ("I64".into(), vec![k.len()], k.iter().flat_map(|v| (*v as i64).to_le_bytes()).collect()));
                    }
                }
                let last = kv.kv.size() / (kv.rows * kv.row_bytes).max(1) - 1;
                let some = [0, 10, 20, 30].into_iter().filter(|b| *b < last).map(|b| (format!("ref_kv_block{b}"), b));
                for (name, b) in some.chain([("ref_kv_last".to_string(), last)]) {
                    let mut bytes = vec![0u8; kv.rows * kv.row_bytes];
                    kv.kv.download(b * kv.rows * kv.row_bytes, &mut bytes, &env.st)?;
                    d.insert(name, ("BF16".into(), vec![kv.rows, 2, moss::F], bytes));
                }
            }
        }
        let st = &env.st;
        let mut stats = Stats::default();
        let t0 = Instant::now();
        let guided = r.sampling.uses_negative();
        if r.positive.is_empty() || (guided && r.negative.is_empty()) {
            bail!("a prompt without conditioning entries");
        }
        let pos_keys = r.positive.iter().map(|c| f.key(&c.prompt, &r.tard)).collect::<Result<Vec<_>>>()?;
        let neg_keys = if guided { r.negative.iter().map(|c| f.key(&c.prompt, &r.tard)).collect::<Result<Vec<_>>>()? } else { Vec::new() };
        let text_rows = pos_keys.iter().chain(&neg_keys).map(|key| {
            key.tokens.iter().zip(&key.artists).map(|((ids, _), artists)| {
                ids.len() + artists.as_ref().map_or(0, moss_tard::Prefix::rows)
            }).sum::<usize>()
        }).max().unwrap_or(0).max(MOSS_TEXT);
        let step_bytes = moss::step_activation_bytes(lh * lw + text_rows);
        let together = {
            let m = f.model.as_mut().context("no diffusion model loaded")?;
            let together = env.batch_fit(&m.dit.blocks, images, 0, step_bytes + snap_need)?;
            let activation = (together * step_bytes).max(flux2vae::Vae::activation_bytes(lh, lw));
            env.plan(&mut m.dit.blocks, &m.st, activation + together * snap_need)?;
            together
        };
        f.contexts_for(&pos_keys.iter().chain(&neg_keys).collect::<Vec<_>>(), st, dump.as_deref_mut())?;
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        let m = f.model.as_mut().unwrap();
        let contexts = &f.contexts;
        // SnapRef Moss: the positive reads; the negative too, at its share, when Fidelity is below 1
        let snap = match (&r.snapref, &f.snapref, &f.ref_kv) {
            (Some(sr), Some(ad), Some((_, kv))) => {
                let gains = DevBuf::alloc(ad.lam.len() * 4)?;
                gains.upload(0, &st::f32_bytes(&ad.gains(sr.strength)), st)?;
                Some((ad, kv, gains, snapref_moss::groups(&kv.sizes, &sr.weights), sr.uncond_share))
            }
            _ => None,
        };
        let read_pos = snap.as_ref().map(|(ad, kv, gains, groups, _)| moss::Read { adapter: ad, kv, gains, groups, share: 1.0 });
        let read_neg = snap.as_ref().filter(|s| s.4 > 0.0).map(|(ad, kv, gains, groups, share)| moss::Read { adapter: ad, kv, gains, groups,
            share: *share });
        let find = |p: &MossKey| contexts.iter().find(|(k, _)| k == p).map(|(_, c)| c).unwrap();
        let pos: Vec<&moss::Context> = pos_keys.iter().map(find).collect();
        let neg: Vec<&moss::Context> = neg_keys.iter().map(find).collect();
        // the rope tables by text length
        let mut ropes: Vec<(usize, DevBuf)> = Vec::new();
        for c in pos.iter().chain(&neg) {
            if !ropes.iter().any(|(len, _)| *len == c.len) {
                ropes.push((c.len, m.dit.rope(lh, lw, c.len, st)?));
            }
        }
        let rope_of = |c: &moss::Context| &ropes.iter().find(|(len, _)| *len == c.len).unwrap().1;
        let pos_bias = pos.iter().map(|c| moss::upload_key_bias(lh * lw, &c.key_bias, st)).collect::<Result<Vec<_>>>()?;
        let neg_bias = neg.iter().map(|c| moss::upload_key_bias(lh * lw, &c.key_bias, st)).collect::<Result<Vec<_>>>()?;
        let copied0 = m.dit.blocks.copied_bytes;
        let mut model = |x: &DevBuf, out: &DevBuf, sigma: f32, side: Side, eval: usize, k: usize| -> Result<()> {
            if side.negative {
                let c = neg[side.entry];
                let skip = r.skip_layers.as_ref().filter(|s| s.applies(sigma)).map_or(&[][..], |s| &s.blocks[..]);
                return m.dit.predict(x, k, lh, lw, c, rope_of(c), sigma, out, read_neg.as_ref(), skip, neg_bias[side.entry].as_ref(), st, None);
            }
            let c = pos[side.entry];
            if eval > 0 {
                env.relieve(&mut m.dit.blocks, &m.st, k * step_bytes)?;
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            {
                let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                    if eval == 0 && side.entry == 0 && matches!(name, "video_embedder_out" | "block0" | "block1" | "block41" | "final_tokens") {
                        let mut v = vec![0u8; bytes];
                        b.download(0, &mut v, st).unwrap();
                        probes.push((name.to_string(), v));
                    }
                };
                let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
                m.dit.predict(x, k, lh, lw, c, rope_of(c), sigma, out, read_pos.as_ref(), &[], pos_bias[side.entry].as_ref(), st, probe_ref)?;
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
            dm.insert("samples".into(), ("F32".into(), vec![moss::CH, lh, lw], st::f32_bytes(&latent).to_vec()));
        }
        Ok((latent, stats))
    }

    /// Decode a host MOSS Image latent ([128, H/16, W/16] f32) to RGB8 pixels.
    pub fn decode_moss(&mut self, latent: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
        let (lh, lw) = (height / 16, width / 16);
        if latent.len() != moss::CH * lh * lw {
            bail!("latent has {} values, expected {}", latent.len(), moss::CH * lh * lw);
        }
        self.make_room(flux2vae::Vae::activation_bytes(lh, lw))?;
        let st = &self.env.st;
        let vae = &self.flux2_vae.as_ref().context("no VAE loaded")?.1;
        vae.decode(&upload(latent, st)?, lh, lw, st)
    }

    /// Encode RGB f32 [height, width, 3], 0 to 1, with the Flux 2 VAE into a MOSS Image latent
    /// ([128, H/16, W/16] f32). Pixels past a multiple of 16 are cropped evenly from each side, as ComfyUI's VAE does.
    /// SnapRef Moss: one picture fitted, its foreground found ([`snapref_moss::prepare`], with isnetis as the matte)
    /// and VAE-encoded. `px` is 8-bit RGB, transparent pixels already painted white; `alpha` its transparency.
    pub fn snapref_moss_picture(&mut self, px: &[u8], width: usize, height: usize, alpha: Option<&[u8]>,
        background: snapref_moss::Background, matte: &mut crate::isnetis::Matte) -> Result<(Reference, snapref_moss::Prepared)> {
        if alpha.is_none() && background != snapref_moss::Background::Keep {
            self.make_room(crate::isnetis::PEAK_BYTES)?;
        }
        let st = &self.env.st;
        let pic = snapref_moss::prepare(px, width, height, alpha, background, &mut |p, w, h| matte.mask(p, w, h, st))?;
        let rgb: Vec<f32> = pic.rgb.iter().map(|v| *v as f32 / 255.0).collect();
        Ok((self.encode_moss(&rgb, pic.width, pic.height)?, pic))
    }

    pub fn encode_moss(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Reference> {
        let (cropped, cw, ch) = crop(rgb, width, height, 3, 16)?;
        self.make_room(flux2vae::Vae::activation_bytes(ch / 16, cw / 16))?;
        let st = &self.env.st;
        let vae = &self.flux2_vae.as_ref().context("no VAE loaded")?.1;
        let t0 = Instant::now();
        let latent = vae.encode(&cropped, ch, cw, st)?;
        eprintln!("VAE encode {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(Reference { latent, height: ch / 16, width: cw / 16 })
    }
}
