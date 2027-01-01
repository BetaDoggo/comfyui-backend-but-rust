//! Ideogram 4.6: its diffusion model and the prompts encoded through it. The text encoder is the generator's (the 8B
//! Qwen3-VL, shared with Krea 2 and Qwen Image 2.1), and the VAE the generator's Flux 2 one, shared with MOSS Image.

use super::{nothing_for, regions, remember, run_batches, scale_rows, shared_te_loras, touch, PLAIN};
use super::{Cond, Dump, Env, FamilyState, Generator, Kind, Prompt, Reference, Sampling, SharedTe, Side, Stats, Step, CONTEXTS};
use crate::cuda::{DevBuf, Stream};
use crate::vision::{self, PromptImage};
use crate::{cuda, formats, ideogram, lora, offload, st};
use crate::tiled::Tiles;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Text rows budgeted when planning before the prompts are known: the model's captions are long JSON.
const IDEOGRAM_TEXT: usize = 1024;

pub struct IdeogramRequest {
    /// The positive conditioning entries, mixed as ComfyUI's `calc_cond_batch` mixes them.
    pub positive: Vec<Cond>,
    /// Only encoded when the sampling uses it.
    pub negative: Vec<Cond>,
    pub width: usize,
    pub height: usize,
    /// Its `images` are sampled together.
    pub sampling: Sampling,
    /// The images' noise, one after another.
    pub noise: Vec<f32>,
    /// Each entry's reference latents (`ReferenceLatent`) at model scale, the first the image being edited: one list per
    /// entry of `positive`, then one per entry of `negative`.
    pub references: [Vec<Vec<Reference>>; 2],
    /// Each entry's pictures for the text encoder's vision tower, in front of its prompt as ComfyUI's Qwen3-VL template
    /// puts them (SwarmUI's prompt images); empty lists, or none at all, for none.
    pub pictures: [Vec<Vec<PromptImage>>; 2],
}

struct Model {
    path: PathBuf,
    dit: ideogram::Dit,
    st: st::SafeTensors,
    lora: ideogram::LoraState,
}

/// A prompt as the text encoder saw it: its tokens, its pictures and `ConditioningMultiply`'s factor.
#[derive(Clone, PartialEq)]
struct Key {
    ids: Vec<u32>,
    images: Vec<PromptImage>,
    scale: u32,
}

#[derive(Default)]
pub(super) struct Ideogram {
    model: Option<Model>,
    /// Latest encoded prompts, most recent last.
    contexts: Vec<(Key, ideogram::Context)>,
}

impl FamilyState for Ideogram {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        if m.dit.apply_loras(&m.st, &mut m.lora, loras, st)? {
            // the prompts have been through the model's projection
            self.clear_prompts();
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, shared: Option<&mut SharedTe>, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        if shared_te_loras(shared, loras, st)? {
            self.clear_prompts();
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

/// One image's activations in a step with `prefix` rows before it.
fn step_need(width: usize, height: usize, prefix: usize) -> usize {
    ideogram::step_activation_bytes((height / 16) * (width / 16) + prefix.max(IDEOGRAM_TEXT))
}

/// Peak activation memory of `images` sampled together: their step, a prompt's encoding, or the VAE.
fn ideogram_need(width: usize, height: usize, prefix: usize, images: usize) -> usize {
    (images * step_need(width, height, prefix)).max(crate::flux2vae::Vae::activation_bytes(height / 16, width / 16))
        .max(ideogram::context_bytes(prefix.max(IDEOGRAM_TEXT)))
}

/// The text of a prompt. Ideogram's tokenizer takes no weights and its context norm would cancel them, and `<break>`'s
/// joined chunks would each carry a template.
fn prompt_text(p: &Prompt) -> Result<String> {
    let segments = match p.chunks.as_slice() {
        [segments] => segments,
        _ => return Err(lora::Unsupported("<break> on Ideogram 4.6".into()).into()),
    };
    if segments.iter().any(|(_, w)| *w != 1.0) {
        return Err(lora::Unsupported("prompt weights on Ideogram 4.6 (its context norm cancels them)".into()).into());
    }
    Ok(segments.iter().map(|(t, _)| t.as_str()).collect())
}

fn same_references(a: &[Reference], b: &[Reference]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.height == b.height && a.width == b.width && a.latent == b.latent)
}

impl Ideogram {
    /// The key of `prompt` with `images`, its tokens through `te`'s tokenizer.
    fn key(te: &SharedTe, prompt: &Prompt, images: &[PromptImage]) -> Result<Key> {
        let ids = ideogram::tokens(te.enc.tokenizer(), &prompt_text(prompt)?, images.len())?;
        Ok(Key { ids, images: images.to_vec(), scale: prompt.scale.to_bits() })
    }

    /// Move the context of `key` to the end of the cache, encoding it if needed, and keep at most `keep` contexts.
    fn context(&mut self, te: &mut SharedTe, env: &Env, key: &Key, keep: usize, mut dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(k, _)| k == key) {
            return Ok(());
        }
        ideogram::check_encoder(te.enc.spec.d)?;
        if !te.enc.spec.is_vl() {
            bail!("this text encoder is a Qwen3 8B, not the Qwen3-VL 8B Ideogram 4.6 needs");
        }
        let st = &env.st;
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        let embeds = te.vision_embeds(&key.images, env, dump.as_deref_mut())?;
        let pictures: Vec<&vision::Embeds> = embeds.iter().map(|e| &**e).collect();
        let t0 = Instant::now();
        let (taps, len) = te.enc.encode_ideogram(&key.ids, &pictures, st)?;
        let width = ideogram::TE_TAPS * ideogram::TE_D;
        let scale = f32::from_bits(key.scale);
        scale_rows(&taps, width, &vec![scale; len], st)?;
        let ctx = m.dit.encode_context(&taps, len, st)?;
        st.sync()?;
        eprintln!("text: {len} tokens ({} pictures) in {:.0} ms", key.images.len(), t0.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = dump {
            d.insert("ids".into(), ("I64".into(), vec![key.ids.len()], key.ids.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect()));
            let mut b = vec![0u8; len * width * 4];
            taps.download(0, &mut b, st)?;
            d.insert("cond".into(), ("F32".into(), vec![ideogram::TE_TAPS, len, ideogram::TE_D], tap_major_to_comfy(&b, len)));
            let mut b = vec![0u8; len * ideogram::F * 2];
            ctx.ctx.download(0, &mut b, st)?;
            d.insert("context".into(), ("BF16".into(), vec![len, ideogram::F], b));
        }
        remember(&mut self.contexts, (key.clone(), ctx), keep);
        Ok(())
    }
}

/// The encoder's taps (f32 [len][13][4096] bytes) as [13][len][4096], how ComfyUI's encoder stacks them before its
/// permute.
fn tap_major_to_comfy(b: &[u8], len: usize) -> Vec<u8> {
    let row = ideogram::TE_D * 4;
    let mut out = vec![0u8; b.len()];
    for t in 0..ideogram::TE_TAPS {
        for i in 0..len {
            out[(t * len + i) * row..][..row].copy_from_slice(&b[(i * ideogram::TE_TAPS + t) * row..][..row]);
        }
    }
    out
}

impl super::Family {
    fn ideogram(&mut self) -> Option<&mut Ideogram> {
        match self {
            super::Family::Ideogram(f) => Some(f),
            _ => None,
        }
    }
}

impl Generator {
    /// Load an Ideogram 4.6 diffusion model unless `path` is loaded. Its text encoder is [`Generator::ensure_te`]'s (the
    /// 8B Qwen3-VL), its VAE [`Generator::ensure_flux2_vae`]'s.
    pub fn ensure_ideogram(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Ideogram)?;
        let env = &self.env;
        let f = self.family.ideogram().context("Ideogram not entered")?;
        if f.model.as_ref().is_some_and(|m| m.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        let t0 = Instant::now();
        let mut dst = st::SafeTensors::open(path)?;
        if !ideogram::is_46(|k| dst.has(k)) {
            return Err(lora::Unsupported(format!("{}: Ideogram 4.0 (only 4.6 runs here)", path.display())).into());
        }
        formats::at(path, ideogram::prepare(&mut dst, &env.st))?;
        let globals = ideogram::globals_layout(&dst)?.size;
        let free = cuda::device_free()?;
        let budget = free.saturating_sub(env.reserve + globals + ideogram_need(env.max_width, env.max_height, 0, 1));
        let mut dit = ideogram::Dit::load(&dst, budget, env.slots, env.threads, &env.st)?;
        dit.attn_variant = env.attn_variant;
        dit.int8_attn = env.int8_attn;
        dit.override_attn = env.override_attn;
        let marks = dit.int8_marks();
        eprintln!("Ideogram 4.6 ready in {:.1}s; {} of {} blocks marked for int8 attention", t0.elapsed().as_secs_f64(),
            marks.iter().filter(|m| **m).count(), marks.len());
        f.model = Some(Model { path: path.to_path_buf(), dit, st: dst, lora: ideogram::LoraState::default() });
        Ok(())
    }

    /// Ideogram 4.6 latents, sampled as ComfyUI's KSampler does.
    pub fn sample_ideogram(&mut self, r: &IdeogramRequest, mut progress: impl FnMut(Step) -> bool, mut dump: Option<&mut Dump>)
        -> Result<(Vec<f32>, Stats)> {
        let env = &self.env;
        env.check_size(r.width, r.height)?;
        let (lh, lw) = (r.height / 16, r.width / 16);
        let images = r.sampling.images;
        let n = images * ideogram::CH * lh * lw;
        if r.noise.len() != n {
            bail!("noise has {} values, expected {n}", r.noise.len());
        }
        let sides: [&[Cond]; 2] = [&r.positive, &r.negative];
        for (s, conds) in sides.iter().enumerate() {
            if r.references[s].len() != conds.len() {
                bail!("{} conditioning entries with {} lists of reference latents", conds.len(), r.references[s].len());
            }
            if !r.pictures[s].is_empty() && r.pictures[s].len() != conds.len() {
                bail!("{} conditioning entries with {} lists of pictures", conds.len(), r.pictures[s].len());
            }
        }
        let f = self.family.ideogram().context("no diffusion model loaded")?;
        let te = self.te.as_mut().context("no text encoder loaded")?;
        let guided = r.sampling.uses_negative();
        let used = if guided { 2 } else { 1 };
        if r.positive.is_empty() || (guided && r.negative.is_empty()) {
            bail!("a prompt without conditioning entries");
        }
        let mut stats = Stats::default();
        let t0 = Instant::now();
        let mut keys: [Vec<Key>; 2] = Default::default();
        for s in 0..used {
            keys[s] = sides[s].iter().enumerate()
                .map(|(i, c)| Ideogram::key(te, &c.prompt, r.pictures[s].get(i).map_or(&[][..], |p| &p[..])))
                .collect::<Result<_>>()?;
        }
        let all: Vec<&Key> = keys.iter().flatten().collect();
        let keep = CONTEXTS.max(super::distinct(&all));
        while f.contexts.len() > keep {
            f.contexts.remove(0);
        }
        for (i, k) in all.iter().enumerate() {
            f.context(te, env, k, keep, if i == 0 { dump.as_deref_mut() } else { None })?;
        }
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        // one sequence per context and reference list
        let mut unique: Vec<(&Key, &[Reference])> = Vec::new();
        let mut which: [Vec<usize>; 2] = Default::default();
        for s in 0..used {
            for (i, key) in keys[s].iter().enumerate() {
                let refs = &r.references[s][i][..];
                let at = unique.iter().position(|&(k, rs)| k == key && same_references(rs, refs));
                which[s].push(at.unwrap_or_else(|| {
                    unique.push((key, refs));
                    unique.len() - 1
                }));
            }
        }
        let m = f.model.as_mut().context("no diffusion model loaded")?;
        let st = &env.st;
        let find = |k: &Key| f.contexts.iter().find(|(c, _)| c == k).map(|(_, c)| c).unwrap();
        // with references the text stops before the assistant turn, as the reference continues the user's
        let mut seqs = Vec::with_capacity(unique.len());
        let mut prefix = 0;
        for &(key, refs) in &unique {
            let c = find(key);
            for x in refs {
                if x.latent.len() != ideogram::CH * x.height * x.width {
                    bail!("a reference latent of {} values for {}x{}x{}", x.latent.len(), ideogram::CH, x.height, x.width);
                }
            }
            let text = if refs.is_empty() { c.len } else { c.len.checked_sub(ideogram::ASSISTANT_PROMPT_TOKENS).context("a prompt shorter than its template")? };
            let embedded = if refs.is_empty() {
                None
            } else {
                let list: Vec<(&[f32], usize, usize)> = refs.iter().map(|x| (&x.latent[..], x.height, x.width)).collect();
                Some(m.dit.encode_refs(&list, st)?)
            };
            let grids = embedded.as_ref().map_or(Vec::new(), |e| e.grids.clone());
            let rope = m.dit.rope(text, &grids, lh, lw, st)?;
            prefix = prefix.max(text + embedded.as_ref().map_or(0, |e| e.rows));
            seqs.push((c, text, embedded, rope));
        }
        if let (Some(d), Some((_, text, Some(e), _))) = (dump.as_deref_mut(), seqs.first()) {
            let mut b = vec![0u8; e.rows * ideogram::F * 2];
            e.emb.download(0, &mut b, st)?;
            d.insert("ref_rows".into(), ("BF16".into(), vec![e.rows, ideogram::F], b));
            d.insert("text_rows".into(), ("I64".into(), vec![1], (*text as i64).to_le_bytes().to_vec()));
        }
        let together = env.batch_fit(&m.dit.blocks, images, 0, step_need(r.width, r.height, prefix))?;
        env.plan(&mut m.dit.blocks, &m.st, ideogram_need(r.width, r.height, prefix, together))?;

        let copied0 = m.dit.blocks.copied_bytes;
        let mut model = |x: &DevBuf, out: &DevBuf, sigma: f32, side: Side, eval: usize, k: usize| -> Result<()> {
            let Some(&u) = which[side.negative as usize].get(side.entry) else {
                bail!("no prompt encoded for entry {} of the {} side", side.entry, if side.negative { "negative" } else { "positive" });
            };
            let (c, text, refs, rope) = &seqs[u];
            if side.negative {
                return m.dit.predict(x, k, lh, lw, c, *text, refs.as_ref(), rope, sigma, out, st, None);
            }
            if eval > 0 {
                env.relieve(&mut m.dit.blocks, &m.st, k * step_need(r.width, r.height, prefix))?;
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            {
                let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                    if eval == 0 && side.entry == 0 && matches!(name, "input" | "layer0" | "layer1" | "layer33" | "final") {
                        let mut v = vec![0u8; bytes];
                        b.download(0, &mut v, st).unwrap();
                        probes.push((name.to_string(), v));
                    }
                };
                let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
                m.dit.predict(x, k, lh, lw, c, *text, refs.as_ref(), rope, sigma, out, st, probe_ref)?;
            }
            if let Some(dm) = dump.as_deref_mut() {
                for (name, v) in probes {
                    dm.insert(name, ("BF16".into(), vec![v.len() / 2], v));
                }
            }
            Ok(())
        };
        let negative = if guided { regions(&r.negative) } else { PLAIN.to_vec() };
        // an empty latent is zeros at the VAE's scale, which `process_in` moves to the shift
        let empty;
        let sampling = match &r.sampling.latent {
            Some(_) => &r.sampling,
            None => {
                let mut zeros = vec![0f32; n];
                ideogram::latent_in(&mut zeros, lh * lw);
                empty = Sampling { latent: Some(zeros), ..r.sampling.clone() };
                &empty
            }
        };
        let latent = run_batches(sampling, &r.noise, [&regions(&r.positive)[..], &negative[..]], together, st, &mut stats, &mut model, &mut progress)?;
        stats.streamed_gb = (m.dit.blocks.copied_bytes - copied0) as f64 / 1e9;
        eprintln!("{:.2} GB streamed over PCIe", stats.streamed_gb);
        if let Some(dm) = dump {
            dm.insert("samples".into(), ("F32".into(), vec![ideogram::CH, lh, lw], st::f32_bytes(&latent).to_vec()));
        }
        Ok((latent, stats))
    }

    /// Decode a host Ideogram 4.6 latent ([128, H/16, W/16] f32, model scale) to RGB8 pixels with the Flux 2 VAE.
    pub fn decode_ideogram(&mut self, latent: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Vec<u8>> {
        let (lh, lw) = (height / 16, width / 16);
        if latent.len() != ideogram::CH * lh * lw {
            bail!("latent has {} values, expected {}", latent.len(), ideogram::CH * lh * lw);
        }
        let mut v = latent.to_vec();
        ideogram::latent_out(&mut v, lh * lw);
        self.decode_moss(&v, width, height, tiles)
    }

    /// VAE-encode RGB f32 [height, width, 3], 0 to 1, into an Ideogram 4.6 latent at model scale. Pixels past a multiple
    /// of 16 are cropped evenly from each side, as ComfyUI's VAE does.
    pub fn encode_ideogram(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Reference> {
        let mut r = self.encode_moss(rgb, width, height, None)?;
        ideogram::latent_in(&mut r.latent, r.height * r.width);
        Ok(r)
    }
}
