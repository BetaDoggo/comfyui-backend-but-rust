//! Qwen-Image and Qwen-Image-Edit: the diffusion model, its Qwen2.5-VL text encoder, and the prompts encoded through it.
//! The VAE is the generator's 16-channel one, Krea 2's and Anima's.

use super::krea::{chunk_weights, ChunkWeights};
use super::{distinct, nothing_for, regions, remember, run_batches, scale_rows, touch, PLAIN};
use super::{Cond, Dump, Env, FamilyState, Generator, Kind, Prompt, Reference, Sampling, SharedTe, Side, Stats, Step, CONTEXTS};
use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::qwen25vl::{self, Embeds, Encoder};
use crate::qwenimage::{self, RefMethod};
use crate::tokenizer::{self, Tokenizer};
use crate::vision::PromptImage;
use crate::{families, formats, latent_ops, lora, offload, st, te};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Pictures whose tokens stay cached: three, in two sizes.
const PICTURES: usize = 6;

const EDIT_SYSTEM: &str = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n";
const USER: &str = "<|im_start|>user\n";
const TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// The turns ComfyUI puts a prompt in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QwenTemplate {
    /// Text to image's, or with a picture the first Edit model's (`TextEncodeQwenImageEdit`)
    #[default]
    Plain,
    /// Edit 2509's and 2511's, which numbers its pictures (`TextEncodeQwenImageEditPlus`)
    EditPlus,
}

/// A picture for the text encoder and the number [`QwenTemplate::EditPlus`] gives it.
#[derive(Clone, PartialEq)]
pub struct QwenPicture {
    pub number: usize,
    pub image: PromptImage,
}

/// One conditioning entry and what its nodes gave it.
#[derive(Clone)]
pub struct QwenImageEntry {
    pub cond: Cond,
    pub template: QwenTemplate,
    /// Pictures the text encoder sees before the prompt, as they are: see [`picture`] for the edit nodes' sizes.
    pub pictures: Vec<QwenPicture>,
    /// Reference latents at model scale, see [`Generator::encode_image`].
    pub references: Vec<Reference>,
    /// `FluxKontextMultiReferenceLatentMethod`; the model's own without.
    pub method: Option<RefMethod>,
}

impl QwenImageEntry {
    pub fn plain(prompt: Prompt) -> Self {
        QwenImageEntry { cond: Cond::plain(prompt), template: QwenTemplate::Plain, pictures: Vec::new(), references: Vec::new(), method: None }
    }

    fn key(&self) -> Key {
        Key { prompt: self.cond.prompt.clone(), template: self.template, pictures: self.pictures.clone() }
    }
}

pub struct QwenImageRequest {
    /// The positive conditioning entries, mixed as ComfyUI's `calc_cond_batch` mixes them.
    pub positive: Vec<QwenImageEntry>,
    /// Only encoded when the sampling uses it.
    pub negative: Vec<QwenImageEntry>,
    pub width: usize,
    pub height: usize,
    /// Its `images` are sampled together.
    pub sampling: Sampling,
    /// The images' noise, one after another.
    pub noise: Vec<f32>,
}

/// `img` at about `side` x `side` pixels, its sides multiples of `multiple`, as the edit nodes resize their pictures: 384
/// and 1 for [`QwenTemplate::EditPlus`]'s text encoder, 1024 and 8 for its reference latents.
pub fn picture(img: &PromptImage, side: usize, multiple: usize) -> Result<PromptImage> {
    let (w, h) = (img.width, img.height);
    ensure!(w > 0 && h > 0 && img.rgb.len() == w * h * 3, "a {w}x{h} picture of {} values", img.rgb.len());
    let by = ((side * side) as f64 / (w * h) as f64).sqrt();
    let to = |n: usize| (n as f64 * by / multiple as f64).round_ties_even() as usize * multiple;
    let (ow, oh) = (to(w), to(h));
    ensure!(ow > 0 && oh > 0, "a {w}x{h} picture is too narrow to edit");
    let planes: Vec<f32> = (0..3).flat_map(|c| img.rgb.iter().skip(c).step_by(3).copied()).collect();
    let out = latent_ops::interpolate(&planes, [1, 3, h, w], oh, ow, "area")?;
    let n = ow * oh;
    Ok(PromptImage { width: ow, height: oh, rgb: (0..n).flat_map(|i| [out[i], out[n + i], out[2 * n + i]]).collect() })
}

struct Model {
    path: PathBuf,
    dit: qwenimage::Dit,
    st: Arc<st::SafeTensors>,
    lora: lora::State,
}

/// A prompt as the text encoder sees it.
#[derive(Clone, PartialEq)]
struct Key {
    prompt: Prompt,
    template: QwenTemplate,
    pictures: Vec<QwenPicture>,
}

struct Te {
    path: PathBuf,
    enc: Encoder,
    tok: Tokenizer,
    /// Latest pictures, most recent last.
    seen: Vec<(PromptImage, Arc<Embeds>)>,
}

#[derive(Default)]
pub(super) struct QwenImage {
    model: Option<Model>,
    te: Option<Te>,
    /// Latest encoded prompts, most recent last.
    contexts: Vec<(Key, qwenimage::Context)>,
}

impl FamilyState for QwenImage {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        if lora::apply(lora::Arch::QwenImage, &m.st, "", m.dit.stores(), &mut m.lora, loras, st)? {
            m.dit.clear_mods();
            // the prompts have been through the model's own layers
            self.clear_prompts();
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, _: Option<&mut SharedTe>, loras: &[lora::Lora], _: &Stream) -> Result<()> {
        if self.te.is_none() {
            return nothing_for(loras, "text encoder");
        }
        // a loader gives the file to both models, and one for the diffusion model alone has nothing for this one
        for l in loras {
            if lora::names_text_encoder(&l.path)? {
                return Err(lora::Unsupported(format!("LoRAs on Qwen-Image's text encoder ({})", lora::file_label(&l.path))).into());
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
        self.model.as_mut().map(|m| (&mut m.dit.blocks, &*m.st))
    }

    fn idle(&mut self) -> Result<()> {
        if let Some(m) = &mut self.model {
            m.dit.blocks.set_resident(0, 1, &m.st)?;
        }
        Ok(())
    }
}

/// `text` as ComfyUI's tokenizers without weights read it.
fn literal(text: &str) -> Result<String> {
    if tokenizer::names_embedding(text) {
        return Err(lora::Unsupported("textual inversion embeddings in prompts".into()).into());
    }
    Ok(tokenizer::unescape(text))
}

/// What comes before the prompt, and after it. `numbers` are its pictures'.
fn shell(template: QwenTemplate, numbers: &[usize]) -> (String, &'static str) {
    let head = match template {
        QwenTemplate::Plain if numbers.is_empty() => te::TEMPLATE.split_once("{}").unwrap().0.to_string(),
        // its template has one picture, and ComfyUI gives it one
        QwenTemplate::Plain => format!("{EDIT_SYSTEM}{USER}{}", te::VISION_BLOCK),
        QwenTemplate::EditPlus => numbers.iter().fold(format!("{EDIT_SYSTEM}{USER}"), |s, n| s + &format!("Picture {n}: {}", te::VISION_BLOCK)),
    };
    (head, TAIL)
}

/// A chunk's tokens and their weights. With `leaves`, as SwarmTextEncodeAdvanced builds them: each segment tokenized apart, in
/// the template of an empty prompt.
fn prompt_tokens(tok: &Tokenizer, template: QwenTemplate, numbers: &[usize], segments: &[(String, f32)], leaves: bool) -> Result<(Vec<u32>, Vec<f32>)> {
    let (head, tail) = shell(template, numbers);
    if !leaves {
        if segments.iter().any(|(_, w)| *w != 1.0) {
            bail!("prompt weights on a prompt tokenized as one text");
        }
        let text = literal(&segments.iter().map(|(t, _)| t.as_str()).collect::<String>())?;
        // a prompt that has its own turns is taken as it is, but one that the numbered pictures come before doesn't start with them
        let own = ["<|im_start|>", "<|start_header_id|>"].iter().any(|t| text.starts_with(t)) && (template == QwenTemplate::Plain || numbers.is_empty());
        let ids = tok.encode(&if own { text } else { head + &text + tail })?;
        let weights = vec![1.0; ids.len()];
        return Ok((ids, weights));
    }
    let mut ids = tok.encode(&head)?;
    let mut weights = vec![1.0; ids.len()];
    for (text, weight) in segments {
        ids.extend(tok.encode(&literal(text)?)?.into_iter().filter(|&t| t != tokenizer::QWEN_PAD));
        weights.resize(ids.len(), *weight);
    }
    ids.extend(tok.encode(tail)?);
    weights.resize(ids.len(), 1.0);
    Ok((ids, weights))
}

impl Te {
    /// The tokens of `img`, through the cache.
    fn see(&mut self, img: &PromptImage, st: &Stream) -> Result<Arc<Embeds>> {
        if !touch(&mut self.seen, |(k, _)| k == img) {
            let t0 = Instant::now();
            let e = Arc::new(self.enc.see(img, st)?);
            eprintln!("vision: {}x{}, {} tokens in {:.0} ms", img.width, img.height, e.tokens, t0.elapsed().as_secs_f64() * 1e3);
            remember(&mut self.seen, (img.clone(), e), PICTURES);
        }
        Ok(self.seen.last().unwrap().1.clone())
    }

    /// The chunks of `key`, encoded apart and joined: f32 [rows, 3584].
    fn encode(&mut self, key: &Key, st: &Stream, mut dump: Option<&mut Dump>) -> Result<(DevBuf, usize)> {
        ensure!(!key.prompt.chunks.is_empty(), "a prompt without chunks");
        if key.template == QwenTemplate::Plain && key.pictures.len() > 1 {
            return Err(lora::Unsupported("more than one picture in Qwen-Image-Edit's first prompt template".into()).into());
        }
        let embeds = key.pictures.iter().map(|p| self.see(&p.image, st)).collect::<Result<Vec<_>>>()?;
        let embeds: Vec<&Embeds> = embeds.iter().map(|e| &**e).collect();
        let numbers: Vec<usize> = key.pictures.iter().map(|p| p.number).collect();
        let mut parts = Vec::new();
        for (i, segments) in key.prompt.chunks.iter().enumerate() {
            let (ids, weights) = prompt_tokens(&self.tok, key.template, &numbers, segments, key.prompt.leaves)?;
            // a prompt with its own turns may have no place for the pictures, which ComfyUI then leaves out
            let places = ids.iter().filter(|&&t| t == te::IMAGE_PAD).count();
            let (rows, len) = self.enc.encode(&ids, &embeds[..places.min(embeds.len())], st)?;
            let ChunkWeights { rows: weighted, whole, .. } = chunk_weights(segments, &weights, len);
            let mut factors = vec![whole * key.prompt.scale; len];
            weighted.iter().for_each(|&(r, w)| factors[r] *= w);
            scale_rows(&rows, qwen25vl::D, &factors, st)?;
            if let (0, Some(d)) = (i, dump.as_deref_mut()) {
                d.insert("ids".into(), ("I64".into(), vec![ids.len()], ids.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect()));
            }
            parts.push((rows, len));
        }
        let width = qwen25vl::D * 4;
        let len = parts.iter().map(|p| p.1).sum();
        let all = DevBuf::alloc_async(len * width, st)?;
        let mut at = 0;
        for (rows, n) in &parts {
            memcpy_d2d(all.at(at * width), rows.ptr(), n * width, st)?;
            at += n;
        }
        Ok((all, len))
    }
}

impl QwenImage {
    /// Move the context of `key` to the end of the cache, encoding it if needed, and keep at most `keep` contexts.
    fn context(&mut self, env: &Env, key: &Key, keep: usize, mut dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(k, _)| k == key) {
            return Ok(());
        }
        let st = &env.st;
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        let te = self.te.as_mut().context("no Qwen2.5-VL text encoder loaded")?;
        let t0 = Instant::now();
        let (cond, rows) = te.encode(key, st, dump.as_deref_mut())?;
        let ctx = m.dit.encode_context(&cond, rows, st)?;
        st.sync()?;
        eprintln!("text: {rows} tokens in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = dump {
            let mut b = vec![0u8; rows * qwen25vl::D * 4];
            cond.download(0, &mut b, st)?;
            d.insert("cond".into(), ("F32".into(), vec![rows, qwen25vl::D], b));
        }
        remember(&mut self.contexts, (key.clone(), ctx), keep);
        Ok(())
    }
}

impl super::Family {
    fn qwen_image(&mut self) -> Option<&mut QwenImage> {
        match self {
            super::Family::QwenImage(f) => Some(f),
            _ => None,
        }
    }
}

impl Generator {
    /// Load a Qwen-Image or Qwen-Image-Edit diffusion model unless `path` is loaded. Its text encoder is
    /// [`Generator::ensure_qwen_image_te`]'s and its VAE [`Generator::ensure_vae`]'s.
    pub fn ensure_qwen_image(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::QwenImage)?;
        let env = &self.env;
        let f = self.family.qwen_image().context("Qwen-Image not entered")?;
        if f.model.as_ref().is_some_and(|m| m.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        let t0 = Instant::now();
        let mut dst = st::SafeTensors::open(path)?;
        let found = qwenimage::Config::of(&dst).with_context(|| path.display().to_string())?;
        ensure!(found.is_some(), "{} is not a Qwen-Image diffusion model", path.display());
        formats::at(path, qwenimage::prepare(&mut dst, &env.st))?;
        let dst = Arc::new(dst);
        let mut dit = qwenimage::Dit::load(&dst, env.threads, &env.st)?;
        (dit.int8_attn, dit.attn_variant) = (env.int8_attn, env.attn_variant);
        eprintln!("{} ready in {:.1}s", families::QWEN_IMAGE.name, t0.elapsed().as_secs_f64());
        f.model = Some(Model { path: path.to_path_buf(), dit, st: dst, lora: lora::State::default() });
        Ok(())
    }

    /// Load the Qwen2.5-VL 7B text encoder unless `path` is loaded.
    pub fn ensure_qwen_image_te(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::QwenImage)?;
        let f = self.family.qwen_image().context("Qwen-Image not entered")?;
        if f.te.as_ref().is_some_and(|t| t.path == path) {
            return Ok(());
        }
        self.env.st.sync()?;
        f.clear_prompts();
        f.te = None;
        let enc = formats::at(path, Encoder::load(st::SafeTensors::open(path)?))?;
        f.te = Some(Te { path: path.to_path_buf(), enc, tok: Tokenizer::new()?, seen: Vec::new() });
        Ok(())
    }

    /// Qwen-Image latents, sampled as ComfyUI's KSampler does. [`Generator::decode_latent`] decodes them.
    pub fn sample_qwen_image(&mut self, r: &QwenImageRequest, mut progress: impl FnMut(Step) -> bool, mut dump: Option<&mut Dump>) -> Result<(Vec<f32>, Stats)> {
        let env = &self.env;
        env.check_size(r.width, r.height)?;
        let f = self.family.qwen_image().context("no diffusion model loaded")?;
        let own_method = f.model.as_ref().context("no diffusion model loaded")?.dit.c.method;
        let ch = qwenimage::CH;
        let (lh, lw) = (r.height / 8, r.width / 8);
        let images = r.sampling.images;
        let n = images * ch * lh * lw;
        if r.noise.len() != n {
            bail!("noise has {} values, expected {n}", r.noise.len());
        }
        let guided = r.sampling.uses_negative();
        if r.positive.is_empty() || (guided && r.negative.is_empty()) {
            bail!("a prompt without conditioning entries");
        }
        let sides: [&[QwenImageEntry]; 2] = [&r.positive, if guided { &r.negative } else { &[] }];
        let mut stats = Stats::default();
        let t0 = Instant::now();
        let keys: [Vec<Key>; 2] = sides.map(|s| s.iter().map(QwenImageEntry::key).collect());
        let all: Vec<&Key> = keys.iter().flatten().collect();
        let keep = CONTEXTS.max(distinct(&all));
        while f.contexts.len() > keep {
            f.contexts.remove(0);
        }
        for (i, k) in all.iter().enumerate() {
            f.context(env, k, keep, if i == 0 { dump.as_deref_mut() } else { None })?;
        }
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        // one sequence for each entry with its own context or references
        let st = &env.st;
        let m = f.model.as_mut().unwrap();
        let contexts = &f.contexts;
        struct Sequence<'a> {
            ctx: &'a qwenimage::Context,
            refs: Option<Arc<qwenimage::Refs>>,
            rope: DevBuf,
        }
        // both sides often have the same references
        let mut embedded: Vec<(&[Reference], RefMethod, Arc<qwenimage::Refs>)> = Vec::new();
        let mut made: Vec<(&Key, &[Reference], RefMethod)> = Vec::new();
        let mut seqs: Vec<Sequence> = Vec::new();
        let mut which: [Vec<usize>; 2] = Default::default();
        for s in 0..2 {
            for (e, k) in sides[s].iter().zip(&keys[s]) {
                let (list, method) = (&e.references[..], e.method.unwrap_or(own_method));
                let id = (k, list, method);
                if let Some(at) = made.iter().position(|x| *x == id) {
                    which[s].push(at);
                    continue;
                }
                let ctx = contexts.iter().find(|(c, _)| c == k).map(|(_, c)| c).unwrap();
                let refs = match embedded.iter().find(|x| x.0 == list && x.1 == method) {
                    Some(x) => Some(x.2.clone()),
                    None if list.is_empty() => None,
                    None => {
                        let latents: Vec<(&[f32], usize, usize)> = list.iter().map(|x| (&x.latent[..], x.height, x.width)).collect();
                        let refs = Arc::new(m.dit.encode_refs(&latents, method, st)?);
                        embedded.push((list, method, refs.clone()));
                        Some(refs)
                    }
                };
                let rope = m.dit.rope(ctx.len, (lh, lw), refs.as_deref(), st)?;
                which[s].push(seqs.len());
                made.push(id);
                seqs.push(Sequence { ctx, refs, rope });
            }
        }
        let extra = seqs.iter().map(|s| s.ctx.len + s.refs.as_ref().map_or(0, |r| r.rows)).max().unwrap_or(0);
        let step = qwenimage::step_activation_bytes((lh / qwenimage::PATCH) * (lw / qwenimage::PATCH) + extra);
        let together = env.batch_fit(&m.dit.blocks, images, 0, step)?;
        env.plan(&mut m.dit.blocks, &m.st, together * step)?;

        let copied0 = m.dit.blocks.copied_bytes;
        let mut model = |x: &DevBuf, out: &DevBuf, sigma: f32, side: Side, eval: usize, k: usize| -> Result<()> {
            let Some(q) = which[side.negative as usize].get(side.entry).map(|&u| &seqs[u]) else {
                bail!("no prompt encoded for entry {} of the {} side", side.entry, if side.negative { "negative" } else { "positive" });
            };
            if eval > 0 && !side.negative {
                env.relieve(&mut m.dit.blocks, &m.st, k * step)?;
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            {
                let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                    if eval == 0 && side == Side::POSITIVE && matches!(name, "input" | "block0" | "block29" | "block59" | "final") {
                        let mut v = vec![0u8; bytes];
                        b.download(0, &mut v, st).unwrap();
                        probes.push((format!("dit_{name}"), v));
                    }
                };
                let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
                m.dit.predict(x, k, (lh, lw), q.ctx, q.refs.as_deref(), &q.rope, sigma, out, st, probe_ref)?;
            }
            if let Some(dm) = dump.as_deref_mut() {
                for (name, v) in probes {
                    dm.insert(name, ("BF16".into(), vec![v.len() / 2], v));
                }
                if eval == 0 {
                    let mut v = vec![0u8; k * ch * lh * lw * 4];
                    out.download(0, &mut v, st)?;
                    let name = if side.negative { "negative0" } else { "positive0" };
                    dm.insert(name.into(), ("F32".into(), vec![k, ch, lh, lw], v));
                }
            }
            Ok(())
        };
        let of = |s: &[QwenImageEntry]| regions(&s.iter().map(|e| e.cond.clone()).collect::<Vec<_>>());
        let negative = if guided { of(sides[1]) } else { PLAIN.to_vec() };
        let latent = run_batches(&r.sampling, &r.noise, [&of(sides[0]), &negative], together, st, &mut stats, &mut model, &mut progress)?;
        stats.streamed_gb = (m.dit.blocks.copied_bytes - copied0) as f64 / 1e9;
        eprintln!("{:.2} GB streamed over PCIe", stats.streamed_gb);
        if let Some(dm) = dump {
            for (i, x) in sides[0][0].references.iter().enumerate() {
                dm.insert(format!("ref{i}"), ("F32".into(), vec![ch, x.height, x.width], st::f32_bytes(&x.latent).to_vec()));
            }
            dm.insert("samples".into(), ("F32".into(), vec![ch, lh, lw], st::f32_bytes(&latent[..ch * lh * lw]).to_vec()));
        }
        Ok((latent, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(t: &str) -> Vec<(String, f32)> {
        vec![(t.to_string(), 1.0)]
    }

    #[test]
    fn leaves_tokenize_as_the_whole_prompt() {
        let tok = Tokenizer::new().unwrap();
        for (template, numbers) in [(QwenTemplate::Plain, &[][..]), (QwenTemplate::Plain, &[1]), (QwenTemplate::EditPlus, &[1, 3]), (QwenTemplate::EditPlus, &[])] {
            let (whole, _) = prompt_tokens(&tok, template, numbers, &one("a red barn"), false).unwrap();
            let (leaf, _) = prompt_tokens(&tok, template, numbers, &one("a red barn"), true).unwrap();
            assert_eq!(whole, leaf, "{template:?} {numbers:?}");
            assert_eq!(whole.iter().filter(|&&t| t == te::IMAGE_PAD).count(), numbers.len());
            // the system turn goes, and the conditioning starts with the prompt or its first picture
            let end = te::template_end(&whole);
            let text = if numbers.is_empty() { "a red barn".into() } else { shell(template, numbers).0[EDIT_SYSTEM.len() + USER.len()..].to_string() + "a red barn" };
            assert_eq!(whole[end..], tok.encode(&(text + TAIL)).unwrap());
        }
    }

    #[test]
    fn a_prompt_with_turns_keeps_them() {
        let tok = Tokenizer::new().unwrap();
        let own = "<|im_start|>user\na lake<|im_end|>";
        let ids = |t, n: &[usize]| prompt_tokens(&tok, t, n, &one(own), false).unwrap().0;
        assert_eq!(ids(QwenTemplate::Plain, &[]), tok.encode(own).unwrap());
        assert_eq!(ids(QwenTemplate::EditPlus, &[]), tok.encode(own).unwrap());
        assert!(ids(QwenTemplate::EditPlus, &[1]).len() > tok.encode(own).unwrap().len() + 20);
    }

    #[test]
    fn leaf_weights_stay_on_their_tokens() {
        let tok = Tokenizer::new().unwrap();
        let segments = [("a ".to_string(), 1.0), ("lake".to_string(), 1.5)];
        let (ids, weights) = prompt_tokens(&tok, QwenTemplate::Plain, &[], &segments, true).unwrap();
        let at: Vec<u32> = (0..ids.len()).filter(|&i| weights[i] == 1.5).map(|i| ids[i]).collect();
        assert_eq!(at, tok.encode("lake").unwrap());
        assert!(prompt_tokens(&tok, QwenTemplate::Plain, &[], &segments, false).is_err());
    }

    #[test]
    fn pictures_take_the_edit_nodes_sizes() {
        let img = PromptImage { width: 200, height: 100, rgb: [0.25, 0.5, 0.75].repeat(200 * 100) };
        let seen = picture(&img, 384, 1).unwrap();
        assert_eq!((seen.width, seen.height, seen.rgb.len()), (543, 272, 543 * 272 * 3));
        assert!(seen.rgb.chunks_exact(3).all(|p| (p[0] - 0.25).abs() < 1e-5 && (p[2] - 0.75).abs() < 1e-5));
        let latent = picture(&img, 1024, 8).unwrap();
        assert_eq!((latent.width, latent.height), (1448, 728));
    }
}
