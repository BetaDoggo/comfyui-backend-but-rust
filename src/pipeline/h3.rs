//! MiniMax H3: its diffusion model, text encoder with its vision tower, video and audio decoders, the VAE encoder for
//! reference pictures and keyframes, and encoded prompts.

use super::tokens::h3_with_prefix;
use super::{PLAIN, Side, nothing_for, regions, remember, run_sampler, scale_rows, touch};
use super::{Cond, Dump, FamilyState, Generator, Kind, Prompt, Sampling, SharedTe, Stats, Step, TokenKey, CONTEXTS, VISION_CACHE};
use crate::cuda::{self, DevBuf, Stream};
use crate::st::f32_bytes;
use crate::vision::{self, PromptImage};
use crate::{formats, h3, h3dwd, h3te, h3vae, h3window, lora, offload, st, tokenizer};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// A reference picture: the copy the vision tower sees, and the one the VAE encodes into a reference latent (sides
/// multiples of 32), if any.
#[derive(Clone, PartialEq)]
pub struct H3Picture {
    pub vision: PromptImage,
    pub latent: Option<PromptImage>,
}

/// Frames of a reference video, RGB `[frames][height][width][3]`, 0 to 1.
#[derive(PartialEq)]
pub struct VideoFrames {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub rgb: Vec<f32>,
}

/// A reference video, `MiniMaxH3ReferenceToVideo`'s `ref_videos`: its frames at 2 fps in pairs, each pair one temporal
/// patch of the vision tower, the count of those frames, and the frames the VAE encodes into a reference latent, if any.
#[derive(Clone, PartialEq)]
pub struct H3Video {
    pub vision: Vec<[PromptImage; 2]>,
    pub sampled: usize,
    pub latent: Option<Arc<VideoFrames>>,
    /// Its soundtrack, presented before it as `<Audio {}>: `.
    pub soundtrack: Option<Arc<H3Audio>>,
}

/// Reference audio as the audio VAE takes it: stereo samples at 32 kHz, the left channel's then the right's.
#[derive(PartialEq)]
pub struct H3Audio {
    pub wave: Vec<f32>,
}

impl H3Audio {
    /// Channels at `rate` Hz as `_encode_ref_audio` prepares them: resampled, the first two kept and mono in both.
    pub fn new(channels: &[&[f32]], rate: u32) -> Result<Self> {
        let Some(left) = channels.first() else { bail!("reference audio without channels") };
        if left.is_empty() || rate == 0 || channels.iter().any(|c| c.len() != left.len()) {
            bail!("reference audio without samples");
        }
        if h3vae::audio_output_len(left.len(), rate, 32000) > (4usize << 30) / size_of::<[f32; 2]>() {
            bail!("resampled reference audio would exceed 4 GiB");
        }
        Ok(H3Audio { wave: h3vae::stereo_32k(left, channels.get(1).copied(), rate) })
    }

    fn seconds(&self) -> f64 {
        self.wave.len() as f64 / 64000.0
    }
}

/// What a positive conditioning entry is conditioned on besides its text.
#[derive(Clone, Default, PartialEq)]
pub struct H3Conds {
    /// The label before each picture in the text encoder's presentation, `{}` its number from 1: `<Picture {}>: ` for
    /// the video model's references, `Picture {}: ` for MiniMax-H3-Image's edits.
    pub label: String,
    pub pictures: Vec<H3Picture>,
    /// Reference videos, presented after the pictures as `<Video {}>: `.
    pub videos: Vec<H3Video>,
    /// Reference audio, presented after the videos as `<Audio {}>: `, numbered on from their soundtracks.
    pub audios: Vec<Arc<H3Audio>>,
    /// The VAE whose encoder makes the pictures' and videos' latents.
    pub vae: Option<PathBuf>,
    /// The audio VAE, whose encoder makes the soundtracks' and audio's. Without it they are only presented.
    pub audio_vae: Option<PathBuf>,
    /// Keyframes: the pixel frame each anchors, and its latent `[24, 1, h, w]` at the clip's size.
    pub keyframes: Vec<(usize, Vec<f32>)>,
}

impl H3Conds {
    /// Whether it packs anything beside its text: keyframes, or references with latents.
    pub fn packs(&self) -> bool {
        !self.keyframes.is_empty()
            || self.pictures.iter().any(|p| p.latent.is_some())
            || self.videos.iter().any(|v| v.latent.is_some())
            || (self.audio_vae.is_some() && !self.audios.is_empty())
    }
}

/// What a condition's latent is: latent frames, height and width of a picture or video, or the latents of audio.
#[derive(Clone)]
enum Packed {
    /// frames, height, width, and the tokens kept of a pruned reference video
    Video(usize, usize, usize, Option<Arc<Vec<bool>>>),
    Audio(usize),
}

/// Reference latents kept between runs.
const REF_LATENTS: usize = 8;

/// `_size_short_edge`: an aspect-kept size whose short edge is within [low, high], each side rounded to 32.
pub fn size_short_edge(width: usize, height: usize, low: usize, high: usize) -> (usize, usize) {
    let short = width.min(height) as f64;
    let scale = short.clamp(low as f64, high as f64) / short;
    let side = |v: usize| ((v as f64 * scale / 32.0).round_ties_even() as usize * 32).max(32);
    (side(width), side(height))
}

/// `MiniMaxH3ReferenceToVideo`'s size for a reference picture: scaled down to the clip's area (`match`) or to a 2048
/// short edge (`max`), never up, each side rounded to 32.
pub fn ref2va_size(width: usize, height: usize, (cw, ch): (usize, usize), max: bool) -> (usize, usize) {
    let scale = if max { (2048.0 / width.min(height) as f64).min(1.0) } else { ((cw * ch) as f64 / (width * height) as f64).sqrt().min(1.0) };
    let side = |v: usize| ((v as f64 * scale / 32.0).round_ties_even() as usize * 32).max(32);
    (side(width), side(height))
}

/// `common_upscale(..., "lanczos", "disabled")` to `width` x `height`; `_resize_to` leaves a picture already that size
/// untouched.
pub fn resize(img: &PromptImage, width: usize, height: usize) -> PromptImage {
    if (img.width, img.height) == (width, height) {
        return img.clone();
    }
    PromptImage { width, height, rgb: crate::pixal3d::lanczos_f32(&img.rgb, img.width, img.height, 3, width, height) }
}

/// MiniMax-H3-Image's edit pictures from `images` (`MiniMaxH3ImageConditioning`): the vision tower sees each at a 1024
/// short edge, the VAE within 1024 to 2048, when there is one.
pub fn image_pictures(images: &[PromptImage], vae: bool) -> Vec<H3Picture> {
    images.iter().map(|img| {
        let (vw, vh) = size_short_edge(img.width, img.height, 1024, 1024);
        let (lw, lh) = size_short_edge(img.width, img.height, 1024, 2048);
        H3Picture { vision: resize(img, vw, vh), latent: vae.then(|| resize(img, lw, lh)) }
    }).collect()
}

/// The video model's reference pictures (`MiniMaxH3ReferenceToVideo`, SwarmUI's references): one copy for both.
pub fn ref2va_pictures(images: &[PromptImage], clip: (usize, usize), max: bool, vae: bool) -> Vec<H3Picture> {
    images.iter().map(|img| {
        let (w, h) = ref2va_size(img.width, img.height, clip, max);
        let r = resize(img, w, h);
        H3Picture { latent: vae.then(|| r.clone()), vision: r }
    }).collect()
}

/// `adapt_canvas`: a 768 short edge for the aspect of `width` x `height`, its area capped at 768 x 1344, each side rounded
/// to 32.
pub fn adapt_canvas(width: usize, height: usize) -> (usize, usize) {
    let ratio = width as f64 / height as f64;
    let (mut w, mut h) = if ratio >= 1.0 { (768.0 * ratio, 768.0) } else { (768.0, 768.0 / ratio) };
    let max = 768.0 * 1344.0;
    if w * h > max {
        let s = (max / (w * h)).sqrt();
        (w, h) = (w * s, h * s);
    }
    let side = |v: f64| ((v / 32.0).round_ties_even() as usize * 32).max(32);
    (side(w), side(h))
}

/// The frames of a clip of `frames` on MiniMax H3's grid: 17k + 5, or one or two for a still.
pub fn h3_clip_frames(frames: usize) -> usize {
    match frames {
        1 | 2 => frames,
        n => crate::h3::align_frames(n.max(5)),
    }
}

/// A reference video as `MiniMaxH3ReferenceToVideo` prepares it for a clip of `clip_frames` frames: resized to the
/// reference canvas (never up), cut to the clip's length and down to the 17k + 5 grid, with every twelfth frame (2 fps)
/// for the vision tower, in pairs, the last repeated to make the pairs even. `vae` keeps the frames for the VAE.
pub fn ref2va_video(frames: &[PromptImage], clip_frames: usize, vae: bool) -> Result<H3Video> {
    let mut builder = ReferenceVideo::new(vae);
    for frame in frames.iter().take(clip_frames) {
        builder.push(frame)?;
    }
    builder.finish()
}

/// Resize one decoded frame at a time. Keep the VAE's contiguous pixels and
/// one frame per half second for the vision tower, never the entire source.
pub struct ReferenceVideo {
    source: Option<(usize, usize)>,
    canvas: (usize, usize),
    count: usize,
    pixels: Option<Vec<f32>>,
    picked: Vec<PromptImage>,
}

impl ReferenceVideo {
    pub fn new(vae: bool) -> Self {
        Self { source: None, canvas: (0, 0), count: 0, pixels: vae.then(Vec::new), picked: Vec::new() }
    }

    pub fn push(&mut self, frame: &PromptImage) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(frame.rgb.len()) {
            bail!("invalid reference video frame size");
        }
        if let Some(source) = self.source {
            if source != (w, h) {
                bail!("a reference video whose frames differ in size");
            }
        } else {
            self.source = Some((w, h));
            let (cw, ch) = adapt_canvas(w, h);
            self.canvas = if w * h < cw * ch {
                let side = |v: usize| ((v as f64 / 32.0).round_ties_even() as usize * 32).max(32);
                (side(w), side(h))
            } else {
                (cw, ch)
            };
        }
        if self.pixels.is_some() || self.count % 12 == 0 {
            let resized = resize(frame, self.canvas.0, self.canvas.1);
            if let Some(rgb) = &mut self.pixels {
                rgb.try_reserve(resized.rgb.len())?;
                rgb.extend_from_slice(&resized.rgb);
            }
            if self.count % 12 == 0 {
                self.picked.push(resized);
            }
        }
        self.count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<H3Video> {
        if self.count < 5 {
            bail!("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)");
        }
        let frames = (self.count - 5) / 17 * 17 + 5;
        let sampled = frames.div_ceil(12);
        self.picked.truncate(sampled);
        if sampled % 2 == 1 {
            self.picked.push(self.picked[sampled - 1].clone());
        }
        let mut iter = self.picked.into_iter();
        let vision = std::iter::from_fn(|| Some([iter.next()?, iter.next()?])).collect();
        let (width, height) = self.canvas;
        let latent = self.pixels.map(|mut rgb| {
            rgb.truncate(frames * width * height * 3);
            Arc::new(VideoFrames { width, height, frames, rgb })
        });
        Ok(H3Video { vision, sampled, latent, soundtrack: None })
    }

}

/// `<T.T seconds>` of a vision block of a video's `frames` frames at 2 fps: the mean of its two frames' times, the last
/// of an odd count repeated.
fn block_seconds(block: usize, frames: usize) -> String {
    let at = |i: usize| i.min(frames - 1) as f64 / 2.0;
    let t = (at(2 * block) + at(2 * block + 1)) / 2.0;
    // Python's %.1f rounds the exact binary value half to even: 0.25 is 0.2
    format!("<{:.1} seconds>", (t * 10.0).round_ties_even() / 10.0)
}

pub struct H3Request {
    /// The positive conditioning entries, mixed as ComfyUI's `calc_cond_batch` does.
    pub positive: Vec<Cond>,
    /// Only encoded when the sampling uses it. Takes no pictures or keyframes.
    pub negative: Vec<Cond>,
    pub shape: h3::Shape,
    pub sampling: Sampling,
    /// video, audio
    pub shifts: (f64, f64),
    /// video, then audio
    pub noise: Vec<f32>,
    /// block-sparse self-attention
    pub sparse: Option<h3::SparseAttn>,
    /// Video Context Window: each evaluation runs on overlapping windows of the clip. FreeNoise
    /// is applied to `noise` by the caller.
    pub windows: Option<h3window::ContextWindows>,
    /// RIFLEx: the RoPE time frequency slowed for clips longer than H3's own ([`h3::riflex_freqs`])
    pub riflex: Option<usize>,
    /// Reference pictures and keyframes of each positive entry.
    pub conds: Vec<H3Conds>,
    /// The sampler's seed, which the conditions' noise is drawn from.
    pub seed: u64,
}

/// A prompt's tokens with the vision blocks shown before them: a picture, or two frames of a video.
type H3Key = (TokenKey, Vec<Vec<PromptImage>>);

struct Model {
    path: PathBuf,
    dit: h3::Dit,
    st: Arc<st::SafeTensors>,
    lora: lora::State,
    /// the LakonLab adapter among the LoRAs, whose small tensors the model holds
    adapter: Option<(PathBuf, Arc<st::SafeTensors>)>,
}

#[derive(Default)]
pub(super) struct H3 {
    model: Option<Model>,
    te: Option<(PathBuf, h3te::TextEncoder)>,
    tokenizer: Option<tokenizer::Tokenizer>,
    vae: Option<(PathBuf, h3vae::VideoDecoder)>,
    audio: Option<(PathBuf, h3vae::AudioDecoder)>,
    /// The text encoder file's vision tower, loaded by the first picture.
    vision: Option<(PathBuf, vision::Vision)>,
    /// The tower's attention in bf16 flash attention (`--lossy`)
    vision_flash: bool,
    /// Latest pictures and frame pairs through the tower, most recent last.
    vision_cache: Vec<(Vec<PromptImage>, Arc<vision::Embeds>)>,
    /// Latest reference latents by VAE and picture, most recent last.
    ref_latents: Vec<((PathBuf, PromptImage), Arc<Vec<f32>>)>,
    /// Latest reference video latents by VAE and frames, most recent last.
    video_latents: Vec<((PathBuf, Arc<VideoFrames>), Arc<Vec<f32>>)>,
    /// Latest reference audio latents by VAE and samples, most recent last.
    audio_latents: Vec<((PathBuf, Arc<H3Audio>), Arc<Vec<f32>>)>,
    /// Latest encoded prompts with their length and per-token tags (1 text, 0 vision), most recent last.
    contexts: Vec<(H3Key, usize, DevBuf, Vec<u8>)>,
    /// The pixel head of the adapter's file, loaded by the first run that decodes with it.
    dwd: Option<(PathBuf, h3dwd::Refiner)>,
    /// The frames that head decoded at the end of the latest run.
    dwd_pixels: Option<h3vae::Clip>,
}

impl FamilyState for H3 {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        if m.dit.is_hyperflow() && !loras.is_empty() {
            bail!("LoRAs on HyperFlow H3 Flash: its layers are pruned and factorized, so H3 LoRAs don't fit them");
        }
        if m.dit.is_image() && !loras.is_empty() {
            bail!("LoRAs on MiniMax-H3-Image (not supported yet)");
        }
        if m.dit.is_nvfp4() {
            // Swarm submits the stack on every job. Keep the pinned replacements and device
            // branches until it changes. Only apply_except records a successful change.
            if m.lora.matches(loras) {
                return Ok(());
            }
            m.lora.invalidate_stack();
            self.contexts.clear();
        }
        // a LakonLab adapter (pi-H3) also replaces small tensors and may bring a DWD pixel head
        let mut adapters = Vec::new();
        for l in loras {
            let f = st::SafeTensors::open(&l.path)?;
            if lora::is_lakonlab_adapter(&f) {
                adapters.push((l.path.clone(), f));
            }
        }
        if adapters.len() > 1 {
            return Err(lora::Unsupported("more than one LakonLab adapter on MiniMax H3".into()).into());
        }
        let adapter = adapters.pop();
        if m.adapter.as_ref().map(|a| &a.0) != adapter.as_ref().map(|a| &a.0) {
            let name = adapter.as_ref().map(|(p, _)| p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
            m.dit.set_adapter(&m.st, adapter.as_ref().map(|a| &a.1), st).map_err(|e| lora::Unsupported(format!("{}: {e:#}", name.unwrap_or_default())))?;
            m.adapter = adapter.map(|(p, f)| (p, Arc::new(f)));
            self.dwd = None;
            self.dwd_pixels = None;
        }
        if m.dit.is_nvfp4() {
            // the NVFP4 block linears take their LoRAs as branches beside them; anything else bakes as usual
            let linear = |t: &str| t.starts_with("blocks.") && ["attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"].iter().any(|x| t.ends_with(x));
            let (pairs, replaced) = lora::branch_pairs(lora::Arch::H3, &m.st, "", loras, &linear)?;
            if m.dit.update_branches(&pairs, &replaced, st)? {
                m.lora.forget_store("blocks.");
            }
            lora::apply_except(lora::Arch::H3, &m.st, "", m.dit.stores(), &mut m.lora, loras, &linear, st)?;
            return Ok(());
        }
        if lora::apply(lora::Arch::H3, &m.st, "", m.dit.stores(), &mut m.lora, loras, st)? {
            self.clear_prompts();
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, _: Option<&mut SharedTe>, loras: &[lora::Lora], _: &Stream) -> Result<()> {
        if !loras.is_empty() {
            bail!("MiniMax H3's text encoder doesn't take LoRAs");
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

    /// H3 places its own blocks per request ([`h3::Dit::reserve`]) and parks them for the decoders.
    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        None
    }

    fn idle(&mut self) -> Result<()> {
        if let Some(m) = &mut self.model {
            m.dit.park()?;
        }
        Ok(())
    }
}

/// Drop the oldest entries of `cache` until one more fits within [`CONTEXTS`], never one `kept` holds on to.
fn evict<T>(cache: &mut Vec<T>, kept: impl Fn(&T) -> bool) {
    while cache.len() >= CONTEXTS {
        match cache.iter().position(|e| !kept(e)) {
            Some(i) => drop(cache.remove(i)),
            None => break,
        }
    }
}

/// The distinct (prompt, pictures and keyframes) of a run's entries, and which one each entry of each side uses.
fn units<K: PartialEq, C: PartialEq>(positive: impl IntoIterator<Item = (K, C)>, negative: impl IntoIterator<Item = (K, C)>) -> (Vec<(K, C)>, [Vec<usize>; 2]) {
    let mut units: Vec<(K, C)> = Vec::new();
    let mut map = [Vec::new(), Vec::new()];
    for (side, entries) in [(0, positive.into_iter().collect::<Vec<_>>()), (1, negative.into_iter().collect())] {
        for u in entries {
            let i = units.iter().position(|v| *v == u).unwrap_or_else(|| {
                units.push(u);
                units.len() - 1
            });
            map[side].push(i);
        }
    }
    (units, map)
}

/// The ids and per-token factors of `pictures` pictures, each `label` with its number then its vision block, then of
/// videos of `videos` frames at 2 fps, each `<Video k>: ` then each pair's time and vision block, after an `<Audio j>: `
/// if it has a soundtrack, then of `audios` more `<Audio j>: `, before `segments`: `MiniMaxH3Tokenizer`'s presentation,
/// which has no template.
pub fn h3_presentation(t: &tokenizer::Tokenizer, label: &str, pictures: usize, videos: &[(usize, bool)], audios: usize, segments: &[(String, f32)])
    -> Result<(Vec<u32>, Vec<f32>)> {
    let ids = h3_prefix(t, label, pictures, videos, audios)?;
    h3_with_prefix(t, ids, segments, true)
}

fn h3_prefix(t: &tokenizer::Tokenizer, label: &str, pictures: usize, videos: &[(usize, bool)], audios: usize) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    let vision = [h3te::VISION_START, h3te::IMAGE_PAD, h3te::VISION_END];
    for i in 1..=pictures {
        ids.extend(t.encode(&label.replace("{}", &i.to_string()))?);
        ids.extend(vision);
    }
    let mut sounds = 0;
    for (k, &(frames, soundtrack)) in videos.iter().enumerate() {
        if soundtrack {
            sounds += 1;
            ids.extend(t.encode(&format!("<Audio {sounds}>: "))?);
        }
        ids.extend(t.encode(&format!("<Video {}>: ", k + 1))?);
        for b in 0..frames.div_ceil(2) {
            ids.extend(t.encode(&block_seconds(b, frames))?);
            ids.extend(vision);
        }
    }
    for j in 1..=audios {
        ids.extend(t.encode(&format!("<Audio {}>: ", sounds + j))?);
    }
    Ok(ids)
}

impl H3 {
    /// The vision tower's tokens for `blocks`, each a picture or two frames of a video, through the cache.
    fn vision_embeds(&mut self, blocks: &[Vec<PromptImage>], threads: usize, st: &Stream) -> Result<Vec<Arc<vision::Embeds>>> {
        let mut out = Vec::with_capacity(blocks.len());
        for img in blocks {
            if touch(&mut self.vision_cache, |(k, _)| k == img) {
                out.push(self.vision_cache.last().unwrap().1.clone());
                continue;
            }
            let (path, _) = self.te.as_ref().context("no H3 text encoder")?;
            if self.vision.as_ref().is_none_or(|(p, _)| p != path) {
                self.vision = None;
                let t0 = Instant::now();
                self.vision = Some((path.clone(), vision::Vision::load(st::SafeTensors::open(path)?, threads, st)?));
                eprintln!("vision tower ready in {:.1}s", t0.elapsed().as_secs_f64());
            }
            let t0 = Instant::now();
            let tower = &mut self.vision.as_mut().unwrap().1;
            tower.flash = self.vision_flash;
            let e = Arc::new(match &img[..] {
                [a] => tower.encode(a, st, None)?,
                [a, b] => tower.encode_pair(a, b, st)?,
                _ => bail!("{} frames in one vision block", img.len()),
            });
            eprintln!("vision: {} frame(s) of {}x{}, {} tokens in {:.0} ms", img.len(), img[0].width, img[0].height, e.tokens, t0.elapsed().as_secs_f64() * 1e3);
            out.push(e.clone());
            remember(&mut self.vision_cache, (img.clone(), e), VISION_CACHE);
        }
        Ok(out)
    }

    /// The cache key of `prompt` with the pictures, then the frame pairs of the videos, then the audio of `c` before it.
    fn key(&self, prompt: &Prompt, c: &H3Conds) -> Result<H3Key> {
        let tok = self.tokenizer.as_ref().context("no H3 tokenizer")?;
        let sampled: Vec<(usize, bool)> = c.videos.iter().map(|v| (v.sampled, v.soundtrack.is_some())).collect();
        let prefix = h3_prefix(tok, &c.label, c.pictures.len(), &sampled, c.audios.len())?;
        let (ids, mut factors) = h3_with_prefix(tok, prefix, prompt.segments()?, prompt.leaves)?;
        factors.iter_mut().for_each(|f| *f *= prompt.scale);
        let mut blocks: Vec<Vec<PromptImage>> = c.pictures.iter().map(|p| vec![p.vision.clone()]).collect();
        blocks.extend(c.videos.iter().flat_map(|v| v.vision.iter().map(|p| p.to_vec())));
        Ok((vec![(ids, factors)], blocks))
    }

    /// Move the refined context of `key` to the end of the cache, encoding it if needed. A new one makes room by
    /// dropping the oldest that isn't in `keep`, the run's others.
    fn context(&mut self, key: &H3Key, keep: &[&H3Key], env: &super::Env, dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(k, ..)| k == key) {
            return Ok(());
        }
        let t0 = Instant::now();
        let st = &env.st;
        let embeds = self.vision_embeds(&key.1, env.threads, st)?;
        let refs: Vec<&vision::Embeds> = embeds.iter().map(|e| &**e).collect();
        let (ids, factors) = &key.0[0];
        // each picture's factor and tags cover its tokens
        let expanded = h3te::TextEncoder::expand(ids, &refs);
        let mut grown = Vec::with_capacity(expanded.len());
        let mut next = refs.iter();
        for (&t, &f) in ids.iter().zip(factors) {
            let n = if t == h3te::IMAGE_PAD { next.next().map_or(1, |e| e.tokens) } else { 1 };
            grown.extend(std::iter::repeat_n(f, n));
        }
        let vision_ids = [h3te::VISION_START, h3te::IMAGE_PAD, h3te::VISION_END];
        let tags: Vec<u8> = expanded.iter().map(|t| u8::from(!vision_ids.contains(t))).collect();
        let len = expanded.len();
        let (_, te) = self.te.as_mut().context("no H3 text encoder")?;
        // Keep the one-pass encoder from crowding out blocks read at every step.
        let repeated = self.model.as_ref().filter(|m| m.dit.is_image() || m.dit.is_nvfp4())
            .map_or(0, |m| m.dit.blocks.layouts.iter().map(|l| l.size).sum());
        te.leave_ram_for(repeated);
        let fp16 = env.fp16_shortcuts && self.model.as_ref().is_some_and(|m| m.dit.is_image()) && !embeds.is_empty();
        let cond = te.encode_with_precision(ids, &embeds, st, fp16)?;
        scale_rows(&cond, h3te::D, &grown, st)?;
        if let Some(d) = dump {
            let mut b = vec![0u8; len * h3te::D * 4];
            cond.download(0, &mut b, st)?;
            d.insert("context".into(), ("F32".into(), vec![1, len, h3te::D], b));
            // each vision block's merged tokens
            for (i, e) in embeds.iter().enumerate() {
                let mut b = vec![0u8; e.merged.size()];
                e.merged.download(0, &mut b, st)?;
                d.insert(format!("vision{i}"), ("F32".into(), vec![e.tokens, b.len() / 4 / e.tokens], b));
                for (j, ds) in e.deepstack.iter().enumerate() {
                    let mut b = vec![0u8; ds.size()];
                    ds.download(0, &mut b, st)?;
                    d.insert(format!("vision{i}_ds{j}"), ("F32".into(), vec![e.tokens, b.len() / 4 / e.tokens], b));
                }
            }
        }
        let m = self.model.as_mut().context("no H3 model")?;
        let ctx = m.dit.encode_context(&cond, len, st)?;
        st.sync()?;
        eprintln!("text encoded in {:.2}s, {len} tokens", t0.elapsed().as_secs_f64());
        evict(&mut self.contexts, |(k, ..)| keep.contains(&k));
        self.contexts.push((key.clone(), len, ctx, tags));
        Ok(())
    }

    /// The sampler's latents of `pictures` through the encoder of `vae`, through the cache.
    fn ref_latents(&mut self, vae: &Path, pictures: &[&PromptImage], st: &Stream, stage: &mut dyn FnMut(H3Stage, usize, usize)) -> Result<Vec<Arc<Vec<f32>>>> {
        let mut out = Vec::with_capacity(pictures.len());
        let mut enc = None;
        for (i, &img) in pictures.iter().enumerate() {
            if touch(&mut self.ref_latents, |((p, k), _)| p == vae && k == img) {
                out.push(self.ref_latents.last().unwrap().1.clone());
                continue;
            }
            if enc.is_none() {
                // the diffusion model's blocks make room; it places them again when it samples
                if let Some(m) = &mut self.model {
                    st.sync()?;
                    m.dit.park()?;
                    cuda::trim_pool()?;
                }
                enc = Some(h3vae::Encoder::load(vae, st)?);
            }
            stage(H3Stage::EncodePictures, i, pictures.len());
            let t0 = Instant::now();
            let z = Arc::new(enc.as_ref().unwrap().encode(&img.rgb, img.height, img.width, st)?);
            eprintln!("reference picture {}x{} encoded in {:.0} ms", img.width, img.height, t0.elapsed().as_secs_f64() * 1e3);
            out.push(z.clone());
            remember(&mut self.ref_latents, ((vae.to_path_buf(), img.clone()), z), REF_LATENTS);
        }
        Ok(out)
    }

    /// The sampler's latent of reference video `frames` through the encoder of `vae`, through the cache.
    fn video_latent(&mut self, vae: &Path, frames: &Arc<VideoFrames>, st: &Stream, stage: &mut dyn FnMut(H3Stage, usize, usize)) -> Result<Arc<Vec<f32>>> {
        if touch(&mut self.video_latents, |((p, k), _)| p == vae && k == frames) {
            return Ok(self.video_latents.last().unwrap().1.clone());
        }
        stage(H3Stage::EncodeVideo, 0, 0);
        // the diffusion model's blocks make room; it places them again when it samples
        if let Some(m) = &mut self.model {
            st.sync()?;
            m.dit.park()?;
            cuda::trim_pool()?;
        }
        let enc = h3vae::Encoder::load(vae, st)?;
        let t0 = Instant::now();
        let z = Arc::new(enc.encode_video(&frames.rgb, frames.frames, frames.height, frames.width, st, &mut |i, n| stage(H3Stage::EncodeVideo, i, n))?);
        eprintln!("reference video of {} frames at {}x{} encoded in {:.0} ms", frames.frames, frames.width, frames.height, t0.elapsed().as_secs_f64() * 1e3);
        remember(&mut self.video_latents, ((vae.to_path_buf(), frames.clone()), z.clone()), REF_LATENTS);
        Ok(z)
    }

    /// The sampler's latent `[32, 2, t]` of reference audio through the encoder of `vae`, through the cache.
    fn audio_latent(&mut self, vae: &Path, audio: &Arc<H3Audio>, st: &Stream, stage: &mut dyn FnMut(H3Stage, usize, usize)) -> Result<Arc<Vec<f32>>> {
        if touch(&mut self.audio_latents, |((p, k), _)| p == vae && k == audio) {
            return Ok(self.audio_latents.last().unwrap().1.clone());
        }
        stage(H3Stage::EncodeAudio, 0, 0);
        // the diffusion model's blocks make room; it places them again when it samples
        if let Some(m) = &mut self.model {
            st.sync()?;
            m.dit.park()?;
            cuda::trim_pool()?;
        }
        let t0 = Instant::now();
        let z = Arc::new(h3vae::encode_audio(vae, &audio.wave, st)?.0);
        eprintln!("reference audio of {:.2}s encoded in {:.0} ms", audio.seconds(), t0.elapsed().as_secs_f64() * 1e3);
        remember(&mut self.audio_latents, ((vae.to_path_buf(), audio.clone()), z.clone()), REF_LATENTS);
        Ok(z)
    }
}

impl super::Family {
    fn h3(&mut self) -> Option<&mut H3> {
        match self {
            super::Family::H3(f) => Some(f),
            _ => None,
        }
    }
}

/// What [`Generator::sample_h3`] does, in order, where nothing is cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H3Stage {
    /// The prompts, with the pictures and videos they show the text encoder.
    EncodePrompt,
    /// The reference pictures, through the VAE.
    EncodePictures,
    /// The reference videos, through the VAE.
    EncodeVideo,
    /// The reference audio, through the audio VAE.
    EncodeAudio,
    /// The diffusion model's blocks go to VRAM.
    Place,
    Sample,
    /// A DWD adapter's pixel head decodes the frames.
    DecodePixels,
}

impl Generator {
    /// Load a MiniMax H3 diffusion model unless `path` is loaded. VRAM is taken when it samples.
    pub fn ensure_h3(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::H3)?;
        let env = &self.env;
        let f = self.family.h3().context("MiniMax H3 not entered")?;
        if f.model.as_ref().is_some_and(|m| m.path == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        let t0 = Instant::now();
        if h3::is_hyperflow_diffusers(path) {
            bail!("{}", h3::HYPERFLOW_DIFFUSERS);
        }
        let mut file = st::SafeTensors::open(path)?;
        h3::prepare(&mut file)?;
        formats::at(path, h3::other_formats(&mut file, &env.st))?;
        let dst = Arc::new(file);
        let mut dit = h3::Dit::load(&dst, env.threads, &env.st)?;
        dit.attn_variant = env.attn_variant;
        dit.int8_attn = env.int8_attn;
        let name = if dit.is_hyperflow() { "HyperFlow H3 Flash" } else { "MiniMax H3" };
        eprintln!("{name} loaded in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some(Model { path: path.to_path_buf(), dit, st: dst, lora: lora::State::default(), adapter: None });
        f.dwd_pixels = None;
        Ok(())
    }

    /// Load H3's text encoder unless `path` is loaded. It streams from pinned RAM.
    pub fn ensure_h3_te(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::H3)?;
        let env = &self.env;
        let f = self.family.h3().context("MiniMax H3 not entered")?;
        f.vision_flash = env.lossy;
        if f.te.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        f.te = None;
        f.te = Some((path.to_path_buf(), h3te::TextEncoder::load(path, env.threads)?));
        if f.tokenizer.is_none() {
            f.tokenizer = Some(tokenizer::Tokenizer::new()?);
        }
        Ok(())
    }

    /// The diffusion model leaves VRAM for a decoder, keeping its LoRAs and encoded prompts.
    fn park_h3(&mut self) -> Result<()> {
        self.enter(Kind::H3)?;
        self.env.st.sync()?;
        if let Some(m) = self.family.h3().and_then(|f| f.model.as_mut()) {
            m.dit.park()?;
        }
        cuda::trim_pool()
    }

    /// A picture through the encoder of the H3 VAE at `vae` (sides multiples of 16): the sampler's latent
    /// `[24, h / 16, w / 16]`, for keyframes.
    pub fn encode_h3(&mut self, vae: &Path, img: &PromptImage) -> Result<Vec<f32>> {
        self.enter(Kind::H3)?;
        let st = &self.env.st;
        let f = self.family.h3().context("MiniMax H3 not entered")?;
        Ok(f.ref_latents(vae, &[img], st, &mut |_, _, _| {})?.remove(0).as_ref().clone())
    }

    /// Decode the audio of a clip, [32, 2, t] latents to stereo samples.
    pub fn decode_h3_audio(&mut self, path: &Path, latent: &[f32], t: usize) -> Result<Vec<f32>> {
        self.park_h3()?;
        let f = self.family.h3().context("MiniMax H3 not entered")?;
        if f.audio.as_ref().is_none_or(|(p, _)| p != path) {
            f.audio = None;
            f.audio = Some((path.to_path_buf(), h3vae::AudioDecoder::load(path)?));
        }
        h3vae::decode_audio(&f.audio.as_ref().unwrap().1, latent, t, &self.env.st)
    }

    /// Decode the video of a clip. Without the diffusion model in VRAM, the decoder's layers stay
    /// resident rather than crossing the bus once per tile. `progress` is told how many chunks are decoded, of how many.
    pub fn decode_h3(&mut self, path: &Path, latent: &[f32], sh: h3::Shape, frames: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<h3vae::Clip> {
        let t0 = Instant::now();
        self.park_h3()?;
        let parked = t0.elapsed().as_secs_f64();
        let env = &self.env;
        let budget = cuda::device_free()?.saturating_sub(env.reserve + (3 << 30));
        let f = self.family.h3().context("MiniMax H3 not entered")?;
        if f.vae.as_ref().is_none_or(|(p, _)| p != path) {
            f.vae = None;
            f.vae = Some((path.to_path_buf(), h3vae::VideoDecoder::load(path, env.threads, &env.st)?));
        }
        let v = &mut f.vae.as_mut().unwrap().1;
        v.place(budget)?;
        let loaded = t0.elapsed().as_secs_f64();
        let out = v.decode(&latent[..sh.video_len()], sh.t, sh.h, sh.w, frames, &env.st, progress)?;
        env.st.sync()?;
        v.park()?;
        if std::env::var_os("PROFILE").is_some() {
            eprintln!("[prof] decode: park {:.0} ms, load {:.0} ms, tiles and blends {:.0} ms", parked * 1e3, (loaded - parked) * 1e3, (t0.elapsed().as_secs_f64() - loaded) * 1e3);
        }
        Ok(out)
    }

    /// The frames a DWD adapter's pixel head decoded at the end of the latest [`Self::sample_h3`], RGB f32
    /// `[3, frames, h, w]` in 0..1.
    pub fn take_h3_dwd_pixels(&mut self) -> Option<h3vae::Clip> {
        self.family.h3().and_then(|f| f.dwd_pixels.take())
    }

    /// Sample a clip; returns the pack of latents, video then audio. `stage` is told what it is about to do besides steps,
    /// with how much of it is done, of how much (0 of 0 where that isn't counted).
    pub fn sample_h3(&mut self, r: &H3Request, mut progress: impl FnMut(Step) -> bool, stage: &mut dyn FnMut(H3Stage, usize, usize), mut dump: Option<&mut Dump>) -> Result<(Vec<f32>, Stats)> {
        let t0 = Instant::now();
        let mut stats = Stats::default();
        let env = &self.env;
        let st = &env.st;
        let f = self.family.h3().context("no H3 model")?;
        let prune_refs = env.prune_refs;
        let shifts = (r.shifts.0 as f32, r.shifts.1 as f32);
        let dit = &mut f.model.as_mut().context("no H3 model")?.dit;
        if dit.is_hyperflow() && !h3::hyperflow_sampler_ok(&r.sampling.sampler) {
            bail!("the {} sampler on HyperFlow H3 Flash (only euler and res_multistep)", r.sampling.sampler);
        }
        if r.sparse.is_some() {
            super::needs_sm80("sparse attention")?;
        }
        dit.shifts = shifts;
        dit.sparse = r.sparse.clone().map(|sp| sp.for_schedule(&r.sampling.sigmas));
        if env.ref_kv_refresh > 1 && r.sparse.is_some() && r.conds.iter().any(H3Conds::packs) {
            return Err(lora::Unsupported("--ref-kv-refresh with sparse attention".into()).into());
        }
        dit.set_compact(env.h3_compact)?;
        dit.begin_ref_kv(env.ref_kv_refresh, st)?;
        if r.conds.len() != r.positive.len() {
            bail!("{} sets of pictures and keyframes for {} positive entries", r.conds.len(), r.positive.len());
        }
        let windowed = r.windows.as_ref().is_some_and(|w| w.applies(&r.shape));
        let dwd = dit.has_dwd();
        if dwd && r.positive.len() > 1 {
            // ComfyUI-piFlow only decodes an evaluation of one positive entry, and finds no pixels otherwise
            return Err(lora::Unsupported("several positive conditioning entries with a DWD adapter".into()).into());
        }
        if dwd && r.sampling.uses_negative() {
            // the head decodes the positive evaluation's features alone, so its frames would ignore the guidance the
            // latent got; ComfyUI-piFlow finds no pixels when cond and uncond run together
            let what = format!("CFG {} or the {} sampler with a DWD adapter (it runs at CFG 1, without the negative prompt)", r.sampling.cfg, r.sampling.sampler);
            return Err(lora::Unsupported(what).into());
        }
        if r.conds.iter().any(H3Conds::packs) && (windowed || r.sparse.as_ref().is_some_and(|sp| !sp.takes_conditions())) {
            bail!("keyframes and references with context windows or sparse attention");
        }
        if dit.is_image() && r.conds.iter().any(|c| !c.videos.is_empty() || !c.audios.is_empty()) {
            bail!("reference videos and audio on MiniMax-H3-Image");
        }
        let several = r.positive.len() > 1 || r.sampling.uses_negative() && r.negative.len() > 1;
        if windowed && several && r.windows.as_ref().is_some_and(|w| w.split_conds) {
            bail!("split_conds_to_windows with several conditioning entries");
        }
        // each distinct prompt with its pictures and keyframes is encoded and packed once
        let none = H3Conds::default();
        let mut positive = Vec::with_capacity(r.positive.len());
        for (p, c) in r.positive.iter().zip(&r.conds) {
            positive.push((f.key(&p.prompt, c)?, c));
        }
        let mut negative = Vec::new();
        if r.sampling.uses_negative() {
            for n in &r.negative {
                negative.push((f.key(&n.prompt, &none)?, &none));
            }
        }
        let (units, map) = units(positive, negative);
        let Some(&main) = map[0].first() else { bail!("a positive prompt without conditioning entries") };
        let needed: Vec<&H3Key> = units.iter().map(|(k, _)| k).collect();
        for (u, (key, _)) in units.iter().enumerate() {
            if !f.contexts.iter().any(|(k, ..)| k == key) {
                stage(H3Stage::EncodePrompt, u, units.len());
            }
            f.context(key, &needed, env, if u == main { dump.as_deref_mut() } else { None })?;
        }
        // per unit: keyframes, then the references, as they pack, and their embedded rows
        let mut packs: Vec<(h3::Extra, Option<DevBuf>)> = Vec::with_capacity(units.len());
        for (u, (_, c)) in units.iter().enumerate() {
            let mut extra = h3::Extra::default();
            // each with its latent frames, height and width, or the audio latents of sound
            let mut latents: Vec<(Arc<Vec<f32>>, Packed)> = Vec::new();
            for (index, z) in &c.keyframes {
                if z.len() != 24 * r.shape.h * r.shape.w {
                    bail!("a keyframe latent of {} values for a {}x{} clip", z.len(), r.shape.w * 16, r.shape.h * 16);
                }
                extra.keyframes.push((*index, 1));
                latents.push((Arc::new(z.clone()), Packed::Video(1, r.shape.h, r.shape.w, None)));
            }
            let to_encode: Vec<&PromptImage> = c.pictures.iter().filter_map(|p| p.latent.as_ref()).collect();
            if !to_encode.is_empty() {
                let vae = c.vae.as_ref().context("reference pictures to encode without a VAE")?;
                for (z, img) in f.ref_latents(vae, &to_encode, st, stage)?.into_iter().zip(&to_encode) {
                    extra.refs.push((img.height / 16, img.width / 16));
                    latents.push((z, Packed::Video(1, img.height / 16, img.width / 16, None)));
                }
            }
            for v in &c.videos {
                let Some(frames) = &v.latent else { continue };
                let vae = c.vae.as_ref().context("reference videos to encode without a VAE")?;
                let mut audio_t = 0;
                if let (Some(a), Some(vae)) = (&v.soundtrack, &c.audio_vae) {
                    let z = f.audio_latent(vae, a, st, stage)?;
                    audio_t = z.len() / 64;
                    latents.push((z, Packed::Audio(audio_t)));
                }
                let z = f.video_latent(vae, frames, st, stage)?;
                let (h, w) = (frames.height / 16, frames.width / 16);
                let t = z.len() / (24 * h * w);
                // --prune-refs: the tokens that change; the first frame's all stay
                let keep = (prune_refs > 0.0 && t > 1).then(|| Arc::new(h3::prune_mask(&z, t, h, w, prune_refs)));
                if let Some(k) = &keep {
                    let kept = k.iter().filter(|&&b| b).count();
                    eprintln!("reference video {}x{}x{} (latent): {kept} of {} tokens kept by --prune-refs {prune_refs}", t, h, w, k.len());
                }
                extra.videos.push(h3::RefVideo { t, h, w, audio_t, keep: keep.clone() });
                latents.push((z, Packed::Video(t, h, w, keep)));
            }
            if let Some(vae) = &c.audio_vae {
                for a in &c.audios {
                    let z = f.audio_latent(vae, a, st, stage)?;
                    extra.audios.push(z.len() / 64);
                    latents.push((z.clone(), Packed::Audio(z.len() / 64)));
                }
            }
            if let (true, Some(d)) = (u == main, dump.as_deref_mut()) {
                for (i, (z, _)) in latents.iter().skip(c.keyframes.len()).enumerate() {
                    d.insert(format!("ref{i}"), ("F32".into(), vec![z.len()], f32_bytes(z).to_vec()));
                }
            }
            let m = f.model.as_ref().context("no H3 model")?;
            let rows = if extra.is_empty() {
                None
            } else {
                let views: Vec<h3::CondLatent> = latents.iter().map(|(z, p)| match p {
                    Packed::Video(t, h, w, keep) => h3::CondLatent::Video { z, t: *t, h: *h, w: *w, keep: keep.as_ref().map(|k| k.as_slice()) },
                    Packed::Audio(t) => h3::CondLatent::Audio { z, t: *t },
                }).collect();
                Some(m.dit.cond_rows(&views, r.seed, st)?)
            };
            packs.push((extra, rows));
        }
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;
        let contexts = &f.contexts;
        let mut encoded: Vec<(&DevBuf, usize, &[u8])> = Vec::with_capacity(units.len());
        for (key, _) in &units {
            let (_, len, ctx, tags) = contexts.iter().find(|(k, ..)| k == key).context("an encoded prompt left the cache")?;
            encoded.push((ctx, *len, tags.as_slice()));
        }
        if let Some(d) = dump.as_deref_mut() {
            let (pos, text, _) = encoded[main];
            let bytes = text * 5376 * 2;
            let mut v = vec![0u8; bytes];
            pos.download(0, &mut v, st)?;
            d.insert("ctx".into(), ("BF16".into(), vec![bytes / 2], v));
        }
        let m = f.model.as_mut().unwrap();
        stage(H3Stage::Place, 0, 0);
        // what is left after the activations goes to the blocks, re-planned for this shape
        st.sync()?;
        cuda::trim_pool()?;
        // with context windows, a call only holds one window's tokens
        let windows = r.windows.as_ref().filter(|c| c.applies(&r.shape));
        let shapes: Vec<h3::Shape> = match windows {
            Some(c) => c.windows(&r.shape).iter().map(|w| w.shape(&r.shape)).collect(),
            None => vec![r.shape],
        };
        let largest = shapes.iter().map(|s| 2 * s.audio_t + s.t * (s.h / 2) * (s.w / 2)).max().unwrap_or(0);
        let tokens = encoded.iter().zip(&packs).map(|((_, len, _), (extra, _))| len + extra.rows(&r.shape)).max().unwrap_or(0) + largest;
        let budget = (cuda::device_free()? + m.dit.blocks_vram()).saturating_sub(env.reserve + (1 << 29) + m.dit.step_activation_bytes(tokens));
        m.dit.reserve(budget, env.slots)?;
        // a rope table per text length, packed extras and window shape: windows can differ by an audio latent
        let mut ropes: Vec<(usize, &h3::Extra, h3::Shape, DevBuf)> = Vec::new();
        for ((_, len, _), (extra, _)) in encoded.iter().zip(&packs) {
            for s in &shapes {
                if !ropes.iter().any(|(l, e, k, _)| l == len && *e == extra && k == s) {
                    ropes.push((*len, extra, *s, m.dit.rope(*len, s, extra, r.riflex, st)?));
                }
            }
        }
        if let Some(c) = windows {
            eprintln!("context windows: {} of {} latents with {} overlapping, for {} latents", shapes.len(), c.length, c.overlap, r.shape.t);
        }
        let dit = &mut m.dit;
        let n = r.noise.len();
        let mut first = dump;
        let sigmas = &r.sampling.sigmas;
        // the DWD head decodes the positive evaluation at the schedule's last sigma above zero, as `torch.isclose` finds it
        let last = sigmas.iter().rev().copied().find(|s| *s > 0.0).unwrap_or(0.0);
        f.dwd_pixels = None;
        // the features the DWD head decodes: the last step's positive evaluation's, or with context windows, its
        // windows' blended as their denoised outputs are
        let mut dwd_features: Option<(DevBuf, (usize, usize, usize))> = None;
        let mut model = |x: &DevBuf, den: &DevBuf, sigma: f32, side: Side, e: usize| -> Result<()> {
            let u = *map[usize::from(side.negative)].get(side.entry).context("no such conditioning entry")?;
            let (ctx, text, tags) = encoded[u];
            let (extra, rows) = &packs[u];
            let at_last = (sigma - last).abs() <= 1e-8 + 1e-5 * last.abs();
            let pack = h3::Pack { tags, cond: rows.as_ref().map(|c| (c, extra)), dwd: dwd && !side.negative && at_last };
            // the first evaluation of the first positive entry is dumped
            let dumped = e == 0 && side == Side::POSITIVE;
            // the schedule's next sigma after the nearest one, as HyperFlow's ComfyUI node finds it
            let i = (0..sigmas.len()).min_by(|&a, &b| (sigmas[a] - sigma).abs().total_cmp(&(sigmas[b] - sigma).abs())).unwrap_or(0);
            let next = sigmas.get(i + 1).or(sigmas.last()).copied().unwrap_or(0.0);
            let dumping = dumped && first.is_some();
            let mut keep = |name: &str, b: &DevBuf, bytes: usize| {
                if let (true, Some(d)) = (dumped, first.as_mut()) {
                    let mut v = vec![0u8; bytes];
                    if b.download(0, &mut v, st).is_ok() {
                        d.insert(name.to_string(), ("BF16".into(), vec![bytes / 2], v));
                    }
                }
            };
            // returns the DWD features the evaluation kept, if it kept any
            let mut call = |x: &DevBuf, sh: &h3::Shape, den: &DevBuf, probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>| -> Result<Option<(DevBuf, (usize, usize, usize))>> {
                let (.., rope) = ropes.iter().find(|(l, e, k, _)| *l == text && *e == extra && k == sh).context("no rope table for this window")?;
                dit.predict(x, sh, ctx, text, pack, rope, sigma, next, den, st, probe)?;
                Ok(dit.take_dwd_features())
            };
            match windows {
                None => {
                    // a probed evaluation keeps every buffer apart
                    let probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dumping { Some(&mut keep) } else { None };
                    if let Some(kept) = call(x, &r.shape, den, probe)? {
                        dwd_features = Some(kept);
                    }
                }
                Some(c) => {
                    let mut b = vec![0u8; n * 4];
                    x.download(0, &mut b, st)?;
                    let full: Vec<f32> = b.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
                    // the windows' DWD features, `[t, th * tw * width]`, blended with the video's weights
                    let mut blend: Option<(h3window::Blend, (usize, usize, usize))> = None;
                    let fused = c.run(&full, &r.shape, |pack, w, sh| {
                        let wx = DevBuf::alloc_async(pack.len() * 4, st)?;
                        wx.upload(0, &f32_bytes(pack), st)?;
                        let wd = DevBuf::alloc_async(pack.len() * 4, st)?;
                        if let Some((feat, (t, th, tw))) = call(&wx, sh, &wd, None)? {
                            if t != w.video.len() {
                                bail!("DWD features of {t} latents for a window of {}", w.video.len());
                            }
                            let tokens = t * th * tw;
                            let width = feat.size() / 2 / tokens.max(1);
                            let mut v = vec![0u8; tokens * width * 2];
                            feat.download(0, &mut v, st)?;
                            drop(feat);
                            let v: Vec<f32> = v.chunks_exact(2).map(|h| f32::from_bits(u32::from(u16::from_le_bytes([h[0], h[1]])) << 16)).collect();
                            let (b, grid) = blend.get_or_insert_with(|| (c.video_blend(&r.shape, 1, th * tw * width), (r.shape.t, th, tw)));
                            if (grid.1, grid.2) != (th, tw) {
                                bail!("DWD features of a {th}x{tw} grid in one window and {}x{} in another", grid.1, grid.2);
                            }
                            b.add(&w.video, &v)?;
                        }
                        let mut o = vec![0u8; pack.len() * 4];
                        wd.download(0, &mut o, st)?;
                        Ok(o.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect())
                    })?;
                    den.upload(0, &f32_bytes(&fused), st)?;
                    if let Some((b, grid)) = blend {
                        // every window's evaluation keeps features or none does: an uncovered latent is an error
                        let v = b.finish()?;
                        let feat = DevBuf::alloc_async(v.len() * 2, st)?;
                        feat.upload(0, &crate::st::bf16_bytes(&v), st)?;
                        dwd_features = Some((feat, grid));
                    }
                }
            }
            if let (true, Some(d)) = (dumped, first.as_mut()) {
                let mut b = vec![0u8; n * 4];
                den.download(0, &mut b, st)?;
                d.insert("denoised0".into(), ("F32".into(), vec![n], b));
            }
            Ok(())
        };
        stage(H3Stage::Sample, 0, r.sampling.sigmas.len().saturating_sub(1));
        // the negative's entries are only read under guidance
        let pos_regions = regions(&r.positive);
        let neg_regions = if r.sampling.uses_negative() { regions(&r.negative) } else { PLAIN.to_vec() };
        let mut out = run_sampler(&r.sampling, &r.noise, [&pos_regions, &neg_regions], st, &mut stats, &mut model, &mut progress)?;
        // --ref-kv-refresh's page-locked caches go back
        dit.begin_ref_kv(0, st)?;
        if let Some((features, grid)) = dwd_features {
            if let Some(d) = first.as_mut() {
                let mut v = vec![0u8; features.size()];
                features.download(0, &mut v, st)?;
                d.insert("dwd_features".into(), ("BF16".into(), vec![v.len() / 2], v));
            }
            stage(H3Stage::DecodePixels, 0, 0);
            // the pixel head runs with the blocks out of VRAM, as a decoder does
            let t1 = Instant::now();
            st.sync()?;
            dit.park()?;
            cuda::trim_pool()?;
            let (path, ad) = m.adapter.as_ref().context("DWD features without an adapter")?;
            if f.dwd.as_ref().is_none_or(|(p, _)| p != path) {
                f.dwd = None;
                f.dwd = Some((path.clone(), h3dwd::Refiner::load(ad, env.threads, st)?));
            }
            let head = &mut f.dwd.as_mut().unwrap().1;
            head.place(cuda::device_free()?.saturating_sub(env.reserve + (3 << 30) + h3dwd::activation_bytes(grid)))?;
            let pixels = head.decode(features, grid, st)?;
            head.park()?;
            eprintln!("DWD head: {} frames of {}x{} in {:.2}s", pixels.t, pixels.w, pixels.h, t1.elapsed().as_secs_f64());
            f.dwd_pixels = Some(pixels);
        } else if dwd {
            // the clip would only decode through the VAE, which a DWD adapter isn't meant for: fail instead
            bail!("a DWD adapter's run kept no features at the schedule's last sigma above zero, so its pixel head has nothing to decode");
        }
        // the sampler carries the audio scaled onto the video schedule
        let scale = shifts.0 / shifts.1;
        for v in &mut out[r.shape.video_len()..] {
            *v /= scale;
        }
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_audio_checks_expansion_and_keeps_the_first_pair() {
        let samples = vec![0.; 17000];
        assert!(H3Audio::new(&[&samples], 1).is_err());
        assert!(H3Audio::new(&[&[1.], &[]], 32000).is_err());
        let stereo = H3Audio::new(&[&[1., 2.], &[3., 4.], &[5., 6.]], 32000).unwrap();
        assert_eq!(stereo.wave, [1., 2., 3., 4.]);
    }

    #[test]
    fn entries_share_units_by_prompt_pictures_and_keyframes() {
        let (units, map) = units([("a", 1), ("b", 1), ("a", 1), ("a", 2)], [("a", 0), ("n", 0)]);
        assert_eq!(units, [("a", 1), ("b", 1), ("a", 2), ("a", 0), ("n", 0)]);
        assert_eq!(map, [vec![0, 1, 0, 2], vec![3, 4]]);
    }

    #[test]
    fn video_blocks_are_timed_like_the_tokenizer() {
        // "%.1f" % 0.25 is "0.2"; an odd count's last frame pairs with itself
        assert_eq!(block_seconds(0, 2), "<0.2 seconds>");
        assert_eq!(block_seconds(1, 4), "<1.2 seconds>");
        assert_eq!(block_seconds(1, 3), "<1.0 seconds>");
        assert_eq!(block_seconds(0, 1), "<0.0 seconds>");
    }

    #[test]
    fn references_are_presented_like_the_tokenizer() {
        // MiniMaxH3Tokenizer on a picture, a soundtrack, a video of two frames and audio, its vision entries as IMAGE_PAD
        let want = [
            21604, 3826, 220, 16, 26818, 220, 151652, 151655, 151653, 65406, 220, 16, 26818, 220, 27, 10724, 220, 16, 26818, 220, 27, 15, 13, 17, 6486, 29, 151652, 151655, 151653, 65406,
            220, 17, 26818, 220, 9534, 366, 14755, 220, 17, 29, 448, 366, 10724, 220, 16, 29,
        ];
        let t = tokenizer::Tokenizer::new().unwrap();
        let prompt = [("continue <Audio 2> with <Video 1>".to_string(), 1.0)];
        let (ids, factors) = h3_presentation(&t, "<Picture {}>: ", 1, &[(2, true)], 1, &prompt).unwrap();
        assert_eq!(ids, want);
        assert_eq!(factors.len(), ids.len());
    }

    #[test]
    fn streamed_reference_discards_partial_grid_and_pairs_last_frame() {
        let mut builder = ReferenceVideo::new(true);
        for i in 0..21 {
            builder.push(&PromptImage { width: 32, height: 32, rgb: vec![i as f32; 32 * 32 * 3] }).unwrap();
        }
        let v = builder.finish().unwrap();
        assert_eq!((v.sampled, v.vision.len()), (1, 1));
        assert_eq!(v.vision[0][1].rgb[0], 0.0);
        let latent = v.latent.unwrap();
        assert_eq!(latent.rgb.len(), 5 * 32 * 32 * 3);
        assert_eq!(latent.rgb.last(), Some(&4.0));
    }

    #[test]
    fn reference_videos_take_the_reference_canvas() {
        assert_eq!(adapt_canvas(1920, 1080), (1344, 768));
        assert_eq!(adapt_canvas(640, 640), (768, 768));
        let frame = PromptImage { width: 640, height: 640, rgb: vec![0.5; 640 * 640 * 3] };
        // 30 frames for a 22 frame clip: cut to 22, every twelfth frame for the tower
        let v = ref2va_video(&vec![frame; 30], 22, true).unwrap();
        assert_eq!((v.sampled, v.vision.len()), (2, 1));
        let f = v.latent.unwrap();
        assert_eq!((f.width, f.height, f.frames), (640, 640, 22));
        // 21 frames fall back to the 17k + 5 grid's 5
        let frame = PromptImage { width: 64, height: 48, rgb: vec![0.5; 64 * 48 * 3] };
        let v = ref2va_video(&vec![frame; 21], 124, true).unwrap();
        assert_eq!(v.latent.unwrap().frames, 5);
        assert!(ref2va_video(&[], 22, true).is_err());
    }

    #[test]
    fn eviction_keeps_the_runs_prompts() {
        let mut cache: Vec<usize> = (0..CONTEXTS).collect();
        evict(&mut cache, |e| *e == 0);
        assert_eq!(cache, (0..CONTEXTS).filter(|&e| e != 1).collect::<Vec<_>>());
        // a run that needs more than CONTEXTS keeps them all
        let mut cache: Vec<usize> = (0..CONTEXTS + 2).collect();
        evict(&mut cache, |_| true);
        assert_eq!(cache.len(), CONTEXTS + 2);
        // and the next run trims back
        evict(&mut cache, |_| false);
        assert_eq!(cache.len(), CONTEXTS - 1);
    }
}
