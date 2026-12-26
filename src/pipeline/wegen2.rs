//! WeGen2: one file holds the model, its tokenizer and its pixel patchify and unpatchify; there is no VAE or separate
//! text encoder, and the sampler is the model's own (see [`crate::wegen2`]).

use super::{remember, touch, FamilyState, Generator, Kind, SharedTe, CONTEXTS};
use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, s, P};
use crate::wegen2::{self, Context, Model, Picture, Rescale, Segment};
use crate::{lora, offload, st};
use anyhow::{bail, Context as _, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub struct WegenRequest {
    pub prompt: String,
    /// Multiples of 32.
    pub width: usize,
    pub height: usize,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub images: usize,
    /// Schedule points: `steps - 1` Euler updates, as the model counts them.
    pub steps: usize,
    /// Text guidance: 1 turns it off.
    pub text_guidance: f32,
    /// An edit's guidance by its pictures: 1 turns it off. Needs text guidance above 1.
    pub image_guidance: f32,
    /// None: the model's choice, global for text to image and per token of the text guidance for edits.
    pub rescale: Option<Rescale>,
    /// With any, an edit of these pictures, in order.
    pub pictures: Vec<Picture>,
    /// Int8 attention instead of flash. Flash is WeGen2's default: an edit's branch with both text and pictures
    /// amplifies int8's rounding.
    pub int8_attention: bool,
}

#[derive(Default)]
pub(super) struct Wegen {
    model: Option<(PathBuf, Model)>,
    /// Latest prompts' contexts, by their segments and their pictures' fingerprints, most recent last.
    prompts: Vec<((Vec<Segment>, Vec<u64>), Arc<Context>)>,
}

fn no_loras(loras: &[lora::Lora]) -> Result<()> {
    if !loras.is_empty() {
        return Err(lora::Unsupported("LoRAs on WeGen2".into()).into());
    }
    Ok(())
}

impl FamilyState for Wegen {
    fn set_loras(&mut self, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        no_loras(loras)
    }

    fn set_text_encoder_loras(&mut self, _shared: Option<&mut SharedTe>, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        no_loras(loras)
    }

    fn clear_prompts(&mut self) {
        self.prompts.clear();
    }

    fn set_int8_attention(&mut self, on: bool) {
        if let Some((_, m)) = &mut self.model {
            m.int8_attn = on;
        }
    }

    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        None
    }

    /// The experts in VRAM stay: refilling them from RAM costs more than the idle VRAM is worth.
    fn idle(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A prompt's context, from the cache or encoded: `segs` after nothing.
fn context(f: &mut Wegen, segs: Vec<Segment>, pictures: &[Picture], st: &Stream) -> Result<Arc<Context>> {
    let prints = segs.iter().filter_map(|s| match s {
        Segment::Picture(i) => Some(pictures[*i].fingerprint()),
        Segment::Text(_) => None,
    }).collect::<Vec<_>>();
    let key = (segs, prints);
    if touch(&mut f.prompts, |(k, _)| *k == key) {
        return Ok(f.prompts.last().unwrap().1.clone());
    }
    let (_, m) = f.model.as_mut().context("no WeGen2 model loaded")?;
    let c = Arc::new(m.encode(&key.0, pictures, st)?);
    remember(&mut f.prompts, (key, c.clone()), CONTEXTS);
    Ok(c)
}

impl Generator {
    /// Load WeGen2 unless `path` is loaded. Other families go first: its experts take the VRAM that is free.
    pub fn ensure_wegen2(&mut self, path: &Path) -> Result<()> {
        super::needs_sm80("WeGen2")?;
        self.enter(Kind::Wegen)?;
        let max_tokens = (self.env.max_width / wegen2::STRIDE) * (self.env.max_height / wegen2::STRIDE);
        let super::Family::Wegen(f) = &mut self.family else { unreachable!() };
        if f.model.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        f.model = None;
        f.prompts.clear();
        crate::cuda::trim_pool()?;
        let t0 = Instant::now();
        let mut m = Model::load(path, self.env.threads, self.env.reserve, max_tokens.max(1024), self.env.lossy, &self.env.st)?;
        m.attn_variant = self.env.attn_variant;
        eprintln!("WeGen2 ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some((path.to_path_buf(), m));
        Ok(())
    }

    /// The request's images, RGB8 [height][width][3] each. `progress(step, of)` hears each step and stops the run with
    /// [`super::Cancelled`] by returning false.
    pub fn generate_wegen2(&mut self, r: &WegenRequest, mut progress: impl FnMut(usize, usize) -> bool) -> Result<Vec<Vec<u8>>> {
        self.env.check_size_of(r.width, r.height, wegen2::STRIDE)?;
        let (th, tw) = wegen2::grid(r.width, r.height)?;
        if r.steps < 2 || r.images == 0 {
            bail!("WeGen2 needs at least 2 schedule points and one image");
        }
        if !(r.text_guidance.is_finite() && r.text_guidance >= 1.0 && r.image_guidance.is_finite() && r.image_guidance >= 1.0) {
            bail!("WeGen2's guidance scales are at least 1");
        }
        let edit = !r.pictures.is_empty();
        if r.image_guidance > 1.0 && r.text_guidance <= 1.0 {
            bail!("WeGen2's image guidance needs text guidance above 1");
        }
        if r.image_guidance > 1.0 && !edit {
            bail!("WeGen2's image guidance needs reference pictures");
        }
        let rescale = r.rescale.unwrap_or(if edit { Rescale::TextChannel } else { Rescale::Global });
        let st = &self.env.st;
        let super::Family::Wegen(f) = &mut self.family else { bail!("no WeGen2 model loaded") };
        let (_, m) = f.model.as_mut().context("no WeGen2 model loaded")?;
        if m.int8_attn != r.int8_attention {
            // the kept prompts were made with the other attention
            m.int8_attn = r.int8_attention;
            f.prompts.clear();
        }
        let (_, m) = f.model.as_ref().context("no WeGen2 model loaded")?;
        let ids = wegen2::text_ids(m.tokenizer(), &r.prompt)?;
        let t0 = Instant::now();
        // the branches: the prompt after the pictures; the pictures alone; the prompt alone
        let pics: Vec<Segment> = (0..r.pictures.len()).map(Segment::Picture).collect();
        let mut segs = pics.clone();
        segs.push(Segment::Text(ids.clone()));
        let mut ctxs = vec![context(f, segs, &r.pictures, st)?];
        let text = r.text_guidance > 1.0;
        let image = r.image_guidance > 1.0;
        if text {
            ctxs.push(if pics.is_empty() { Arc::new(Context::empty()) } else { context(f, pics, &r.pictures, st)? });
        }
        if image {
            ctxs.push(context(f, vec![Segment::Text(ids)], &r.pictures, st)?);
        }
        st.sync()?;
        eprintln!("WeGen2 prompt: {} branches in {:.0} ms", ctxs.len(), t0.elapsed().as_secs_f64() * 1e3);

        let (_, m) = f.model.as_mut().context("no WeGen2 model loaded")?;
        let n = th * tw;
        let vals = n * 3 * wegen2::STRIDE * wegen2::STRIDE;
        let (_, times, deltas) = wegen2::schedule(n, r.steps);
        let refs: Vec<&Context> = ctxs.iter().map(|c| c.as_ref()).collect();
        let v: Vec<DevBuf> = refs.iter().map(|_| DevBuf::alloc(vals * 4)).collect::<Result<_>>()?;
        let dump = std::env::var_os("WEGEN2_DUMP").map(PathBuf::from);
        let mut out = Vec::with_capacity(r.images);
        for i in 0..r.images {
            let seed = r.seed.wrapping_add(i as u64);
            let noise = crate::sampling::torch_randn(seed, vals);
            let x = DevBuf::alloc(vals * 4)?;
            x.upload(0, &st::f32_bytes(&noise), st)?;
            for step in 0..times.len() {
                // guidance runs at every step: the model's default interval
                m.velocity(&x, times[step], th, tw, &refs, &v, st)?;
                if let Some(d) = dump.as_ref().filter(|_| i == 0 && step == 0) {
                    std::fs::create_dir_all(d)?;
                    for (j, b) in v.iter().enumerate() {
                        let got = wegen2::download_tokens(b, n, st)?;
                        std::fs::write(d.join(format!("v0_{j}.f32")), st::f32_bytes(&got))?;
                    }
                }
                let ones = vec![1f32; n];
                let ratio = if !text {
                    ones
                } else {
                    // text = uncond + g (cond - uncond), into the second branch
                    let c = |j: usize| v[j].ptr() as P;
                    let (p, w) = ([c(0), c(1)], [r.text_guidance, 1.0 - r.text_guidance]);
                    k!(gpu_lincomb(v[1].ptr(), vals as i64, 2, p.as_ptr(), w.as_ptr(), s(st)))?;
                    let cond = wegen2::row_sumsq(v[0].ptr(), n, st)?;
                    let mut ratio = ones.clone();
                    if rescale == Rescale::TextChannel {
                        let t = wegen2::row_sumsq(v[1].ptr(), n, st)?;
                        wegen2::scale_rows(&v[1], &wegen2::rescale_ratios(&cond, &t, true, 0.0), st)?;
                    }
                    if image {
                        // guided = without_images + g (text - without_images), into the second branch
                        let (p, w) = ([c(1), c(2)], [r.image_guidance, 1.0 - r.image_guidance]);
                        k!(gpu_lincomb(v[1].ptr(), vals as i64, 2, p.as_ptr(), w.as_ptr(), s(st)))?;
                    }
                    if rescale != Rescale::TextChannel {
                        let g = wegen2::row_sumsq(v[1].ptr(), n, st)?;
                        ratio = wegen2::rescale_ratios(&cond, &g, rescale == Rescale::Channel, 0.0);
                    }
                    ratio
                };
                wegen2::euler(&x, &v[if text { 1 } else { 0 }], &ratio, deltas[step], st)?;
                if !progress(step + 1, times.len()) {
                    return Err(super::Cancelled.into());
                }
            }
            let tokens = wegen2::download_tokens(&x, n, st)?;
            if tokens.iter().any(|v| !v.is_finite()) {
                bail!("WeGen2 made nonfinite pixels");
            }
            if let Some(d) = dump.as_ref().filter(|_| i == 0) {
                std::fs::write(d.join("final.f32"), st::f32_bytes(&tokens))?;
            }
            out.push(wegen2::to_rgb8(&tokens, th, tw));
        }
        Ok(out)
    }
}
