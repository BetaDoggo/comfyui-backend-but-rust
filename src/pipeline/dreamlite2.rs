//! DreamLite2: text to image and edits of one or more pictures, by Base with guidance or Mobile without it (see
//! [`crate::dreamlite2`]).

use super::{remember, touch, FamilyState, Generator, Kind, SharedTe, CONTEXTS};
use crate::cuda::{DevBuf, Stream};
use crate::dreamlite2::{self as dl2, Down, Model};
use crate::dreamlite2_te::{self as te, TextEncoder};
use crate::dreamlite2_vae::{self as vae, Vae};
use crate::ffi::{k, s, P};
use crate::tokenizer::Tokenizer;
use crate::{cuda, lora, offload, st};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// A picture to edit or compose, RGB8 [height][width][3], at its own size.
#[derive(Clone)]
pub struct DreamLite2Picture {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

pub struct DreamLite2Request {
    pub prompt: String,
    pub negative: String,
    /// Multiples of 32.
    pub width: usize,
    pub height: usize,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub images: usize,
    pub steps: usize,
    /// Text guidance: 1 turns it off.
    pub cfg: f32,
    /// An edit's guidance by its pictures: 1 turns it off. Mobile takes 1 for both.
    pub image_cfg: f32,
    /// With any, an edit of these pictures, in order.
    pub pictures: Vec<DreamLite2Picture>,
}

/// What a check against the model's own code sees: (name, the first image's f32 values, latents channel first).
pub type Probe<'a> = &'a mut dyn FnMut(&str, &DevBuf, usize);

struct Text {
    rows: DevBuf,
    len: usize,
}
// Only reached through the Generator, which one thread holds at a time.
unsafe impl Sync for Text {}

#[derive(Default)]
pub(super) struct DreamLite2 {
    model: Option<(PathBuf, Model)>,
    te: Option<(PathBuf, TextEncoder)>,
    vae: Option<(PathBuf, Vae)>,
    tokenizer: Option<Tokenizer>,
    /// Latest prompts as the model's cross-attention takes them, by their text and whether they are an edit's, most
    /// recent last.
    prompts: Vec<((String, bool), Arc<Text>)>,
}

fn no_loras(loras: &[lora::Lora]) -> Result<()> {
    if !loras.is_empty() {
        return Err(lora::Unsupported("LoRAs on DreamLite2".into()).into());
    }
    Ok(())
}

impl FamilyState for DreamLite2 {
    fn set_loras(&mut self, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        no_loras(loras)
    }

    fn set_text_encoder_loras(&mut self, _shared: Option<&mut SharedTe>, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        no_loras(loras)
    }

    fn clear_prompts(&mut self) {
        self.prompts.clear();
    }

    // its attention always runs in f32
    fn set_int8_attention(&mut self, _on: bool) {}

    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        None
    }

    fn idle(&mut self) -> Result<()> {
        let st = Stream::new()?;
        if let Some((_, m)) = &mut self.model {
            m.park(&st)?;
        }
        if let Some((_, t)) = &mut self.te {
            t.park(&st)?;
        }
        if let Some((_, v)) = &mut self.vae {
            v.park(&st)?;
        }
        Ok(())
    }
}

impl super::Family {
    fn dreamlite2(&mut self) -> Option<&mut DreamLite2> {
        match self {
            super::Family::DreamLite2(f) => Some(f),
            _ => None,
        }
    }
}

/// Whether `need` bytes and the reserve are free, once cached allocations are given back.
fn fits(need: usize, reserve: usize) -> Result<bool> {
    let need = need + reserve;
    if cuda::device_free()? >= need {
        return Ok(true);
    }
    cuda::trim_pool()?;
    Ok(cuda::device_free()? >= need)
}

/// The branches a step evaluates. With pictures, the unconditional one sees blank latents in their place.
#[derive(Clone, Copy, PartialEq)]
enum Branch {
    Cond,
    PicturesOnly,
    Uncond,
}

impl Generator {
    /// Load DreamLite2's diffusion model, text encoder and autoencoder, each unless it is loaded.
    pub fn ensure_dreamlite2(&mut self, dit: &Path, te: &Path, vae: &Path) -> Result<()> {
        self.enter(Kind::DreamLite2)?;
        let st = &self.env.st;
        let f = self.family.dreamlite2().context("DreamLite2 not entered")?;
        let t0 = Instant::now();
        let mut loaded = false;
        if f.te.as_ref().is_none_or(|(p, _)| p != te) {
            st.sync()?;
            (f.te, loaded) = (None, true);
            f.prompts.clear();
            f.te = Some((te.to_path_buf(), TextEncoder::load(te, st)?));
        }
        if f.model.as_ref().is_none_or(|(p, _)| p != dit) {
            st.sync()?;
            (f.model, loaded) = (None, true);
            f.prompts.clear();
            f.model = Some((dit.to_path_buf(), Model::load(dit, st)?));
        }
        if f.vae.as_ref().is_none_or(|(p, _)| p != vae) {
            st.sync()?;
            (f.vae, loaded) = (None, true);
            f.vae = Some((vae.to_path_buf(), Vae::load(vae, st)?));
        }
        if f.tokenizer.is_none() {
            f.tokenizer = Some(Tokenizer::qwen35_marks()?);
        }
        if loaded {
            st.sync()?;
            eprintln!("DreamLite2 ready in {:.1}s", t0.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// The request's images, RGB8 [height][width][3] each. `progress(step, of)` hears each step and stops the run with
    /// [`super::Cancelled`] by returning false. `probe` sees the stages of the first image.
    pub fn generate_dreamlite2(&mut self, r: &DreamLite2Request, mut progress: impl FnMut(usize, usize) -> bool, mut probe: Option<Probe>)
        -> Result<Vec<Vec<u8>>> {
        let env = &self.env;
        env.check_size_of(r.width, r.height, dl2::TOKEN)?;
        if r.steps == 0 || r.images == 0 {
            bail!("DreamLite2 needs at least one step and one image");
        }
        let f = self.family.dreamlite2().context("no DreamLite2 model loaded")?;
        let (Some((_, m)), Some((_, te)), Some((_, vae)), Some(tok)) = (&mut f.model, &mut f.te, &mut f.vae, &f.tokenizer) else {
            bail!("no DreamLite2 model loaded");
        };
        let st = &env.st;
        let edit = !r.pictures.is_empty();
        // `sample` and `sample_edit`'s guidance as each branch's share
        let all = if edit {
            vec![(Branch::Cond, r.cfg), (Branch::PicturesOnly, r.image_cfg - r.cfg), (Branch::Uncond, 1.0 - r.image_cfg)]
        } else {
            vec![(Branch::Cond, r.cfg), (Branch::Uncond, 1.0 - r.cfg)]
        };
        let branches: Vec<(Branch, f32)> = all.into_iter().filter(|b| b.1 != 0.0).collect();
        if branches.is_empty() {
            bail!("a guidance of {} leaves DreamLite2 nothing to follow", r.cfg);
        }

        m.restore(st)?;
        let t0 = Instant::now();
        let mut texts = Vec::new();
        for &(b, _) in &branches {
            let key = ((if b == Branch::Cond { &r.prompt } else { &r.negative }).trim().to_owned(), edit);
            if !touch(&mut f.prompts, |(k, _)| *k == key) {
                let (ids, drop, cut) = te::prompt_ids(tok, &key.0, edit)?;
                if cut {
                    eprintln!("the prompt is longer than DreamLite2 reads: only its first {} tokens count", ids.len() - drop);
                }
                te.restore(st)?;
                let states = te.encode(&ids, st)?;
                let len = ids.len() - drop;
                let kept = DevBuf::alloc(len * dl2::TEXT * 4)?;
                cuda::memcpy_d2d(kept.ptr(), states.at(drop * dl2::TEXT * 4), kept.size(), st)?;
                if let Some(p) = probe.as_deref_mut() {
                    p(if b == Branch::Cond { "text" } else { "negative_text" }, &kept, len * dl2::TEXT);
                }
                let rows = m.project_text(kept.ptr(), len, st)?;
                remember(&mut f.prompts, (key, Arc::new(Text { rows, len })), CONTEXTS);
            }
            texts.push(f.prompts.last().unwrap().1.clone());
        }
        st.sync()?;
        eprintln!("prompt: {} branches in {:.0} ms", branches.len(), t0.elapsed().as_secs_f64() * 1e3);

        // the text encoder is done until the next prompt, so it is what makes room
        let work = dl2::step_bytes(r.width, r.height, r.pictures.len()).max(vae::work_bytes(r.width, r.height));
        if !fits(work, env.reserve)? {
            te.park(st)?;
        }
        vae.restore(st)?;
        let (h, w) = (r.height / dl2::SCALE, r.width / dl2::SCALE);
        let n = h * w * dl2::LAT;
        // latents as a dump has them
        let mut show = |name: &str, x: &DevBuf, positions: usize, st: &Stream| -> Result<()> {
            if let Some(p) = probe.as_deref_mut() {
                let planes = DevBuf::alloc(positions * dl2::LAT * 4)?;
                vae::latent_layout(x.ptr(), planes.ptr(), positions, false, st)?;
                p(name, &planes, positions * dl2::LAT);
            }
            Ok(())
        };
        let mut pictures = Vec::new();
        for (i, p) in r.pictures.iter().enumerate() {
            let (pw, ph) = dl2::picture_size(i, p.width, p.height, (r.width, r.height));
            let rgb = crate::pil::pil_lanczos(&p.rgb, p.width, p.height, pw, ph);
            let latent = vae.encode(&rgb, pw, ph, st)?;
            let size = (ph / dl2::SCALE, pw / dl2::SCALE);
            show(&format!("reference_{i}"), &latent, size.0 * size.1, st)?;
            pictures.push((latent, size));
        }
        let blank = if edit && branches.iter().any(|b| b.0 == Branch::Uncond) {
            let z = DevBuf::alloc(n * 4)?;
            k!(gpu_zero_f32(z.ptr(), n as i64, s(st)))?;
            Some(z)
        } else {
            None
        };

        let sigmas = dl2::sigmas(r.steps, r.width, r.height);
        let mut out = Vec::with_capacity(r.images);
        let (x, planes) = (DevBuf::alloc(n * 4)?, DevBuf::alloc(n * 4)?);
        let preds: Vec<DevBuf> = branches.iter().map(|_| DevBuf::alloc(n * 4)).collect::<Result<_>>()?;
        for image in 0..r.images {
            m.restore(st)?;
            planes.upload(0, &st::f32_bytes(&crate::sampling::torch_randn(r.seed.wrapping_add(image as u64), n)), st)?;
            vae::latent_layout(planes.ptr(), x.ptr(), h * w, true, st)?;
            for (i, &sigma) in sigmas.iter().enumerate() {
                let step = m.step((sigma * 1000.0) as f32, st)?;
                // the branches differ only in the transformer's prompt and pictures: the way down is shared
                let target = m.down(x.ptr(), h, w, &step, st)?;
                let tokens = |of: &DevBuf, (h, w): (usize, usize)| m.down(of.ptr(), h, w, &step, st);
                let seen: Vec<Down> = pictures.iter().map(|(p, size)| tokens(p, *size)).collect::<Result<_>>()?;
                let unseen: Vec<Down> = match &blank {
                    Some(z) => pictures.iter().map(|(_, size)| tokens(z, *size)).collect::<Result<_>>()?,
                    None => Vec::new(),
                };
                for (((b, _), text), pred) in branches.iter().zip(&texts).zip(&preds) {
                    let from = if *b == Branch::Uncond { &unseen } else { &seen };
                    let with: Vec<_> = from.iter().zip(&pictures).map(|(d, p)| (d, p.1)).collect();
                    m.predict(&target, h, w, &with, &text.rows, text.len, &step, pred.ptr(), st)?;
                    if i == 0 && image == 0 {
                        let name = match b {
                            Branch::Cond => "prediction",
                            Branch::PicturesOnly => "pictures",
                            Branch::Uncond => "blank",
                        };
                        show(name, pred, h * w, st)?;
                    }
                }
                // Euler over the guided prediction: x + (next - sigma) * prediction
                let d = (sigmas.get(i + 1).copied().unwrap_or(0.0) - sigma) as f32;
                let ptrs: Vec<P> = std::iter::once(&x).chain(&preds).map(|b| b.ptr() as P).collect();
                let coefs: Vec<f32> = std::iter::once(1.0).chain(branches.iter().map(|b| d * b.1)).collect();
                k!(gpu_lincomb(x.ptr(), n as i64, ptrs.len() as i32, ptrs.as_ptr(), coefs.as_ptr(), s(st)))?;
                st.sync()?;
                if !progress(i + 1, sigmas.len()) {
                    return Err(super::Cancelled.into());
                }
            }
            if image == 0 {
                show("latent", &x, h * w, st)?;
            }
            if !fits(vae::work_bytes(r.width, r.height), env.reserve)? {
                m.park(st)?;
            }
            out.push(vae.decode(&x, w, h, st)?);
        }
        Ok(out)
    }
}
