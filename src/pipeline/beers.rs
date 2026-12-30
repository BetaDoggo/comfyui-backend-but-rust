//! Beers-CPT: one model holds the language model, its vision tower and the diffusion heads, and draws in pixels. There
//! is no VAE or separate text encoder; the sampler is the model's own (see [`crate::beers`]).

use super::{remember, touch, FamilyState, Generator, Kind, SharedTe, CONTEXTS};
use crate::beers::{self, Model, Picture, Piece, Prefix};
use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, s, P};
use crate::{cuda, lora, offload, st};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub struct BeersRequest {
    pub prompt: String,
    /// Empty: the model's unconditional branch, which has no prompt at all.
    pub negative: String,
    /// Multiples of 32.
    pub width: usize,
    pub height: usize,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub images: usize,
    pub steps: usize,
    pub shift: f64,
    /// Text guidance: 1 turns it off.
    pub cfg: f32,
    /// An edit's guidance by its pictures (`image_cfg_scale`): 1 drops the unconditional branch.
    pub image_cfg: f32,
    pub kappa: f64,
    /// With any, an edit of these pictures.
    pub pictures: Vec<Picture>,
    /// The first image's starting state in place of its seed's noise, already scaled ([n][768]): a reference dump's.
    pub noise: Option<Vec<f32>>,
}

/// What a check against the model's own code sees: (name, the first image's values, f32 or bf16).
pub type Probe<'a> = &'a mut dyn FnMut(&str, &DevBuf, usize, bool);

#[derive(Default)]
pub(super) struct Beers {
    model: Option<(PathBuf, Model)>,
    /// Latest prompts' keys and values, by their pieces and their pictures' fingerprints, most recent last.
    prompts: Vec<((Vec<Piece>, Vec<u64>), Arc<Prefix>)>,
}

fn no_loras(loras: &[lora::Lora]) -> Result<()> {
    if !loras.is_empty() {
        return Err(lora::Unsupported("LoRAs on Beers".into()).into());
    }
    Ok(())
}

impl FamilyState for Beers {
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
        self.model.as_mut().map(|(_, m)| m.blocks_and_file())
    }

    fn idle(&mut self) -> Result<()> {
        if let Some((_, m)) = &mut self.model {
            let (blocks, st) = m.blocks_and_file();
            blocks.set_resident(0, 1, st)?;
        }
        Ok(())
    }
}

impl super::Family {
    fn beers(&mut self) -> Option<&mut Beers> {
        match self {
            super::Family::Beers(f) => Some(f),
            _ => None,
        }
    }
}

/// A prompt's tokens, as the model's own sequence builders make them: text to image (with its instruction), an edit
/// (pictures then text), an edit's picture-only branch, or the unconditional branch of either, which an empty
/// negative prompt makes no prompt at all.
fn pieces(m: &Model, text: &str, pictures: usize, branch: Branch) -> Result<Vec<Piece>> {
    let tok = m.tokenizer();
    Ok(match branch {
        Branch::Cond if pictures > 0 => beers::edit_pieces(tok, text, pictures, false)?,
        Branch::ImageOnly => beers::edit_pieces(tok, text, pictures, true)?,
        Branch::Uncond if text.is_empty() => Vec::new(),
        _ => beers::prompt_ids(tok, text, beers::INSTRUCTION)?.into_iter().map(Piece::Token).collect(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Branch {
    Cond,
    ImageOnly,
    Uncond,
}

impl Generator {
    /// Load Beers-CPT from one of its shards (or its folder) unless it is loaded.
    pub fn ensure_beers(&mut self, path: &Path) -> Result<()> {
        // either shard is the same model
        let path = &st::first_shard(&beers::shard_path(path)?);
        self.enter(Kind::Beers)?;
        let env = &self.env;
        let f = self.family.beers().context("Beers not entered")?;
        if f.model.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        env.st.sync()?;
        f.model = None;
        f.prompts.clear();
        cuda::trim_pool()?;
        let t0 = Instant::now();
        let free = cuda::device_free()?;
        let need = beers::step_bytes(env.max_height / beers::PATCH, env.max_width / beers::PATCH, 512, 1);
        let budget = free.saturating_sub(env.reserve + (256 << 20) + need);
        let mut m = Model::load(path, budget, env.slots, env.threads, &env.st)?;
        m.int8_attn = env.int8_attn;
        m.attn_variant = env.attn_variant;
        eprintln!("Beers ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some((path.to_path_buf(), m));
        Ok(())
    }

    /// The request's images, RGB8 [height][width][3] each. `progress(step, of)` hears each step and stops the run with
    /// [`super::Cancelled`] by returning false. `probe` sees the first step's stages of the first image.
    pub fn generate_beers(&mut self, r: &BeersRequest, mut progress: impl FnMut(usize, usize) -> bool, mut probe: Option<Probe>)
        -> Result<Vec<Vec<u8>>> {
        let env = &self.env;
        env.check_size_of(r.width, r.height, beers::TOKEN)?;
        if r.steps == 0 || r.images == 0 {
            bail!("Beers needs at least one step and one image");
        }
        let f = self.family.beers().context("no Beers model loaded")?;
        let (_, m) = f.model.as_mut().context("no Beers model loaded")?;
        let st = &env.st;
        let (gh, gw) = (r.height / beers::PATCH, r.width / beers::PATCH);
        let n = gh * gw * 3 * beers::PATCH * beers::PATCH;
        let edit = !r.pictures.is_empty();
        let guided = r.cfg != 1.0 || edit && r.image_cfg != 1.0;
        // the branches each step evaluates, the conditional first
        let mut branches = vec![Branch::Cond];
        if guided && edit {
            branches.push(Branch::ImageOnly);
        }
        if guided && !(edit && r.image_cfg == 1.0) {
            branches.push(Branch::Uncond);
        }
        let t0 = Instant::now();
        let mut prefixes = Vec::new();
        for &b in &branches {
            let text = if b == Branch::Uncond { &r.negative } else { &r.prompt };
            let pcs = pieces(m, text, r.pictures.len(), b)?;
            let pics: &[Picture] = if b == Branch::Uncond { &[] } else { &r.pictures };
            let key = (pcs, pics.iter().map(Picture::fingerprint).collect::<Vec<_>>());
            if touch(&mut f.prompts, |(k, _)| *k == key) {
                prefixes.push(f.prompts.last().unwrap().1.clone());
                continue;
            }
            let p = Arc::new(m.encode(&key.0, pics, st)?);
            remember(&mut f.prompts, (key, p.clone()), CONTEXTS);
            prefixes.push(p);
        }
        st.sync()?;
        eprintln!("prompt: {} branches in {:.0} ms", branches.len(), t0.elapsed().as_secs_f64() * 1e3);

        let longest = prefixes.iter().map(|p| p.len).max().unwrap_or(0);
        let held: usize = prefixes.iter().map(|p| Prefix::bytes(p.len)).sum();
        let per_image = beers::step_bytes(gh, gw, longest, 1) + 4 * n * 4;
        let together = env.batch_fit(&m.blocks, r.images, held, per_image)?;
        let (blocks, file) = m.blocks_and_file();
        env.plan(blocks, file, together * per_image)?;
        let sigmas = beers::sigmas(r.steps, r.shift, r.kappa)?;
        let scale = beers::noise_scale(gh, gw);
        let mut out = Vec::with_capacity(r.images);
        let mut first = 0;
        while first < r.images {
            let b = together.min(r.images - first);
            let mut noise = Vec::with_capacity(b * n);
            for i in 0..b {
                match (&r.noise, first + i) {
                    (Some(v), 0) => {
                        if v.len() != n {
                            bail!("a starting state of {} values, expected {n}", v.len());
                        }
                        noise.extend_from_slice(v);
                    }
                    _ => noise.extend(crate::sampling::torch_randn(r.seed.wrapping_add((first + i) as u64), n).into_iter().map(|v| v * scale)),
                }
            }
            let x = DevBuf::alloc(b * n * 4)?;
            x.upload(0, &crate::st::f32_bytes(&noise), st)?;
            let preds: Vec<DevBuf> = branches.iter().map(|_| DevBuf::alloc(b * n * 4)).collect::<Result<_>>()?;
            for (i, &sigma) in sigmas.iter().enumerate() {
                for (j, pf) in prefixes.iter().enumerate() {
                    let pr = if i == 0 && j == 0 && first == 0 { probe.as_deref_mut() } else { None };
                    m.predict(&x, b, gh, gw, pf, sigma, &preds[j], st, pr)?;
                }
                // the guided prediction (`_run_denoising_loop`), into the first
                let c = |j: usize| preds[j].ptr() as P;
                let (ptrs, coefs): (Vec<P>, Vec<f32>) = match branches.len() {
                    1 => (vec![c(0)], vec![1.0]),
                    // text guidance, or an edit's with image_cfg 1: the second branch is the one it leaves out
                    2 => (vec![c(0), c(1)], vec![r.cfg, 1.0 - r.cfg]),
                    _ => (vec![c(0), c(1), c(2)], vec![r.cfg, r.image_cfg - r.cfg, 1.0 - r.image_cfg]),
                };
                if branches.len() > 1 {
                    if let Some(p) = probe.as_deref_mut().filter(|_| i == 0 && first == 0) {
                        for (j, &br) in branches.iter().enumerate().skip(1) {
                            p(if br == Branch::Uncond { "uncond_x0" } else { "img_only_x0" }, &preds[j], n, false);
                        }
                    }
                    k!(gpu_lincomb(preds[0].ptr(), (b * n) as i64, ptrs.len() as i32, ptrs.as_ptr(), coefs.as_ptr(), s(st)))?;
                }
                // Euler on the clean prediction: x + (x - x0) / sigma * (next - sigma)
                let next = sigmas.get(i + 1).copied().unwrap_or(0.0);
                let d = (next - sigma) / sigma;
                let (ptrs, coefs) = ([x.ptr() as P, preds[0].ptr() as P], [1.0 + d, -d]);
                k!(gpu_lincomb(x.ptr(), (b * n) as i64, 2, ptrs.as_ptr(), coefs.as_ptr(), s(st)))?;
                if let Some(p) = probe.as_deref_mut().filter(|_| i == 0 && first == 0) {
                    p("guided_x0", &preds[0], n, false);
                    p("state1", &x, n, false);
                }
                st.sync()?;
                if !progress(i + 1, sigmas.len()) {
                    return Err(super::Cancelled.into());
                }
            }
            let mut host = vec![0u8; b * n * 4];
            x.download(0, &mut host, st)?;
            st.sync()?;
            let state: Vec<f32> = host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            for i in 0..b {
                out.push(beers::to_rgb8(&state[i * n..(i + 1) * n], gh, gw));
            }
            first += b;
        }
        Ok(out)
    }
}
