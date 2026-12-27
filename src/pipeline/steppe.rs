//! Steppe's latent upscalers and translators, and AyVAE, the VAE most of them end in.
//!
//! Like SeedVR2 and RelayVSR they live beside whichever family is loaded: SwarmUI upscales another model's latent in the
//! same job.

use super::Generator;
use crate::ayvae::{AyVae, Effort, TileSize, CELL};
use crate::cuda;
use crate::steppe::{self, Info, Opacity, Settings, AY};
use crate::{comfy_memory, st};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// VRAM the tiles leave alone.
const RESERVE: usize = 384 << 20;

pub(super) struct Model {
    path: PathBuf,
    net: steppe::Model,
    st: st::SafeTensors,
}

/// Latents as ComfyUI's `LATENT` holds them, f32 [count][channels][h][w].
pub struct Latents<'a> {
    pub data: &'a [f32],
    pub count: usize,
    pub h: usize,
    pub w: usize,
}

/// A run's latents, with their size.
pub struct SteppeOutput {
    pub data: Vec<f32>,
    pub channels: usize,
    pub h: usize,
    pub w: usize,
}

impl Generator {
    /// Load the Steppe upscaler or translator at `path` unless it is loaded, and the AyVAE at `vae` if it reads or
    /// writes opacity, which is relative to that file's.
    pub fn ensure_steppe(&mut self, path: &Path, vae: Option<&Path>) -> Result<&Info> {
        if self.steppe.as_ref().is_none_or(|m| m.path != path) {
            let env = &self.env;
            env.st.sync()?;
            self.steppe = None;
            let t0 = Instant::now();
            let file = st::SafeTensors::open(path)?;
            let budget = if env.comfy { usize::MAX } else { 0 };
            let net = steppe::Model::load(&file, budget, env.slots, env.threads, &env.st)?;
            eprintln!("Steppe {} ready in {:.1}s", net.info.name, t0.elapsed().as_secs_f64());
            self.steppe = Some(Model { path: path.to_path_buf(), net, st: file });
        }
        if self.steppe.as_ref().is_some_and(|m| m.net.needs_opacity()) {
            let vae = vae.context("this Steppe model needs ayvae_2d.safetensors in the VAE folder, whose opacity its latents are relative to")?;
            self.ensure_ayvae(vae)?;
        }
        Ok(&self.steppe.as_ref().unwrap().net.info)
    }

    /// Open the AyVAE at `path` unless it is open. Its networks load as they are used.
    pub fn ensure_ayvae(&mut self, path: &Path) -> Result<()> {
        if self.ayvae.as_ref().is_none_or(|(p, _)| p != path) {
            self.env.st.sync()?;
            self.ayvae = None;
            self.ayvae = Some((path.to_path_buf(), AyVae::open(path)?));
        }
        Ok(())
    }

    /// Latents through the loaded Steppe model, each seeded by its place in the batch. `pass` hears each evaluation, as
    /// (done, of), and can stop the run.
    pub fn run_steppe(&mut self, x: &Latents, set: &Settings, mut pass: impl FnMut(usize, usize) -> Result<()>) -> Result<SteppeOutput> {
        let need = self.steppe.as_ref().context("no Steppe model loaded")?.net.activation_bytes(x.h, x.w);
        self.make_room(need)?;
        let env = &self.env;
        let m = self.steppe.as_mut().unwrap();
        let per = m.net.info.input().channels * x.h * x.w;
        if x.count == 0 || x.data.len() != x.count * per {
            bail!("{} values for {} latents of {per}", x.data.len(), x.count);
        }
        env.plan(&mut m.net.blocks, &m.st, need)?;
        let st = &env.st;
        let total = x.count * m.net.passes(set);
        let t0 = Instant::now();
        let (channels, h, w) = m.net.output_shape(x.h, x.w);
        let mut data = Vec::with_capacity(x.count * channels * h * w);
        let mut done = 0;
        let scale = self.ayvae.as_ref().map(|(_, v)| v.alpha_scale().to_vec());
        let mut run = || -> Result<()> {
            for (i, latent) in x.data.chunks_exact(per).enumerate() {
                let ayvae = &mut self.ayvae;
                let mut opaque = |h: usize, w: usize| ayvae.as_mut().context("no AyVAE loaded")?.1.opaque(h, w, st);
                let opacity = scale.as_ref().map(|scale| Opacity { scale, opaque: &mut opaque });
                data.extend(m.net.run(latent, x.h, x.w, i, set, opacity, st, &mut || {
                    done += 1;
                    pass(done, total)
                })?);
            }
            Ok(())
        };
        let ran = run();
        if !env.comfy {
            env.st.sync()?;
            m.net.blocks.set_resident(0, 1, &m.st)?;
            cuda::trim_pool()?;
        }
        ran?;
        eprintln!("Steppe {}: {} latents of {}x{} to {w}x{h} in {:.0} ms", m.net.info.name, x.count, x.w, x.h, t0.elapsed().as_secs_f64() * 1e3);
        Ok(SteppeOutput { data, channels, h, w })
    }

    /// VRAM AyVAE's tiles may use for `need` bytes of activations: what is free once the models that can go have gone.
    fn tile_budget(&mut self, need: usize) -> Result<usize> {
        self.make_room(need + RESERVE)?;
        let held = if self.env.comfy { comfy_memory::resident_bytes() } else { 0 };
        Ok((cuda::device_free()? + held).saturating_sub(RESERVE).max(256 << 20))
    }

    /// Pictures of `h` x `w` pixels, f32 [count][h][w][channels] from 0 to 1, to AyVAE latents, f32
    /// [count][48][h / 8][w / 8]. `alpha` is their opacity, [count][h][w]. Both sides are multiples of 8.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ayvae(&mut self, pixels: &[f32], channels: usize, h: usize, w: usize, alpha: Option<&[f32]>, tiles: TileSize,
        mut tick: impl FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        let (lh, lw) = (h / CELL, w / CELL);
        let budget = self.tile_budget(AyVae::activation_bytes(lh, lw, None))?;
        let vae = &mut self.ayvae.as_mut().context("no AyVAE loaded")?.1;
        let count = pixels.len() / (h * w * channels).max(1);
        let total = count * AyVae::tile_count(lh, lw, None, tiles, budget) * if alpha.is_some() { 2 } else { 1 };
        let t0 = Instant::now();
        let mut done = 0;
        let mut out = Vec::with_capacity(count * AY * lh * lw);
        for (i, px) in pixels.chunks_exact((h * w * channels).max(1)).enumerate() {
            let a = alpha.map(|a| &a[i * h * w..][..h * w]);
            out.extend(vae.encode(px, channels, h, w, a, tiles, budget, &self.env.st, || {
                done += 1;
                tick(done, total)
            })?);
        }
        eprintln!("AyVAE encode of {count} at {w}x{h}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(out)
    }

    /// AyVAE latents, f32 [count][48][h][w], to pictures, f32 [count][8h][8w][3], or 4 channels with `alpha`.
    pub fn decode_ayvae(&mut self, x: &Latents, effort: Effort, alpha: bool, tiles: TileSize, mut tick: impl FnMut(usize, usize) -> Result<()>)
        -> Result<Vec<f32>> {
        if !self.env.comfy {
            if let Some(m) = &mut self.steppe {
                m.net.blocks.set_resident(0, 1, &m.st)?;
            }
        }
        let budget = self.tile_budget(AyVae::activation_bytes(x.h, x.w, Some(effort)))?;
        let vae = &mut self.ayvae.as_mut().context("no AyVAE loaded")?.1;
        let t0 = Instant::now();
        // the full decoder goes over each tile twice for opacity
        let total = x.count * AyVae::tile_count(x.h, x.w, Some(effort), tiles, budget) * if alpha && effort == Effort::High { 2 } else { 1 };
        let mut done = 0;
        let mut out = Vec::new();
        for z in x.data.chunks_exact((AY * x.h * x.w).max(1)) {
            out.extend(vae.decode(z, x.h, x.w, effort, alpha, tiles, budget, &self.env.st, || {
                done += 1;
                tick(done, total.max(done))
            })?);
        }
        eprintln!("AyVAE decode of {} at {}x{}: {:.0} ms", x.count, x.w * CELL, x.h * CELL, t0.elapsed().as_secs_f64() * 1e3);
        Ok(out)
    }

    /// Steppe's blocks and AyVAE's networks out of VRAM (the legacy planner's idle release).
    pub(super) fn steppe_idle(&mut self) -> Result<()> {
        if let Some(m) = &mut self.steppe {
            m.net.blocks.set_resident(0, 1, &m.st)?;
        }
        if let Some((_, v)) = &mut self.ayvae {
            v.release();
        }
        Ok(())
    }
}
