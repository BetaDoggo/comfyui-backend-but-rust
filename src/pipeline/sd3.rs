//! SD 3's and 3.5's text encoders, as ComfyUI's `SD3ClipModel` joins them. The diffusion model, its VAE (FLUX.1's with
//! another scale) and the sampling are [`super::flux`]'s.

use super::flux::{t5_rows, t5_tokens};
use super::sd::{encode_weighted, g_chunks, G_PAD};
use super::{scale_rows, Prompt};
use crate::clip::{has_clip_g, has_clip_l, with_loras, Clip};
use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::sd3::{CONTEXT, POOLED};
use crate::tokenizer::{self, ClipTokenizer, T5Tokenizer, CLIP_CHUNK, CLIP_END};
use crate::{formats, lora, st, t5};
use anyhow::{ensure, Result};
use std::path::{Path, PathBuf};

/// CLIP-L's width, whose columns come before bigG's.
const L: usize = 768;
const G: usize = 1280;
/// T5's prompts are padded to this, where FLUX.1's take 256.
const T5_TOKENS: usize = 77;
/// VRAM the encoders take at once at most, bigG in fp16 with its scratch or one of T5's matrices in float32, and their
/// activations.
pub(super) const ROOM: usize = 1700 << 20;

/// Any of CLIP-L, CLIP-G and T5-XXL, each from a file of its own or from one that holds several. What is missing counts as
/// zeros, or as no rows for T5, as in ComfyUI. T5 reads its file as it runs, and the CLIPs are loaded for each prompt.
pub(super) struct Encoders {
    paths: [Option<PathBuf>; 3],
    l: Option<st::SafeTensors>,
    g: Option<st::SafeTensors>,
    /// What LoRAs make of the CLIPs' files, once there have been any
    patched: [Option<st::SafeTensors>; 2],
    loras: [lora::State; 2],
    t5: Option<t5::T5>,
    t5_tokenizer: T5Tokenizer,
    clip_tokenizer: ClipTokenizer,
}

/// Which of (CLIP-L, CLIP-G, T5-XXL) a file holds.
pub fn sd3_encoders(st: &st::SafeTensors) -> [bool; 3] {
    [has_clip_l(st), has_clip_g(st), t5::prefix(st.tensors.keys(), |k| st.info(k).ok().map(|i| i.shape.clone())).is_some()]
}

const NAMES: [&str; 3] = ["CLIP-L", "CLIP-G", "T5-XXL"];

impl Encoders {
    /// From the files of CLIP-L, CLIP-G and T5-XXL, in that order.
    pub fn load(paths: [Option<&Path>; 3], s0: &Stream) -> Result<Self> {
        let open = |i: usize| paths[i].map(|p| -> Result<_> {
            let file = st::SafeTensors::open(p)?;
            ensure!(sd3_encoders(&file)[i], "{} has no {} text encoder", p.display(), NAMES[i]);
            Ok((p, file))
        }).transpose();
        ensure!(paths.iter().any(Option::is_some), "no text encoder");
        Ok(Encoders {
            paths: paths.map(|p| p.map(Path::to_path_buf)),
            l: open(0)?.map(|x| x.1),
            g: open(1)?.map(|x| x.1),
            patched: [None, None],
            loras: Default::default(),
            t5: open(2)?.map(|(p, file)| formats::at(p, t5::T5::load(file, s0))).transpose()?,
            t5_tokenizer: T5Tokenizer::new()?,
            clip_tokenizer: ClipTokenizer::new()?,
        })
    }

    /// Make the encoders run with `loras`. Returns true if that changes any.
    pub fn apply_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<bool> {
        let (l, g) = (self.l.is_some(), self.g.is_some());
        let mut changed = match &mut self.t5 {
            Some(t5) => t5.apply_loras(loras, (l, g), st)?,
            None => false,
        };
        for (i, (file, width, first)) in [(&self.l, L, true), (&self.g, G, !l)].into_iter().enumerate() {
            let Some(file) = file else { continue };
            let patched = &mut self.patched[i];
            changed |= with_loras(file, width, first, &mut self.loras[i], loras, st, |f| {
                *patched = Some(f);
                Ok(())
            })?;
        }
        Ok(changed)
    }

    /// Whether these are the encoders in `paths`.
    pub fn are(&self, paths: [Option<&Path>; 3]) -> bool {
        self.paths.iter().map(Option::as_deref).eq(paths)
    }

    pub fn names(&self) -> String {
        self.paths.iter().zip(NAMES).filter(|(p, _)| p.is_some()).map(|(_, n)| n).collect::<Vec<_>>().join(", ")
    }

    /// One conditioning: each of the prompt's chunks as its CLIP rows, then its T5 rows, f32 [rows, 4096], and the pooled
    /// outputs of the first, [`POOLED`] values.
    pub fn encode(&self, prompt: &Prompt, st: &Stream) -> Result<(DevBuf, usize, Vec<f32>)> {
        ensure!(!prompt.chunks.is_empty(), "a prompt without chunks");
        // a CLIP stays loaded for every chunk: bigG is 1.4 GB
        let clip_rows = |file: Option<&st::SafeTensors>, width: usize| -> Result<Option<Vec<(Vec<f32>, Vec<f32>)>>> {
            let Some(file) = file else { return Ok(None) };
            let enc = Clip::load(file, width, st)?;
            ensure!(enc.layers() >= 2, "a CLIP of {} layers", enc.layers());
            prompt.chunks.iter().map(|segments| {
                let chunks = tokenizer::clip_chunks(&self.clip_tokenizer, segments, CLIP_END)?;
                // the layer before the last, not normed; bigG's pooled output is projected and CLIP-L's isn't
                let (chunks, pad) = if width == G { (g_chunks(&chunks), G_PAD) } else { (chunks, CLIP_END) };
                let (rows, pooled) = encode_weighted(&enc, &chunks, pad, (enc.layers() - 2, false), Some(width == G), st)?;
                Ok((rows, pooled.unwrap_or_default()))
            }).collect::<Result<Vec<_>>>().map(Some)
        };
        let [l, g] = &self.patched;
        let l = clip_rows(l.as_ref().or(self.l.as_ref()), L)?;
        let g = clip_rows(g.as_ref().or(self.g.as_ref()), G)?;
        let mut parts: Vec<(DevBuf, usize)> = Vec::new();
        for (i, segments) in prompt.chunks.iter().enumerate() {
            let of = |x: &Option<Vec<(Vec<f32>, Vec<f32>)>>| x.as_ref().map(|x| x[i].0.clone());
            if let Some(rows) = join(of(&l).as_deref(), of(&g).as_deref()) {
                let b = DevBuf::alloc_async(rows.len() * 4, st)?;
                b.upload(0, &st::f32_bytes(&rows), st)?;
                parts.push((b, rows.len() / CONTEXT));
            }
            if let Some(t5) = &self.t5 {
                let chunk = t5_tokens(&self.t5_tokenizer, segments, T5_TOKENS)?;
                parts.push((t5_rows(t5, &chunk, true, st)?, chunk.len()));
            }
        }
        let rows = parts.iter().map(|p| p.1).sum();
        let out = DevBuf::alloc_async(rows * CONTEXT * 4, st)?;
        let mut at = 0;
        for (b, n) in &parts {
            memcpy_d2d(out.at(at * CONTEXT * 4), b.ptr(), n * CONTEXT * 4, st)?;
            at += n;
        }
        scale_rows(&out, CONTEXT, &vec![prompt.scale; rows], st)?;
        let first = |x: Option<Vec<(Vec<f32>, Vec<f32>)>>, width: usize| x.map_or(vec![0.0; width], |mut x| x.swap_remove(0).1);
        let pooled: Vec<f32> = first(l, L).into_iter().chain(first(g, G)).map(|v| v * prompt.scale).collect();
        ensure!(pooled.len() == POOLED, "pooled outputs of {} values", pooled.len());
        Ok((out, rows, pooled))
    }
}

/// The CLIPs' rows side by side in T5's width, zeros where there is nothing: `None` without either.
fn join(l: Option<&[f32]>, g: Option<&[f32]>) -> Option<Vec<f32>> {
    let rows = l.map(|v| v.len() / L).into_iter().chain(g.map(|v| v.len() / G)).min()?;
    debug_assert_eq!(rows % CLIP_CHUNK, 0);
    let mut out = vec![0f32; rows * CONTEXT];
    for (r, row) in out.chunks_exact_mut(CONTEXT).enumerate() {
        if let Some(l) = l {
            row[..L].copy_from_slice(&l[r * L..(r + 1) * L]);
        }
        if let Some(g) = g {
            row[L..L + G].copy_from_slice(&g[r * G..(r + 1) * G]);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clips_sit_side_by_side() {
        let (l, g) = (vec![1f32; 77 * L], vec![2f32; 77 * G]);
        let sums = |v: &[f32]| v.chunks_exact(CONTEXT).map(|r| (r[0], r[L - 1], r[L], r[L + G - 1], r[L + G])).collect::<Vec<_>>();
        assert_eq!(sums(&join(Some(&l), Some(&g)).unwrap()), vec![(1.0, 1.0, 2.0, 2.0, 0.0); 77]);
        // without CLIP-L, CLIP-G keeps its columns
        assert_eq!(sums(&join(None, Some(&g)).unwrap())[0], (0.0, 0.0, 2.0, 2.0, 0.0));
        assert_eq!(sums(&join(Some(&l), None).unwrap())[0], (1.0, 1.0, 0.0, 0.0, 0.0));
        assert!(join(None, None).is_none());
    }

    #[test]
    fn t5_prompts_pad_to_a_clip_chunk() {
        let tok = T5Tokenizer::new().unwrap();
        assert_eq!(t5_tokens(&tok, &[("a lake".to_string(), 1.0)], T5_TOKENS).unwrap().len(), 77);
        assert!(t5_tokens(&tok, &[("a lake ".repeat(60), 1.0)], T5_TOKENS).unwrap().len() > 77);
    }
}
