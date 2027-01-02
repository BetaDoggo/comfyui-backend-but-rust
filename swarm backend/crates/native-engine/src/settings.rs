//! A model's patches as the settings it samples with.

use diffusion::h3;
use diffusion::h3window;
use diffusion::lora::Lora;
use diffusion::samplers::{CfgFunction, CfgTweaks, ModelSampling};
use swarm_engine_api::*;

use crate::detect::{sd_file_is_zsnr, Family};
use crate::families::h3::h3_image_sampling;
use crate::unsupported;

/// A family's model sampling from [`diffusion::families`], ComfyUI's `sampling_settings`, used when SwarmUI sends no
/// Sigma Shift.
fn default_sampling(d: &diffusion::families::Defaults) -> ModelSampling {
    d.sampling.expect("a family whose sampling doesn't come from its checkpoint")
}

/// `ModelSamplingFlux`: `max_shift` applies at 2560 latent patches, `base_shift` at 256.
fn flux_shift(max_shift: f64, base_shift: f64, width: u32, height: u32) -> f64 {
    let mm = (max_shift - base_shift) / (2560.0 - 256.0);
    (width as f64 * height as f64 / (8.0 * 8.0 * 2.0 * 2.0)) * mm + base_shift - mm * 256.0
}

pub(crate) struct ModelSettings {
    pub(crate) model_sampling: ModelSampling,
    pub(crate) int8_attention: bool,
    /// The `fp4` attention backend: Anima's test of FP4 attention, refused on every other model.
    pub(crate) fp4_attention: bool,
    /// Whether a patch picked the attention backend, which `--fp4-yolo` leaves as it is.
    pub(crate) attention_chosen: bool,
    pub(crate) loras: Vec<Lora>,
    /// MiniMax H3's audio flow shift.
    pub(crate) audio_shift: f64,
    pub(crate) tweaks: CfgTweaks,
    /// `DifferentialDiffusion`'s strength, for noise masks.
    pub(crate) differential: Option<f32>,
    /// `BlockSparseAttention`, on H3.
    pub(crate) sparse: Option<h3::SparseAttn>,
    /// `MiniMaxH3ContextWindows`.
    pub(crate) windows: Option<h3window::ContextWindows>,
    /// `MiniMaxH3RIFLEx`'s frequency.
    pub(crate) riflex: Option<usize>,
    /// `SnapRef`, on Anima.
    pub(crate) snapref: Option<Box<SnapRefPatch>>,
    /// `RefrainPasses`, `RefrainImages` and `RefrainPlacement`, on a Refrain model.
    pub(crate) refrain: RefrainSettings,
    /// `SnapRefMossAdvanced`, on MOSS Image.
    pub(crate) snapref_moss: Option<Box<SnapRefMossPatch>>,
    pub(crate) moss_tard: Option<MossTardPatch>,
    /// `SkipLayerGuidanceDiTSimple`'s blocks, start and end percent, on MOSS Image.
    pub(crate) skip_layers: Option<(Vec<usize>, f64, f64)>,
    /// `BrokeAnimaStyleReference`, on Anima and Krea 2.
    pub(crate) style: Option<Box<StyleRefPatch>>,
    /// SD: `ModelSamplingDiscrete`'s prediction type, in place of the checkpoint's.
    pub(crate) v_pred: Option<bool>,
    /// `SwarmAttnTokenWeights`: the conditioning whose first entry's per-token weights apply inside attention, on the
    /// models whose ComfyUI attention takes `attn1_patch`.
    pub(crate) attn_token_weights: Option<Conditioning>,
}

/// A Refrain model's nodes.
#[derive(Default)]
pub(crate) struct RefrainSettings {
    pub(crate) passes: Option<u32>,
    pub(crate) images: Option<Box<RefrainImagesPatch>>,
    pub(crate) placement: Option<diffusion::refrain::Placement>,
}

pub(crate) fn model_settings(model: &ModelHandle, family: Family) -> EngineResult<ModelSettings> {
    let model_sampling = match family {
        Family::H3Image => h3_image_sampling(&model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?.path)?,
        Family::Krea2 => default_sampling(&diffusion::families::KREA2),
        Family::Qwen21 => default_sampling(&diffusion::families::QWEN21),
        Family::QwenImage => default_sampling(&diffusion::families::QWEN_IMAGE),
        Family::Anima => default_sampling(&diffusion::families::ANIMA),
        Family::Ming => default_sampling(&diffusion::families::MING),
        Family::Ideogram => default_sampling(&diffusion::families::IDEOGRAM),
        Family::Flux(arch) => default_sampling(arch.defaults()),
        Family::Moss => default_sampling(&diffusion::families::MOSS),
        Family::H3 => default_sampling(&diffusion::families::H3),
        Family::Ltx => ModelSampling::Flux { shift: diffusion::ltx::SHIFT },
        // ComfyUI's SeedVR2 sampling_settings
        Family::SeedVr2 => ModelSampling::Flow { shift: 1.0 },
        // WAN22_RelayVSR keeps WAN21_T2V's sampling_settings
        Family::RelayVsr => ModelSampling::Flow { shift: 8.0 },
        Family::Sd => ModelSampling::Discrete { zsnr: model.source.as_ref().map_or(Ok(false), sd_file_is_zsnr)? },
        Family::SenseNova => ModelSampling::SenseNova { shift: diffusion::sensenova::SHIFT as f64 },
    };
    let mut s = ModelSettings { model_sampling, int8_attention: true, fp4_attention: false, attention_chosen: false, loras: Vec::new(), audio_shift: h3::SHIFT_AUDIO, tweaks: CfgTweaks::default(), differential: None, sparse: None, windows: None, riflex: None, refrain: RefrainSettings::default(), snapref: None, snapref_moss: None, moss_tard: None, skip_layers: None, style: None, v_pred: None, attn_token_weights: None };
    let mut sparse = None;
    for p in &model.patches {
        match p {
            ModelPatch::SamplingFlux { max_shift, base_shift, width, height } if matches!(family, Family::Krea2 | Family::Qwen21 | Family::QwenImage) || family.flux_shift() => {
                s.model_sampling = ModelSampling::Flux { shift: flux_shift(*max_shift, *base_shift, *width, *height) }
            }
            ModelPatch::SenseNovaSampling { shift } if family == Family::SenseNova => s.model_sampling = ModelSampling::SenseNova { shift: *shift },
            ModelPatch::SamplingSd3 { shift } if family.is_sd3() => s.model_sampling = ModelSampling::Flow { shift: *shift },
            // AuraFlow's times run to 1, not to SD 3's 1000
            ModelPatch::SamplingAuraFlow { shift, sampling } if !matches!(family, Family::Krea2 | Family::Sd | Family::SenseNova) && !family.is_sd3() && (!family.flux_shift() || family.flow_shift()) && sampling == "flow" => {
                s.model_sampling = ModelSampling::Flow { shift: *shift }
            }
            ModelPatch::SamplingDiscrete { sampling, zsnr } if family == Family::Sd => {
                // the node's own schedule, in place of the checkpoint's
                s.model_sampling = ModelSampling::Discrete { zsnr: *zsnr };
                s.v_pred = Some(match sampling.as_str() {
                    "eps" => false,
                    "v_prediction" => true,
                    other => return Err(unsupported(format!("ModelSamplingDiscrete sampling {other}"))),
                });
            }
            ModelPatch::MiniMaxH3Shift { shift_video, shift_audio } if family == Family::H3 => {
                s.model_sampling = ModelSampling::Flow { shift: *shift_video };
                s.audio_shift = *shift_audio;
            }
            ModelPatch::MiniMaxH3ContextWindows { context_length, context_overlap, fuse_method, freenoise, split_conds_to_windows } => {
                if family != Family::H3 {
                    return Err(unsupported("context windows on this model (only MiniMax H3 takes them)"));
                }
                // split_conds_to_windows only picks among several conditioning entries, refused in sample_h3
                let fuse = h3window::Fuse::parse(fuse_method).ok_or_else(|| EngineError::InvalidInput(format!("fuse_method {fuse_method}")))?;
                let mut w = h3window::ContextWindows::from_frames(*context_length as usize, *context_overlap as usize, fuse, *freenoise)
                    .map_err(|e| EngineError::InvalidInput(e.to_string()))?;
                w.split_conds = *split_conds_to_windows;
                s.windows = Some(w);
            }
            ModelPatch::MiniMaxH3Riflex { k } => {
                if family != Family::H3 {
                    return Err(unsupported("RIFLEx on this model (only MiniMax H3 clips take it)"));
                }
                s.riflex = Some(*k as usize);
            }
            ModelPatch::BlockSparseAttention(sp) => {
                if let SparseAttentionMethod::Vsa { .. } = sp.method {
                    return Err(unsupported(
                        "VSA sparse attention: it needs FastH3's VSA-trained weights and kernel. Use Sol-Attn or Top-K (SLA) instead",
                    ));
                }
                if family != Family::H3 {
                    return Err(unsupported("sparse attention on this model (only MiniMax H3 takes it)"));
                }
                sparse = Some(sp.clone());
            }
            ModelPatch::AttentionBackend { backend } => {
                s.attention_chosen = true;
                (s.int8_attention, s.fp4_attention) = match backend.as_str() {
                    "int8" => (true, false),
                    "flash" => (false, false),
                    "fp4" if family == Family::Anima => (true, true),
                    "fp4" => return Err(unsupported("the fp4 attention backend on this model (only Anima takes it, as a test)")),
                    b => return Err(unsupported(format!("attention backend {b}"))),
                }
            }
            // H3's and LTX 2.5's latents pack two streams, which ComfyUI's patches read as nested tensors. RescaleCFG's other branch,
            // for EPS and v-prediction models, isn't ported.
            ModelPatch::RescaleCfg { multiplier } if !matches!(family, Family::H3 | Family::Ltx | Family::Sd) => {
                s.tweaks.function = Some(CfgFunction::Rescale { multiplier: *multiplier as f32 })
            }
            ModelPatch::RenormCfg { cfg_trunc, renorm_cfg } if !matches!(family, Family::H3 | Family::Ltx) => {
                s.tweaks.function = Some(CfgFunction::Renorm { cfg_trunc: *cfg_trunc as f32, renorm_cfg: *renorm_cfg as f32 })
            }
            ModelPatch::CfgZeroStar if !matches!(family, Family::H3 | Family::Ltx) => s.tweaks.zero_star = true,
            ModelPatch::Tcfg if !matches!(family, Family::H3 | Family::Ltx) => s.tweaks.tangential = true,
            // only read with a noise mask, which H3 refuses
            ModelPatch::DifferentialDiffusion { strength } => s.differential = Some(*strength as f32),
            // Weighted prompts are refused in encode_text; with none this patch has no effect.
            ModelPatch::AttnTokenWeights { .. } if matches!(family, Family::Flux(_) | Family::QwenImage) => return Err(unsupported("SwarmAttnTokenWeights on this model")),
            ModelPatch::AttnTokenWeights { conditioning } => s.attn_token_weights = Some((**conditioning).clone()),
            ModelPatch::Compile { .. } => {}
            ModelPatch::Lora { file, strength } => s.loras.push(Lora { path: file.path.clone(), strength: *strength }),
            ModelPatch::SnapRef(p) => {
                if family != Family::Anima {
                    return Err(unsupported("SnapRef on this model (it is an Anima adapter)"));
                }
                if s.snapref.is_some() {
                    return Err(unsupported("more than one SnapRef node on a model"));
                }
                if p.ref_guidance.is_some() {
                    return Err(unsupported("SnapRef's ref_guidance_on (its extra model call per step)"));
                }
                s.snapref = Some(p.clone());
            }
            ModelPatch::RefrainPasses { .. } | ModelPatch::RefrainImages(_) | ModelPatch::RefrainPlacement { .. } if family != Family::Anima => {
                return Err(unsupported("Refrain's nodes on a model other than Refrain"));
            }
            // a later node of a kind replaces an earlier one, as the node pack's do
            ModelPatch::RefrainPasses { passes } => s.refrain.passes = Some(*passes),
            ModelPatch::RefrainImages(p) => s.refrain.images = Some(p.clone()),
            ModelPatch::RefrainPlacement { first_right, divider, all_blocks } => {
                s.refrain.placement = Some(diffusion::refrain::Placement { first_right: *first_right, divider: *divider, all_blocks: *all_blocks })
            }
            ModelPatch::SkipLayerGuidance { double_layers, single_layers, start_percent, end_percent } => {
                if family != Family::Moss {
                    return Err(unsupported("skip-layer guidance on this model (it runs on MOSS Image)"));
                }
                if !double_layers.is_empty() {
                    return Err(unsupported("skip-layer guidance's double_layers on MOSS Image, which has only single blocks"));
                }
                // ComfyUI keeps one such function per model: a second node would replace the first
                if s.skip_layers.is_some() {
                    return Err(unsupported("more than one skip-layer guidance node on a model"));
                }
                s.skip_layers = Some((single_layers.iter().map(|b| *b as usize).collect(), *start_percent, *end_percent));
            }
            ModelPatch::SnapRefMoss(p) => {
                if family != Family::Moss {
                    return Err(unsupported("SnapRef Moss on this model (it is a MOSS Image adapter)"));
                }
                if s.snapref_moss.is_some() {
                    return Err(unsupported("more than one SnapRef Moss node on a model"));
                }
                s.snapref_moss = Some(p.clone());
            }
            ModelPatch::MossTard(p) => {
                if family != Family::Moss {
                    return Err(unsupported("MOSS-TARD engrams on a model other than MOSS Image"));
                }
                s.moss_tard = Some(p.clone());
            }
            ModelPatch::StyleReference(p) => {
                if !matches!(family, Family::Anima | Family::Krea2) {
                    return Err(unsupported("Broke Anima Style Reference on this model (it works with Anima and Krea 2)"));
                }
                if s.style.is_some() {
                    return Err(unsupported("more than one Broke Anima Style Reference node on a model"));
                }
                s.style = Some(p.clone());
            }
            other => {
                let name = format!("{other:?}");
                return Err(unsupported(format!("model option {}", name.split([' ', '{', '(']).next().unwrap_or("?"))));
            }
        }
    }
    // after the loop: the window is in the model's sigmas, which a later shift patch may change
    s.sparse = sparse.map(|sp| sparse_attention(&sp, s.model_sampling)).transpose()?;
    Ok(s)
}

/// `BlockSparseAttention`'s settings for the H3 model, its window turned into sigmas as ComfyUI's `percent_to_sigma`.
fn sparse_attention(sp: &SparseAttention, ms: ModelSampling) -> EngineResult<h3::SparseAttn> {
    let method = match sp.method {
        SparseAttentionMethod::SolAttn { tau } => h3::SparseMethod::Sol { tau: tau as f32 },
        SparseAttentionMethod::Sla { keep_percent } => h3::SparseMethod::TopK { ratio: keep_percent / 100.0 },
        SparseAttentionMethod::Vsa { .. } => unreachable!("refused above"),
    };
    let sinks = match sp.sink_conditioning.as_str() {
        "off" => h3::SparseSinks::Off,
        "exact_kv" => h3::SparseSinks::ExactKv,
        "exact_kv_and_rows" => h3::SparseSinks::ExactKvAndRows,
        other => return Err(EngineError::InvalidInput(format!("sink_conditioning {other}"))),
    };
    if sp.extra_tokens > 256 || sp.extra_tokens % 64 != 0 {
        return Err(EngineError::InvalidInput(format!("extra_tokens {} (0 to 256, in steps of 64)", sp.extra_tokens)));
    }
    Ok(h3::SparseAttn {
        method,
        sigma_start: ms.percent_to_sigma(sp.start_percent),
        sigma_end: ms.percent_to_sigma(sp.end_percent),
        min_tokens: sp.min_tokens as usize,
        dense_blocks: block_list(&sp.dense_blocks),
        sinks,
        extra_tokens: sp.extra_tokens as usize,
        verbose: sp.verbose,
    })
}

/// ComfyUI's `parse_block_list`: the matches of `\d+\s*-\s*\d+|\d+`, so `"0, 1, 47-49"` is blocks 0, 1 and 47 to 49.
fn block_list(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    let number = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        text[start..*i].parse::<usize>().unwrap_or(usize::MAX)
    };
    let skip_space = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let first = number(&mut i);
        let mut j = i;
        skip_space(&mut j);
        if j < b.len() && b[j] == b'-' {
            j += 1;
            skip_space(&mut j);
            if j < b.len() && b[j].is_ascii_digit() {
                let last = number(&mut j);
                let (lo, hi) = (first.min(last), first.max(last));
                out.extend(lo..=hi.min(lo.saturating_add(1 << 16)));
                i = j;
                continue;
            }
        }
        out.push(first);
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_block_lists() {
        assert_eq!(block_list("0, 1, 47-49"), vec![0, 1, 47, 48, 49]);
        assert_eq!(block_list("5 - 3;9"), vec![3, 4, 5, 9]);
        assert_eq!(block_list(""), Vec::<usize>::new());
        assert_eq!(block_list("2-, x7"), vec![2, 7]);
    }

    #[test]
    fn flux_shift_with_equal_bounds_is_that_shift() {
        assert!((flux_shift(1.15, 1.15, 1024, 1024) - 1.15).abs() < 1e-12);
        assert!((flux_shift(1.15, 1.15, 2048, 512) - 1.15).abs() < 1e-12);
    }

    #[test]
    fn flux_shift_matches_comfy_endpoints() {
        // 2560 and 256 patches are the points ModelSamplingFlux interpolates between.
        assert!((flux_shift(1.15, 0.5, 16 * 256, 16) - 0.5).abs() < 1e-12);
        assert!((flux_shift(1.15, 0.5, 16 * 2560, 16) - 1.15).abs() < 1e-12);
    }
}
