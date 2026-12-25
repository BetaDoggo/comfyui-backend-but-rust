//! The Broke Anima Style Reference, on Anima and Krea 2.

use diffusion::pipeline::StyleRequest;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, single_prompt, DeferredCond};
use crate::detect::{is_flux2_vae, is_h3_vae, is_ming_vae, is_qwen21_vae, Family};
use crate::pixels::rgb_f32;
use crate::{internal, unsupported, NativeEngine};

impl NativeEngine {
    /// The `BrokeAnimaStyleReference` node's picture, encoded as it does (`_encode_image` at `reference_megapixels`), and its
    /// settings over `steps` sampling steps of `family` (Anima or Krea 2). `prompt` is the positive's conditioning, whose
    /// text encoder the node's caption must share.
    pub(crate) fn style_request(&self, p: &StyleRefPatch, prompt: &DeferredCond, steps: usize, family: Family) -> EngineResult<StyleRequest> {
        let (cc, caption) = single_prompt(&p.caption, family)?;
        if cc.text_encoder != prompt.text_encoder {
            return Err(unsupported("a Broke Anima Style Reference CLIP other than the prompt's text encoder"));
        }
        check_text_encoder_loras(prompt, cc)?;
        let vae = p.vae.source.as_ref().ok_or_else(|| unsupported("Broke Anima Style Reference with the pixel-space VAE"))?;
        if is_qwen21_vae(vae) || is_ming_vae(vae) || is_flux2_vae(vae) || is_h3_vae(vae) {
            return Err(unsupported("Broke Anima Style Reference with a VAE other than the Qwen Image VAE"));
        }
        if !StyleRequest::NODE_MEGAPIXELS_RANGE.contains(&p.reference_megapixels) {
            return Err(EngineError::InvalidInput(format!("reference_megapixels {} (0.5 to 4)", p.reference_megapixels)));
        }
        let (rgb, w, h) = diffusion::snapref::shrink(&rgb_f32(&p.image), p.image.width as usize, p.image.height as usize,
            p.reference_megapixels);
        let mut gen = self.gen();
        gen.ensure_vae(&vae.path).map_err(internal)?;
        let reference = gen.encode_image(&rgb, w, h, None).map_err(internal)?;
        let mut r = StyleRequest::node(reference, p.stats_match as f32, p.restyle, steps);
        r.caption = caption;
        Ok(r)
    }
}
