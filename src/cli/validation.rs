//! Checks that run after family selection, before loading model weights.
use super::Args;
use anyhow::{bail, Result};
use diffusion::families;

impl Args {
    pub(crate) fn validate_generation(&self) -> Result<()> {
        if self.count == 0 || self.batch == 0 {
            bail!("--count and --batch must be positive");
        }
        if self.width == 0 || self.height == 0 {
            bail!("--width and --height must be positive");
        }
        if self.h3 || self.h3_image {
            if self.batch > 1 {
                bail!("--batch on MiniMax H3: use --count for several outputs, one after another");
            }
            if self.count > 1 && self.ref_noise.is_some() {
                bail!("--ref-noise takes --count 1");
            }
        }
        if self.h3 {
            self.video_frames()?;
        } else {
            self.reject_video_options()?;
        }
        self.check_sparse()?;
        if self.steps.is_some_and(|steps| steps == 0 || steps == usize::MAX) {
            bail!("--steps must be a positive schedule length");
        }
        if self.cfg.is_some_and(|v| !v.is_finite()) {
            bail!("--cfg must be finite");
        }
        if self.shift.is_some_and(|v| !v.is_finite()) {
            bail!("--shift must be finite");
        }
        if self.slots == 0 {
            bail!("--slots must be positive");
        }
        if self.resident_blocks.is_some() && !self.legacy_offload {
            bail!("--resident-blocks needs --legacy-offload");
        }
        if self.ref_noise.is_some() && self.batch.min(self.count) > 1 {
            bail!("--ref-noise takes --batch 1");
        }
        self.check_sampler_flags()?;
        if self.fps.is_some() && !(self.magi2 || self.ltx) {
            bail!("--fps is for MAGI-2 (--magi2) and LTX 2.5 (--ltx)");
        }
        self.int8_attention()?;
        if self.skip_layers.is_some() && !self.moss {
            bail!("--skip-layers is for MOSS Image (--moss)");
        }
        if self.prune_refs.is_some_and(|t| !(t >= 0.0 && t.is_finite())) {
            bail!("--prune-refs takes a finite threshold of 0 or more");
        }
        if self.riflex.is_some_and(|k| k >= 16) {
            bail!("--riflex takes a frequency of H3's RoPE, 0 to 15");
        }
        if !self.prompt_image.is_empty() && !(self.ideogram || self.flux3) {
            bail!("--prompt-image is for Ideogram 4.6 (--ideogram) and FLUX.3 (--flux3); other models take prompt pictures with --image");
        }
        self.fp4_weights()?;
        if self.generate_text || self.tipo {
            self.check_text()
        } else if self.nemotron {
            self.check_nemotron()
        } else if self.beers {
            self.check_beers()
        } else if self.dreamlite2 {
            self.check_dreamlite2()
        } else if self.wegen2 {
            self.check_wegen2()
        } else if self.magi2 {
            self.check_magi2()
        } else if self.ltx {
            self.check_ltx()
        } else {
            self.check_image_inputs()?;
            self.check_shift(self.family())?;
            if self.anima {
                self.check_anima()?;
            }
            Ok(())
        }
    }

    /// Modes routed to the diffusion samplers. The pixel and text generators
    /// have their own input checks below.
    fn check_image_inputs(&self) -> Result<()> {
        let krea = self.family().dit == families::KREA2.dit;
        if self.guidance.is_some_and(|g| !g.is_finite() || g < 0.0) {
            bail!("--guidance takes a finite number of 0 or more");
        }
        if self.guidance.is_some() && !(self.flux || self.flux2 || self.chroma) {
            bail!("--guidance requires FLUX.1 (--flux), FLUX.2 dev (--flux2) or Chroma (--chroma)");
        }
        if self.te2.is_some() && !(self.flux || self.sd3) {
            bail!("--te2 requires FLUX.1 (--flux) or SD 3 (--sd3)");
        }
        if (self.te3.is_some() || !self.sd3_te.is_empty()) && !self.sd3 {
            bail!("--te3 and --sd3-te require SD 3 (--sd3)");
        }
        if self.init_image.is_some() && !self.anima {
            bail!("--init-image requires --anima");
        }
        if self.denoise != 1.0 && self.init_image.is_none() {
            bail!("--denoise requires --init-image");
        }
        if self.init_image.is_some() && !(self.denoise > 0.0 && self.denoise <= 1.0) {
            bail!("--denoise must be above 0 and at most 1");
        }
        if self.style_image.is_some() && !(self.anima || krea) {
            bail!("--style-image requires Krea 2 or Anima");
        }
        if self.snapref.is_some() && !(self.anima || self.moss) {
            bail!("--snapref requires Anima or MOSS Image");
        }
        if !self.ref_image.is_empty() && !(krea || self.qwen21) {
            bail!("--ref-image requires Krea 2 or Qwen Image 2.1");
        }
        if !self.image.is_empty() {
            if self.moss && self.snapref.is_none() {
                bail!("--image on MOSS Image requires --snapref");
            }
            if self.sd || self.sdxl || self.ming || self.zimage || self.chroma || self.sd3 {
                bail!("{} doesn't take --image", self.family().name);
            }
        }
        if self.snapref_weights.is_some() || self.snapref_background != "auto" {
            if !self.moss || self.snapref.is_none() {
                bail!("--snapref-weights and --snapref-background require --moss with --snapref");
            }
        }
        if self.moss && self.snapref.is_some() && self.image.is_empty() {
            bail!("--snapref needs at least one --image");
        }
        if !self.anima && (!self.steer.is_empty() || self.concept.is_some() || self.steer_record.is_some()) {
            bail!("--steer, --concept and --steer-record require --anima");
        }
        if (self.sd || self.sdxl) && self.te.is_some() {
            bail!("--te doesn't apply to an SD checkpoint with its own text encoder");
        }
        Ok(())
    }

    fn check_sampler_flags(&self) -> Result<()> {
        if self.generate_text || self.tipo || self.nemotron || self.beers || self.dreamlite2 || self.wegen2 || self.magi2 {
            if self.sampler.is_some() {
                bail!("--sampler does not apply to this mode");
            }
            if self.scheduler.is_some() {
                bail!("--scheduler does not apply to this mode");
            }
        }
        Ok(())
    }

    fn check_nemotron(&self) -> Result<()> {
        let unused = [
            (!self.lora.is_empty(), "--lora"),
            (!self.image.is_empty() || !self.ref_image.is_empty(), "--image / --ref-image"),
            (self.init_image.is_some(), "--init-image"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.te.is_some() || self.vae.is_some(), "--te / --vae (the file holds its tokenizer and decoder)"),
            (self.steps.is_some() || self.cfg.is_some() || self.shift.is_some(), "--steps / --cfg / --shift"),
            (self.ref_noise.is_some() || self.dump.is_some(), "--ref-noise / --dump"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("Nemotron-Labs-Image doesn't take {flag}");
        }
        if self.batch > families::NEMOTRON_MAX_BATCH {
            bail!("Nemotron-Labs-Image samples up to {} images together (--batch)", families::NEMOTRON_MAX_BATCH);
        }
        Ok(())
    }

    fn check_beers(&self) -> Result<()> {
        let unused = [
            (!self.lora.is_empty(), "--lora"),
            (!self.ref_image.is_empty() || self.init_image.is_some(), "--ref-image / --init-image"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.te.is_some() || self.vae.is_some(), "--te / --vae (the model holds its own)"),
            (self.ref_noise.is_some() || self.dump.is_some(), "--ref-noise / --dump (see --beers-ref)"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("Beers doesn't take {flag}");
        }
        Ok(())
    }

    fn check_dreamlite2(&self) -> Result<()> {
        let unused = [
            (!self.lora.is_empty(), "--lora"),
            (!self.ref_image.is_empty() || self.init_image.is_some(), "--ref-image / --init-image"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.shift.is_some() || self.kappa.is_some(), "--shift / --kappa (the model's schedule shifts by the picture's size)"),
            (self.ref_noise.is_some() || self.dump.is_some() || self.beers_ref.is_some(), "--ref-noise / --dump / --beers-ref (see --dreamlite2-ref)"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("DreamLite2 doesn't take {flag}");
        }
        Ok(())
    }

    fn check_wegen2(&self) -> Result<()> {
        let unused = [
            (!self.lora.is_empty(), "--lora"),
            (!self.negative.is_empty(), "--negative (the unconditional branch is the prompt's pictures without its text)"),
            (!self.ref_image.is_empty() || self.init_image.is_some(), "--ref-image / --init-image (give pictures with --image)"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.te.is_some() || self.vae.is_some(), "--te / --vae (the model holds its own)"),
            (self.shift.is_some() || self.kappa.is_some(), "--shift / --kappa (the model's schedule shifts by the picture's size)"),
            (self.ref_noise.is_some() || self.dump.is_some() || self.beers_ref.is_some(), "--ref-noise / --dump / --beers-ref (see WEGEN2_DUMP)"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("WeGen2 doesn't take {flag}");
        }
        Ok(())
    }

    fn check_magi2(&self) -> Result<()> {
        let unused = [
            (!self.negative.is_empty() || self.cfg.is_some(), "--negative / --cfg (the model is made to run without guidance)"),
            (!self.image.is_empty() || !self.ref_image.is_empty() || self.init_image.is_some() || self.first_frame.is_some() || self.last_frame.is_some(),
                "--image / --ref-image / --init-image / --first-frame / --last-frame (only text to video)"),
            (!self.ref_video.is_empty() || !self.ref_audio.is_empty(), "--ref-video / --ref-audio"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.shift.is_some() || self.kappa.is_some(), "--shift / --kappa"),
            (self.ref_noise.is_some() || self.dump.is_some(), "--ref-noise / --dump"),
            (self.context_windows.is_some() || self.riflex.is_some(), "--context-windows / --riflex"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
            (self.attention.is_some() && self.int8_attention()?, "--attention int8 (its attention sinks need flash)"),
            (self.batch > 1, "--batch"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("MAGI-2 doesn't take {flag}");
        }
        diffusion::magi2::Shape::new(self.width, self.height, self.frames.unwrap_or(5), self.fps.unwrap_or(12.5))?;
        Ok(())
    }

    fn check_ltx(&self) -> Result<()> {
        let unused = [
            (!self.lora.is_empty(), "--lora"),
            (!self.image.is_empty() || !self.ref_image.is_empty() || self.init_image.is_some(), "--image / --ref-image / --init-image (give the picture a clip starts from with --first-frame)"),
            (self.last_frame.is_some(), "--last-frame"),
            (!self.ref_video.is_empty() || !self.ref_audio.is_empty(), "--ref-video / --ref-audio"),
            (self.style_image.is_some() || self.snapref.is_some(), "--style-image / --snapref"),
            (self.shift.is_some() || self.kappa.is_some() || self.guidance.is_some(), "--shift / --kappa / --guidance"),
            (self.ref_noise.is_some() || self.dump.is_some(), "--ref-noise / --dump"),
            (self.context_windows.is_some() || self.riflex.is_some() || self.sparse.is_some(), "--context-windows / --riflex / --sparse"),
            (!self.steer.is_empty() || self.concept.is_some(), "--steer / --concept"),
            (self.batch > 1, "--batch"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("LTX 2.5 doesn't take {flag}");
        }
        diffusion::ltx::Shape::new(self.width, self.height, self.frames.unwrap_or(97), self.fps.unwrap_or(diffusion::ltx::FPS))?;
        Ok(())
    }

    fn check_text(&self) -> Result<()> {
        let mode = if self.tipo { "--tipo" } else { "--generate-text" };
        let unused = [
            (!self.image.is_empty() || !self.ref_image.is_empty(), "--image / --ref-image"),
            (self.init_image.is_some() || self.style_image.is_some() || self.snapref.is_some(), "--init-image / --style-image / --snapref"),
            (self.dit.is_some() || self.vae.is_some(), "--dit / --vae"),
            (self.steps.is_some() || self.cfg.is_some() || self.shift.is_some(), "--steps / --cfg / --shift"),
            (self.ref_noise.is_some(), "--ref-noise"),
            (self.tipo && (self.system.is_some() || self.thinking), "--system / --thinking"),
            (self.tipo && !self.lora.is_empty(), "--lora"),
            (self.batch > 1, "--batch"),
        ];
        if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
            bail!("{mode} doesn't take {flag}");
        }
        if self.generate_text && self.drafts > families::TEXT_DRAFTS {
            bail!("--drafts is 0 to {}", families::TEXT_DRAFTS);
        }
        Ok(())
    }

    fn check_anima(&self) -> Result<()> {
        let pictures = !self.image.is_empty() && self.snapref.is_none();
        if !pictures && (self.refrain_two_characters || self.refrain_layout.is_some() || self.refrain_roles.is_some() || self.refrain_strengths.is_some()
            || self.refrain_mode != "cs" || self.refrain_fidelity != 1.0)
        {
            bail!("Refrain's picture flags need at least one --image, and don't go with --snapref");
        }
        if self.refrain_layout.is_none() && (self.refrain_divider != 0.5 || self.refrain_all_blocks) {
            bail!("--refrain-divider and --refrain-all-blocks need --refrain-layout");
        }
        if self.snapref.is_some() {
            if self.image.is_empty() {
                bail!("--snapref needs at least one --image");
            }
            if self.snapref_character_strength != 1.0 {
                bail!("--snapref-character-strength is for SnapRef Moss v4. Anima Mix uses --snapref-strength");
            }
            if [self.snapref_strength, self.snapref_style_strength].iter().any(|s| !s.is_finite() || *s <= 0.0) {
                bail!("--snapref-strength and --snapref-style-strength must be finite and above 0");
            }
            if !(0.0..=1.0).contains(&self.snapref_fidelity) {
                bail!("--snapref-fidelity must be between 0 and 1");
            }
        }
        Ok(())
    }
}
