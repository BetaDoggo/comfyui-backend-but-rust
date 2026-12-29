//! Checks that can run before opening model files or initializing the GPU.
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
        self.check_sampler_flags()?;
        self.int8_attention()?;
        if self.skip_layers.is_some() && !self.moss {
            bail!("--skip-layers is for MOSS Image (--moss)");
        }
        match self.prune_refs {
            Some(_) if !self.h3 => bail!("--prune-refs is for MiniMax H3's reference videos (--h3)"),
            Some(t) if !(t >= 0.0 && t.is_finite()) => bail!("--prune-refs takes a threshold of 0 or more, not {t}"),
            _ => {}
        }
        if self.riflex.is_some() && !self.h3 {
            bail!("--riflex is for MiniMax H3 clips (--h3)");
        }
        if self.riflex.is_some_and(|k| k >= 16) {
            bail!("--riflex takes a frequency of H3's RoPE, 0 to 15");
        }
        if self.ref_kv_refresh.is_some() && !self.h3 {
            bail!("--ref-kv-refresh is for MiniMax H3's keyframes and references (--h3)");
        }
        if !self.prompt_image.is_empty() && !self.ideogram {
            bail!("--prompt-image is for Ideogram 4.6 (--ideogram); other models take prompt pictures with --image");
        }
        self.fp4_weights()?;
        if self.generate_text || self.tipo {
            self.check_text()
        } else if self.nemotron {
            self.check_nemotron()
        } else if self.beers {
            self.check_beers()
        } else if self.wegen2 {
            self.check_wegen2()
        } else {
            self.check_shift(self.family())?;
            if self.anima {
                self.check_anima()?;
            }
            Ok(())
        }
    }

    fn check_sampler_flags(&self) -> Result<()> {
        if self.generate_text || self.tipo || self.nemotron || self.beers || self.wegen2 {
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
