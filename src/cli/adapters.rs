//! Parse LoRA arguments before a generator is created. Numeric suffixes are
//! read from the right so a Windows drive letter stays part of the path.
use super::Args;
use anyhow::{ensure, Result};
use diffusion::lora::Lora;
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Clone, Debug)]
pub(crate) struct Adapter {
    path: PathBuf,
    strength: f32,
    clip_strength: f32,
}

impl FromStr for Adapter {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, String> {
        fn suffix(s: &str) -> Option<(&str, f32)> {
            let (prefix, value) = s.rsplit_once(':')?;
            Some((prefix, value.parse().ok()?))
        }
        let (path, strength, clip_strength) = match suffix(spec) {
            None => (spec, 1.0, 1.0),
            Some((p, last)) => match suffix(p) {
                None => (p, last, last),
                Some((p, first)) => (p, first, last),
            },
        };
        if path.is_empty() {
            return Err("missing LoRA path".into());
        }
        if !strength.is_finite() || !clip_strength.is_finite() {
            return Err("LoRA strengths must be finite".into());
        }
        Ok(Self { path: path.into(), strength, clip_strength })
    }
}

impl Args {
    pub(crate) fn check_lora_files(&self) -> Result<()> {
        for lora in &self.lora {
            ensure!(lora.path.is_file(), "no LoRA file at {}", lora.path.display());
        }
        Ok(())
    }

    pub(crate) fn model_loras(&self) -> Vec<Lora> {
        self.lora.iter().map(|a| Lora { path: a.path.clone(), strength: a.strength }).collect()
    }

    pub(crate) fn encoder_loras(&self) -> Vec<Lora> {
        self.lora.iter().map(|a| Lora { path: a.path.clone(), strength: a.clip_strength }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn suffixes_preserve_paths_order_and_separate_encoder_strengths() {
        let args = Args::try_parse_from([
            "diffusion", "--lora", r"C:\weights\base.safetensors",
            "--lora", "sub/a.safetensors:-0.25",
            "--lora", r"D:\more\b.safetensors:1.5:0",
        ]).unwrap();
        let (model, encoder) = (args.model_loras(), args.encoder_loras());
        assert_eq!(model[0].path, PathBuf::from(r"C:\weights\base.safetensors"));
        assert_eq!(model[2].path, PathBuf::from(r"D:\more\b.safetensors"));
        assert!(model.iter().zip(&encoder).all(|(m, e)| m.path == e.path));
        assert_eq!(model.iter().map(|l| l.strength).collect::<Vec<_>>(), [1.0, -0.25, 1.5]);
        assert_eq!(encoder.iter().map(|l| l.strength).collect::<Vec<_>>(), [1.0, -0.25, 0.0]);
    }

    #[test]
    fn invalid_adapters_fail_before_loading() {
        for spec in [":1", "a:NaN", "a:1:inf", "a:-inf:0", "a:1e100"] {
            let e = Args::try_parse_from(["diffusion", "--lora", spec]).unwrap_err();
            assert_eq!(e.kind(), clap::error::ErrorKind::ValueValidation, "{spec}");
        }
        let args = Args::try_parse_from(["diffusion", "--lora", "."]).unwrap();
        assert!(args.check_lora_files().is_err());
    }
}
