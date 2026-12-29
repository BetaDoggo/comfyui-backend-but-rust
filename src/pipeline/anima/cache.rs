//! Conditioning belongs to one loaded Anima model. Adapter weights and sigma
//! modulations live separately so changing the text encoder can keep them.
use super::{Prompt, Reference};
use anyhow::Result;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

#[derive(Debug, PartialEq)]
pub(super) enum Encoder {
    SnapRef { adapter: PathBuf, caption: Prompt },
    Refrain { duo: bool, passes: usize },
}

/// Strength, placement and fidelity only affect the target read. Keep the exact
/// caption and modes, but avoid retaining a second copy of the latent arrays.
#[derive(Debug, PartialEq)]
pub(super) struct PictureKey {
    encoder: Encoder,
    target: (usize, usize),
    attention: (bool, bool),
    roles: Vec<String>,
    latents: u64,
}

impl PictureKey {
    pub(super) fn new(encoder: Encoder, target: (usize, usize), attention: (bool, bool), roles: &[String], images: &[Reference]) -> Self {
        let mut hash = DefaultHasher::new();
        for image in images {
            (image.height, image.width, image.latent.len()).hash(&mut hash);
            for value in &image.latent {
                value.to_bits().hash(&mut hash);
            }
        }
        Self { encoder, target, attention, roles: roles.to_vec(), latents: hash.finish() }
    }
}

/// Anima's encode_context reads the LLM adapter and cross-attention K, V and
/// K norm. The per-sigma cache reads the time embedding and block modulations.
/// Every known block edit can affect later pictures. Unknown layouts drop both.
#[derive(Default, Debug, PartialEq)]
pub(super) struct Invalidation {
    pub prompts: bool,
    pub modulations: bool,
    pub pictures: bool,
}

impl Invalidation {
    pub(super) fn for_weights<'a>(changed: impl Iterator<Item = &'a str>) -> Self {
        let mut invalidate = Self::default();
        for name in changed {
            let block = name.strip_prefix("blocks.").and_then(|s| s.split_once('.')).map(|(_, suffix)| suffix);
            match block {
                Some(s) if s.starts_with("self_attn.") || s.starts_with("mlp.")
                    || s.starts_with("cross_attn.q_proj.") || s.starts_with("cross_attn.q_norm.")
                    || s.starts_with("cross_attn.output_proj.") => {}
                Some(s) if s.starts_with("cross_attn.") => invalidate.prompts = true,
                Some(s) if s.starts_with("adaln_modulation_") => invalidate.modulations = true,
                None if name.starts_with("llm_adapter.") => invalidate.prompts = true,
                None if name.starts_with("t_embedder.") => invalidate.modulations = true,
                None if name.starts_with("x_embedder.") => {}
                // The output head runs after the final block and never during reference encoding.
                None if name.starts_with("final_layer.") => continue,
                _ => return Self { prompts: true, modulations: true, pictures: true },
            }
            invalidate.pictures = true;
        }
        invalidate
    }
}

pub(super) struct Conditioning<C, V> {
    /// Most recently used last.
    pub(super) prompts: Vec<(Prompt, C)>,
    pictures: Option<(PictureKey, V)>,
}

impl<C, V> Conditioning<C, V> {
    pub(super) fn new() -> Self {
        Self { prompts: Vec::new(), pictures: None }
    }

    pub(super) fn clear(&mut self) {
        self.prompts.clear();
        self.clear_pictures();
    }

    pub(super) fn clear_pictures(&mut self) {
        self.pictures = None;
    }

    pub(super) fn pictures(&self) -> Option<&V> {
        self.pictures.as_ref().map(|(_, value)| value)
    }

    pub(super) fn matches(&self, key: &PictureKey) -> bool {
        self.pictures.as_ref().is_some_and(|(stored, _)| stored == key)
    }

    /// Free the old allocation before planning VRAM. The encoder synchronizes
    /// its stream before returning, so errors never publish partial pictures.
    pub(super) fn encode(&mut self, key: PictureKey, build: impl FnOnce(&[(Prompt, C)]) -> Result<V>) -> Result<()> {
        if !self.matches(&key) {
            self.clear_pictures();
            let value = build(&self.prompts)?;
            self.pictures = Some((key, value));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidate_only_inputs_to_each_cache_and_fall_back_for_unknown_weights() {
        let effects = |names: &[&str]| {
            let i = Invalidation::for_weights(names.iter().copied());
            (i.prompts, i.modulations, i.pictures)
        };
        assert_eq!(effects(&[]), (false, false, false));
        assert_eq!(effects(&["final_layer.linear.weight"]), (false, false, false));
        for w in ["blocks.1.mlp.layer1.weight", "blocks.3.self_attn.k_proj.weight", "blocks.4.cross_attn.q_proj.weight"] {
            assert_eq!(effects(&[w]), (false, false, true), "{w}");
        }
        for w in ["llm_adapter.blocks.1.mlp.0.weight", "blocks.2.cross_attn.k_proj.weight", "blocks.2.cross_attn.k_norm.weight"] {
            assert_eq!(effects(&[w]), (true, false, true), "{w}");
        }
        let modulation = "blocks.5.adaln_modulation_mlp.1.weight";
        assert_eq!(effects(&[modulation]), (false, true, true));
        assert_eq!(effects(&[modulation, "blocks.1.cross_attn.v_proj.weight"]), (true, true, true));
        assert_eq!(effects(&["blocks.0.future.weight"]), (true, true, true));
    }

    #[test]
    fn switching_stacks_combines_restored_and_new_dependencies() -> Result<()> {
        use crate::lora::{Lora, State};
        let mut state = State::default();
        let mut switch = |file: &str, weight: &str| -> Result<Invalidation> {
            let stack = [Lora { path: file.into(), strength: 1.0 }];
            let patches = [(weight.to_owned(), file.to_owned())].into();
            let changes = state.update(&stack, patches, |_, _| Ok(()))?;
            Ok(Invalidation::for_weights(changes.names()))
        };
        let cross = "blocks.4.cross_attn.k_proj.weight";
        let time = "t_embedder.1.linear_1.weight";
        assert_eq!(switch("a", cross)?, Invalidation { prompts: true, modulations: false, pictures: true });
        assert_eq!(switch("b", time)?, Invalidation { prompts: true, modulations: true, pictures: true });
        assert_eq!(switch("b", time)?, Invalidation::default());
        Ok(())
    }

    fn snap() -> Encoder {
        Encoder::SnapRef { adapter: "ref".into(), caption: Prompt::text("forest") }
    }

    fn key(encoder: Encoder) -> PictureKey {
        let image = Reference { height: 2, width: 2, latent: vec![0.25; 4] };
        PictureKey::new(encoder, (64, 32), (true, false), &["style".into()], &[image])
    }

    #[test]
    fn encoding_inputs_control_reuse() {
        let original = key(snap());
        let mut caption = Prompt::text("forest");
        caption.scale = 0.5;
        assert_ne!(original, key(Encoder::SnapRef { adapter: "ref".into(), caption }));
        assert_ne!(original, key(Encoder::SnapRef { adapter: "other".into(), caption: Prompt::text("forest") }));
        let mut image = Reference { height: 2, width: 2, latent: vec![0.25; 4] };
        let make = |size, attention, role: &str, image: &Reference| {
            PictureKey::new(snap(), size, attention, &[role.into()], std::slice::from_ref(image))
        };
        assert_eq!(original, make((64, 32), (true, false), "style", &image));
        assert_ne!(original, make((32, 64), (true, false), "style", &image));
        assert_ne!(original, make((64, 32), (true, true), "style", &image));
        assert_ne!(original, make((64, 32), (false, false), "style", &image));
        assert_ne!(original, make((64, 32), (true, false), "char", &image));
        image.latent[0] = 0.5;
        assert_ne!(original, make((64, 32), (true, false), "style", &image));
        let route = |duo, passes| key(Encoder::Refrain { duo, passes });
        assert_ne!(route(true, 2), route(false, 2));
        assert_ne!(route(true, 2), route(true, 3));
    }

    #[test]
    fn idle_preserves_prompts_and_weight_changes_drop_both() -> Result<()> {
        let mut cache = Conditioning::new();
        cache.prompts.push((Prompt::text("forest"), 1));
        cache.encode(key(snap()), |p| Ok(p[0].1))?;
        cache.encode(key(snap()), |_| panic!("warm hit encoded again"))?;
        cache.clear_pictures();
        assert!(cache.pictures().is_none());
        cache.encode(key(snap()), |p| Ok(p[0].1))?;
        cache.clear();
        assert!(cache.prompts.is_empty() && cache.pictures().is_none());
        Ok(())
    }

    #[test]
    fn failed_replacement_requires_a_fresh_encode_even_for_the_old_key() -> Result<()> {
        let mut cache = Conditioning::<(), _>::new();
        cache.encode(key(snap()), |_| Ok(1))?;
        let other = || key(Encoder::Refrain { duo: false, passes: 2 });
        assert!(cache.encode(other(), |_| anyhow::bail!("sync failed")).is_err());
        assert!(cache.pictures().is_none());
        cache.encode(key(snap()), |_| Ok(2))?;
        assert_eq!(cache.pictures(), Some(&2));
        Ok(())
    }
}
