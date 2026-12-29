use anyhow::{bail, Result};

/// A prompt as ComfyUI's conditioning is built from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    /// `<break>` chunks, encoded apart and joined. Each is (text, weight) segments.
    pub chunks: Vec<Vec<(String, f32)>>,
    /// `ConditioningMultiply` and `ConditioningZeroOut`, on the text encoder's output.
    pub scale: f32,
}

impl Prompt {
    pub fn new(segments: Vec<(String, f32)>) -> Self {
        Prompt { chunks: vec![segments], scale: 1.0 }
    }

    pub fn text(text: &str) -> Self {
        Self::new(vec![(text.to_string(), 1.0)])
    }

    /// For the models whose prompts can't take `<break>`.
    pub(super) fn segments(&self) -> Result<&[(String, f32)]> {
        match self.chunks.as_slice() {
            [segments] => Ok(segments),
            _ => bail!("this model takes one prompt chunk"),
        }
    }
}

/// A reference latent, [channels, height, width] f32 at model scale: 16 channels for Krea 2, 64 for Qwen Image 2.1.
#[derive(Clone)]
pub struct Reference {
    pub latent: Vec<f32>,
    pub height: usize,
    pub width: usize,
}
