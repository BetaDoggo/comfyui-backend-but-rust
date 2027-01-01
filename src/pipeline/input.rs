use anyhow::{bail, Result};

/// A prompt as ComfyUI's conditioning is built from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    /// `<break>` chunks, encoded apart and joined. Each is (text, weight) segments.
    pub chunks: Vec<Vec<(String, f32)>>,
    /// SwarmTextEncodeAdvanced tokenizes each leaf separately, even for one unweighted string.
    pub leaves: bool,
    /// `ConditioningMultiply` and `ConditioningZeroOut`, on the text encoder's output.
    pub scale: f32,
}

impl Prompt {
    /// A Swarm prompt with separately tokenized segments.
    pub fn new(segments: Vec<(String, f32)>) -> Self {
        Prompt { chunks: vec![segments], leaves: true, scale: 1.0 }
    }

    /// A plain prompt, tokenized with the model's template as one string.
    pub fn text(text: &str) -> Self {
        Prompt { chunks: vec![vec![(text.to_string(), 1.0)]], leaves: false, scale: 1.0 }
    }

    /// For the models whose prompts can't take `<break>`.
    pub(super) fn segments(&self) -> Result<&[(String, f32)]> {
        match self.chunks.as_slice() {
            [segments] => Ok(segments),
            _ => bail!("this model takes one prompt chunk"),
        }
    }
}

/// A reference latent, [channels, height, width] f32 at model scale: 16 channels for Krea 2 and FLUX.1, 64 for Qwen Image 2.1.
#[derive(Clone, PartialEq)]
pub struct Reference {
    pub latent: Vec<f32>,
    pub height: usize,
    pub width: usize,
}

#[test]
fn plain_and_swarm_prompts_have_distinct_cache_keys() {
    let text = "<|im_start|>user\nlake<|im_end|>";
    let plain = Prompt::text(text);
    let swarm = Prompt::new(vec![(text.into(), 1.0)]);
    assert_eq!(plain.chunks, swarm.chunks);
    assert_ne!(plain, swarm);
}
