//! Text generation with the Qwen3-VL and Qwen3.5 text encoders.

use diffusion::pipeline;
use diffusion::textgen::{Role, Sampling};
use swarm_engine_api::*;

use crate::detect::{thinks, writes_text};
use crate::pixels::rgb_frames;
use crate::{internal, unsupported, NativeEngine};

impl NativeEngine {
    pub(crate) fn run_text(&self, req: &TextGenerateRequest, progress: &mut dyn ProgressSink) -> EngineResult<TextReply> {
        if !writes_text(&req.model) {
            return Err(unsupported(format!("text generation with {} (the Qwen3-VL 4B and 8B and the Qwen3.5 9B text encoders in int8 write text)", req.model.name)));
        }
        if req.thinking && !thinks(&req.model) {
            return Err(unsupported(format!("thinking with {} (only Qwen3.5 thinks)", req.model.name)));
        }
        let turn = |t: &ChatTurn| {
            let role = match t.role {
                ChatRole::System => Role::System,
                ChatRole::User => Role::User,
                ChatRole::Assistant => Role::Assistant,
            };
            (role, t.text.clone())
        };
        let s = &req.sampling;
        let sampling = Sampling {
            temperature: s.temperature as f32,
            top_k: s.top_k as usize,
            top_p: s.top_p as f32,
            min_p: s.min_p as f32,
            repetition_penalty: s.repetition_penalty as f32,
            presence_penalty: s.presence_penalty as f32,
            seed: s.seed,
        };
        sampling.check().map_err(|e| EngineError::InvalidInput(e.to_string()))?;
        let mut loras = Vec::new();
        for p in &req.patches {
            match p {
                TextEncoderPatch::Lora { file, strength } => loras.push(diffusion::lora::Lora { path: file.path.clone(), strength: *strength }),
                TextEncoderPatch::Hooks { .. } => return Err(unsupported("LoRA hooks on text generation: load the LoRA with LoraLoader")),
                TextEncoderPatch::StopAtLayer { .. } => return Err(unsupported("CLIPSetLastLayer on text generation")),
            }
        }
        let r = pipeline::TextRequest {
            text_encoder: req.model.path.clone(),
            turns: req.turns.iter().map(turn).collect(),
            max_tokens: req.max_tokens as usize,
            thinking: req.thinking,
            sampling,
            loras,
            images: req.images.iter().flat_map(rgb_frames).collect(),
            drafts: diffusion::textgen::DRAFTS,
        };
        let out = self.gen().generate_text(&r, None, |_, tokens| {
            progress.progress(tokens as u32, req.max_tokens);
            !progress.interrupted()
        });
        let out = out.map_err(internal)?;
        Ok(TextReply { text: out.text, prompt_tokens: out.prompt_tokens as u32, tokens: out.tokens as u32, ended: out.ended })
    }
}
