//! Text generation with the shared Qwen3-VL text encoder (see [`crate::textgen`]), beside whichever family is loaded.

use super::{shared_te_loras, Dump, Generator, Kind};
use crate::textgen::{Role, Sampling};
use crate::{cuda, offload};
use anyhow::Result;
use std::path::PathBuf;

pub struct TextRequest {
    /// A Qwen3-VL 4B or 8B text encoder.
    pub text_encoder: PathBuf,
    /// The conversation, put in the model's chat template.
    pub turns: Vec<(Role, String)>,
    pub max_tokens: usize,
    pub sampling: Sampling,
}

#[derive(Clone, Debug)]
pub struct TextReply {
    pub text: String,
    pub prompt_tokens: usize,
    pub tokens: usize,
    /// False when `max_tokens` cut it short.
    pub ended: bool,
}

impl Generator {
    /// The model's reply. `progress(piece, tokens)` hears the text as it is written, and stops the run with
    /// [`super::Cancelled`] by returning false. Text encoder LoRAs are taken off first, so the model is the file's.
    pub fn generate_text(&mut self, r: &TextRequest, dump: Option<&mut Dump>, mut progress: impl FnMut(&str, usize) -> bool) -> Result<TextReply> {
        r.sampling.check()?;
        self.ensure_te(&r.text_encoder)?;
        if self.family.kind().is_some_and(Kind::uses_shared_te) {
            self.set_text_encoder_loras(&[])?;
        } else {
            shared_te_loras(self.te.as_mut(), &[], &self.env.st)?;
        }
        let enc = &self.te.as_ref().unwrap().enc;
        let ids = enc.chat_tokens(&r.turns)?;
        let decoder = enc.tokenizer().decoder();
        // under the older planner the encoder's layers get what VRAM can be freed for them, and give it back after
        let need = enc.generate_bytes(ids.len(), ids.len() + r.max_tokens)?;
        if self.env.dynamic {
            let weights = enc.ws.layouts.iter().map(|l| l.size).sum::<usize>();
            self.make_room(weights + need)?;
            self.env.st.sync()?;
            cuda::trim_pool()?;
            let room = cuda::device_free()?.saturating_sub(need + self.env.reserve);
            let enc = &mut self.te.as_mut().unwrap().enc;
            let p = offload::plan(&enc.ws.layouts, room, self.env.slots);
            enc.ws.set_resident(p.resident, p.slots, &enc.st)?;
        }
        // text not passed on yet: a token may end inside a character
        let mut pending: Vec<u8> = Vec::new();
        let mut written = 0;
        let enc = &mut self.te.as_mut().unwrap().enc;
        let out = enc.generate(&ids, r.max_tokens, &r.sampling, &self.env.st, dump, &mut |id| {
            pending.extend_from_slice(decoder.token(id));
            written += 1;
            let n = match std::str::from_utf8(&pending) {
                Ok(_) => pending.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => pending.len(),
            };
            let piece = String::from_utf8_lossy(&pending[..n]).into_owned();
            pending.drain(..n);
            progress(&piece, written)
        });
        if self.env.dynamic {
            self.env.st.sync()?;
            let enc = &mut self.te.as_mut().unwrap().enc;
            enc.ws.set_resident(0, self.env.slots, &enc.st)?;
        }
        if self.env.comfy {
            crate::comfy_memory::node_done()?;
        }
        let (tokens, ended) = out?;
        Ok(TextReply { text: decoder.text(&tokens), prompt_tokens: ids.len(), tokens: tokens.len(), ended })
    }
}
