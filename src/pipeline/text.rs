//! Text generation with the shared Qwen3-VL text encoder (see [`crate::textgen`]) or with MOSS Image's Qwen3.5
//! ([`crate::qwen35gen`]), beside whichever family is loaded.

use super::moss::Te;
use super::{shared_te_loras, Dump, Env, Family, FamilyState, Generator, Kind};
use crate::offload::{self, WeightSet};
use crate::textgen::{Role, Sampling};
use crate::vision::PromptImage;
use crate::{cuda, lora, qwen35, qwen35gen, st, te, tokenizer};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct TextRequest {
    /// A Qwen3-VL 4B or 8B text encoder, or a Qwen3.5 9B one.
    pub text_encoder: PathBuf,
    /// The conversation, put in the model's chat template.
    pub turns: Vec<(Role, String)>,
    /// Thinking included.
    pub max_tokens: usize,
    /// Qwen3.5: think before replying. The thinking is left out of the reply. Other models are refused.
    pub thinking: bool,
    pub sampling: Sampling,
    /// Text encoder LoRAs, at their clip strengths, baked in for this reply. Qwen3-VL only.
    pub loras: Vec<lora::Lora>,
    /// Pictures in front of the last user turn's text, as ComfyUI's Qwen3-VL template puts them. Qwen3-VL only.
    pub images: Vec<PromptImage>,
    /// Qwen3-VL: tokens drafted from the conversation after each one and checked in the same pass, 0 to 3
    /// ([`crate::textgen::DRAFTS`]). Only the speed changes: replies are drawn as without, from other random numbers.
    /// Qwen3.5 drafts none.
    pub drafts: usize,
}

#[derive(Clone, Debug)]
pub struct TextReply {
    /// Empty if `max_tokens` came while the model was thinking.
    pub text: String,
    pub prompt_tokens: usize,
    /// Thinking included.
    pub tokens: usize,
    /// False when `max_tokens` cut it short.
    pub ended: bool,
}

/// Tokens back to text as they come: one may end inside a character.
struct Pieces<F> {
    decoder: tokenizer::Decoder,
    /// The token that ends the thinking, until it comes: what is before it isn't text.
    until: Option<u32>,
    /// The text's tokens.
    text: Vec<u32>,
    /// Bytes not passed on yet.
    pending: Vec<u8>,
    written: usize,
    progress: F,
}

impl<F: FnMut(&str, usize) -> bool> Pieces<F> {
    fn new(decoder: tokenizer::Decoder, until: Option<u32>, progress: F) -> Self {
        Pieces { decoder, until, text: Vec::new(), pending: Vec::new(), written: 0, progress }
    }

    fn token(&mut self, id: u32) -> bool {
        self.written += 1;
        if let Some(end) = self.until {
            if id == end {
                self.until = None;
            }
            return (self.progress)("", self.written);
        }
        self.text.push(id);
        self.pending.extend_from_slice(self.decoder.token(id));
        let n = match std::str::from_utf8(&self.pending) {
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            _ => self.pending.len(),
        };
        let piece = String::from_utf8_lossy(&self.pending[..n]).into_owned();
        self.pending.drain(..n);
        (self.progress)(&piece, self.written)
    }

    fn reply(&self, prompt: usize, (tokens, ended): (Vec<u32>, bool)) -> TextReply {
        TextReply { text: self.decoder.text(&self.text), prompt_tokens: prompt, tokens: tokens.len(), ended }
    }
}

/// Under the older planner the encoder's layers get what VRAM is free past `need` for a reply, and go back to the units there
/// were, which this returns, after it ([`give_back`]).
fn take_room(env: &Env, ws: &mut WeightSet, st: &st::SafeTensors, need: usize) -> Result<usize> {
    let before = ws.resident();
    if !env.dynamic {
        return Ok(before);
    }
    env.st.sync()?;
    cuda::trim_pool()?;
    let room = (cuda::device_free()? + ws.vram_bytes()).saturating_sub(need + env.reserve);
    let p = offload::plan(&ws.layouts, room, env.slots);
    ws.set_resident(p.resident, p.slots, st)?;
    Ok(before)
}

fn give_back(env: &Env, ws: &mut WeightSet, st: &st::SafeTensors, before: usize) -> Result<()> {
    if env.dynamic {
        env.st.sync()?;
        ws.set_resident(before, env.slots, st)?;
    }
    if env.comfy {
        crate::comfy_memory::node_done()?;
    }
    Ok(())
}

fn weights(ws: &WeightSet) -> usize {
    ws.layouts.iter().map(|l| l.size).sum()
}

impl Generator {
    /// TIPO's expansion of an image prompt (see [`crate::tipo`]), with the checkpoint at `path`. Its weights are read into
    /// VRAM for the request and let go after it. `on_token(tokens)` stops the run with [`super::Cancelled`] by returning false.
    pub fn tipo(&mut self, path: &Path, r: &crate::tipo::Request, on_token: impl FnMut(usize) -> bool) -> Result<crate::tipo::Reply> {
        let model = crate::tipo::Model::load(path, &self.env.st)?;
        let out = model.expand(r, &self.env.st, on_token);
        self.tipo_done(model)?;
        out
    }

    /// TIPO's prompt for `r`, its ids, and the scores after each, to check the model against a reference.
    pub fn tipo_scores(&mut self, path: &Path, r: &crate::tipo::Request) -> Result<(String, Vec<u32>, Vec<Vec<f32>>)> {
        let model = crate::tipo::Model::load(path, &self.env.st)?;
        let p = crate::tipo::read_prompt(&r.prompt);
        let (prompt, _) = crate::tipo::build(&p, r.caption, r.length, r.aspect_ratio);
        let out = model.encode(&prompt).and_then(|ids| Ok((prompt, ids.clone(), model.scores(&ids, &self.env.st)?)));
        self.tipo_done(model)?;
        out
    }

    fn tipo_done(&mut self, model: crate::tipo::Model) -> Result<()> {
        self.env.st.sync()?;
        drop(model);
        if self.env.comfy {
            crate::comfy_memory::node_done()?;
        }
        Ok(())
    }

    /// The model's reply. `progress(piece, tokens)` hears the text as it is written, and stops the run with
    /// [`super::Cancelled`] by returning false; it hears empty pieces while the model thinks. Text encoder LoRAs are taken off first, so the model is the file's.
    pub fn generate_text(&mut self, r: &TextRequest, dump: Option<&mut Dump>, progress: impl FnMut(&str, usize) -> bool) -> Result<TextReply> {
        r.sampling.check()?;
        if qwen35gen::writes_text(&st::SafeTensors::open(&r.text_encoder)?) {
            if !r.loras.is_empty() || !r.images.is_empty() {
                return Err(lora::Unsupported("LoRAs and pictures on Qwen3.5's text generation: only Qwen3-VL's takes them".into()).into());
            }
            return self.generate_text35(r, dump, progress);
        }
        if r.thinking {
            return Err(lora::Unsupported("thinking with this text encoder: only Qwen3.5 thinks".into()).into());
        }
        self.ensure_te(&r.text_encoder)?;
        // a strength of 0 skips a LoRA, as ComfyUI's loader does
        let loras: Vec<lora::Lora> = r.loras.iter().filter(|l| l.strength != 0.0).cloned().collect();
        self.te.as_ref().unwrap().enc.check_generate_loras(&loras)?;
        if self.family.kind().is_some_and(Kind::uses_shared_te) {
            self.set_text_encoder_loras(&loras)?;
        } else {
            shared_te_loras(self.te.as_mut(), &loras, &self.env.st)?;
        }
        let mut turns = r.turns.clone();
        if !r.images.is_empty() {
            let Some(user) = turns.iter_mut().rev().find(|(role, _)| *role == Role::User) else {
                anyhow::bail!("pictures need a user turn to go in");
            };
            user.1 = format!("{}{}", te::VISION_BLOCK.repeat(r.images.len()), user.1);
        }
        let shared = self.te.as_mut().unwrap();
        let embeds = if r.images.is_empty() { Vec::new() } else { shared.vision_embeds(&r.images, &self.env, None)? };
        let images: Vec<&crate::vision::Embeds> = embeds.iter().map(|e| e.as_ref()).collect();
        let enc = &self.te.as_ref().unwrap().enc;
        let ids = enc.chat_tokens(&turns)?;
        // each picture's tokens take the place of its one <|image_pad|>
        let rows = ids.len() + images.iter().map(|e| e.tokens - 1).sum::<usize>();
        let mut pieces = Pieces::new(enc.tokenizer().decoder(), None, progress);
        let need = enc.generate_bytes(rows, rows + r.max_tokens)?;
        self.make_room(weights(&self.te.as_ref().unwrap().enc.ws) + need)?;
        let enc = &mut self.te.as_mut().unwrap().enc;
        let before = take_room(&self.env, &mut enc.ws, &enc.st, need)?;
        let out = enc.generate(&ids, &images, r.max_tokens, r.drafts, &r.sampling, &self.env.st, dump, &mut |id| pieces.token(id));
        give_back(&self.env, &mut enc.ws, &enc.st, before)?;
        Ok(pieces.reply(rows, out?))
    }

    /// As MOSS Image's own encoder if that family is loaded, and beside the family otherwise.
    fn generate_text35(&mut self, r: &TextRequest, dump: Option<&mut Dump>, progress: impl FnMut(&str, usize) -> bool) -> Result<TextReply> {
        let own = matches!(self.family, Family::Moss(_));
        let mut te = match own {
            true => {
                self.ensure_qwen35(&r.text_encoder)?;
                let Family::Moss(f) = &mut self.family else { unreachable!() };
                let mut te = f.te.take().unwrap();
                if te.enc.apply_loras(&[], &self.env.st)? {
                    f.clear_prompts();
                }
                te
            }
            false => match self.te35.take().filter(|t| t.path == r.text_encoder) {
                Some(t) => t,
                None => self.load_te35(&r.text_encoder)?,
            },
        };
        let out = self.write35(&mut te, r, dump, progress);
        match &mut self.family {
            Family::Moss(f) => f.te = Some(te),
            _ => self.te35 = Some(te),
        }
        out
    }

    fn load_te35(&mut self, path: &Path) -> Result<Te> {
        self.env.st.sync()?;
        // nothing else uses the other text encoder
        if !self.family.kind().is_some_and(Kind::uses_shared_te) {
            self.te = None;
        }
        let t0 = Instant::now();
        let enc = qwen35::TextEncoder::load(qwen35::open(path, &self.env.st)?, 0, self.env.threads, &self.env.st)?;
        eprintln!("text encoder ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(Te { path: path.to_path_buf(), enc, tok: tokenizer::Tokenizer::qwen35()? })
    }

    fn write35(&mut self, te: &mut Te, r: &TextRequest, dump: Option<&mut Dump>, progress: impl FnMut(&str, usize) -> bool) -> Result<TextReply> {
        let ids = te.tok.encode(&qwen35gen::chat(&r.turns, r.thinking))?;
        let mut pieces = Pieces::new(te.tok.decoder(), r.thinking.then_some(qwen35gen::THINK_END), progress);
        let need = te.enc.generate_bytes(ids.len(), ids.len() + r.max_tokens)?;
        let enc = &mut te.enc;
        self.make_room(weights(&enc.ws) + need)?;
        let before = take_room(&self.env, &mut enc.ws, &enc.st, need)?;
        let out = enc.generate(&ids, r.max_tokens, &r.sampling, &self.env.st, dump, &mut |id| pieces.token(id));
        give_back(&self.env, &mut enc.ws, &enc.st, before)?;
        Ok(pieces.reply(ids.len(), out?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_is_left_out_of_the_text() {
        let tok = tokenizer::Tokenizer::qwen35().unwrap();
        let ids = tok.encode("a plan\n</think>\n\nA lake 🌊, as I \"think\".").unwrap();
        let run = |ids: &[u32], until: Option<u32>| {
            let mut heard = String::new();
            let mut p = Pieces::new(tok.decoder(), until, |t: &str, _| {
                heard.push_str(t);
                true
            });
            assert!(ids.iter().all(|id| p.token(*id)));
            let r = p.reply(3, (ids.to_vec(), true));
            assert_eq!(r.text, heard);
            assert_eq!(r.tokens, ids.len());
            r.text
        };
        assert_eq!(run(&ids, Some(qwen35gen::THINK_END)), "\n\nA lake 🌊, as I \"think\".");
        assert_eq!(run(&ids[..2], Some(qwen35gen::THINK_END)), "");
        assert_eq!(run(&ids[..2], None), "a plan");
    }
}
