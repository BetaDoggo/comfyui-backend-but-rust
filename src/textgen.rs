//! Text generation with the Qwen3-VL text encoders of [`crate::te`]: the prompt runs through the encoder's own layers, as
//! for an image, and each new token through them one row at a time, with the earlier tokens' keys and values cached. The
//! weights stay the encoder's: only what encoding has no use for (the 4B's last layer, the final norm and the output
//! head) is read for this. Qwen3.5's side is [`crate::qwen35gen`].
//!
//! The sampling is ComfyUI's `BaseGenerate.sample_token`, with the random draw from a generator of our own.

use crate::cuda::{memcpy_2d_d2d, DevBuf, PinnedBuf, Stream};
use crate::ffi::{k, null, off, s, DT_F32, PM, PRO_PLAIN, PRO_RMS, PRO_SWIGLU};
use crate::offload::Layout;
use crate::pipeline::{Cancelled, Dump};
use crate::te::{position_ids, rope_table, Spec, TextEncoder, EPS, HD, HK, HQ, IM_START, PAD};
use crate::vision::Embeds;
use anyhow::{bail, ensure, Result};
use std::time::Instant;

const IM_END: u32 = 151645;
/// The model's tokens that end a reply.
const STOP: [u32; 2] = [IM_END, PAD];
/// Width of one token's cached keys, and of its values.
const KV: usize = HK * HD;
/// Tokens of prompt and reply together.
pub const MAX_CONTEXT: usize = 8192;
/// Steps whose logits a dump keeps.
const DUMP_STEPS: usize = 16;

/// The system turn that makes the model rewrite a short prompt as a detailed one.
pub const EXPAND: &str = "You write prompts for a text-to-image model. Rewrite the user's idea as one detailed prompt. Keep every subject, action, \
style, color, count and piece of text the user gave, in the meaning they gave it, and invent no new main subjects. Where the idea is vague, add concrete \
visual detail: composition and viewpoint, setting, lighting, colors, materials, textures, mood and, if none is given, a fitting visual style. Write plain \
descriptive sentences in one paragraph of 60 to 150 words. Answer with the prompt alone: no title, no quotes around it, no explanation.";

/// How the next token is drawn. The defaults are ComfyUI's Generate Text node's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 takes the likeliest token.
    pub temperature: f32,
    /// Only this many of the likeliest tokens; 0 is all of them.
    pub top_k: usize,
    /// Only the likeliest tokens that together reach this probability; 1 is all of them.
    pub top_p: f32,
    /// Only the tokens at least this many times as likely as the likeliest; 0 is all of them.
    pub min_p: f32,
    /// Divides (or, below zero, multiplies) the score of a token already written.
    pub repetition_penalty: f32,
    /// Taken off the score of a token already written.
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, top_k: 64, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.05, presence_penalty: 0.0, seed: 0 }
    }
}

impl Sampling {
    pub fn check(&self) -> Result<()> {
        let range = |name: &str, v: f32, lo: f32, hi: f32| {
            ensure!(v.is_finite() && (lo..=hi).contains(&v), "{name} {v} must be from {lo} to {hi}");
            Ok(())
        };
        range("temperature", self.temperature, 0.0, 2.0)?;
        range("top_p", self.top_p, 0.0, 1.0)?;
        range("min_p", self.min_p, 0.0, 1.0)?;
        range("presence penalty", self.presence_penalty, -5.0, 5.0)?;
        range("repetition penalty", self.repetition_penalty, 0.01, 5.0)
    }

    /// The next token from its scores, in which the tokens already `seen`, each listed once, are penalized first. `draw` is
    /// from 0 to 1.
    pub(crate) fn pick(&self, logits: &mut [f32], seen: &[u32], draw: f32) -> u32 {
        match self.choices(logits, seen) {
            Choices::Greedy(id) => id,
            Choices::Weighted(top, p) => draw_from(&top, &p, draw),
        }
    }

    /// What [`Self::pick`] draws from.
    fn choices(&self, logits: &mut [f32], seen: &[u32]) -> Choices {
        if self.repetition_penalty != 1.0 || self.presence_penalty != 0.0 {
            for &id in seen {
                let v = &mut logits[id as usize];
                *v = if *v < 0.0 { *v * self.repetition_penalty } else { *v / self.repetition_penalty } - self.presence_penalty;
            }
        }
        let max = greatest(logits);
        if self.temperature == 0.0 {
            return Choices::Greedy(logits.iter().position(|v| *v == max).unwrap_or(0) as u32);
        }
        let t = self.temperature;
        // a score below what min_p allows is dropped here, with room for rounding, as nearly every one is: min_p is applied
        // to what is left
        let floor = if self.min_p > 0.0 { max + t * (self.min_p.ln() - 0.1) } else { f32::NEG_INFINITY };
        // likeliest first. With top_k, only the scores at least as high as the k-th highest can stay: one pass finds it, so
        // the rest of the vocabulary isn't gathered and sorted. Dividing by t can tie scores that differ, so the bar is
        // that score over t, which keeps every tie for the sort below to settle by id, as before
        let bar = match self.top_k {
            k @ 1..=256 => kth_greatest(logits, k) / t,
            _ => f32::NEG_INFINITY,
        };
        let mut top: Vec<(f32, u32)> = logits.iter().enumerate().filter(|(_, v)| **v >= floor && **v / t >= bar).map(|(i, v)| (v / t, i as u32)).collect();
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if self.top_k > 0 && self.top_k < top.len() {
            top.select_nth_unstable_by(self.top_k - 1, order);
            top.truncate(self.top_k);
        }
        if self.min_p > 0.0 {
            // a probability against the greatest one is the exponential of the scores' difference
            let max = top.iter().fold(f32::NEG_INFINITY, |m, v| m.max(v.0));
            top.retain(|v| (v.0 - max).exp() >= self.min_p);
        }
        top.sort_unstable_by(order);
        let max = top[0].0;
        let mut p: Vec<f64> = top.iter().map(|v| ((v.0 - max) as f64).exp()).collect();
        let sum: f64 = p.iter().sum();
        if self.top_p < 1.0 {
            // a token stays while those before it fall short of top_p
            let mut before = 0.0;
            let n = p.iter().take_while(|&&v| { let keep = before < self.top_p as f64; before += v / sum; keep }).count();
            p.truncate(n.max(1));
        }
        top.truncate(p.len());
        Choices::Weighted(top, p)
    }
}

/// The tokens a draw can give: the likeliest alone, or each kept one (likeliest first) with its weight, not normalized.
enum Choices {
    Greedy(u32),
    Weighted(Vec<(f32, u32)>, Vec<f64>),
}

/// The token `draw` (from 0 to 1) lands on, across the weights `p` of `top`'s tokens.
fn draw_from(top: &[(f32, u32)], p: &[f64], draw: f32) -> u32 {
    let mut left = draw as f64 * p.iter().sum::<f64>();
    for (v, (_, id)) in p.iter().zip(top) {
        left -= v;
        if left < 0.0 {
            return *id;
        }
    }
    top[p.len() - 1].1
}

/// Speculative decoding's check of a drafted token against the model's choices for that place: the token itself with the
/// probability the model gives it, else one drawn from what is left once it is taken out. What comes out is distributed as
/// a plain draw would be. `draw` is called once or twice.
fn check_draft(choices: Choices, drafted: u32, draw: &mut dyn FnMut() -> f32) -> u32 {
    match choices {
        Choices::Greedy(id) => id,
        Choices::Weighted(top, mut p) => {
            let sum: f64 = p.iter().sum();
            let at = top.iter().position(|v| v.1 == drafted);
            if let Some(i) = at {
                if (draw() as f64) < p[i] / sum {
                    return drafted;
                }
                p[i] = 0.0;
                if p.iter().all(|v| *v == 0.0) {
                    return drafted;
                }
            }
            draw_from(&top, &p, draw())
        }
    }
}

/// Up to `k` tokens that may come next, copied from the last place in `ctx` that ended as it ends now (on its last 3
/// tokens, else 2, else 1): prompt lookup, which suits replies that restate their prompt.
fn draft(ctx: &[u32], k: usize) -> Vec<u32> {
    if k == 0 {
        return Vec::new();
    }
    for n in (1..=3).rev() {
        if ctx.len() <= n {
            continue;
        }
        let tail = &ctx[ctx.len() - n..];
        if let Some(s) = (0..ctx.len() - n).rev().find(|&s| &ctx[s..s + n] == tail) {
            let from = s + n;
            return ctx[from..(from + k).min(ctx.len())].to_vec();
        }
    }
    Vec::new()
}

/// The k-th greatest value (counting equal ones apart), or minus infinity where there are fewer: one pass that keeps the k
/// greatest so far, smallest first, which almost every value falls short of.
fn kth_greatest(v: &[f32], k: usize) -> f32 {
    let mut kept: Vec<f32> = Vec::with_capacity(k + 1);
    let mut bar = f32::NEG_INFINITY;
    for &x in v {
        if kept.len() == k && x <= bar {
            continue;
        }
        let at = kept.partition_point(|&y| y < x);
        kept.insert(at, x);
        if kept.len() > k {
            kept.remove(0);
        }
        if kept.len() == k {
            bar = kept[0];
        }
    }
    if kept.len() == k { bar } else { f32::NEG_INFINITY }
}

/// The greatest value, in lanes the compiler can run side by side.
fn greatest(v: &[f32]) -> f32 {
    let mut m = [f32::NEG_INFINITY; 16];
    let chunks = v.chunks_exact(16);
    let rest = chunks.remainder().iter().fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
    for c in chunks {
        for (m, &x) in m.iter_mut().zip(c) {
            *m = if x > *m { x } else { *m };
        }
    }
    m.into_iter().fold(rest, f32::max)
}

/// SplitMix64, as a draw from 0 to 1 (excluded).
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn draw(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Who wrote a turn of the conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

/// The model's chat template around `turns`, ready for the assistant's next one.
pub fn chat(turns: &[(Role, String)]) -> String {
    let mut out = String::new();
    for (role, text) in turns {
        let name = match role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|im_start|>{name}\n{text}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// What encoding doesn't use, held in pinned RAM since the first request: the layers past the encoder's last, and the
/// final norm with the output head.
pub struct Extra {
    tail: Vec<PinnedBuf>,
    head: PinnedBuf,
}

/// One reply's caches, and its copy of [`Extra`] in VRAM.
pub struct Cache {
    /// The layers past the encoder's last, in order.
    pub(crate) tail: Vec<(DevBuf, Layout)>,
    head: (DevBuf, Layout),
    /// Each layer's, f32 [cap, KV].
    keys: Vec<DevBuf>,
    values: Vec<DevBuf>,
    cap: usize,
}

impl Cache {
    /// Keep the keys and values of `rows` tokens from `pos`, out of the layer's `qkv` rows.
    pub(crate) fn keep(&self, layer: usize, pos: usize, qkv: PM, rows: usize, st: &Stream) -> Result<()> {
        ensure!(pos + rows <= self.cap, "past the {} tokens there is room for", self.cap);
        let stride = (HQ + 2 * HK) * HD * 4;
        let copy = |dst: &DevBuf, from: usize| memcpy_2d_d2d(dst.at(pos * KV * 4), KV * 4, off(qkv, from * 4), stride, KV * 4, rows, st);
        copy(&self.keys[layer], HQ * HD)?;
        copy(&self.values[layer], HQ * HD + KV)
    }
}

/// One row's scratch.
struct Row {
    x: DevBuf,
    xr: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    gu: DevBuf,
    /// A row of the embedding table on its way to `x`, where the table isn't in VRAM.
    emb: DevBuf,
}

/// csrc/textgen.cu's `TgToken`: one token's forward pass.
#[repr(C)]
pub struct Token {
    /// `TgLayer`s, of 14 pointers each.
    pub layers: PM,
    pub norm: PM,
    pub head: PM,
    pub shead: PM,
    /// This token's row.
    pub rope: PM,
    pub x: PM,
    pub qkv: PM,
    pub attn: PM,
    pub gu: PM,
    pub logits: PM,
    pub nlayers: i32,
    pub d: i32,
    pub ff: i32,
    pub vocab: i32,
    pub pos: i32,
    pub eps: f32,
}

/// Fails for a request no model can take.
pub(crate) fn check_request(ids: &[u32], max_tokens: usize, sampling: &Sampling) -> Result<()> {
    sampling.check()?;
    ensure!(!ids.is_empty() && max_tokens > 0, "a reply needs a prompt and at least one token");
    if ids.len() + max_tokens > MAX_CONTEXT {
        return Err(crate::lora::Unsupported(format!("{} prompt tokens and {max_tokens} more: the context is {MAX_CONTEXT} tokens", ids.len())).into());
    }
    Ok(())
}

/// What [`write_reply`] wrote.
pub(crate) struct Written {
    /// Without the token that ends the reply.
    pub tokens: Vec<u32>,
    /// Whether the model ended it.
    pub ended: bool,
    prompt_s: f64,
    wrote_s: f64,
}

impl Written {
    pub fn report(&self, ids: &[u32], resident: usize, units: usize) {
        // the first token comes out of the prompt's run
        let steps = (self.tokens.len() + self.ended as usize).saturating_sub(1).max(1);
        eprintln!("text: {} prompt tokens in {:.2}s, {} tokens in {:.2}s ({:.1} ms a token), {resident} of {units} units in VRAM", ids.len(), self.prompt_s,
            self.tokens.len(), self.wrote_s, self.wrote_s * 1e3 / steps as f64);
    }
}

/// The reply to `ids`, whose last token's scores are in `scores` (f32, `vocab` of them) or on their way
/// there since `t0`. `next(id, pos)` leaves the scores after the token `id` at `pos` there.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_reply(ids: &[u32], max_tokens: usize, sampling: &Sampling, stop: &[u32], scores: &DevBuf, vocab: usize, t0: Instant, st: &Stream,
    mut dump: Option<&mut Dump>, on_token: &mut dyn FnMut(u32) -> bool, next: &mut dyn FnMut(u32, usize) -> Result<()>) -> Result<Written> {
    let mut bytes = PinnedBuf::alloc(vocab * 4)?;
    let mut logits = vec![0f32; vocab];
    let mut seen: Vec<u32> = Vec::new();
    let mut rng = Rng(sampling.seed);
    let mut reply = Vec::new();
    let mut ended = false;
    let mut prompt_s = 0.0;
    for step in 0..max_tokens {
        scores.download(0, bytes.as_mut_slice(), st)?;
        // SAFETY: any four bytes are an f32, and the buffer holds `vocab` of them
        logits.copy_from_slice(unsafe { std::slice::from_raw_parts(bytes.ptr() as *const f32, vocab) });
        if step == 0 {
            prompt_s = t0.elapsed().as_secs_f64();
        }
        if let Some(d) = dump.as_deref_mut().filter(|_| step < DUMP_STEPS) {
            d.insert(format!("logits.{step}"), ("F32".into(), vec![vocab], bytes.as_mut_slice().to_vec()));
        }
        // an infinity's and a NaN's exponent is all ones
        let bad = logits.iter().fold(false, |b, v| b | (v.to_bits() & 0x7f80_0000 == 0x7f80_0000));
        ensure!(!bad, "the model's scores aren't finite at token {step}");
        let id = sampling.pick(&mut logits, &seen, rng.draw());
        if stop.contains(&id) {
            ended = true;
            break;
        }
        if !seen.contains(&id) {
            seen.push(id);
        }
        reply.push(id);
        if !on_token(id) {
            bail!(Cancelled);
        }
        if step + 1 < max_tokens {
            next(id, ids.len() + step)?;
        }
    }
    st.sync()?;
    if let Some(d) = dump {
        let raw = |v: &[u32]| ("I32".to_string(), vec![v.len()], v.iter().flat_map(|t| (*t as i32).to_le_bytes()).collect());
        d.insert("ids".into(), raw(ids));
        d.insert("tokens".into(), raw(&reply));
    }
    Ok(Written { tokens: reply, ended, prompt_s, wrote_s: t0.elapsed().as_secs_f64() - prompt_s })
}

/// Rows a pass of [`write_drafted`] runs at most: the new token and the drafts after it.
pub(crate) const MAX_ROWS: usize = DRAFTS + 1;

/// Tokens drafted after each one by default: as many as a pass takes.
pub use crate::families::TEXT_DRAFTS as DRAFTS;

/// [`write_reply`] with speculative decoding: after each token, up to `drafts` (at most `MAX_ROWS - 1`) tokens [`draft`]ed
/// from the prompt and the reply so far go through the model with it in one pass, and are kept while [`check_draft`] keeps
/// them. The reply is drawn as `write_reply` would draw it, with other random numbers. `scores` holds `MAX_ROWS` rows of
/// `vocab`; `next(tokens, pos)` leaves there the scores after each of `tokens`, the first at `pos`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_drafted(ids: &[u32], max_tokens: usize, drafts: usize, sampling: &Sampling, stop: &[u32], scores: &DevBuf, vocab: usize, t0: Instant,
    st: &Stream, on_token: &mut dyn FnMut(u32) -> bool, next: &mut dyn FnMut(&[u32], usize) -> Result<()>) -> Result<Written> {
    let drafts = drafts.min(MAX_ROWS - 1);
    let mut bytes = PinnedBuf::alloc(MAX_ROWS * vocab * 4)?;
    let mut logits = vec![0f32; vocab];
    let mut seen: Vec<u32> = Vec::new();
    let mut rng = Rng(sampling.seed);
    let mut ctx = ids.to_vec();
    let mut reply = Vec::new();
    let mut ended = false;
    let mut prompt_s = 0.0;
    // the tokens after the one the last pass ran first
    let mut fed: Vec<u32> = Vec::new();
    let (mut passes, mut kept) = (0usize, 0usize);
    'reply: loop {
        let rows = fed.len() + 1;
        scores.download(0, &mut bytes.as_mut_slice()[..rows * vocab * 4], st)?;
        if passes == 0 {
            prompt_s = t0.elapsed().as_secs_f64();
        }
        passes += 1;
        for row in 0..rows {
            // SAFETY: any four bytes are an f32, and the buffer holds `rows * vocab` of them
            logits.copy_from_slice(unsafe { std::slice::from_raw_parts((bytes.ptr() as *const f32).add(row * vocab), vocab) });
            let bad = logits.iter().fold(false, |b, v| b | (v.to_bits() & 0x7f80_0000 == 0x7f80_0000));
            ensure!(!bad, "the model's scores aren't finite at token {}", reply.len());
            let choices = sampling.choices(&mut logits, &seen);
            let id = match fed.get(row) {
                Some(&d) => check_draft(choices, d, &mut || rng.draw()),
                None => match choices {
                    Choices::Greedy(id) => id,
                    Choices::Weighted(top, p) => draw_from(&top, &p, rng.draw()),
                },
            };
            if stop.contains(&id) {
                ended = true;
                break 'reply;
            }
            if !seen.contains(&id) {
                seen.push(id);
            }
            reply.push(id);
            ctx.push(id);
            if !on_token(id) {
                bail!(Cancelled);
            }
            if reply.len() == max_tokens {
                break 'reply;
            }
            if fed.get(row) != Some(&id) {
                break;
            }
            kept += 1;
        }
        // the newest token, then what may follow it, within the reply's length
        let last = *reply.last().unwrap();
        fed = draft(&ctx, drafts.min(max_tokens - reply.len() - 1));
        let tokens: Vec<u32> = std::iter::once(last).chain(fed.iter().copied()).collect();
        next(&tokens, ids.len() + reply.len() - 1)?;
    }
    st.sync()?;
    if passes > 1 {
        eprintln!("text: {} tokens in {} passes, {kept} drafted tokens kept", reply.len(), passes - 1);
    }
    Ok(Written { tokens: reply, ended, prompt_s, wrote_s: t0.elapsed().as_secs_f64() - prompt_s })
}

/// Whether `st` is a text encoder that can write text: Qwen3-VL 4B or 8B, or Qwen3.5 9B, in int8, with the layers and the
/// norm that encoding alone doesn't need.
pub fn writes_text(st: &crate::st::SafeTensors) -> bool {
    crate::qwen35gen::writes_text(st) || qwen3vl_writes_text(st)
}

fn qwen3vl_writes_text(st: &crate::st::SafeTensors) -> bool {
    let Ok(spec) = Spec::detect(st) else { return false };
    let has = |x: &str| st.has(&format!("{}{x}", spec.pre));
    // an fp8 file's embedding is quantized as it loads
    has("layers.35.self_attn.q_proj.weight_scale") && has("layers.0.self_attn.q_norm.weight") && (has("embed_tokens.weight_scale") || spec.is_fp8(st)) && has("norm.weight")
        && !has("layers.36.input_layernorm.weight")
}

/// Where the output head is: its own tensor, or the embedding table.
fn head_name(st: &crate::st::SafeTensors, spec: &Spec) -> String {
    if st.has("lm_head.weight") { "lm_head".into() } else { format!("{}embed_tokens", spec.pre) }
}

fn head_layout(st: &crate::st::SafeTensors, spec: &Spec) -> Result<Layout> {
    let name = head_name(st, spec);
    let mut l = Layout::new();
    l.raw(st, "w", &[format!("{name}.weight")])?;
    l.raw(st, "s", &[format!("{name}.weight_scale")])?;
    l.f32(st, "norm", &format!("{}norm.weight", spec.pre), 0.0)?;
    Ok(l)
}

impl TextEncoder {
    /// The layers in the file, of which encoding runs the first.
    fn file_layers(&self) -> usize {
        (0..).take_while(|i| self.st.has(&format!("{}layers.{i}.input_layernorm.weight", self.spec.pre))).count()
    }

    /// VRAM a reply takes next to the encoder's own weights, with room for `cap` tokens of which `prompt` at once.
    pub fn generate_bytes(&self, prompt: usize, cap: usize) -> Result<usize> {
        let layers = self.file_layers();
        let mut tail = head_layout(&self.st, &self.spec)?.size;
        for i in self.ws.len()..layers {
            tail += self.spec.layer(&self.st, i)?.size;
        }
        let Spec { d, ff, .. } = self.spec;
        let vocab = self.st.info(&format!("{}.weight", head_name(&self.st, &self.spec)))?.shape[0];
        // a drafted pass's rows and their scores
        let rows = MAX_ROWS * (d + (HQ + 2 * HK) * HD + HQ * HD + 2 * ff + vocab) * 4;
        Ok(tail + 2 * layers * cap * KV * 4 + 2 * ff * d * 4 + prompt * (2 * d + 3 * ff + 3 * HQ * HD) * 4 + rows)
    }

    /// Refuses LoRAs a reply couldn't take whole: their patches go into the encoder's loaded layers and its vision tower
    /// only, and a module that matches none of them (the output head's, another model's) would be passed over.
    pub fn check_generate_loras(&self, loras: &[crate::lora::Lora]) -> Result<()> {
        if loras.is_empty() {
            return Ok(());
        }
        let (loaded, layers) = (self.ws.len(), self.file_layers());
        if loaded < layers {
            return Err(crate::lora::Unsupported(format!("text encoder LoRAs on text generation with an encoder loaded for {loaded} of its {layers} layers")).into());
        }
        // the vision tower's modules are baked into it, by the shared encoder that holds both
        let vision = crate::vision::Spec::detect(&self.st).ok().map(|(_, pre)| pre);
        for l in loras {
            let misses = crate::lora::text_encoder_misses(self.lora_comfy(), &self.st, self.spec.pre, vision, l)?;
            if let Some(first) = misses.first() {
                let name = l.path.file_name().map_or_else(|| l.path.display().to_string(), |n| n.to_string_lossy().into_owned());
                return Err(crate::lora::Unsupported(format!("{name}: {} of its modules patch nothing this engine can change in the text encoder, such as {first}", misses.len())).into());
            }
        }
        Ok(())
    }

    fn load_extra(&mut self) -> Result<()> {
        if self.gen.is_some() {
            return Ok(());
        }
        let d = self.spec.d;
        ensure!(qwen3vl_writes_text(&self.st), "this text encoder file can't write text: it isn't a whole Qwen3-VL 4B or 8B in int8 or fp8");
        let t0 = Instant::now();
        let pack = |l: &Layout| -> Result<PinnedBuf> {
            let mut b = PinnedBuf::alloc(l.size)?;
            l.pack(&self.st, b.as_mut_slice())?;
            Ok(b)
        };
        let name = head_name(&self.st, &self.spec);
        let w = self.st.info(&format!("{name}.weight"))?;
        ensure!(w.shape.len() == 2 && w.shape[1] == d && w.dtype == crate::st::Dt::I8, "{name} isn't an int8 output head {d} wide");
        let head = pack(&head_layout(&self.st, &self.spec)?)?;
        let tail = (self.ws.len()..self.file_layers()).map(|i| pack(&self.spec.layer(&self.st, i)?)).collect::<Result<Vec<_>>>()?;
        eprintln!("text generation: {} more layer(s) and the output head read in {:.1}s", tail.len(), t0.elapsed().as_secs_f64());
        self.gen = Some(Extra { tail, head });
        Ok(())
    }

    fn cache(&self, cap: usize, st: &Stream) -> Result<Cache> {
        let extra = self.gen.as_ref().unwrap();
        let up = |host: &PinnedBuf| -> Result<DevBuf> {
            let b = DevBuf::alloc(host.size())?;
            // SAFETY: the pinned copy lives in `self.gen`, and the stream is synchronized below before this returns
            unsafe { crate::cuda::memcpy_h2d(b.ptr(), host.ptr(), host.size(), st) }?;
            Ok(b)
        };
        let tail = extra.tail.iter().enumerate().map(|(i, h)| Ok((up(h)?, self.spec.layer(&self.st, self.ws.len() + i)?))).collect::<Result<Vec<_>>>()?;
        let head = (up(&extra.head)?, head_layout(&self.st, &self.spec)?);
        st.sync()?;
        let layers = self.ws.len() + tail.len();
        let kv = || (0..layers).map(|_| DevBuf::alloc_async(cap * KV * 4, st)).collect::<Result<Vec<_>>>();
        Ok(Cache { tail, head, keys: kv()?, values: kv()?, cap })
    }

    /// Scores of every token after the hidden state at `x`, f32 [vocabulary].
    fn score(&self, c: &Cache, x: PM, w: &Row, vocab: usize, out: &DevBuf, st: &Stream) -> Result<()> {
        let (b, l) = &c.head;
        let d = self.spec.d;
        k!(gpu_rotate_rows_f32(PRO_RMS, x, d as i64, 0, b.at(l.off("norm")), EPS, w.xr.ptr(), 1, d as i32, s(st)))?;
        k!(gpu_tg_gemv_i8(b.at(l.off("w")), b.at(l.off("s")), w.xr.ptr(), out.ptr(), vocab as i32, d as i32, 0, s(st)))
    }

    /// The embedding of `id` into row `row` of `w.x`.
    fn embed_one(&self, c: &Cache, id: u32, w: &Row, row: usize, st: &Stream) -> Result<()> {
        let (d, t) = (self.spec.d, id as usize);
        let x = w.x.at(row * d * 4);
        if head_name(&self.st, &self.spec) != "lm_head" {
            let (b, l) = &c.head;
            return k!(gpu_embed_dequant(b.at(l.off("w") + t * d), b.at(l.off("s") + t * 4), x, 1, d as i32, 1, s(st)));
        }
        let name = format!("{}embed_tokens", self.spec.pre);
        let row = &self.st.bytes(&format!("{name}.weight"))?[t * d..(t + 1) * d];
        let scale = &self.st.bytes(&format!("{name}.weight_scale"))?[t * 4..t * 4 + 4];
        w.emb.upload(0, row, st)?;
        w.emb.upload(d, scale, st)?;
        k!(gpu_embed_dequant(w.emb.ptr(), w.emb.at(d), x, 1, d as i32, 1, s(st)))
    }

    /// Every layer's pointers for `gpu_tg_token` (`TgLayer`), with the encoder's units held, if they are all in VRAM; `None`
    /// where the token has to go through the layers one by one.
    fn hold_layers(&mut self, c: &Cache, st: &Stream) -> Result<Option<DevBuf>> {
        let Spec { d, ff, .. } = self.spec;
        let n = self.ws.len();
        // SAFETY: reads a device attribute
        if unsafe { crate::ffi::gpu_tg_can_token(d as i32, ff as i32) } == 0 || self.ws.resident() != n {
            return Ok(None);
        }
        let mut table: Vec<u8> = Vec::new();
        for i in 0..n + c.tail.len() {
            let (base, lay) = match c.tail.get(i.wrapping_sub(n)) {
                Some((b, l)) => (b.ptr(), l),
                None => (self.ws.acquire(i, st)?, &self.ws.layouts[i]),
            };
            let own = ["wqkv", "sqkv", "wo", "so", "wgu", "sgu", "wd", "sd", "ln1", "ln2", "qn", "kn"].map(|key| off(base, lay.off(key)));
            let caches = [c.keys[i].ptr(), c.values[i].ptr()];
            table.extend(own.iter().chain(&caches).flat_map(|p| (*p as u64).to_le_bytes()));
        }
        let b = DevBuf::alloc_async(table.len(), st)?;
        b.upload(0, &table, st)?;
        st.sync()?;
        Ok(Some(b))
    }

    /// The layers over the token at `pos`, whose embedding is in `w.x`.
    fn forward_row(&mut self, c: &Cache, w: &Row, rope: &DevBuf, pos: usize, st: &Stream) -> Result<()> {
        let Spec { d, ff, .. } = self.spec;
        let qkv_w = (HQ + 2 * HK) * HD;
        let (x, xr) = (w.x.ptr(), w.xr.ptr());
        for i in 0..self.ws.len() + c.tail.len() {
            let tail = c.tail.get(i.wrapping_sub(self.ws.len()));
            let (base, lay) = match tail {
                Some((b, l)) => (b.ptr(), l),
                None => (self.ws.acquire(i, st)?, &self.ws.layouts[i]),
            };
            let at = |key: &str| off(base, lay.off(key));
            let lin = |wq: &str, sc: &str, n: usize, kk: usize, out: PM, add: i32| -> Result<()> {
                k!(gpu_tg_gemv_i8(at(wq), at(sc), xr, out, n as i32, kk as i32, add, s(st)))
            };
            k!(gpu_rotate_rows_f32(PRO_RMS, x, d as i64, 0, at("ln1"), EPS, xr, 1, d as i32, s(st)))?;
            lin("wqkv", "sqkv", qkv_w, d, w.qkv.ptr(), 0)?;
            k!(gpu_qk_norm_rope(DT_F32, HD as i32, w.qkv.ptr(), qkv_w as i64, 0, (HQ * HD) as i32, HQ as i32, HK as i32, at("qn"), at("kn"), EPS,
                rope.at(pos * HD * 4), 2, 1, s(st)))?;
            c.keep(i, pos, w.qkv.ptr(), 1, st)?;
            k!(gpu_nm_attn_rows(w.qkv.ptr(), qkv_w as i64, c.keys[i].ptr(), c.values[i].ptr(), KV as i64, HQ as i32, HK as i32, HD as i32, 1,
                pos as i32 + 1, w.attn.ptr(), (HQ * HD) as i64, 1.0 / (HD as f32).sqrt(), pos as i32 + 1, s(st)))?;
            k!(gpu_rotate_rows_f32(PRO_PLAIN, w.attn.ptr(), (HQ * HD) as i64, 0, null(), 0.0, xr, 1, (HQ * HD) as i32, s(st)))?;
            lin("wo", "so", d, HQ * HD, x, 1)?;
            k!(gpu_rotate_rows_f32(PRO_RMS, x, d as i64, 0, at("ln2"), EPS, xr, 1, d as i32, s(st)))?;
            lin("wgu", "sgu", 2 * ff, d, w.gu.ptr(), 0)?;
            k!(gpu_rotate_rows_f32(PRO_SWIGLU, w.gu.ptr(), (2 * ff) as i64, ff as i64, null(), 0.0, xr, 1, ff as i32, s(st)))?;
            lin("wd", "sd", d, ff, x, 1)?;
            if tail.is_none() {
                self.ws.release(i, st)?;
            }
        }
        Ok(())
    }

    /// The reply to the prompt `ids`, at most `max_tokens` of it, without the token that ends it, and whether the model
    /// ended it. `images` go in place of the first `<|image_pad|>` tokens, in order. `on_token` hears each token as it
    /// comes, and stops the run with [`Cancelled`] by returning false. The encoder's weights are kept in VRAM for the run
    /// while there is room, over the diffusion model's. With every layer in VRAM and no `dump`, up to `drafts` tokens are
    /// drafted after each one ([`write_drafted`]).
    #[allow(clippy::too_many_arguments)]
    pub fn generate(&mut self, ids: &[u32], images: &[&Embeds], max_tokens: usize, drafts: usize, sampling: &Sampling, st: &Stream, dump: Option<&mut Dump>,
        on_token: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, bool)> {
        check_request(ids, max_tokens, sampling)?;
        let pads = ids.iter().filter(|&&t| t == crate::te::IMAGE_PAD).count();
        ensure!(pads >= images.len(), "{} pictures for {pads} <|image_pad|> tokens", images.len());
        // each picture's tokens take the place of its one pad
        let rows = ids.len() + images.iter().map(|e| e.tokens - 1).sum::<usize>();
        if rows + max_tokens > MAX_CONTEXT {
            return Err(crate::lora::Unsupported(format!("{rows} prompt tokens, pictures included, and {max_tokens} more: the context is {MAX_CONTEXT} tokens")).into());
        }
        self.load_extra()?;
        self.ws.run_often(true)?;
        let mut held = false;
        let out = self.generate_held(ids, images, rows, max_tokens, drafts, sampling, st, dump, on_token, &mut held);
        if held {
            for i in 0..self.ws.len() {
                self.ws.release(i, st)?;
            }
        }
        let back = self.ws.run_often(false);
        let out = out?;
        back?;
        Ok(out)
    }

    /// `held` is set when the encoder's units are, which the caller lets go.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn generate_held(&mut self, ids: &[u32], images: &[&Embeds], rows: usize, max_tokens: usize, drafts: usize, sampling: &Sampling, st: &Stream,
        dump: Option<&mut Dump>, on_token: &mut dyn FnMut(u32) -> bool, held: &mut bool) -> Result<(Vec<u32>, bool)> {
        let Spec { d, ff, .. } = self.spec;
        let vocab = self.st.info(&format!("{}.weight", head_name(&self.st, &self.spec)))?.shape[0];
        let t0 = Instant::now();
        let cap = rows + max_tokens;
        let c = self.cache(cap, st)?;
        let (hidden, l, spans) = self.forward(ids, images, Some(&c), st)?;
        ensure!(l == rows, "the prompt came to {l} rows, not {rows}");
        let f = |n: usize| DevBuf::alloc_async(n * 4, st);
        // room for the rows of a drafted pass
        let m = MAX_ROWS;
        let w = Row { x: f(m * d)?, xr: f(ff.max(HQ * HD))?, qkv: f(m * (HQ + 2 * HK) * HD)?, attn: f(m * HQ * HD)?, gu: f(m * 2 * ff)?, emb: f(d / 4 + 4)? };
        let logits_d = f(m * vocab)?;
        let rope = f(cap * HD)?;
        // the reply's positions go on from the pictures' MRoPE ones
        rope.upload(0, &crate::st::f32_bytes(&rope_table(&position_ids(cap, &spans))), st)?;
        self.score(&c, off(hidden.ptr(), (l - 1) * d * 4), &w, vocab, &logits_d, st)?;

        *held = true;
        let table = self.hold_layers(&c, st)?;
        let token = table.as_ref().map(|t| {
            let (b, l) = &c.head;
            Token {
                layers: t.ptr(), norm: b.at(l.off("norm")), head: b.at(l.off("w")), shead: b.at(l.off("s")), rope: rope.ptr(), x: w.x.ptr(), qkv: w.qkv.ptr(),
                attn: w.attn.ptr(), gu: w.gu.ptr(), logits: logits_d.ptr(), nlayers: c.keys.len() as i32, d: d as i32, ff: ff as i32, vocab: vocab as i32,
                pos: 0, eps: EPS,
            }
        });

        // write_reply counts positions in `ids`, in which each picture is one token
        let grown = rows - ids.len();
        if let (Some(t), None, 1..) = (&token, &dump, drafts) {
            let mut next = |tokens: &[u32], pos: usize| -> Result<()> {
                let pos = pos + grown;
                for (row, &id) in tokens.iter().enumerate() {
                    self.embed_one(&c, id, &w, row, st)?;
                }
                let t = Token { rope: rope.at(pos * HD * 4), pos: pos as i32, ..*t };
                k!(gpu_tg_rows(&t as *const Token as *const _, tokens.len() as i32, s(st)))
            };
            let r = write_drafted(ids, max_tokens, drafts, sampling, &STOP, &logits_d, vocab, t0, st, on_token, &mut next)?;
            r.report(ids, self.ws.resident(), self.ws.len());
            return Ok((r.tokens, r.ended));
        }
        let mut next = |id: u32, pos: usize| -> Result<()> {
            let pos = pos + grown;
            self.embed_one(&c, id, &w, 0, st)?;
            if let Some(t) = &token {
                let t = Token { rope: rope.at(pos * HD * 4), pos: pos as i32, ..*t };
                k!(gpu_tg_token(&t as *const Token as *const _, s(st)))
            } else {
                self.forward_row(&c, &w, &rope, pos, st)?;
                self.score(&c, w.x.ptr(), &w, vocab, &logits_d, st)
            }
        };
        let r = write_reply(ids, max_tokens, sampling, &STOP, &logits_d, vocab, t0, st, dump, on_token, &mut next)?;
        r.report(ids, self.ws.resident(), self.ws.len());
        Ok((r.tokens, r.ended))
    }

    /// The tokens of [`chat`]'s text.
    pub fn chat_tokens(&self, turns: &[(Role, String)]) -> Result<Vec<u32>> {
        let ids = self.tok.encode(&chat(turns))?;
        debug_assert_eq!(ids.first(), Some(&IM_START));
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_follows_the_template() {
        let turns = [(Role::System, "Be brief.".to_string()), (Role::User, "a lake".to_string())];
        assert_eq!(chat(&turns), "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\na lake<|im_end|>\n<|im_start|>assistant\n");
    }

    const PLAIN: Sampling = Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0, presence_penalty: 0.0, seed: 0 };

    /// Every token `s` can draw from `logits`.
    fn drawn(s: Sampling, logits: &[f32], seen: &[u32]) -> Vec<u32> {
        let mut v: Vec<u32> = (0..1000).map(|i| s.pick(&mut logits.to_vec(), seen, i as f32 / 1000.0)).collect();
        v.sort();
        v.dedup();
        v
    }

    #[test]
    fn filters_keep_what_comfy_keeps() {
        // probabilities 0.1, 0.4, 0.2, 0.3
        let l: Vec<f32> = [0.1f32, 0.4, 0.2, 0.3].iter().map(|p| p.ln()).collect();
        let none = [];
        assert_eq!(drawn(PLAIN, &l, &none), [0, 1, 2, 3]);
        assert_eq!(drawn(Sampling { top_k: 2, ..PLAIN }, &l, &none), [1, 3]);
        // 0.4 and 0.3 reach 0.65 together
        assert_eq!(drawn(Sampling { top_p: 0.65, ..PLAIN }, &l, &none), [1, 3]);
        assert_eq!(drawn(Sampling { top_p: 0.0, ..PLAIN }, &l, &none), [1]);
        // at least 0.6 times 0.4
        assert_eq!(drawn(Sampling { min_p: 0.6, ..PLAIN }, &l, &none), [1, 3]);
        assert_eq!(drawn(Sampling { temperature: 0.0, ..PLAIN }, &l, &none), [1]);
        // a token already written gives way: 0.4's score -0.92 doubles to below 0.3's -1.2
        let seen = [1];
        assert_eq!(drawn(Sampling { temperature: 0.0, repetition_penalty: 2.0, ..PLAIN }, &l, &seen), [3]);
        assert_eq!(drawn(Sampling { temperature: 0.0, presence_penalty: 0.5, ..PLAIN }, &l, &seen), [3]);
    }

    /// The one-pass top-k keeps what gathering every score kept, ties included.
    #[test]
    fn top_k_matches_a_full_sort() {
        let mut rng = Rng(3);
        for trial in 0..200 {
            // coarse values, so ties are common
            let logits: Vec<f32> = (0..3000).map(|_| (rng.draw() * 40.0).floor() * 0.25 - 5.0).collect();
            let s = Sampling { temperature: 0.3 + (trial % 7) as f32 * 0.2, top_k: 1 + trial % 40, top_p: 0.9, ..PLAIN };
            for d in [0.0, 0.3, 0.77, 0.999] {
                let fast = s.pick(&mut logits.clone(), &[], d);
                // the same draw without the top-k shortcut: top_k past 256 sorts every score
                let mut slow = logits.clone();
                let full = Sampling { top_k: 0, ..s };
                let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                let mut all: Vec<(f32, u32)> = slow.iter_mut().enumerate().map(|(i, v)| (*v / s.temperature, i as u32)).collect();
                all.sort_by(order);
                let keep: Vec<u32> = all[..s.top_k].iter().map(|v| v.1).collect();
                let mut masked = logits.clone();
                masked.iter_mut().enumerate().filter(|(i, _)| !keep.contains(&(*i as u32))).for_each(|(_, v)| *v = f32::NEG_INFINITY);
                assert_eq!(fast, full.pick(&mut masked, &[], d), "trial {trial} draw {d}");
            }
        }
        assert_eq!(kth_greatest(&[1.0, 3.0, 3.0, 2.0], 2), 3.0);
        assert_eq!(kth_greatest(&[1.0, 3.0, 3.0, 2.0], 3), 2.0);
        assert_eq!(kth_greatest(&[1.0], 2), f32::NEG_INFINITY);
    }

    #[test]
    fn draws_follow_the_probabilities() {
        let l: Vec<f32> = [0.1f32, 0.4, 0.2, 0.3].iter().map(|p| p.ln()).collect();
        let mut rng = Rng(7);
        let mut n = [0; 4];
        for _ in 0..20_000 {
            n[PLAIN.pick(&mut l.clone(), &[], rng.draw()) as usize] += 1;
        }
        for (n, p) in n.iter().zip([0.1, 0.4, 0.2, 0.3]) {
            assert!((*n as f64 / 20_000.0 - p).abs() < 0.015, "{n} of 20000 for {p}");
        }
    }
}
