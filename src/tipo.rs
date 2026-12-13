//! TIPO v2.1 (KBlueLeaf/TIPO-v2.1-1B-A200M): a small mixture-of-experts language model that expands an image prompt's
//! booru tags, and writes a caption for them. It is a completion model: the prompt is a few metadata lines, a `target:`
//! line naming the length and the task, and the sections it starts from, and it writes on from there.
//!
//! The model is written against the checkpoint, as `modeling_kohaku.py` defines it: 16 layers 768 wide, 12 query heads
//! and 2 key/value heads of 64 with QK-norm before RoPE (theta 100000, halves rotated), a dense SwiGLU MLP 2048 wide in
//! layer 0 and, in the others, a shared expert and 8 of 64 routed ones, 384 wide, picked by sigmoid score plus a
//! selection-only bias and weighted by their scores over their sum. Its fp16 weights are read in VRAM as they are, and
//! everything else is f32, one token at a time (csrc/tipo.cu). The prompt's format is the KohakUwULLM renderer's that
//! trained it; KGen, which runs TIPO in ComfyUI and the WebUIs, builds the same.

use crate::cuda::{DevBuf, PinnedBuf, Stream};
use crate::ffi::{k, null, s, P};
use crate::pipeline::Cancelled;
use crate::st::{Dt, SafeTensors};
use crate::textgen::{Rng, Sampling};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::time::Instant;

const D: usize = 768;
const LAYERS: usize = 16;
const HQ: usize = 12;
const HK: usize = 2;
const HD: usize = 64;
const QKV: usize = (HQ + 2 * HK) * HD;
const EXPERTS: usize = 64;
const TOP: usize = 8;
const EXPERT_FF: usize = 384;
const FF: usize = 2048;
const VOCAB: usize = 65536;
const EPS: f32 = 1e-6;
const PRE: &str = "model.";
/// `<|eos|>`, which ends a reply.
pub const EOS: u32 = 64001;
/// The context it was trained at, prompt and reply together.
pub const CONTEXT: usize = 4096;
/// Tokens written when a request doesn't say: KGen's.
pub const MAX_TOKENS: usize = 512;

/// KGen's TIPO node's sampling: temperature 0.5, top-p 0.95, min-p 0.05, top-k 80, and a repetition penalty of 1.17,
/// which, as in transformers, counts the prompt's tokens too.
pub fn sampling(seed: u64) -> Sampling {
    Sampling { temperature: 0.5, top_k: 80, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.17, presence_penalty: 0.0, seed }
}

/// Whether `st` is TIPO v2.1's checkpoint, in fp16 as it is published.
pub fn is_tipo(st: &SafeTensors) -> bool {
    let f16 = |x: &str, d: &[usize]| st.info(x).is_ok_and(|i| i.shape == d && i.dtype == Dt::F16);
    let last = LAYERS - 1;
    f16(&format!("{PRE}embed_tokens.weight"), &[VOCAB, D])
        && f16("lm_head.weight", &[VOCAB, D])
        && f16(&format!("{PRE}layers.0.mlp.gate_proj.weight"), &[FF, D])
        && f16(&format!("{PRE}layers.0.self_attn.q_norm.weight"), &[HD])
        && f16(&format!("{PRE}layers.0.self_attn.k_proj.weight"), &[HK * HD, D])
        && f16(&format!("{PRE}layers.{last}.mlp.gate_proj"), &[EXPERTS, EXPERT_FF, D])
        && f16(&format!("{PRE}layers.{last}.mlp.expert_bias"), &[EXPERTS])
        && f16(&format!("{PRE}layers.{last}.mlp.shared_expert.down_proj.weight"), &[D, EXPERT_FF])
        && !st.has(&format!("{PRE}layers.{LAYERS}.input_layernorm.weight"))
}

/// How long the result should be: the model's length tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Length {
    VeryShort,
    Short,
    Long,
    VeryLong,
}

impl Length {
    pub const NAMES: [&'static str; 4] = ["very_short", "short", "long", "very_long"];

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    pub fn parse(s: &str) -> Option<Self> {
        [Length::VeryShort, Length::Short, Length::Long, Length::VeryLong].into_iter().find(|l| l.name() == s)
    }
}

/// What to write, from what.
#[derive(Clone, Debug)]
pub struct Request {
    /// The image prompt: tags, and sentences, which count as a caption to start from (see [`read_prompt`]).
    pub prompt: String,
    /// Write a caption after the tags, in place of any the prompt has.
    pub caption: bool,
    pub length: Length,
    /// Width over height, for the `aspect ratio` line.
    pub aspect_ratio: Option<f64>,
    pub sampling: Sampling,
    pub max_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct Reply {
    /// The prompt's tags with the new ones after them, then the caption: the expanded prompt.
    pub text: String,
    /// The new tags alone.
    pub tags: Vec<String>,
    /// Empty without [`Request::caption`].
    pub caption: String,
    /// What the model wrote, as it wrote it.
    pub raw: String,
    pub prompt_tokens: usize,
    pub tokens: usize,
    /// False when `max_tokens` cut it short.
    pub ended: bool,
}

/// The quality words of TIPO v2.1's vocabulary, eras included.
const QUALITY: [&str; 12] = ["worst quality", "low quality", "normal quality", "good quality", "great quality", "best quality", "masterpiece", "old",
    "early", "mid", "recent", "newest"];
const RATING: [&str; 4] = ["safe", "sensitive", "nsfw", "explicit"];

/// A prompt taken apart.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prompt {
    /// The tags as they were written, quality and rating ones included, in order.
    pub written: Vec<String>,
    /// The tags as the model reads them, without quality and rating, person counts first.
    pub tags: Vec<String>,
    pub quality: Vec<String>,
    pub rating: Vec<String>,
    /// The sentences, joined by spaces.
    pub caption: String,
}

/// A tag as the model learned it: escaped brackets plain, and underscores as spaces in tags of 4 characters or more
/// (the renderer's `normalize_tag`), lower case for matching.
fn model_tag(t: &str) -> String {
    let t = t.trim().replace("\\(", "(").replace("\\)", ")");
    if t.chars().count() >= 4 { t.replace('_', " ") } else { t }
}

/// `1girl`, `2boys`, `6+others`, `multiple girls` and the like, which v2.1 always puts first.
fn person_count(t: &str) -> bool {
    let t = t.to_lowercase();
    if let Some(rest) = t.strip_prefix("multiple ") {
        return matches!(rest, "girls" | "boys" | "others");
    }
    let digits = t.trim_start_matches(|c: char| c.is_ascii_digit());
    digits.len() < t.len() && matches!(digits.trim_start_matches('+'), "girl" | "girls" | "boy" | "boys" | "other" | "others")
}

/// Splits `text` into tags and a caption. Lines, and sentences ending in `.`, `!` or `?`, are read apart: one is caption
/// when a piece of it between commas has five words or more, or when it ends a sentence and either its pieces average
/// three words or more or it opens with a capital letter and a piece of two words or more. The pieces a caption opens
/// with that start in lower case or with a digit and have at most three words are tags, as in `scenery, A cabin in the
/// snow.` The rest is tags.
pub fn read_prompt(text: &str) -> Prompt {
    let mut p = Prompt::default();
    let mut caption: Vec<String> = Vec::new();
    for line in text.lines() {
        // sentences: up to and including a mark followed by a space or the end
        let mut parts: Vec<(&str, bool)> = Vec::new();
        let mut start = 0;
        let b = line.as_bytes();
        for i in 0..b.len() {
            if matches!(b[i], b'.' | b'!' | b'?') && (i + 1 == b.len() || b[i + 1] == b' ') {
                parts.push((&line[start..=i], true));
                start = i + 1;
            }
        }
        if start < line.len() {
            parts.push((&line[start..], false));
        }
        for (part, sentence) in parts {
            let pieces: Vec<&str> = part.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
            if pieces.is_empty() {
                continue;
            }
            let words: Vec<usize> = pieces.iter().map(|x| x.split_whitespace().count()).collect();
            let longest = *words.iter().max().unwrap();
            let average = words.iter().sum::<usize>() as f64 / words.len() as f64;
            let capital = pieces[0].starts_with(|c: char| c.is_uppercase()) && words[0] >= 2;
            let mut tags = pieces.as_slice();
            if longest >= 5 || (sentence && (average >= 3.0 || capital)) {
                let lead = pieces.iter().zip(&words).take_while(|(x, w)| **w <= 3 && !x.starts_with(|c: char| c.is_uppercase())).count();
                tags = &pieces[..lead];
                // the caption from its first piece on, as written
                let first = pieces.get(lead).copied().unwrap_or("");
                let at = part.find(first).unwrap_or(0);
                let rest = part[at..].trim();
                if !rest.is_empty() {
                    caption.push(rest.to_string());
                }
            }
            for &piece in tags {
                let piece = piece.trim_end_matches(['.', '!', '?']).trim();
                if piece.is_empty() {
                    continue;
                }
                p.written.push(piece.to_string());
                let m = model_tag(piece);
                let lower = m.to_lowercase();
                if QUALITY.contains(&lower.as_str()) {
                    p.quality.push(m);
                } else if RATING.contains(&lower.as_str()) {
                    p.rating.push(m);
                } else {
                    p.tags.push(m);
                }
            }
        }
    }
    // stable: person counts first, the rest in order
    p.tags.sort_by_key(|t| !person_count(t));
    p.caption = caption.join(" ");
    p
}

/// The model's prompt, and the section it ends with: `tag`, or `long` when it writes a caption.
pub fn build(p: &Prompt, caption: bool, length: Length, aspect_ratio: Option<f64>) -> (String, &'static str) {
    let mut out = String::new();
    if !p.quality.is_empty() {
        out += &format!("quality: {}\n", p.quality.join(", "));
    }
    if !p.rating.is_empty() {
        out += &format!("rating: {}\n", p.rating.join(", "));
    }
    if let Some(r) = aspect_ratio {
        out += &format!("aspect ratio: {r:.1}\n");
    }
    let has_caption = !p.caption.is_empty();
    let task = match (has_caption, caption) {
        (false, false) => None,
        (false, true) => Some("tag_to_long"),
        (true, false) => Some("short_to_tag"),
        (true, true) => Some("short_to_tag_to_long"),
    };
    out += &format!("target: <|{}|>", length.name());
    if let Some(t) = task {
        out += &format!(" <|{t}|>");
    }
    out += "\n";
    if has_caption {
        out += &format!("short: {}\n", p.caption);
    }
    if !p.tags.is_empty() {
        // left open after a comma, where the model goes on with the next tag. In training the tags it was given end the
        // line, and what it writes starts with ", "; the tokenizer reads the comma apart from the words either way. Left
        // without it, the model may go on with the last tag's word, "mountain" into "mountainous horizon"
        out += &format!("tag: {},", p.tags.join(", "));
    }
    // as KGen leaves it when there are no tags
    let out = out.trim_end().to_string();
    (out, if caption { "long" } else { "tag" })
}

/// The keys of the lines the model writes.
const KEYS: [&str; 11] = ["quality", "rating", "artist", "characters", "copyrights", "meta", "aspect ratio", "target", "tag", "short", "long"];

/// The sections of `text` after its `target:` line, each key's first, a line that doesn't open with a known key belonging
/// to the one before; and whether the last one has ended in a newline.
fn sections(text: &str) -> (Vec<(&'static str, String)>, bool) {
    let mut out: Vec<(&'static str, String)> = Vec::new();
    let mut seen_target = false;
    let mut current: Option<usize> = None;
    let mut skipping = false;
    let mut closed = false;
    let lines: Vec<&str> = text.split('\n').collect();
    for (i, line) in lines.iter().enumerate() {
        let key = KEYS.iter().find(|k| line.strip_prefix(**k).is_some_and(|r| r.starts_with(':')));
        match key {
            Some(&"target") => {
                seen_target = true;
                current = None;
                skipping = true;
            }
            Some(k) if seen_target => {
                let value = line[k.len() + 1..].trim().to_string();
                if out.iter().any(|(o, _)| o == k) {
                    // a key again: not the first's
                    current = None;
                    skipping = true;
                } else {
                    out.push((*k, value));
                    current = Some(out.len() - 1);
                    skipping = false;
                }
            }
            Some(_) => {}
            None if !skipping => {
                if let Some(c) = current {
                    if !line.trim().is_empty() {
                        let v = &mut out[c].1;
                        v.push('\n');
                        v.push_str(line.trim());
                    }
                }
            }
            None => {}
        }
        if i + 1 == lines.len() {
            closed = line.is_empty() && i > 0;
        }
    }
    (out, closed)
}

/// Whether `text` (prompt and reply) has the section `last` whole: it has a line after it.
fn finished(text: &str, last: &str) -> bool {
    let (found, closed) = sections(text);
    let Some(at) = found.iter().position(|(k, _)| *k == last) else { return false };
    at + 1 < found.len() || closed
}

/// A tag as SwarmUI's prompt takes it: brackets escaped, as weights would read them.
fn prompt_tag(t: &str) -> String {
    t.replace('(', "\\(").replace(')', "\\)")
}

/// The reply out of `full`, the prompt and what the model wrote.
fn read_reply(p: &Prompt, full: &str, caption: bool) -> (Vec<String>, String) {
    let (found, _) = sections(full);
    let get = |k: &str| found.iter().find(|(o, _)| *o == k).map(|(_, v)| v.clone()).unwrap_or_default();
    let mut known: Vec<String> = p.written.iter().map(|t| model_tag(t).to_lowercase()).collect();
    let mut tags = Vec::new();
    for t in get("tag").split(',') {
        let t = t.trim();
        if t.is_empty() || t.contains("<|") {
            continue;
        }
        let m = model_tag(t).to_lowercase();
        if known.contains(&m) {
            continue;
        }
        known.push(m);
        tags.push(prompt_tag(&model_tag(t)));
    }
    let mut text = if caption { get("long") } else { String::new() };
    if text.contains("<|empty|>") {
        text.clear();
    }
    (tags, text.trim().to_string())
}

/// The expanded prompt: the prompt's tags as written, the new ones, then the new caption or the prompt's own.
fn expanded(p: &Prompt, tags: &[String], caption: &str) -> String {
    let all: Vec<&str> = p.written.iter().map(String::as_str).chain(tags.iter().map(String::as_str)).collect();
    let mut out = all.join(", ");
    let caption = if caption.is_empty() { p.caption.as_str() } else { caption };
    if !caption.is_empty() {
        if !out.is_empty() {
            out += "\n\n";
        }
        out += caption;
    }
    out
}

struct Layer {
    /// q, k and v, one after the other: [1024, 768].
    qkv: usize,
    o: usize,
    ln1: usize,
    ln2: usize,
    qn: usize,
    kn: usize,
    /// The router and its bias, and the routed experts' gate, up and down: none in layer 0.
    routed: Option<[usize; 5]>,
    /// The shared expert's, or layer 0's dense MLP's, gate, up and down, and its width.
    fixed: [usize; 3],
    fw: usize,
}

/// TIPO's weights in VRAM, and its tokenizer.
pub struct Model {
    w: DevBuf,
    layers: Vec<Layer>,
    embed: usize,
    norm: usize,
    head: usize,
    tokenizer: tokenizers::Tokenizer,
}

/// One reply's scratch and cache.
struct Scratch {
    x: DevBuf,
    xn: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    hid: DevBuf,
    chosen: DevBuf,
    weights: DevBuf,
    logits: DevBuf,
    keys: Vec<DevBuf>,
    values: Vec<DevBuf>,
}

fn f32_buf(n: usize) -> Result<DevBuf> {
    DevBuf::alloc(n * 4)
}

impl Model {
    /// Reads the checkpoint at `path` into VRAM, and `tokenizer.json` beside it.
    pub fn load(path: &Path, st: &Stream) -> Result<Self> {
        let file = SafeTensors::open(path)?;
        ensure!(is_tipo(&file), "{} isn't TIPO v2.1's checkpoint (model.safetensors, in fp16)", path.display());
        let tok_path = path.with_file_name("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("TIPO's tokenizer.json, which goes beside its model.safetensors, at {}", tok_path.display()))?;
        // every tensor's place in one buffer, in order; their sizes are all multiples of 128 bytes, so q, k and v follow
        // each other with nothing between
        let mut names: Vec<String> = Vec::new();
        let place = |name: String, names: &mut Vec<String>| -> Result<usize> {
            ensure!(file.info(&name)?.dtype == Dt::F16, "{name} isn't fp16");
            names.push(name);
            Ok(names.len() - 1)
        };
        let embed = place(format!("{PRE}embed_tokens.weight"), &mut names)?;
        let norm = place(format!("{PRE}norm.weight"), &mut names)?;
        let head = place("lm_head.weight".into(), &mut names)?;
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let l = format!("{PRE}layers.{i}.");
            let qkv = place(format!("{l}self_attn.q_proj.weight"), &mut names)?;
            place(format!("{l}self_attn.k_proj.weight"), &mut names)?;
            place(format!("{l}self_attn.v_proj.weight"), &mut names)?;
            let o = place(format!("{l}self_attn.o_proj.weight"), &mut names)?;
            let ln1 = place(format!("{l}input_layernorm.weight"), &mut names)?;
            let ln2 = place(format!("{l}post_attention_layernorm.weight"), &mut names)?;
            let qn = place(format!("{l}self_attn.q_norm.weight"), &mut names)?;
            let kn = place(format!("{l}self_attn.k_norm.weight"), &mut names)?;
            let (routed, fixed, fw) = if i == 0 {
                let m = format!("{l}mlp.");
                (None, [place(format!("{m}gate_proj.weight"), &mut names)?, place(format!("{m}up_proj.weight"), &mut names)?,
                    place(format!("{m}down_proj.weight"), &mut names)?], FF)
            } else {
                let m = format!("{l}mlp.");
                let routed = [place(format!("{m}gate.weight"), &mut names)?, place(format!("{m}expert_bias"), &mut names)?,
                    place(format!("{m}gate_proj"), &mut names)?, place(format!("{m}up_proj"), &mut names)?, place(format!("{m}down_proj"), &mut names)?];
                let s = format!("{m}shared_expert.");
                (Some(routed), [place(format!("{s}gate_proj.weight"), &mut names)?, place(format!("{s}up_proj.weight"), &mut names)?,
                    place(format!("{s}down_proj.weight"), &mut names)?], EXPERT_FF)
            };
            layers.push(Layer { qkv, o, ln1, ln2, qn, kn, routed, fixed, fw });
        }
        let mut offsets = Vec::with_capacity(names.len());
        let mut size = 0usize;
        for n in &names {
            offsets.push(size);
            size += file.info(n)?.numel() * 2;
            size = size.next_multiple_of(128);
        }
        let w = DevBuf::alloc(size)?;
        for (n, at) in names.iter().zip(&offsets) {
            w.upload(*at, file.bytes(n)?, st)?;
        }
        st.sync()?;
        for l in &layers {
            ensure!(offsets[l.qkv + 1] == offsets[l.qkv] + D * D * 2 && offsets[l.qkv + 2] == offsets[l.qkv + 1] + HK * HD * D * 2, "q, k and v apart");
        }
        let at = |i: usize| offsets[i];
        let layers = layers
            .into_iter()
            .map(|l| Layer {
                qkv: at(l.qkv),
                o: at(l.o),
                ln1: at(l.ln1),
                ln2: at(l.ln2),
                qn: at(l.qn),
                kn: at(l.kn),
                routed: l.routed.map(|r| r.map(at)),
                fixed: l.fixed.map(at),
                fw: l.fw,
            })
            .collect();
        Ok(Model { w, layers, embed: at(embed), norm: at(norm), head: at(head), tokenizer })
    }

    fn p(&self, at: usize) -> P {
        self.w.at(at) as P
    }

    fn scratch(&self, cap: usize) -> Result<Scratch> {
        let kv = || -> Result<Vec<DevBuf>> { (0..LAYERS).map(|_| f32_buf(cap * HK * HD)).collect() };
        Ok(Scratch {
            x: f32_buf(D)?,
            xn: f32_buf(D)?,
            qkv: f32_buf(QKV)?,
            attn: f32_buf(HQ * HD)?,
            hid: f32_buf(TOP * EXPERT_FF + FF)?,
            chosen: DevBuf::alloc(TOP * 4)?,
            weights: f32_buf(TOP)?,
            logits: f32_buf(VOCAB)?,
            keys: kv()?,
            values: kv()?,
        })
    }

    /// The token `id` at `pos` through every layer, its scores into `sc.logits`.
    fn step(&self, id: u32, pos: usize, sc: &Scratch, st: &Stream) -> Result<()> {
        let x = sc.x.ptr();
        k!(gpu_tipo_embed(self.p(self.embed), id as i32, x, s(st)))?;
        for (i, l) in self.layers.iter().enumerate() {
            k!(gpu_tipo_gemv(self.p(l.qkv), x as P, self.p(l.ln1), EPS, sc.qkv.ptr(), QKV as i32, D as i32, 0, s(st)))?;
            k!(gpu_tipo_attn(sc.qkv.ptr() as P, self.p(l.qn), self.p(l.kn), EPS, sc.keys[i].ptr(), sc.values[i].ptr(), pos as i32, sc.attn.ptr(), s(st)))?;
            k!(gpu_tipo_gemv(self.p(l.o), sc.attn.ptr() as P, null(), 0.0, x, D as i32, (HQ * HD) as i32, 1, s(st)))?;
            let (gate, bias, eg, eu, ed, n) = match l.routed {
                Some([g, b, eg, eu, ed]) => (self.p(g), self.p(b), self.p(eg), self.p(eu), self.p(ed), TOP as i32),
                None => (null(), null(), null(), null(), null(), 0),
            };
            k!(gpu_tipo_route(x as P, self.p(l.ln2), EPS, gate, bias, sc.xn.ptr(), sc.chosen.ptr(), sc.weights.ptr(), s(st)))?;
            let [fg, fu, fd] = l.fixed;
            k!(gpu_tipo_ffn(sc.xn.ptr() as P, eg, eu, ed, sc.chosen.ptr() as P, sc.weights.ptr() as P, n, self.p(fg), self.p(fu), self.p(fd),
                l.fw as i32, sc.hid.ptr(), x, s(st)))?;
        }
        k!(gpu_tipo_gemv(self.p(self.head), x as P, self.p(self.norm), EPS, sc.logits.ptr(), VOCAB as i32, D as i32, 0, s(st)))
    }

    /// The prompt's ids, `<|bos|>` first.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false).map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// The scores after each of `ids`, as the model gives them: for checking against the reference.
    pub fn scores(&self, ids: &[u32], st: &Stream) -> Result<Vec<Vec<f32>>> {
        ensure!(ids.len() <= CONTEXT, "{} tokens: the context is {CONTEXT}", ids.len());
        let sc = self.scratch(ids.len())?;
        let mut bytes = vec![0u8; VOCAB * 4];
        let mut out = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            self.step(id, pos, &sc, st)?;
            sc.logits.download(0, &mut bytes, st)?;
            out.push(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        }
        Ok(out)
    }

    /// What the model writes after `ids`, until `<|eos|>`, `max_tokens`, or `done(ids so far)`. `on_token` hears each
    /// token and stops the run with [`Cancelled`] by returning false. Returns the tokens, and whether the model ended.
    pub fn write(&self, ids: &[u32], max_tokens: usize, sampling: &Sampling, st: &Stream, mut done: impl FnMut(&[u32]) -> bool,
        mut on_token: impl FnMut(usize) -> bool) -> Result<(Vec<u32>, bool)> {
        sampling.check()?;
        ensure!(!ids.is_empty() && max_tokens > 0, "a reply needs a prompt and at least one token");
        if ids.len() + max_tokens > CONTEXT {
            return Err(crate::lora::Unsupported(format!("{} prompt tokens and {max_tokens} more: TIPO's context is {CONTEXT} tokens", ids.len())).into());
        }
        let t0 = Instant::now();
        let sc = self.scratch(ids.len() + max_tokens)?;
        for (pos, &id) in ids.iter().enumerate() {
            self.step(id, pos, &sc, st)?;
        }
        let mut bytes = PinnedBuf::alloc(VOCAB * 4)?;
        let mut logits = vec![0f32; VOCAB];
        // transformers' repetition penalty counts the prompt too
        let mut seen: Vec<u32> = Vec::new();
        for &id in ids {
            if !seen.contains(&id) {
                seen.push(id);
            }
        }
        let mut rng = Rng(sampling.seed);
        let mut reply = Vec::new();
        let mut ended = false;
        let mut prompt_s = 0.0;
        for step in 0..max_tokens {
            sc.logits.download(0, bytes.as_mut_slice(), st)?;
            if step == 0 {
                prompt_s = t0.elapsed().as_secs_f64();
            }
            for (v, c) in logits.iter_mut().zip(bytes.as_mut_slice().chunks_exact(4)) {
                *v = f32::from_le_bytes(c.try_into().unwrap());
            }
            ensure!(logits.iter().all(|v| v.is_finite()), "TIPO's scores aren't finite at token {step}");
            let id = sampling.pick(&mut logits, &seen, rng.draw());
            if id == EOS {
                ended = true;
                break;
            }
            if !seen.contains(&id) {
                seen.push(id);
            }
            reply.push(id);
            if !on_token(reply.len()) {
                bail!(Cancelled);
            }
            if done(&reply) {
                ended = true;
                break;
            }
            if step + 1 < max_tokens {
                self.step(id, ids.len() + step, &sc, st)?;
            }
        }
        st.sync()?;
        let wrote = t0.elapsed().as_secs_f64() - prompt_s;
        eprintln!("tipo: {} prompt tokens in {prompt_s:.2}s, {} tokens in {wrote:.2}s ({:.2} ms a token)", ids.len(), reply.len(),
            wrote * 1e3 / reply.len().max(1) as f64);
        Ok((reply, ended))
    }

    /// The expanded prompt.
    pub fn expand(&self, r: &Request, st: &Stream, on_token: impl FnMut(usize) -> bool) -> Result<Reply> {
        let p = read_prompt(&r.prompt);
        let (prompt, last) = build(&p, r.caption, r.length, r.aspect_ratio);
        let ids = self.encode(&prompt)?;
        let (tokens, ended) = self.write(&ids, r.max_tokens, &r.sampling, st, |reply| {
            // the section the reply ends with is whole once a line follows it
            self.decode(reply).is_ok_and(|t| t.contains('\n') && finished(&format!("{prompt}{t}"), last))
        }, on_token)?;
        let raw = self.decode(&tokens)?;
        let (tags, caption) = read_reply(&p, &format!("{prompt}{raw}"), r.caption);
        Ok(Reply { text: expanded(&p, &tags, &caption), tags, caption, raw, prompt_tokens: ids.len(), tokens: tokens.len(), ended })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_split_into_tags_and_caption() {
        let p = read_prompt("masterpiece, newest, safe, scenery, 1girl, cherry_blossoms, hatsune miku \\(cosplay\\)\nA quiet street at dusk with paper lanterns.");
        assert_eq!(p.quality, ["masterpiece", "newest"]);
        assert_eq!(p.rating, ["safe"]);
        assert_eq!(p.tags, ["1girl", "scenery", "cherry blossoms", "hatsune miku (cosplay)"]);
        assert_eq!(p.caption, "A quiet street at dusk with paper lanterns.");
        assert_eq!(p.written.len(), 7);
        // short sentences of tags stay tags
        let p = read_prompt("no humans, scenery, lake.");
        assert_eq!((p.tags.len(), p.caption.as_str()), (3, ""));
        let p = read_prompt("scenery. A boat drifts, slowly, across the lake.");
        assert_eq!((p.tags.as_slice(), p.caption.as_str()), (&["scenery".to_string()][..], "A boat drifts, slowly, across the lake."));
        let p = read_prompt("no humans, scenery, A small cabin in a snowy forest at night, with warm light in the windows.");
        assert_eq!((p.tags.join("|"), p.caption.as_str()), ("no humans|scenery".into(), "A small cabin in a snowy forest at night, with warm light in the windows."));
    }

    #[test]
    fn person_counts_are_found() {
        for t in ["1girl", "2boys", "6+others", "multiple girls"] {
            assert!(person_count(t), "{t}");
        }
        for t in ["girl", "1st place", "multiple views", "100"] {
            assert!(!person_count(t), "{t}");
        }
    }

    #[test]
    fn prompts_follow_the_training_format() {
        let p = read_prompt("masterpiece, newest, safe, no humans, scenery, lake");
        let (text, last) = build(&p, false, Length::Long, Some(832.0 / 1216.0));
        assert_eq!(text, "quality: masterpiece, newest\nrating: safe\naspect ratio: 0.7\ntarget: <|long|>\ntag: no humans, scenery, lake,");
        assert_eq!(last, "tag");
        let (text, last) = build(&p, true, Length::Short, None);
        assert!(text.ends_with("target: <|short|> <|tag_to_long|>\ntag: no humans, scenery, lake,"), "{text}");
        assert_eq!(last, "long");
        let p = read_prompt("A lighthouse on a cliff above a stormy sea.");
        let (text, _) = build(&p, true, Length::VeryLong, None);
        assert_eq!(text, "target: <|very_long|> <|short_to_tag_to_long|>\nshort: A lighthouse on a cliff above a stormy sea.");
        let (text, _) = build(&Prompt::default(), false, Length::Long, None);
        assert_eq!(text, "target: <|long|>");
    }

    #[test]
    fn replies_are_read_back() {
        let p = read_prompt("masterpiece, scenery, lake");
        let (prompt, last) = build(&p, true, Length::Long, None);
        let full = format!("{prompt} mountain, Lake, reflection, tree \\(plant\\)\nlong: A calm lake below mountains.\nIt is dawn.\n");
        assert!(finished(&full, last));
        assert!(!finished(&format!("{prompt} mountain\nlong: A calm"), last));
        assert!(finished(&format!("{prompt} mountain\n"), "tag"));
        assert!(!finished(&format!("{prompt} mountain"), "tag"));
        let (tags, caption) = read_reply(&p, &full, true);
        assert_eq!(tags, ["mountain", "reflection", "tree \\(plant\\)"]);
        assert_eq!(caption, "A calm lake below mountains.\nIt is dawn.");
        assert_eq!(expanded(&p, &tags, &caption), "masterpiece, scenery, lake, mountain, reflection, tree \\(plant\\)\n\nA calm lake below mountains.\nIt is dawn.");
    }
}
