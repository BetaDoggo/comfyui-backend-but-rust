//! Qwen2 byte-level BPE tokenizer (matches transformers' Qwen2Tokenizer as used by ComfyUI), the CLIP tokenizer of SD 1.x
//! and SDXL, and ComfyUI's prompt weights.

use anyhow::{anyhow, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

pub(crate) const MOSS_PAD: u32 = 248044;
pub const MOSS_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n";

const VOCAB: &str = include_str!("../assets/qwen25_tokenizer/vocab.json");
const MERGES: &str = include_str!("../assets/qwen25_tokenizer/merges.txt");
const CONFIG: &str = include_str!("../assets/qwen25_tokenizer/tokenizer_config.json");
const VOCAB35: &str = include_str!("../assets/qwen35_tokenizer/vocab.json");
const MERGES35: &str = include_str!("../assets/qwen35_tokenizer/merges.txt");
const CONFIG35: &str = include_str!("../assets/qwen35_tokenizer/tokenizer_config.json");
const PRETOKENIZE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5's own `tokenizer.json`, where combining marks belong to the word they are in.
const PRETOKENIZE_MARKS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    special: Vec<(String, u32)>,
    /// The added tokens that decoding leaves out, as transformers' `skip_special_tokens` does.
    hidden: Vec<u32>,
    re: Regex,
    byte_enc: [char; 256],
}

/// The tokenizer inside a Mistral text encoder's file (`tekken_model`, a JSON of its own), read as ComfyUI's
/// `from_tekken_json` does: words split by LLaMA's pattern, whatever pattern the file names, and no Unicode normalization.
pub struct Tekken {
    vocab: HashMap<Vec<u8>, u32>,
    special: Vec<(String, u32)>,
    re: Regex,
}

/// Mistral's `<s>`, which starts every prompt, and its `<pad>`.
pub const MISTRAL_START: u32 = 1;
pub const MISTRAL_PAD: u32 = 11;
const PRETOKENIZE_LLAMA: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl Tekken {
    pub fn new(json: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Config {
            default_vocab_size: u32,
            default_num_special_tokens: u32,
        }
        #[derive(serde::Deserialize)]
        struct Word {
            rank: u32,
            token_bytes: String,
        }
        #[derive(serde::Deserialize)]
        struct Special {
            rank: u32,
            token_str: String,
        }
        #[derive(serde::Deserialize)]
        struct File {
            config: Config,
            vocab: Vec<Word>,
            special_tokens: Vec<Special>,
        }
        let f: File = serde_json::from_slice(json).map_err(|e| anyhow!("the text encoder's tekken_model: {e}"))?;
        let first = f.config.default_num_special_tokens;
        let count = f.config.default_vocab_size.checked_sub(first).ok_or_else(|| anyhow!("tekken_model: fewer tokens than special ones"))?;
        let mut vocab = HashMap::with_capacity(count as usize);
        for w in f.vocab.iter().filter(|w| w.rank < count) {
            vocab.insert(base64(&w.token_bytes).ok_or_else(|| anyhow!("tekken_model: token {} isn't base64", w.rank))?, w.rank + first);
        }
        let mut special: Vec<(String, u32)> = f.special_tokens.into_iter().map(|s| (s.token_str, s.rank)).collect();
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Tekken { vocab, special, re: Regex::new(PRETOKENIZE_LLAMA)? })
    }

    /// The tokens of `text`, without the one that starts a prompt.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest special token, the longest of those that start there
            let next = self.special.iter().filter_map(|(s, id)| Some((rest.find(s.as_str())?, s.len(), *id))).min_by_key(|&(p, len, _)| (p, std::cmp::Reverse(len)));
            let plain = next.map_or(rest, |(p, ..)| &rest[..p]);
            for m in self.re.find_iter(plain) {
                self.word(m?.as_str().as_bytes(), &mut out)?;
            }
            let Some((p, len, id)) = next else { break };
            out.push(id);
            rest = &rest[p + len..];
        }
        Ok(out)
    }

    /// ComfyUI ranks a merge by the token it makes, then by its two halves.
    fn word(&self, word: &[u8], out: &mut Vec<u32>) -> Result<()> {
        // each part's end, the first starting at 0
        let mut ends: Vec<usize> = (0..=word.len()).collect();
        let id = |a: usize, b: usize| self.vocab.get(&word[a..b]).copied();
        loop {
            let best = ends.windows(3).filter_map(|w| Some(((id(w[0], w[2])?, id(w[0], w[1])?, id(w[1], w[2])?), [w[0], w[1], w[2]]))).min_by_key(|b| b.0);
            let Some((_, [a, b, c])) = best else { break };
            // every occurrence of the pair, left to right
            let mut i = 0;
            while i + 2 < ends.len() {
                if word[ends[i]..ends[i + 1]] == word[a..b] && word[ends[i + 1]..ends[i + 2]] == word[b..c] {
                    ends.remove(i + 1);
                }
                i += 1;
            }
        }
        for w in ends.windows(2) {
            out.push(id(w[0], w[1]).ok_or_else(|| anyhow!("bytes {:?} not in the vocabulary", &word[w[0]..w[1]]))?);
        }
        Ok(())
    }
}

/// Standard base64, padded; None for anything else.
fn base64(text: &str) -> Option<Vec<u8>> {
    let body = text.trim_end_matches('=');
    if text.len() % 4 != 0 || text.len() - body.len() > 2 {
        return None;
    }
    let (mut out, mut bits, mut held) = (Vec::with_capacity(body.len() * 3 / 4), 0u32, 0);
    for c in body.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | v as u32;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
        }
    }
    Some(out)
}

/// Tokens back to the bytes of the text: [`Tokenizer::decoder`].
pub struct Decoder {
    bytes: HashMap<u32, Vec<u8>>,
}

impl Decoder {
    /// The bytes of `id`, which may be part of a character, and none for a special token or one past the vocabulary.
    pub fn token(&self, id: u32) -> &[u8] {
        self.bytes.get(&id).map_or(&[], Vec::as_slice)
    }

    pub fn text(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&t| self.token(t).iter().copied()).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn new() -> Result<Self> {
        Self::build(VOCAB, MERGES, CONFIG)
    }

    /// The tokenizer of Qwen3.5 text encoders.
    pub fn qwen35() -> Result<Self> {
        Self::build(VOCAB35, MERGES35, CONFIG35)
    }

    /// Qwen3.5's tokenizer as its `tokenizer.json` splits words, for models whose own code runs that file.
    pub fn qwen35_marks() -> Result<Self> {
        Ok(Tokenizer { re: Regex::new(PRETOKENIZE_MARKS)?, ..Self::qwen35()? })
    }

    /// SenseNova's tokenizer: Qwen2.5's, with the tokens `SenseNovaQwen2Tokenizer` adds as special ones, which take the
    /// ids after the last of Qwen's (so `<img>` is 151670).
    pub fn sensenova() -> Result<Self> {
        let mut t = Self::new()?;
        let mut names: Vec<String> = ["<IMG_CONTEXT>", "<img>", "</img>", "<quad>", "</quad>", "<ref>", "</ref>", "<box>", "</box>", "<|action_start|>",
            "<|action_end|>", "<|plugin|>", "<|interpreter|>"]
            .map(String::from)
            .to_vec();
        names.extend((0..254).map(|i| format!("<FAKE_PAD_{i}>")));
        let first = t.special.iter().map(|s| s.1).max().ok_or_else(|| anyhow!("tokenizer without added tokens"))? + 1;
        for (i, n) in names.into_iter().enumerate() {
            t.special.push((n, first + i as u32));
        }
        t.special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(t)
    }

    /// `text` with no added token recognized, as transformers' `split_special_tokens=True` tokenizes it.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.encode_plain(text, &mut out)?;
        Ok(out)
    }

    fn build(vocab: &str, merges: &str, config: &str) -> Result<Self> {
        let vocab: HashMap<String, u32> = serde_json::from_str(vocab)?;
        let mut ranks = HashMap::new();
        for (i, line) in merges.lines().skip(1).enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), i as u32);
            }
        }
        let cfg: serde_json::Value = serde_json::from_str(config)?;
        let (mut special, mut hidden) = (Vec::new(), Vec::new());
        for (id, t) in cfg["added_tokens_decoder"].as_object().ok_or_else(|| anyhow!("tokenizer config"))? {
            let id = id.parse::<u32>()?;
            if t["special"].as_bool() == Some(true) {
                hidden.push(id);
            }
            special.push((t["content"].as_str().unwrap().to_string(), id));
        }
        // longest first so that overlapping specials split greedily
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Tokenizer { vocab, ranks, special, hidden, re: Regex::new(PRETOKENIZE)?, byte_enc: bytes_to_unicode() })
    }

    /// A table from tokens to bytes, which only generating text needs.
    pub fn decoder(&self) -> Decoder {
        let byte_dec: HashMap<char, u8> = self.byte_enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let mut bytes: HashMap<u32, Vec<u8>> =
            self.vocab.iter().map(|(t, id)| (*id, t.chars().filter_map(|c| byte_dec.get(&c).copied()).collect())).collect();
        bytes.extend(self.special.iter().map(|(t, id)| (*id, t.clone().into_bytes())));
        bytes.retain(|id, _| !self.hidden.contains(id));
        Decoder { bytes }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special token occurrence
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.special {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.map_or(true, |b| p < b.0) {
                        best = Some((p, s, *id));
                    }
                }
            }
            match best {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out)?;
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let norm: String = text.nfc().collect();
        for m in self.re.find_iter(&norm) {
            let piece: String = m?.as_str().bytes().map(|b| self.byte_enc[b as usize]).collect();
            for tok in self.bpe(&piece) {
                out.push(*self.vocab.get(&tok).ok_or_else(|| anyhow!("token {tok:?} not in vocab"))?);
            }
        }
        Ok(())
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map_or(true, |b| r < b.0) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let (a, b) = (parts[i].clone(), parts[i + 1].clone());
            // merge every occurrence of the pair, left to right
            let mut merged = Vec::with_capacity(parts.len());
            let mut j = 0;
            while j < parts.len() {
                if j + 1 < parts.len() && parts[j] == a && parts[j + 1] == b {
                    merged.push(format!("{a}{b}"));
                    j += 2;
                } else {
                    merged.push(parts[j].clone());
                    j += 1;
                }
            }
            parts = merged;
        }
        parts
    }
}

const CLIP_VOCAB: &str = include_str!("../assets/sd1_tokenizer/vocab.json");
const CLIP_MERGES: &str = include_str!("../assets/sd1_tokenizer/merges.txt");
const CLIP_PATTERN: &str = r"(?i)<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";
pub const CLIP_START: u32 = 49406;
pub const CLIP_END: u32 = 49407;
/// Tokens in one CLIP chunk, start and end included.
pub const CLIP_CHUNK: usize = 77;
/// `SDTokenizer.max_word_length`: a segment this long may be split between chunks.
const MAX_WORD: usize = 8;

/// ComfyUI's CLIPTokenizer: NFC and lowercase, then byte-level BPE with `</w>` ending each word.
pub struct ClipTokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    re: Regex,
    byte_enc: [char; 256],
}

impl ClipTokenizer {
    pub fn new() -> Result<Self> {
        let vocab: HashMap<String, u32> = serde_json::from_str(CLIP_VOCAB)?;
        let mut ranks = HashMap::new();
        // CLIPTokenizer reads merges[1 : 49152 - 256 - 2 + 1]
        for (i, line) in CLIP_MERGES.lines().skip(1).take(49152 - 256 - 2).enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), i as u32);
            }
        }
        Ok(ClipTokenizer { vocab, ranks, re: Regex::new(CLIP_PATTERN)?, byte_enc: bytes_to_unicode() })
    }

    /// The CLIP regex skips whitespace. Keep adjacent letters together in every script.
    /// The tokenizer lowercases each code point independently, including Greek sigma.
    fn clean(text: &str) -> String {
        text.nfc().flat_map(char::to_lowercase).collect()
    }

    /// The ids of `text`, without the start and end tokens the tokenizer adds.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let clean = Self::clean(text);
        let mut out = Vec::new();
        for m in self.re.find_iter(&clean) {
            match m?.as_str() {
                "<|startoftext|>" => out.push(CLIP_START),
                "<|endoftext|>" => out.push(CLIP_END),
                m => {
                    let piece: Vec<String> = m.bytes().map(|b| self.byte_enc[b as usize].to_string()).collect();
                    for tok in self.bpe(piece) {
                        out.push(self.vocab.get(&tok).copied().unwrap_or(CLIP_END));
                    }
                }
            }
        }
        Ok(out)
    }

    fn bpe(&self, mut parts: Vec<String>) -> Vec<String> {
        if let Some(last) = parts.last_mut() {
            last.push_str("</w>");
        }
        while parts.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map_or(true, |b| r < b.0) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let (a, b) = (parts[i].clone(), parts[i + 1].clone());
            let mut merged = Vec::with_capacity(parts.len());
            let mut j = 0;
            while j < parts.len() {
                if j + 1 < parts.len() && parts[j] == a && parts[j + 1] == b {
                    merged.push(format!("{a}{b}"));
                    j += 2;
                } else {
                    merged.push(parts[j].clone());
                    j += 1;
                }
            }
            parts = merged;
        }
        parts
    }
}

/// True when ComfyUI would read `text` as naming a textual inversion embedding: `embedding:` at its start or after
/// whitespace.
pub(crate) fn names_embedding(text: &str) -> bool {
    text.starts_with("embedding:") || text.char_indices().any(|(i, c)| c.is_whitespace() && text[i + c.len_utf8()..].starts_with("embedding:"))
}

/// `SDTokenizer.tokenize_with_weights` for weighted segments (from [`token_weights`]): chunks of [`CLIP_CHUNK`] (token,
/// weight) pairs, each starting and ending with the start and end tokens and padded with `pad`. A segment shorter than
/// eight tokens that doesn't fit moves whole to the next chunk. Embedding names are refused: none load here.
pub fn clip_chunks(t: &ClipTokenizer, segments: &[(String, f32)], pad: u32) -> Result<Vec<Vec<(u32, f32)>>> {
    let mut groups: Vec<Vec<(u32, f32)>> = Vec::new();
    for (text, weight) in segments {
        if text.is_empty() {
            continue;
        }
        if names_embedding(text) {
            return Err(crate::lora::Unsupported("textual inversion embeddings in prompts".into()).into());
        }
        groups.push(t.encode(text)?.into_iter().map(|id| (id, *weight)).collect());
    }
    let mut chunks = Vec::new();
    let mut batch = vec![(CLIP_START, 1.0)];
    for mut g in groups {
        let large = g.len() >= MAX_WORD;
        while !g.is_empty() {
            if g.len() + batch.len() > CLIP_CHUNK - 1 {
                let remaining = CLIP_CHUNK - batch.len() - 1;
                if large {
                    batch.extend(g.drain(..remaining));
                    batch.push((CLIP_END, 1.0));
                } else {
                    batch.push((CLIP_END, 1.0));
                    batch.resize(batch.len() + remaining, (pad, 1.0));
                }
                chunks.push(std::mem::replace(&mut batch, vec![(CLIP_START, 1.0)]));
            } else {
                batch.append(&mut g);
            }
        }
    }
    batch.push((CLIP_END, 1.0));
    batch.resize(CLIP_CHUNK.max(batch.len()), (pad, 1.0));
    chunks.push(batch);
    Ok(chunks)
}

const T5_JSON: &[u8] = include_bytes!("../assets/t5_tokenizer/tokenizer.json");
pub(crate) const QWEN_PAD: u32 = 151643;
pub const T5_END: u32 = 1;

/// T5 tokenizer (ids only: Anima's adapter embeds them itself).
pub struct T5Tokenizer(tokenizers::Tokenizer);

impl T5Tokenizer {
    pub fn new() -> Result<Self> {
        Ok(T5Tokenizer(tokenizers::Tokenizer::from_bytes(T5_JSON).map_err(|e| anyhow!("T5 tokenizer: {e}"))?))
    }

    /// The ids of `text` alone, without the end token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.0.encode(text, false).map_err(|e| anyhow!("T5 tokenizer: {e}"))?.get_ids().to_vec())
    }
}

/// `sd1_clip.parse_parentheses`.
fn parse_parentheses(text: &str) -> Vec<String> {
    let (mut out, mut cur, mut nesting) = (Vec::new(), String::new(), 0i32);
    for c in text.chars() {
        match c {
            '(' => {
                if nesting == 0 {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    cur.push('(');
                } else {
                    cur.push(c);
                }
                nesting += 1;
            }
            ')' => {
                nesting -= 1;
                if nesting == 0 {
                    cur.push(')');
                    out.push(std::mem::take(&mut cur));
                } else {
                    cur.push(c);
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn weights_inner(text: &str, weight: f64, out: &mut Vec<(String, f32)>) {
    for x in parse_parentheses(text) {
        if x.len() >= 2 && x.starts_with('(') && x.ends_with(')') {
            let inner = &x[1..x.len() - 1];
            let mut w = weight * 1.1;
            let mut body = inner;
            if let Some(i) = inner.rfind(':').filter(|i| *i > 0) {
                if let Ok(v) = inner[i + 1..].trim().parse::<f64>() {
                    w = v;
                    body = &inner[..i];
                }
            }
            weights_inner(body, w, out);
        } else {
            out.push((x, weight as f32));
        }
    }
}

/// ComfyUI's SDTokenizer takes `\(` and `\)` as escaped parentheses, even with weights disabled.
pub(crate) fn unescape(text: &str) -> String {
    text.replace("\\)", ")").replace("\\(", "(")
}

/// ComfyUI's emphasis syntax: `(text:1.2)` and `(text)`, `\(` and `\)` being literal.
pub fn token_weights(text: &str, weight: f32) -> Vec<(String, f32)> {
    let escaped = text.replace("\\)", "\0\u{1}").replace("\\(", "\0\u{2}");
    let mut out = Vec::new();
    weights_inner(&escaped, weight as f64, &mut out);
    for (t, _) in &mut out {
        *t = t.replace("\0\u{1}", ")").replace("\0\u{2}", "(");
    }
    out
}

/// `AnimaTokenizer`: Qwen3 ids (weights dropped) and T5 ids with weights, for weighted segments.
pub fn anima_tokens(qwen: &Tokenizer, t5: &T5Tokenizer, segments: &[(String, f32)]) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
    let (mut q, mut t, mut w) = (Vec::new(), Vec::new(), Vec::new());
    for (text, weight) in segments.iter().filter(|(text, _)| !text.is_empty()) {
        q.extend(qwen.encode(text)?);
        for id in t5.encode(text)? {
            t.push(id);
            w.push(*weight);
        }
    }
    if q.is_empty() {
        q.push(QWEN_PAD);
    }
    t.push(T5_END);
    w.push(1.0);
    Ok((q, t, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_gives_the_text_back() {
        let t = Tokenizer::new().unwrap();
        let d = t.decoder();
        for text in ["A lighthouse, 3 boats\n\nfog at dawn.", "caf\u{e9} \u{706f}\u{5854} \u{1f5fc} it's", "<think>\nno\n</think>"] {
            assert_eq!(d.text(&t.encode(text).unwrap()), text);
        }
        // the turn markers are left out
        assert_eq!(d.text(&t.encode("fog<|im_end|>").unwrap()), "fog");
        assert!(d.token(151_900).is_empty());
    }

    /// A small tekken file, with the ids ComfyUI's `from_tekken_json` gives on it.
    #[test]
    fn tekken_merges_by_the_token_made() {
        let encode = |b: &[u8]| {
            const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            b.chunks(3).map(|c| {
                let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                (0..4).map(|i| if i <= c.len() { DIGITS[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' }).collect::<String>()
            }).collect::<String>()
        };
        for b in [&b"a"[..], b"ab", b"abc", b"\xff\x00\xfe\x01"] {
            assert_eq!(base64(&encode(b)).unwrap(), b);
        }
        assert!(base64("a").is_none() && base64("a*==").is_none());
        let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        // the last is past the vocabulary
        words.extend(["bc", "ab", " a", "abc", "aa", "12", "123", "zz"].map(|w| w.as_bytes().to_vec()));
        let vocab: Vec<_> = words.iter().enumerate().map(|(i, w)| serde_json::json!({"rank": i, "token_bytes": encode(w), "token_str": null})).collect();
        let special: Vec<_> = ["<unk>", "<s>", "[INST]", "[/INST]"].iter().enumerate().map(|(i, s)| serde_json::json!({"rank": i, "token_str": s, "is_control": true})).collect();
        let json = serde_json::json!({"config": {"pattern": "", "default_vocab_size": 4 + 263, "default_num_special_tokens": 4}, "vocab": vocab, "special_tokens": special});
        let t = Tekken::new(json.to_string().as_bytes()).unwrap();
        let byte = |b: u8| 4 + b as u32;
        // `bc` was learned before `ab`, and `abc` is then made of a and bc
        assert_eq!(t.encode("abc").unwrap(), [4 + 259]);
        assert_eq!(t.encode("abab").unwrap(), [4 + 257, 4 + 257]);
        assert_eq!(t.encode("aaa").unwrap(), [4 + 260, byte(b'a')]);
        // digits go in threes, and the space belongs to the word after it
        assert_eq!(t.encode("1231 a").unwrap(), [4 + 262, byte(b'1'), 4 + 258]);
        assert_eq!(t.encode("zz").unwrap(), [byte(b'z'); 2]);
        assert_eq!(t.encode("[INST]ab[/INST]").unwrap(), [2, 4 + 257, 3]);
        assert!(t.encode("").unwrap().is_empty());
    }

    #[test]
    fn clip_unicode_matches_comfy() {
        let t = ClipTokenizer::new().unwrap();
        assert_eq!(t.encode("湖畔").unwrap(), [162, 117, 244, 163, 243, 498]);
        assert_eq!(t.encode("ΟΣ").unwrap(), [138, 123, 139, 481]);
        assert_eq!(t.encode("cafe\u{301}  \t— 夕日").unwrap(), [15304, 2005, 23170, 243, 37156]);
        assert_eq!(t.encode("red\u{200b}boat").unwrap(), [736, 9844, 4440]);
    }

    #[test]
    fn emphasis_matches_comfy() {
        let w = token_weights("a (b:1.2) c \\(d\\) (e)", 1.0);
        assert_eq!(w[0], ("a ".to_string(), 1.0));
        assert_eq!(w[1], ("b".to_string(), 1.2));
        assert_eq!(w[2], (" c (d) ".to_string(), 1.0));
        assert_eq!(w[3].0, "e");
        assert!((w[3].1 - 1.1).abs() < 1e-6);
    }
}
