//! Per-model prompt tokenization before the text encoders run.
use crate::tokenizer;
use anyhow::{Context, Result};

/// The tokens of a prompt's `<break>` chunks, as SwarmTextEncodeAdvanced joins their conditioning: each chunk's Qwen3
/// ids, encoded apart and their hidden states concatenated along tokens, and the first chunk's T5 ids and weights,
/// the only extras the joined conditioning keeps. The LLM adapter then reads every chunk's states (at positions that
/// run on across chunks) with the first chunk's T5 tokens; the later chunks' T5 ids and weights are dropped.
pub(crate) fn chunk_tokens(tq: &tokenizer::Tokenizer, tt: &tokenizer::T5Tokenizer, chunks: &[Vec<(String, f32)>])
    -> Result<(Vec<Vec<u32>>, Vec<u32>, Vec<f32>)> {
    let (first, rest) = chunks.split_first().context("a prompt without chunks")?;
    let (q, tids, weights) = tokenizer::anima_tokens(tq, tt, first)?;
    let mut qids = vec![q];
    for chunk in rest {
        qids.push(tokenizer::anima_tokens(tq, tt, chunk)?.0);
    }
    Ok((qids, tids, weights))
}

/// Token ids and per-token factors of a MiniMax H3 prompt, which has no template.
pub fn h3_tokens(t: &tokenizer::Tokenizer, segments: &[(String, f32)]) -> Result<(Vec<u32>, Vec<f32>)> {
    h3_with_prefix(t, Vec::new(), segments, true)
}

pub(super) fn h3_with_prefix(t: &tokenizer::Tokenizer, mut ids: Vec<u32>, segments: &[(String, f32)], leaves: bool)
    -> Result<(Vec<u32>, Vec<f32>)> {
    let mut factors = vec![1.0; ids.len()];
    for (text, weight) in segments {
        ids.extend(t.encode(&tokenizer::unescape(text))?.into_iter().filter(|&id| !leaves || id != tokenizer::QWEN_PAD));
        factors.resize(ids.len(), *weight);
    }
    if ids.is_empty() {
        ids.push(tokenizer::QWEN_PAD);
        factors.push(1.0);
    }
    Ok((ids, factors))
}

/// MOSSImageTokenizer trims ordinary plain prompts and accepts preformatted chat turns verbatim.
pub(super) fn moss_plain_tokens(t: &tokenizer::Tokenizer, text: &str) -> Result<(Vec<u32>, Vec<f32>)> {
    let text = tokenizer::unescape(text);
    let text = if text.starts_with("<|im_start|>") { text } else { tokenizer::MOSS_TEMPLATE.replace("{}", text.trim()) };
    let ids = t.encode(&text)?;
    let factors = vec![1.0; ids.len()];
    Ok((ids, factors))
}

/// Token ids and per-token factors of a MOSS Image chunk: SwarmTextEncodeAdvanced tokenizes each
/// segment apart and puts them inside the template.
pub fn moss_tokens(t: &tokenizer::Tokenizer, segments: &[(String, f32)]) -> Result<(Vec<u32>, Vec<f32>)> {
    let (head, tail) = tokenizer::MOSS_TEMPLATE.split_once("{}").context("template")?;
    let mut ids = t.encode(head)?;
    let mut factors = vec![1.0; ids.len()];
    for (text, weight) in segments {
        ids.extend(t.encode(&tokenizer::unescape(text))?.into_iter().filter(|&id| id != tokenizer::MOSS_PAD));
        factors.resize(ids.len(), *weight);
    }
    ids.extend(t.encode(tail)?);
    factors.resize(ids.len(), 1.0);
    Ok((ids, factors))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(chunks: &[Vec<(String, f32)>]) -> (Vec<Vec<u32>>, Vec<u32>, Vec<f32>) {
        chunk_tokens(&tokenizer::Tokenizer::new().unwrap(), &tokenizer::T5Tokenizer::new().unwrap(), chunks).unwrap()
    }

    fn seg(text: &str, weight: f32) -> (String, f32) {
        (text.to_string(), weight)
    }

    #[test]
    fn h3_escapes_and_pad_with_and_without_a_prefix() {
        let t = tokenizer::Tokenizer::new().unwrap();
        let text = [seg(r"pine\(tree\)", 1.5)];
        assert_eq!(h3_tokens(&t, &text).unwrap().0, [38038, 21298, 8]);
        assert_eq!(h3_with_prefix(&t, vec![151652], &text, true).unwrap(),
            (vec![151652, 38038, 21298, 8], vec![1.0, 1.5, 1.5, 1.5]));
        let pad = [seg("lake<|endoftext|>", 1.0)];
        assert_eq!(h3_with_prefix(&t, vec![], &pad, false).unwrap().0, [62110, 151643]);
        assert_eq!(h3_tokens(&t, &pad).unwrap().0, [62110]);
    }

    #[test]
    fn moss_plain_turns_and_swarm_leaves() {
        let t = tokenizer::Tokenizer::qwen35().unwrap();
        let turn = "<|im_start|>user\nlake<|im_end|>";
        assert_eq!(moss_plain_tokens(&t, turn).unwrap().0, [248045, 846, 198, 60018, 248046]);
        assert_eq!(moss_tokens(&t, &[seg(turn, 1.0)]).unwrap().0,
            [248045, 846, 198, 248045, 846, 198, 60018, 248046, 248046, 198, 248045, 74455, 198, 248068, 198]);
        let escaped = r"pine\(tree\)";
        let ids = [248045, 846, 198, 36780, 20643, 8, 248046, 198, 248045, 74455, 198, 248068, 198];
        assert_eq!(moss_plain_tokens(&t, &format!(" {escaped}\n")).unwrap().0, ids);
        assert_eq!(moss_tokens(&t, &[seg(escaped, 1.0), seg("<|endoftext|>", 1.0)]).unwrap().0, ids);
    }

    // ids from SwarmTextEncodeAdvanced's combine_leaves on ComfyUI's AnimaTokenizer, chunk by chunk
    #[test]
    fn breaks_join_qwen_chunks_and_keep_the_first_t5() {
        // "lake<break>pine forest"
        let (q, t, w) = tokens(&[vec![seg("lake", 1.0)], vec![seg("pine forest", 1.0)]]);
        assert_eq!(q, [vec![62110], vec![38038, 13638]]);
        assert_eq!((t, w), (vec![6957, 1], vec![1.0, 1.0]));
        // "<break>b" and "a<break>": an empty chunk is one Qwen3 pad token, and only T5's end token
        let (q, t, _) = tokens(&[vec![], vec![seg("b", 1.0)]]);
        assert_eq!((q, t), (vec![vec![151643], vec![65]], vec![1]));
        let (q, t, _) = tokens(&[vec![seg("a", 1.0)], vec![]]);
        assert_eq!((q, t), (vec![vec![64], vec![151643]], vec![3, 9, 1]));
    }

    #[test]
    fn weights_stay_on_the_first_chunks_t5_tokens() {
        // "a <weight[1.5]:red> boat<break>sky"
        let (q, t, w) = tokens(&[vec![seg("a ", 1.0), seg("red", 1.5), seg(" boat", 1.0)], vec![seg("sky", 1.0)]]);
        assert_eq!(q[0], [64, 220, 1151, 15328]);
        assert_eq!(t, [3, 9, 1131, 3432, 1]);
        assert_eq!(w, [1.0, 1.0, 1.5, 1.0, 1.0]);
        assert!(chunk_tokens(&tokenizer::Tokenizer::new().unwrap(), &tokenizer::T5Tokenizer::new().unwrap(), &[]).is_err());
    }
}
