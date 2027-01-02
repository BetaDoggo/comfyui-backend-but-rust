//! SwarmUI's and ComfyUI's prompts as the pieces, `<break>` chunks and weighted segments the pipelines take.

use diffusion::pipeline::FluxArch;
use diffusion::tokenizer::token_weights;
use swarm_engine_api::prompt::{PromptLeaf, PromptLeafKind};
use swarm_engine_api::*;

use crate::detect::Family;

/// `<break>` chunks, each (text, weight) segments.
type Chunks = Vec<Vec<(String, f32)>>;

/// A prompt over a range of sampling progress: SwarmTextEncodeAdvanced's conditioning entries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Piece {
    pub(crate) start_percent: f64,
    pub(crate) end_percent: f64,
    pub(crate) chunks: Chunks,
}

impl Piece {
    fn whole(chunks: Chunks) -> Self {
        Piece { start_percent: 0.0, end_percent: 1.0, chunks }
    }
}

/// A prompt's pieces, as SwarmTextEncodeAdvanced builds them: one for the whole run, or with `<alternate>` and
/// `<fromto>` one per run of steps whose leaves are the same, its range widened by 0.001 on each side (the first from
/// -0.001, the last to 1). Or why it needs something the pipeline doesn't have.
pub(crate) fn prompt_pieces(p: &ParsedPrompt, steps: u32, family: Family) -> Result<Vec<Piece>, String> {
    let steps = steps.max(1);
    if !p.has_steps() {
        return Ok(vec![Piece::whole(prompt_chunks(&p.flatten(0, steps), family)?)]);
    }
    let mut pieces = Vec::new();
    let (mut last, mut start) = (p.flatten(0, steps), 0.0);
    for i in 1..steps {
        let perc = i as f64 / steps as f64;
        let leaves = p.flatten(i, steps);
        if leaves != last {
            pieces.push(Piece { start_percent: start - 0.001, end_percent: perc + 0.001, chunks: prompt_chunks(&last, family)? });
            (last, start) = (leaves, perc);
        }
    }
    pieces.push(Piece { start_percent: start - 0.001, end_percent: 1.0, chunks: prompt_chunks(&last, family)? });
    Ok(pieces)
}

/// One step's leaves as `<break>` chunks of (text, weight) segments, or why the family can't take them.
fn prompt_chunks(leaves: &[PromptLeaf], family: Family) -> Result<Chunks, String> {
    let mut chunks = vec![Vec::new()];
    for leaf in leaves {
        if leaf.kind == PromptLeafKind::Break {
            chunks.push(Vec::new());
        } else {
            chunks.last_mut().unwrap().push(leaf.clone());
        }
    }
    // Anima's joined conditioning keeps only the first chunk's T5 tokens, which carry the weights; ComfyUI weights a
    // later chunk's Qwen3 states instead
    if family == Family::Anima && chunks[1..].iter().any(|c| chunk_segments(c, family).is_ok_and(|s| s.iter().any(|(_, w)| *w != 1.0))) {
        return Err("prompt weights after a <break>".into());
    }
    // SwarmTextEncodeAdvanced joins the chunks' states but keeps the first chunk's token tags, and ComfyUI's model then
    // fails reading tags past them
    if chunks.len() != 1 && matches!(family, Family::H3 | Family::H3Image) {
        return Err("<break> on MiniMax H3 (ComfyUI's model fails on the joined chunks: their token tags cover only the first)".into());
    }
    if chunks.len() != 1 && family == Family::Ltx {
        return Err("<break> on LTX 2.5".into());
    }
    if chunks.len() != 1 && family == Family::Ming {
        return Err("<break> on Ming-Image".into());
    }
    if chunks.len() != 1 && family == Family::Ideogram {
        return Err("<break> on Ideogram 4.6".into());
    }
    chunks.iter().map(|leaves| chunk_segments(leaves, family)).collect()
}

fn chunk_segments(leaves: &[PromptLeaf], family: Family) -> Result<Vec<(String, f32)>, String> {
    let mut text = String::new();
    let mut segments = Vec::new();
    for leaf in leaves {
        match &leaf.kind {
            PromptLeafKind::Text(t) if family == Family::Anima => segments.extend(token_weights(t, leaf.weight as f32)),
            // SenseNova's tokenizer gives every token weight 1, and its prompts are keys and values ComfyUI never weights
            PromptLeafKind::Text(_) if family == Family::SenseNova && leaf.weight != 1.0 => return Err("prompt weights on SenseNova".into()),
            PromptLeafKind::Text(t) if family == Family::SenseNova => text.push_str(t),
            // ComfyUI's tokenizer for Gemma drops weights
            PromptLeafKind::Text(_) if family == Family::Ltx && leaf.weight != 1.0 => return Err("prompt weights on LTX 2.5".into()),
            // the weights would scale hidden states that reach the model by two routes
            PromptLeafKind::Text(_) if family == Family::Ming && leaf.weight != 1.0 => return Err("prompt weights on Ming-Image".into()),
            // ComfyUI's Ideogram tokenizer drops weights, and the model's context norm would cancel a uniform one
            PromptLeafKind::Text(_) if family == Family::Ideogram && leaf.weight != 1.0 => return Err("prompt weights on Ideogram 4.6".into()),
            PromptLeafKind::Text(t) if family == Family::Ideogram => text.push_str(t),
            // one segment per leaf, tokenized apart and weighted by the pipeline, as SwarmTextEncodeAdvanced does for a tokenizer without weights
            PromptLeafKind::Text(t) if matches!(family, Family::Krea2 | Family::Qwen21 | Family::QwenImage) => segments.push((t.clone(), leaf.weight as f32)),
            PromptLeafKind::Text(t) if family.one_piece() => text.push_str(t),
            // SwarmTextEncodeAdvanced tokenizes each piece with weights disabled: parentheses are literal, escaped ones lose
            // their backslash
            PromptLeafKind::Text(t) if family.weights_syntax() => segments.push((t.replace("\\)", ")").replace("\\(", "("), leaf.weight as f32)),
            PromptLeafKind::Text(t) => segments.push((t.clone(), leaf.weight as f32)),
            PromptLeafKind::Embed(_) => return Err("embeddings in prompts".into()),
            PromptLeafKind::LoraHook(_) => return Err("LoRA hooks in prompts".into()),
            PromptLeafKind::Break => unreachable!("chunks() splits on breaks"),
        }
    }
    if matches!(family, Family::SenseNova | Family::Ideogram) || family.one_piece() && !matches!(family, Family::Krea2 | Family::Qwen21 | Family::QwenImage) {
        segments.push((text, 1.0));
    }
    Ok(segments)
}

pub(crate) fn encode_request(req: &TextEncodeRequest, family: Family) -> Result<Vec<Piece>, String> {
    encode_chunks(req, family).map(|c| match c {
        Encoded::Whole(chunks) => vec![Piece::whole(chunks)],
        Encoded::Pieces(pieces) => pieces,
    })
}

/// A text encode's prompt: plain text is one piece; SwarmTextEncodeAdvanced's can have several.
enum Encoded {
    Whole(Chunks),
    Pieces(Vec<Piece>),
}

fn encode_chunks(req: &TextEncodeRequest, family: Family) -> Result<Encoded, String> {
    for p in &req.text_encoder.patches {
        match p {
            TextEncoderPatch::Lora { .. } => {}
            TextEncoderPatch::Hooks { .. } => return Err("LoRA hooks".into()),
            TextEncoderPatch::StopAtLayer { .. } if family == Family::Sd => {}
            // Chroma's prompts already end without padding, and SwarmUI asks for that again
            TextEncoderPatch::T5Length { min_padding: 0, min_length: 0 | 1 } if family == Family::Flux(FluxArch::Chroma) => {}
            TextEncoderPatch::T5Length { .. } => return Err("T5 Tokenizer Options on this model (Chroma takes them at 0)".into()),
            TextEncoderPatch::StopAtLayer { .. } => return Err("CLIP Stop At Layer".into()),
        }
    }
    match &req.mode {
        // Qwen tokenizers run with weights disabled, Anima's T5 tokens take ComfyUI's emphasis.
        TextEncodeMode::Plain { text } if family == Family::Anima => Ok(Encoded::Whole(vec![token_weights(text, 1.0)])),
        // CLIPTextEncode parses ComfyUI's (word:1.2) emphasis
        TextEncodeMode::Plain { text } if family.weights_syntax() => Ok(Encoded::Whole(vec![token_weights(text, 1.0)])),
        TextEncodeMode::Sdxl { text_g, text_l, .. } if family == Family::Sd => {
            if text_g != text_l {
                return Err("different text_g and text_l prompts".into());
            }
            Ok(Encoded::Whole(vec![token_weights(text_g, 1.0)]))
        }
        TextEncodeMode::Sdxl { .. } => Err("CLIPTextEncodeSDXL on a model other than SDXL".into()),
        TextEncodeMode::Plain { text } => Ok(Encoded::Whole(vec![vec![(text.clone(), 1.0)]])),
        TextEncodeMode::MiniMax { text, .. } if family == Family::H3 => Ok(Encoded::Whole(vec![vec![(text.clone(), 1.0)]])),
        TextEncodeMode::MiniMax { .. } => Err("MiniMax H3 pictures on another text encoder".into()),
        TextEncodeMode::QwenImageEdit { images, .. } if family == Family::QwenImage && images.iter().any(|(_, b)| b.count != 1) => {
            Err("a batch of pictures in one input of Qwen-Image-Edit's text encode node".into())
        }
        TextEncodeMode::QwenImageEdit { text, .. } if family == Family::QwenImage => Ok(Encoded::Whole(vec![vec![(text.clone(), 1.0)]])),
        TextEncodeMode::QwenImageEdit { .. } => Err("Qwen-Image-Edit's text encode nodes on another text encoder".into()),
        TextEncodeMode::Swarm(s) => {
            if s.images.is_some() && !family.encoder_images() {
                return Err("Prompt Images".into());
            }
            if s.minimax_refs.is_some() && family != Family::H3 || s.clip_vision.is_some() {
                return Err("image references".into());
            }
            if s.lora_hooks.as_ref().is_some_and(|h| !h.is_empty()) {
                return Err("LoRA hooks".into());
            }
            if s.guidance.is_some() && !family.guidance() {
                return Err("Flux Guidance Scale on this model (only FLUX.1 dev, Kontext, FLUX.2 dev and Chroma take it)".into());
            }
            // The node only uses the template with images (SwarmUI sends `krea2` to MOSS Image too), and Krea 2's is
            // the one its encoder has. Qwen Image 2.1 builds its own.
            let template_used = s.images.is_some() && s.llama_template.is_some();
            // without `krea2` the node neither appends the images nor uses Krea 2's template
            if family == Family::Krea2 && s.images.is_some() && s.llama_template.as_deref() != Some("krea2") {
                return Err("Prompt Images without the krea2 prompt template".into());
            }
            // without a template the node gives Qwen-Image's encoder no images
            if family == Family::QwenImage && s.images.is_some() && s.llama_template.as_deref() != Some("qwen_image_edit_plus") {
                return Err("Prompt Images without the qwen_image_edit_plus prompt template".into());
            }
            if template_used && family != Family::QwenImage && !(family == Family::Krea2 && s.llama_template.as_deref() == Some("krea2")) {
                return Err(format!("prompt template {:?}", s.llama_template));
            }
            let pieces = prompt_pieces(&s.prompt, s.steps, family)?;
            // Qwen Image 2.1's text encoder, and Qwen-Image's, sees the images with every chunk, and the first chunk's image slots are kept
            if pieces.iter().any(|p| p.chunks.len() != 1) && s.images.is_some() && !matches!(family, Family::Qwen21 | Family::QwenImage) {
                return Err("<break> with Prompt Images".into());
            }
            Ok(Encoded::Pieces(pieces))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_prompts_keep_comfy_literal_parentheses() {
        // Qwen3-VL tokenizes with weights disabled, so `(x:1.2)` stays in the text.
        let p = ParsedPrompt::parse("a (red:1.2) fox");
        assert_eq!(whole_chunks(&p, Family::Krea2).unwrap(), [[("a (red:1.2) fox".to_string(), 1.0)]]);
    }

    /// The chunks of a prompt without steps.
    fn whole_chunks(p: &ParsedPrompt, family: Family) -> Result<Chunks, String> {
        let pieces = prompt_pieces(p, 8, family)?;
        assert_eq!(pieces.len(), 1);
        assert_eq!((pieces[0].start_percent, pieces[0].end_percent), (0.0, 1.0));
        Ok(pieces[0].chunks.clone())
    }

    #[test]
    fn stepped_prompts_split_like_swarm_text_encode_advanced() {
        let ranges = |p: &str, steps| -> Vec<(f64, f64, String)> {
            prompt_pieces(&ParsedPrompt::parse(p), steps, Family::Moss).unwrap().into_iter()
                .map(|p| ((p.start_percent * 1e6).round() / 1e6, (p.end_percent * 1e6).round() / 1e6, p.chunks[0].iter().map(|(t, _)| t.as_str()).collect())).collect()
        };
        // a new entry wherever the step's leaves change, widened by 0.001 on each side
        assert_eq!(ranges("x <alternate:a, b>", 4), [
            (-0.001, 0.251, "x a".into()), (0.249, 0.501, "x b".into()), (0.499, 0.751, "x a".into()), (0.749, 1.0, "x b".into())
        ]);
        assert_eq!(ranges("<fromto[0.5]:a, b>", 10), [(-0.001, 0.501, "a".into()), (0.499, 1.0, "b".into())]);
        // fromto at a step count
        assert_eq!(ranges("<fromto[3]:a, b>", 10), [(-0.001, 0.301, "a".into()), (0.299, 1.0, "b".into())]);
    }

    #[test]
    fn prompt_syntax_the_pipeline_cant_honor_is_refused() {
        assert!(whole_chunks(&ParsedPrompt::parse("<embed:x>"), Family::Krea2).is_err());
        for family in [Family::H3] {
            assert!(whole_chunks(&ParsedPrompt::parse("a<break>b"), family).is_err());
        }
    }

    #[test]
    fn anima_breaks_are_chunks_with_weights_only_before_the_first() {
        let chunks = whole_chunks(&ParsedPrompt::parse("lake, <weight[1.3]:pine><break>sky"), Family::Anima).unwrap();
        assert_eq!(chunks.len(), 2);
        assert!((chunks[0].iter().find(|(s, _)| s == "pine").unwrap().1 - 1.3).abs() < 1e-6);
        assert_eq!(chunks[1], [("sky".to_string(), 1.0)]);
        for p in ["lake<break><weight[1.3]:pine>", "lake<break>(sky:1.2)"] {
            assert!(whole_chunks(&ParsedPrompt::parse(p), Family::Anima).is_err(), "{p}");
        }
        // each stepped piece keeps its own chunks
        let pieces = prompt_pieces(&ParsedPrompt::parse("<alternate:lake, sea><break>pine"), 4, Family::Anima).unwrap();
        assert_eq!(pieces.len(), 4);
        assert!(pieces.iter().all(|p| p.chunks.len() == 2 && p.chunks[1] == [("pine".to_string(), 1.0)]));
    }

    #[test]
    fn anima_takes_weights_from_both_syntaxes() {
        let chunks = whole_chunks(&ParsedPrompt::parse("lake, <weight[1.3]:pine> (sky:1.2)"), Family::Anima).unwrap();
        let weight = |t: &str| chunks[0].iter().find(|(s, _)| s.contains(t)).unwrap().1;
        assert!((weight("pine") - 1.3).abs() < 1e-6);
        assert!((weight("sky") - 1.2).abs() < 1e-6);
        assert_eq!(weight("lake"), 1.0);
    }

    #[test]
    fn moss_and_h3_weight_segments_and_keep_emphasis_literal() {
        for family in [Family::Moss, Family::H3] {
            let chunks = whole_chunks(&ParsedPrompt::parse("a (red:1.2) <weight[1.5]:lake>"), family).unwrap();
            assert_eq!(chunks, [[("a (red:1.2) ".to_string(), 1.0), ("lake".to_string(), 1.5)]]);
        }
    }

    #[test]
    fn sd_swarm_pieces_are_literal_with_breaks() {
        // SwarmTextEncodeAdvanced tokenizes each piece with weights off: parentheses stay, escapes lose their backslash
        let chunks = whole_chunks(&ParsedPrompt::parse(r"a (red:1.2) \(b\) <weight[1.5]:lake><break>c"), Family::Sd).unwrap();
        assert_eq!(chunks, vec![vec![("a (red:1.2) (b) ".to_string(), 1.0), ("lake".to_string(), 1.5)], vec![("c".to_string(), 1.0)]]);
    }

    #[test]
    fn flux_prompts() {
        let s = |t: &str, w: f32| (t.to_string(), w);
        let p = ParsedPrompt::parse(r"a \(b\) <weight[1.5]:lake><break>c");
        // T5's and CLIP's pieces lose their backslashes here, Qwen's in the tokenizer
        let t5 = whole_chunks(&p, Family::Flux(FluxArch::Flux1)).unwrap();
        assert_eq!(t5, vec![vec![s("a (b) ", 1.0), s("lake", 1.5)], vec![s("c", 1.0)]]);
        for arch in [FluxArch::ZImage, FluxArch::Klein, FluxArch::Flux2Dev, FluxArch::Flux3] {
            let qwen = whole_chunks(&p, Family::Flux(arch)).unwrap();
            assert_eq!(qwen, vec![vec![s(r"a \(b\) ", 1.0), s("lake", 1.5)], vec![s("c", 1.0)]]);
        }
    }

    #[test]
    fn krea2_takes_a_segment_per_leaf_with_its_weight() {
        // SwarmTextEncodeAdvanced tokenizes each leaf apart; the pipeline weights them
        let chunks = whole_chunks(&ParsedPrompt::parse("a <weight[1.5]:red> boat"), Family::Krea2).unwrap();
        assert_eq!(chunks, [[("a ".to_string(), 1.0), ("red".to_string(), 1.5), (" boat".to_string(), 1.0)]]);
        let pieces = prompt_pieces(&ParsedPrompt::parse("lake <alternate:pine, oak>"), 4, Family::Krea2).unwrap();
        assert_eq!(pieces.len(), 4);
        assert_eq!(pieces[1].chunks, [[("lake ".to_string(), 1.0), ("oak".to_string(), 1.0)]]);
    }

    #[test]
    fn breaks_become_chunks_on_krea2_and_moss() {
        for family in [Family::Krea2, Family::Moss] {
            let chunks = whole_chunks(&ParsedPrompt::parse("a<break>b"), family).unwrap();
            assert_eq!(chunks, [[("a".to_string(), 1.0)], [("b".to_string(), 1.0)]]);
        }
    }

    #[test]
    fn ming_prompts_refuse_weights_and_breaks() {
        let chunks = whole_chunks(&ParsedPrompt::parse("a lake (sky:1.2)"), Family::Ming).unwrap();
        assert_eq!(chunks, [[("a lake (sky:1.2)".to_string(), 1.0)]]);
        assert!(whole_chunks(&ParsedPrompt::parse("<weight[1.3]:pine>"), Family::Ming).is_err());
        assert!(whole_chunks(&ParsedPrompt::parse("hills<break>fog"), Family::Ming).is_err());
    }

    #[test]
    fn qwen_image_edits_take_their_own_template_and_node() {
        let te = TextEncoderHandle { sources: vec![], encoder_type: "qwen_image".into(), device: "default".into(), engine: Opaque::none(), patches: vec![] };
        let picture = |count: u32| ImageBatch::from_u8(count, 1, 1, 3, vec![0; count as usize * 3]);
        let swarm = |template: Option<&str>, family| {
            let s = SwarmTextEncode {
                prompt: ParsedPrompt::parse("lake<break><weight[1.3]:pine>"), steps: 8, width: 64, height: 64, target_width: 64, target_height: 64, guidance: None,
                llama_template: template.map(str::to_string), images: Some(picture(2)), minimax_refs: None, lora_hooks: None, clip_vision: None,
            };
            encode_request(&TextEncodeRequest { text_encoder: te.clone(), mode: TextEncodeMode::Swarm(s) }, family)
        };
        let s = |t: &str, w: f32| (t.to_string(), w);
        assert_eq!(swarm(Some("qwen_image_edit_plus"), Family::QwenImage).unwrap()[0].chunks, [[s("lake", 1.0)], [s("pine", 1.3)]]);
        assert!(swarm(None, Family::QwenImage).is_err());
        assert!(swarm(Some("qwen_image_edit_plus"), Family::Krea2).is_err());
        let node = |count, family| {
            let mode = TextEncodeMode::QwenImageEdit { text: "(lake:1.2)".into(), images: vec![(2, picture(count))], plus: true };
            encode_request(&TextEncodeRequest { text_encoder: te.clone(), mode }, family)
        };
        assert_eq!(node(1, Family::QwenImage).unwrap()[0].chunks, [[s("(lake:1.2)", 1.0)]]);
        assert!(node(2, Family::QwenImage).is_err() && node(1, Family::Qwen21).is_err());
    }

    #[test]
    fn qwen21_prompts_keep_each_piece_and_its_weight() {
        let s = |t: &str, w: f32| (t.to_string(), w);
        let chunks = whole_chunks(&ParsedPrompt::parse("a, b"), Family::Qwen21).unwrap();
        assert_eq!(chunks, [[s("a, b", 1.0)]]);
        // SwarmUI's leaves, from its own parser on these prompts
        let chunks = whole_chunks(&ParsedPrompt::parse("lake, <weight[1.3]:pine <weight[2]:bark>> (sky:1.2)"), Family::Qwen21).unwrap();
        assert_eq!(chunks, [[s("lake, ", 1.0), s("pine ", 1.3), s("bark", 2.6), s(" (sky:1.2)", 1.0)]]);
        let chunks = whole_chunks(&ParsedPrompt::parse("hills<break><weight[0.5]:fog> and <weight[1.5]:rain>"), Family::Qwen21).unwrap();
        assert_eq!(chunks, vec![vec![s("hills", 1.0)], vec![s("fog", 0.5), s(" and ", 1.0), s("rain", 1.5)]]);
        // the tokenizer drops the backslashes, not the parser
        assert_eq!(whole_chunks(&ParsedPrompt::parse(r"a \(b\) c"), Family::Qwen21).unwrap(), [[s(r"a \(b\) c", 1.0)]]);
        assert_eq!(Family::Qwen21.latent(), (64, 16));
    }
}
