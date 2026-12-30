use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use anyhow::{Context, Result};
use diffusion::pipeline;

pub(crate) fn run_generate_text(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::textgen::{Role, Sampling, EXPAND};
    let d = Sampling::default();
    let sampling = Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    let system = args.system.as_deref().unwrap_or(EXPAND);
    // a LoRA's clip strength, on the encoder that writes
    let loras = args.encoder_loras();
    let mut gen = pipeline::Generator::new(&load)?;
    for batch in jobs.iter() {
        let mut turns = Vec::new();
        if !system.is_empty() {
            turns.push((Role::System, system.to_string()));
        }
        turns.push((Role::User, batch.prompt.to_owned()));
        let req = pipeline::TextRequest {
            text_encoder: load.te.clone(),
            turns,
            max_tokens: args.max_tokens.unwrap_or(if args.thinking { 6144 } else { 512 }),
            thinking: args.thinking,
            sampling: Sampling { seed: batch.seed, ..sampling },
            loras: loras.clone(),
            images: Vec::new(),
            drafts: args.drafts,
        };
        let mut dump = pipeline::Dump::new();
        let r = gen.generate_text(&req, args.dump.as_ref().map(|_| &mut dump), |_, _| true)?;
        println!("{}", r.text.trim());
        if !r.ended {
            eprintln!("cut short{} at {} tokens (--max-tokens)", if args.thinking && r.text.is_empty() { " while thinking" } else { "" }, r.tokens);
        }
        if let Some(p) = args.dump.as_ref().map(|d| jobs.dump(d, batch)) {
            write_safetensors(&p, &dump)?;
            eprintln!("dump written to {}", p.display());
        }
    }
    Ok(())
}

pub(crate) fn run_tipo(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::tipo;
    let length = tipo::Length::parse(&args.tipo_length).with_context(|| format!("--tipo-length is one of {}", tipo::Length::NAMES.join(", ")))?;
    let d = tipo::sampling(args.seed);
    let sampling = diffusion::textgen::Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    let mut gen = pipeline::Generator::new(&load)?;
    for batch in jobs.iter() {
        let req = tipo::Request {
            prompt: batch.prompt.to_owned(),
            caption: args.tipo_caption,
            length,
            aspect_ratio: Some(args.width as f64 / args.height as f64),
            sampling: diffusion::textgen::Sampling { seed: batch.seed, ..sampling },
            max_tokens: args.max_tokens.unwrap_or(tipo::MAX_TOKENS),
        };
        if let Some(p) = args.dump.as_ref().map(|d| jobs.dump(d, batch)) {
            let (text, ids, scores) = gen.tipo_scores(&load.te, &req)?;
            let mut dump = pipeline::Dump::new();
            dump.insert("prompt".into(), ("U8".into(), vec![text.len()], text.into_bytes()));
            dump.insert("ids".into(), ("I32".into(), vec![ids.len()], ids.iter().flat_map(|t| (*t as i32).to_le_bytes()).collect()));
            let flat: Vec<u8> = scores.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            dump.insert("logits".into(), ("F32".into(), vec![scores.len(), scores[0].len()], flat));
            write_safetensors(&p, &dump)?;
            eprintln!("{} prompt tokens' scores written to {}", ids.len(), p.display());
            continue;
        }
        let r = gen.tipo(&load.te, &req, |_| true)?;
        eprintln!("--- written:{}", r.raw);
        println!("{}", r.text);
        if !r.ended {
            eprintln!("cut short at {} tokens (--max-tokens)", r.tokens);
        }
    }
    Ok(())
}
