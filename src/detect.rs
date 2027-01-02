//! Choose a CLI runner before checking family-specific options or applying defaults.
use crate::cli::Args;
use anyhow::{bail, Context, Result};
use clap::{ArgMatches, FromArgMatches, Id};
use diffusion::pipeline::FluxArch;
use diffusion::{anima, beers, dit, dreamlite2, h3, ltx, magi2, ideogram, ming, moss, nemotron, qwen21, qwenimage, refrain, st::SafeTensors, unet, wegen2};

pub(super) fn resolve(matches: ArgMatches) -> Result<Args> {
    let mut args = Args::from_arg_matches(&matches)?;
    // The mode group also includes tools whose --dit isn't a generation checkpoint.
    if !matches.contains_id("mode") {
        if let Some(path) = matches.get_one::<std::path::PathBuf>("dit") {
            let shard = beers::shard_path(path)?;
            let st = SafeTensors::open_shards(&shard)?;
            let flag = detect(&st, &mut args).with_context(|| format!("detecting the model family of {}", path.display()))?;
            if path.is_dir() && !args.beers {
                bail!("--dit takes a checkpoint file for {flag}, only --beers takes a folder");
            }
            eprintln!("Detected {flag} from {}", path.display());
        }
    }
    for (group, selected, flag) in [("anima_only", args.anima, "--anima"), ("moss_only", args.moss, "--moss")] {
        if !selected {
            if let Some(id) = matches.get_one::<Id>(group) {
                bail!("--{} requires {flag}", id.as_str().replace('_', "-"));
            }
        }
    }
    Ok(args)
}

// Use the same signatures as the native server and loaders. Only inspect the header
// of the mapping, leaving weight format checks to the selected loader as for explicit flags.
fn detect(st: &SafeTensors, args: &mut Args) -> Result<&'static str> {
    let has = |k: &str| st.has(k);
    let (selected, flag) = if refrain::is_refrain(has) || anima::is_anima(has) {
        (&mut args.anima, "--anima")
    } else if moss::is_moss(has) {
        (&mut args.moss, "--moss")
    } else if dit::is_krea2(has) {
        (&mut args.krea2, "--krea2")
    } else if qwen21::is_qwen21(has) {
        (&mut args.qwen21, "--qwen21")
    } else if qwenimage::Config::of(st)?.is_some() {
        (&mut args.qwen_image, "--qwen-image")
    } else if ming::is_ming(|k| st.tensors.get(k)?.shape.first().copied()) {
        (&mut args.ming, "--ming")
    } else if let Some(arch) = FluxArch::detect(|k| st.tensors.get(k).map(|t| t.shape.clone()))? {
        match arch {
            FluxArch::ZImage => (&mut args.zimage, "--zimage"),
            FluxArch::Flux1 | FluxArch::Schnell => (&mut args.flux, "--flux"),
            FluxArch::Chroma => (&mut args.chroma, "--chroma"),
            FluxArch::Klein | FluxArch::Flux2Dev => (&mut args.flux2, "--flux2"),
            FluxArch::Flux3 => (&mut args.flux3, "--flux3"),
            FluxArch::Sd3 => (&mut args.sd3, "--sd3"),
        }
    } else if ideogram::is_ideogram(has) {
        if !ideogram::is_46(has) {
            bail!("only Ideogram 4.6 is supported");
        }
        (&mut args.ideogram, "--ideogram")
    } else if h3::is_h3_image(has) {
        (&mut args.h3_image, "--h3-image")
    } else if h3::is_h3(has) || (h3::is_hyperflow(has) && st.metadata.contains_key("hyperflow")) {
        (&mut args.h3, "--h3")
    } else if unet::is_unet(has) {
        // SD 2.x and the refiner share the UNet prefix. Check cross-attention width
        // and size conditioning as in the native server's sd_is_xl.
        if st.info("input_blocks.0.0.weight")?.shape.get(1) != Some(&4) {
            bail!("expected SD 1.x or SDXL base with four input channels");
        }
        let context = st.tensors.iter().filter(|(k, _)| k.ends_with("attn2.to_k.weight"))
            .find_map(|(_, t)| t.shape.get(1).copied());
        let adm = st.tensors.get("label_emb.0.0.weight").and_then(|t| t.shape.get(1)).copied();
        match (context, adm) {
            (Some(768), None) => (&mut args.sd, "--sd"),
            (Some(2048), Some(2816)) => (&mut args.sdxl, "--sdxl"),
            _ => bail!("unrecognized UNet, expected SD 1.x or SDXL base"),
        }
    } else if st.metadata.get("nemotron_image").is_some_and(|v| v == nemotron::FORMAT) {
        (&mut args.nemotron, "--nemotron")
    } else if st.metadata.get("wegen2").is_some_and(|v| v == wegen2::FORMAT) {
        (&mut args.wegen2, "--wegen2")
    } else if ltx::is_ltx25(has) {
        (&mut args.ltx, "--ltx")
    } else if ltx::is_other_ltx(has) {
        bail!("{}", ltx::OTHER);
    } else if magi2::is_magi2(st) {
        (&mut args.magi2, "--magi2")
    } else if magi2::is_unpruned(has) {
        bail!("{}", magi2::UNPRUNED);
    } else if beers::is_beers(has) {
        (&mut args.beers, "--beers")
    } else if dreamlite2::is_dreamlite2(st) {
        (&mut args.dreamlite2, "--dreamlite2")
    } else {
        bail!("unknown checkpoint, check --dit or specify its family explicitly (e.g. --anima, --sdxl or --krea2)");
    };
    *selected = true;
    Ok(flag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use diffusion::{families, st::{Dt, TensorInfo}};

    fn parse(flags: &[&str]) -> Result<Args> {
        resolve(Args::command().try_get_matches_from(std::iter::once("diffusion").chain(flags.iter().copied()))?)
    }

    fn header(keys: &[&str]) -> SafeTensors {
        let mut st = SafeTensors::default();
        for &key in keys {
            st.tensors.insert(key.into(), TensorInfo { dtype: Dt::F16, shape: vec![1], file: 0, start: 0, len: 0 });
        }
        st
    }

    #[test]
    fn defaults_and_explicit_modes_skip_detection() {
        assert_eq!(parse(&[]).unwrap().family().dit, families::KREA2.dit);
        for flag in ["--krea2", "--sdxl", "--moss", "--anima", "--h3", "--dreamlite2"] {
            assert!(parse(&["--dit", "not-a-file", flag]).is_ok(), "{flag}");
        }
        assert!(parse(&["--seedvr-check", "reference", "--dit", "not-a-file"]).unwrap().seedvr_check.is_some());
        assert!(parse(&["--krea2", "--sd"]).is_err());
        assert!(parse(&["--moss", "--refrain-mode", "cs"]).is_err());
        assert!(parse(&["--anima", "--snapref-character-strength", "1"]).is_err());
    }

    #[test]
    fn detect_before_family_options_and_defaults() {
        let path = std::env::temp_dir().join(format!("cli-detection-{}.bin", std::process::id()));
        let file = path.to_str().unwrap();
        let write = |keys: &[&str]| {
            let mut json = serde_json::json!({});
            for &k in keys {
                json[k] = serde_json::json!({"dtype":"BF16", "shape":[0], "data_offsets":[0,0]});
            }
            let bytes = serde_json::to_vec(&json).unwrap();
            std::fs::write(&path, [(bytes.len() as u64).to_le_bytes().as_slice(), &bytes].concat()).unwrap();
        };
        write(&["shared.net.blocks.0.mlp.layer1.weight", "main.depth.visit", "duo.depth.visit"]);
        let args = parse(&["--refrain-passes", "3", "--dit", file, "--steps", "7"]).unwrap();
        assert!(args.anima);
        assert_eq!((args.steps(), args.refrain_passes), (7, Some(3)));
        assert!(parse(&["--dit", file, "--sdxl"]).unwrap().sdxl);
        write(&["shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight"]);
        let args = parse(&["--dit", file, "--moss-tard-strength", "1", "--moss-tard-blend"]).unwrap();
        assert!(args.moss && args.moss_tard_blend);
        assert_eq!(args.family().vae, families::MOSS.vae);
        assert!(parse(&["--dit", file, "--refrain-mode", "cs"]).is_err());
        write(&["decoder.conv_in.weight"]);
        let err = parse(&["--dit", file]).unwrap_err();
        assert!(format!("{err:#}").contains("unknown checkpoint"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sd_context_and_conditioning_distinguish_base_models() {
        let mut args = parse(&[]).unwrap();
        let mut st = header(&["input_blocks.0.0.weight", "time_embed.0.weight", "middle_block.1.attn2.to_k.weight", "label_emb.0.0.weight"]);
        st.tensors.get_mut("input_blocks.0.0.weight").unwrap().shape = vec![320, 4, 3, 3];
        st.tensors.get_mut("label_emb.0.0.weight").unwrap().shape = vec![1, 2816];
        let key = "middle_block.1.attn2.to_k.weight";
        st.tensors.get_mut(key).unwrap().shape = vec![1, 2048];
        assert_eq!(detect(&st, &mut args).unwrap(), "--sdxl");
        assert!(args.sdxl);
        st.tensors.remove("label_emb.0.0.weight");
        st.tensors.get_mut(key).unwrap().shape = vec![1, 1024];
        assert!(detect(&st, &mut parse(&[]).unwrap()).is_err());
        st.tensors.get_mut(key).unwrap().shape = vec![1, 768];
        let mut args = parse(&[]).unwrap();
        assert_eq!(detect(&st, &mut args).unwrap(), "--sd");
        assert_eq!((args.steps(), args.cfg()), (20, 7.0));
    }

    #[test]
    fn checkpoint_signatures() {
        for (flag, keys) in [
            ("--anima", &["llm_adapter.blocks.0.cross_attn.q_proj.weight"][..]),
            ("--krea2", &["txtfusion.projector.weight", "blocks.0.attn.gate.weight", "blocks.0.mod.lin"]),
            ("--h3", &["video_patch_proj.weight", "audio_patch_proj.weight"]),
            ("--h3-image", &["video_patch_proj.weight", "condition_proj.weight"]),
            ("--flux3", &["content_mode_blocks.image.0.attn_out.weight", "single_stream_modulations.txt.lin.weight"]),
            ("--ideogram", &["embed_image_indicator.weight", "llm_cond_proj.weight", "final_layer.linear.weight", "ref_latent_proj.weight",
                "reference_latent_indicator.weight"]),
            ("--qwen21", &["txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight", "img_in.weight",
                "proj_out.weight", "transformer_blocks.0.img_mlp.gate_up.weight"]),
            ("--dreamlite2", &["dl2_patch_embed.weight", "dl2_time_mlp.1.weight", "full_attention_blocks_before.0.attn1.to_q.weight"]),
            ("--beers", &["cheers_hi_gate.gate_fc1.weight", "time_token.fc1.weight", "diffusion_head_high_post.layers.0.attn.qkv_proj.weight"]),
        ] {
            assert_eq!(detect(&header(keys), &mut parse(&[]).unwrap()).unwrap(), flag);
        }
        let mut st = header(&["cap_embedder.1.weight", "noise_refiner.0.attention.k_norm.weight", "layers.0.attention.qkv.weight"]);
        st.tensors.get_mut("cap_embedder.1.weight").unwrap().shape = vec![ming::F];
        assert_eq!(detect(&st, &mut parse(&[]).unwrap()).unwrap(), "--ming");
        let keys = ["txt_norm.weight", "img_in.weight", "proj_out.weight", "transformer_blocks.0.attn.norm_added_q.weight", "transformer_blocks.0.img_mod.1.weight"];
        let mut st = header(&keys);
        for (key, shape) in keys.iter().zip([vec![3584], vec![3072, 64], vec![64, 3072]]) {
            st.tensors.get_mut(*key).unwrap().shape = shape;
        }
        assert_eq!(detect(&st, &mut parse(&[]).unwrap()).unwrap(), "--qwen-image");
        st.tensors.get_mut("img_in.weight").unwrap().shape = vec![3072, 128];
        assert!(detect(&st, &mut parse(&[]).unwrap()).is_err());
        for (flag, key, format) in [("--nemotron", "nemotron_image", nemotron::FORMAT), ("--wegen2", "wegen2", wegen2::FORMAT), ("--magi2", "magi2", magi2::FORMAT)] {
            let mut st = SafeTensors::default();
            st.metadata.insert(key.into(), format.into());
            assert_eq!(detect(&st, &mut parse(&[]).unwrap()).unwrap(), flag);
        }
    }
}
