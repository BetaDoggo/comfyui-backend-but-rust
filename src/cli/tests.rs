use super::*;

#[test]
fn fp16_shortcut_flags() {
    let parse = |flags: &[&str]| Args::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert_eq!(parse(&[]).unwrap().fp16_shortcuts(), None);
    assert_eq!(parse(&["--fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--fp16-shortcut"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--no-fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(false));
    assert_eq!(parse(&["--fp16-shortcuts", "--no-fp16-shortcuts"]).unwrap_err().kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn h3_compact_flags() {
    let parse = |flags: &[&str]| Args::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert_eq!(parse(&[]).unwrap().h3_compact(), None);
    assert_eq!(parse(&["--h3-compact"]).unwrap().h3_compact(), Some(true));
    assert_eq!(parse(&["--no-h3-compact"]).unwrap().h3_compact(), Some(false));
    assert_eq!(parse(&["--h3-compact", "--no-h3-compact"]).unwrap_err().kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn fixed_sampling_modes_reject_both_flags_before_loading() {
    for mode in ["--generate-text", "--tipo", "--nemotron", "--beers", "--dreamlite2", "--wegen2", "--magi2"] {
        for (flag, value) in [("--scheduler", "simple"), ("--sampler", "euler")] {
            let args = Args::try_parse_from(["test", mode, flag, value]).unwrap();
            assert!(args.validate_generation().unwrap_err().to_string().contains(flag));
        }
    }
    Args::try_parse_from(["test", "--anima", "--scheduler", "simple"]).unwrap().validate_generation().unwrap();
}

fn parse(flags: &[&str]) -> Args {
    Args::try_parse_from(std::iter::once("diffusion").chain(flags.iter().copied())).unwrap()
}

#[test]
fn model_defaults_and_overrides() {
    let default = parse(&[]);
    assert_eq!(default.family().dit, families::KREA2.dit);
    assert_eq!(default.steps(), 8);
    assert_eq!(default.scheduler(), "simple");
    assert_eq!(parse(&["--ideogram"]).scheduler(), "ideogram46");
    let flux2 = parse(&["--flux2", "--guidance", "4"]);
    assert_eq!((flux2.scheduler(), flux2.steps()), ("flux2", 4));
    flux2.validate_generation().unwrap();
    // the file turned out to be FLUX.2 dev
    flux2.model_steps.set(families::FLUX2_DEV.steps);
    assert_eq!(flux2.steps(), 20);
    assert_eq!((parse(&["--chroma"]).scheduler(), parse(&["--chroma"]).cfg()), ("beta", 4.0));
    assert_eq!(parse(&["--flux3"]).family().sampler, "er_sde");
    assert_eq!((parse(&["--qwen-image"]).steps(), parse(&["--qwen-image"]).cfg()), (40, 4.0));
    let sd3 = parse(&["--sd3", "--sd3-te", "clip_l,clip_g"]);
    assert_eq!((sd3.steps(), sd3.cfg(), &sd3.sd3_te[..]), (40, 4.5, &["clip_l".to_string(), "clip_g".to_string()][..]));
    let args = parse(&["--anima", "--steps", "7", "--cfg", "2.5", "--models", "root", "--te", "custom"]);
    assert_eq!((args.steps(), args.cfg()), (7, 2.5));
    assert_eq!(args.te_of(args.family()), PathBuf::from("custom"));
    assert_eq!(args.vae_of(args.family()), PathBuf::from("root").join(families::ANIMA.vae.unwrap()));
    let jobs = Jobs::new(&parse(&["--batch", "3", "-n", "7"])).unwrap();
    assert_eq!(jobs.iter().map(|b| (b.index, b.len)).collect::<Vec<_>>(), [(0, 3), (3, 3), (6, 1)]);
}

#[test]
fn default_checkpoint_accepts_swarm_capitalization_but_explicit_paths_are_literal() {
    let root = std::env::temp_dir().join(format!("cli-model-case-{}", std::process::id()));
    let dir = root.join("Stable-Diffusion");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("test.bin"), b"").unwrap();
    let args = parse(&["--models", root.to_str().unwrap()]);
    let default = "Stable-diffusion/test.bin";
    assert!(args.model(&None, default).is_file());
    let explicit = root.join(default);
    assert_eq!(args.model(&Some(explicit.clone()), default), explicit);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn modes_accept_their_own_options_without_files() {
    for flags in [
        &["--generate-text", "--drafts", "3"][..],
        &["--tipo", "--tipo-caption"],
        &["--nemotron", "--batch", "8"],
        &["--beers", "--shift", "3"],
        &["--dreamlite2", "--image", "lake.png", "--image-cfg", "1.5"],
        &["--wegen2", "--image", "lake.png"],
        &["--magi2", "--frames", "9", "--fps", "25", "--width", "64", "--height", "48"],
        &["--ltx", "--frames", "25", "--fps", "25", "--width", "64", "--height", "96", "--first-frame", "lake.png", "--sampler", "euler"],
        &["--h3", "--riflex", "15"],
        &["--anima", "--image", "lake.png", "--snapref", "adapter"],
        &["--anima", "--fp4-weights", "--attention", "fp4"],
        &["--moss", "--skip-layers", "1,2"],
    ] {
        parse(flags).validate_generation().unwrap_or_else(|e| panic!("{flags:?}: {e}"));
    }
}

#[test]
fn invalid_combinations_fail_before_loading() {
    for (flags, message) in [
        (&["--generate-text", "--drafts", "4"][..], "--drafts"),
        (&["--tipo", "--ref-noise", "missing"], "--ref-noise"),
        (&["--tipo", "--thinking"], "--thinking"),
        (&["--nemotron", "--batch", "9"], "--batch"),
        (&["--beers", "--vae", "missing"], "--vae"),
        (&["--dreamlite2", "--shift", "3"], "--shift"),
        (&["--wegen2", "--negative", "fog"], "--negative"),
        (&["--magi2", "--image", "lake.png"], "--image"),
        (&["--magi2", "--fps", "24"], "12.5 or 25"),
        (&["--ltx", "--width", "64", "--height", "48"], "multiples of 32"),
        (&["--ltx", "--last-frame", "lake.png"], "--last-frame"),
        (&["--ltx", "--lora", "x"], "--lora"),
        (&["--h3", "--fps", "25"], "--fps"),
        (&["--h3", "--riflex", "16"], "--riflex"),
        (&["--h3-image", "--batch", "2"], "--batch"),
        (&["--h3", "-n", "2", "--ref-noise", "x"], "--count"),
        (&["--sd", "--shift", "4"], "--shift"),
        (&["--anima", "--snapref", "adapter"], "--image"),
        (&["--anima", "--refrain-divider", "0.4"], "--refrain-layout"),
        (&["--anima", "--image", "lake.png", "--snapref", "adapter", "--snapref-strength", "NaN"], "--snapref-strength"),
        (&["--anima", "--fp4-weights", "--no-quant"], "--no-quant"),
        (&["--moss", "--attention", "fp4"], "--attention"),
        (&["--width", "0"], "--width"),
        (&["--batch", "0"], "--batch"),
        (&["--count", "0"], "--count"),
    ] {
        let error = parse(flags).validate_generation().unwrap_err();
        assert!(error.to_string().contains(message), "{flags:?}: {error}");
    }
}

#[test]
fn prompts_restart_seeds_and_number_outputs_and_dumps_separately() {
    let file = std::env::temp_dir().join(format!("cli_prompts_{}.txt", std::process::id()));
    std::fs::write(&file, "  no humans, scenery, lake \r\n\nno humans, scenery, forest\n").unwrap();
    let mut args = parse(&["--qwen21", "-n", "3", "--batch", "2", "--seed", "18446744073709551615"]);
    args.prompt_file = Some(file.clone());
    let jobs = Jobs::new(&args).unwrap();
    std::fs::remove_file(file).unwrap();
    let groups: Vec<Batch<'_>> = jobs.iter().collect();
    assert_eq!(groups.len(), 4);
    assert_eq!(groups[0].prompt, "no humans, scenery, lake");
    assert_eq!(groups[2].prompt, "no humans, scenery, forest");
    assert_eq!(groups[0].seed_at(1), 0);
    assert_eq!(groups.iter().map(|b| (b.index, b.len, b.seed)).collect::<Vec<_>>(),
        [(0, 2, u64::MAX), (2, 1, 1), (3, 2, u64::MAX), (5, 1, 1)]);
    assert_eq!(jobs.output(args.out(), groups[3].index), PathBuf::from("output_5.png"));
    let dump = PathBuf::from("step.safetensors");
    assert_eq!(jobs.dump(&dump, groups[3]), PathBuf::from("step_3.safetensors"));
    let single = Jobs::new(&parse(&["-n", "2", "--batch", "2"])).unwrap();
    assert_eq!(single.dump(&dump, single.iter().next().unwrap()), dump);
}

#[test]
fn job_planning_is_lazy_and_rejects_empty_or_overflowing_prompt_files() {
    let mut args = parse(&[]);
    args.count = usize::MAX;
    assert_eq!(Jobs::new(&args).unwrap().iter().take(2).count(), 2);
    let file = std::env::temp_dir().join(format!("empty_cli_prompts_{}.txt", std::process::id()));
    args.prompt_file = Some(file.clone());
    std::fs::write(&file, " \n\t\n").unwrap();
    assert!(Jobs::new(&args).err().unwrap().to_string().contains("--prompt-file"));
    std::fs::write(&file, "no humans, scenery, lake\nno humans, scenery, forest\n").unwrap();
    assert!(Jobs::new(&args).err().unwrap().to_string().contains("--count"));
    std::fs::remove_file(file).unwrap();
}

#[test]
fn sparse_methods_keep_their_own_schedules_and_prefixes() {
    use diffusion::h3::SparseMethod;
    let sparse = |flags: &[&str]| {
        let args = parse(flags);
        args.validate_generation().unwrap();
        args.sparse_attention(args.model_sampling(&families::H3).unwrap()).unwrap().unwrap()
    };
    let sol = sparse(&["--h3", "--sparse", "sol"]);
    assert_eq!(sol.method, SparseMethod::Sol { tau: 1.3 });
    assert_eq!((sol.extra_tokens, sol.min_tokens), (256, 12288));
    let sla = sparse(&["--h3", "--sparse", "sla", "--sparse-keep", "25", "--sparse-extra-tokens", "64"]);
    assert_eq!(sla.method, SparseMethod::TopK { ratio: 0.25 });
    assert_eq!(sla.extra_tokens, 64);
    let sol3 = sparse(&["--h3", "--sparse", "sol3", "--sol3-dense-blocks", "2"]);
    assert_eq!(sol3.method, SparseMethod::Sol3 { dense_steps: 1, dense_first_blocks: 2 });
    assert_eq!((sol3.extra_tokens, sol3.min_tokens), (0, 4096));
    let spark = sparse(&["--h3", "--sparse", "spark", "--spark-warmup", "0", "--spark-no-reblock"]);
    assert_eq!(spark.method, SparseMethod::Spark { keep: 0.2, warmup: 0.0, reblock: false, reweight: true });
    assert_eq!((spark.extra_tokens, spark.min_tokens), (0, 12288));
}

#[test]
fn incompatible_inputs_are_refused_before_accessing_a_file() {
    for (flags, bad) in [
        (&["--moss", "--image", "lake.png"][..], "--snapref"),
        (&["--ming", "--image", "lake.png"], "--image"),
        (&["--qwen21", "--init-image", "lake.png"], "--init-image"),
        (&["--zimage", "--image", "lake.png"], "--image"),
        (&["--chroma", "--image", "lake.png"], "--image"),
        (&["--chroma", "--te2", "other"], "--te2"),
        (&["--sd3", "--image", "lake.png"], "--image"),
        (&["--sd3", "--guidance", "3"], "--guidance"),
        (&["--qwen-image", "--ref-image", "lake.png"], "--ref-image"),
        (&["--flux", "--sd3-te", "t5"], "--sd3-te"),
        (&["--flux", "--prompt-image", "lake.png"], "--prompt-image"),
        (&["--sdxl", "--te", "other"], "--te"),
        (&["--h3-image", "--frames", "5"], "--frames"),
        (&["--h3-image", "--ref-video", "sea.mp4"], "--ref-video"),
        (&["--h3", "--sparse-min-tokens", "32"], "--sparse-min-tokens"),
        (&["--h3", "--sparse", "sol", "--sparse-keep", "5"], "--sparse-keep"),
        (&["--h3", "--sparse", "sla", "--sparse-tau", "1.2"], "--sparse-tau"),
        (&["--h3", "--sparse", "sla", "--sparse-keep", "NaN"], "--sparse-keep"),
        (&["--h3", "--sparse", "sol3", "--sparse-start", "0.5"], "--sparse-start"),
        (&["--h3", "--sparse", "sol", "--sparse-extra-tokens", "65"], "--sparse-extra-tokens"),
        (&["--h3", "--sparse", "spark", "--spark-warmup", "101"], "--spark-warmup"),
        (&["--anima", "--sparse", "spark"], "--sparse"),
        (&["--slots", "0"], "--slots"),
        (&["--steps", "0"], "--steps"),
        (&["--cfg", "NaN"], "--cfg"),
        (&["--shift", "inf"], "--shift"),
        (&["--resident-blocks", "0"], "--legacy-offload"),
    ] {
        let err = parse(flags).validate_generation().unwrap_err().to_string();
        assert!(err.contains(bad), "{flags:?}: {err}");
    }
    for flags in [
        &["--moss", "--snapref", "adapter", "--image", "lake.png"][..],
        &["--anima", "--init-image", "lake.png", "--denoise", "0.5"],
        &["--h3-image", "--image", "lake.png"],
        &["--qwen-image", "--image", "lake.png", "--image", "forest.png"],
        &["--qwen-image", "--lora", "abc"],
        &["--ref-image", "lake.png", "--style-image", "forest.png"],
        &["--legacy-offload", "--resident-blocks", "0"],
    ] {
        parse(flags).validate_generation().unwrap_or_else(|e| panic!("{flags:?}: {e}"));
    }
}

#[test]
fn video_geometry_is_checked_before_loading_h3() {
    let parse = |value| Args::try_parse_from(["test", "--h3", "--context-windows", value]);
    for invalid in ["124", "21,5", "124,3,9", "oops,39"] {
        assert!(parse(invalid).unwrap_err().to_string().contains("--context-windows"));
    }
    let args = parse("124, 39").unwrap();
    assert_eq!(args.video_frames().unwrap(), 5);
    let w = args.context_windows.unwrap();
    assert_eq!((w.length, w.overlap, w.freenoise), (37, 12, true));
    for value in [0, usize::MAX, usize::MAX / 32] {
        let args = Args::try_parse_from(["test", "--h3", "--frames", &value.to_string()]).unwrap();
        assert!(args.validate_generation().unwrap_err().to_string().contains("--frames"));
    }
    let args = Args::try_parse_from(["test", "--h3", "--frames", "6"]).unwrap();
    assert_eq!(args.video_frames().unwrap(), 22);
}

#[test]
fn h3_video_output_depends_on_detected_mode() {
    let args = Args::try_parse_from(["test", "--h3"]).unwrap();
    assert_eq!(args.out(), std::path::Path::new("output.png"));
    assert_eq!(args.video_out().unwrap(), std::path::Path::new("output.mp4"));
    let explicit = Args::try_parse_from(["test", "--h3", "-o", "test.PNG"]).unwrap();
    assert!(explicit.video_out().is_err());
    assert_eq!(explicit.out(), std::path::Path::new("test.PNG"));
}

#[test]
fn gpu_calibration_is_opt_in() {
    let parse = |flags: &[&str]| Args::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert!(parse(&["--benchmark-gpu", "test.json"]).is_ok());
    assert!(parse(&["--benchmark-gpu", "test.json", "--anima"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--auto-attention", "--auto-fp16-shortcuts"]).is_ok());
    assert!(parse(&["--auto-attention"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--auto-attention", "--attention", "flash"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--auto-fp16-shortcuts", "--no-fp16-shortcuts"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--no-fp16-shortcuts", "--attention", "flash"]).is_ok());
}
