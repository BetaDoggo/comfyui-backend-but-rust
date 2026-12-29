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
fn fixed_sampling_modes_reject_both_flags_before_loading() {
    for mode in ["--generate-text", "--tipo", "--nemotron", "--beers", "--wegen2"] {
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
    let args = parse(&["--anima", "--steps", "7", "--cfg", "2.5", "--models", "root", "--te", "custom"]);
    assert_eq!((args.steps(), args.cfg()), (7, 2.5));
    assert_eq!(args.te_of(args.family()), PathBuf::from("custom"));
    assert_eq!(args.vae_of(args.family()), PathBuf::from("root").join(families::ANIMA.vae.unwrap()));
    assert_eq!(parse(&["--batch", "3", "-n", "7"]).batches(), [(0, 3), (3, 3), (6, 1)]);
}

#[test]
fn modes_accept_their_own_options_without_files() {
    for flags in [
        &["--generate-text", "--drafts", "3"][..],
        &["--tipo", "--tipo-caption"],
        &["--nemotron", "--batch", "8"],
        &["--beers", "--shift", "3"],
        &["--wegen2", "--image", "lake.png"],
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
        (&["--wegen2", "--negative", "fog"], "--negative"),
        (&["--h3", "--riflex", "16"], "--riflex"),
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
