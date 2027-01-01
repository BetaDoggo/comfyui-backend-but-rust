//! Every format against what comfy_kitchen dequantizes it to (tools/formats_ref.py).
use super::*;

fn golden() -> SafeTensors {
    SafeTensors::open(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/formats_golden.bin"))).unwrap()
}

fn stems(st: &SafeTensors) -> Vec<String> {
    let mut v: Vec<String> = st.tensors.keys().filter_map(|k| k.strip_suffix(".want").map(String::from)).collect();
    v.sort();
    v
}

fn decoded(st: &SafeTensors, stem: &str) -> Vec<f32> {
    let w = Weight::read(st, &format!("{stem}.weight")).unwrap();
    let mut out = vec![0f32; w.rows * w.cols];
    let src = st.bytes(&w.name).unwrap();
    each_row(&mut out, w.cols, 0, |r, o| w.decode(src, r, o));
    out
}

/// The largest difference, over the RMS of `want`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|w| (w * w) as f64).sum::<f64>() / want.len() as f64).sqrt() as f32;
    got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max) / rms
}

#[test]
fn every_format_decodes_as_comfy_kitchen_does() {
    let st = golden();
    assert!(stems(&st).len() >= 20);
    for stem in stems(&st) {
        let e = error(&decoded(&st, &stem), &st.f32_vec(&format!("{stem}.want"), false).unwrap());
        assert!(e < 1e-5, "{stem}: {e}");
    }
}

#[test]
fn to_int8_keeps_the_values() {
    let mut st = golden();
    let s0 = Stream::new().unwrap();
    let names = stems(&st);
    let want: Vec<Vec<f32>> = names.iter().map(|n| st.f32_vec(&format!("{n}.want"), false).unwrap()).collect();
    let exact: Vec<bool> = names.iter().map(|n| Weight::read(&st, &format!("{n}.weight")).unwrap().exact()).collect();
    assert!(["w3a8", "w4a8", "w5a8", "w6a8", "w4a4", "int8_256_one", "int8_256_rows"].iter().all(|n| exact[names.iter().position(|x| x == n).unwrap()]));
    to_int8(&mut st, "test", &names, &s0).unwrap();
    for ((n, want), exact) in names.iter().zip(&want).zip(exact) {
        assert!(Weight::read(&st, &format!("{n}.weight")).unwrap().ready(&st), "{n}");
        assert!(["weight_s_rel", "weight_s_channel", "weight_codebook", "weight_scale_2"].iter().all(|x| !st.has(&format!("{n}.{x}"))), "{n}");
        // rows differ tenfold in size, and rounding is to half a step of each row's
        let e = error(&decoded(&st, n), want);
        assert!(e < if exact { 1e-5 } else { 0.2 }, "{n}: {e}");
    }
    // nothing is left to do
    let before: Vec<Vec<u8>> = names.iter().map(|n| st.bytes(&format!("{n}.weight")).unwrap().to_vec()).collect();
    to_int8(&mut st, "test", &names, &s0).unwrap();
    assert!(names.iter().zip(before).all(|(n, b)| st.bytes(&format!("{n}.weight")).unwrap() == b));
}

#[test]
fn to_bf16_keeps_the_values() {
    let mut st = golden();
    let s0 = Stream::new().unwrap();
    let names = stems(&st);
    let want: Vec<Vec<f32>> = names.iter().map(|n| st.f32_vec(&format!("{n}.want"), false).unwrap()).collect();
    rest_to_bf16(&mut st, "test", |_| true, &[], &s0).unwrap();
    for (n, want) in names.iter().zip(&want) {
        let w = format!("{n}.weight");
        assert_eq!(st.info(&w).unwrap().dtype, Dt::BF16, "{n}");
        let e = error(&st.f32_vec(&w, false).unwrap(), want);
        assert!(e < 0.1, "{n}: {e}");
    }
}

/// What doesn't fit in RAM is converted on every read, to what [`to_int8`] holds.
#[test]
fn weights_convert_as_they_are_read() {
    let (mut held, mut read) = (golden(), golden());
    let s0 = Stream::new().unwrap();
    let names = stems(&held);
    to_int8(&mut held, "test", &names, &s0).unwrap();
    int8_within(&mut read, "test", &names, 0, &s0).unwrap();
    for n in &names {
        let (w, sc) = (format!("{n}.weight"), format!("{n}.weight_scale"));
        assert_eq!(read.info(&w).unwrap().shape, held.info(&w).unwrap().shape, "{n}");
        let get = |st: &SafeTensors, k: &str| {
            let mut b = vec![0; st.info(k).unwrap().len];
            st.read_into(k, &mut b).unwrap();
            b
        };
        let floats = |b: Vec<u8>| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        // the scales can be asked for first
        let (a, b) = (floats(get(&read, &sc)), floats(get(&held, &sc)));
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= b.abs() * 1e-5), "{n}");
        // a value halfway between two steps can round either way
        assert!(get(&read, &w).iter().zip(get(&held, &w)).all(|(&a, b)| (a as i8 as i32 - b as i8 as i32).abs() <= 1), "{n}");
        if read.is_made(&w) {
            assert!(read.bytes(&w).unwrap_err().is::<Unsupported>() && read.pin(&w).is_none(), "{n}");
        }
    }
    assert!(names.iter().any(|n| read.is_made(&format!("{n}.weight"))));
}

fn layer(dtype: Dt, cols: usize, scales: usize, config: &str) -> SafeTensors {
    let mut st = SafeTensors::default();
    let mut tensors = vec![("a.weight".to_string(), dtype, vec![2, cols])];
    if scales > 0 {
        tensors.push(("a.weight_scale".into(), Dt::F32, vec![scales]));
    }
    if !config.is_empty() {
        tensors.push(("a.comfy_quant".into(), Dt::U8, vec![config.len()]));
    }
    st.add_memory(tensors, |_, n, d| {
        if n.ends_with("comfy_quant") {
            d.copy_from_slice(config.as_bytes());
        }
        Ok(())
    }).unwrap();
    st
}

#[test]
fn what_cannot_be_read_is_refused() {
    let refusal = |st: SafeTensors| {
        let e = Weight::read(&st, "a.weight").err().expect("read a format that isn't ComfyUI's");
        assert!(e.is::<Unsupported>(), "{e:#}");
        e.to_string()
    };
    assert!(refusal(layer(Dt::U8, 256, 0, r#"{"format": "gptq"}"#)).contains("gptq"));
    assert!(refusal(layer(Dt::U8, 256, 1, "")).contains("U8"));
    assert!(refusal(layer(Dt::I8, 256, 0, "")).contains("weight_scale"));
    assert!(refusal(layer(Dt::I8, 256, 3, "")).contains("3 scales"));
    assert!(refusal(layer(Dt::I8, 256, 2, r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 128}"#)).contains("128"));
    // rows ConvRot's groups don't fit in
    assert!(refusal(layer(Dt::I8, 100, 2, "")).contains("100"));
}

#[test]
fn quantized_blocks_refuse_no_quant_only_with_floats_among_them() {
    let s0 = Stream::new().unwrap();
    let names = ["float8_e4m3fn".to_string(), "float8_e5m2_plain".into()];
    let mut st = golden();
    assert!(!blocks(&mut st, "test", &names, false, &s0).unwrap());
    assert_eq!(st.info("float8_e4m3fn.weight").unwrap().dtype, Dt::BF16);
    let mixed = ["int8_256_rows".to_string(), "float8_e4m3fn".into()];
    assert!(blocks(&mut golden(), "test", &mixed, false, &s0).unwrap_err().is::<Unsupported>());
    assert!(blocks(&mut golden(), "test", &mixed[..1], false, &s0).unwrap());
    assert!(blocks(&mut golden(), "test", &mixed, true, &s0).unwrap());
}

#[test]
fn prefixes_come_off_diffusion_models_only() {
    let bare = |names: &[&str]| {
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        let mut found: Vec<String> = unprefixed(names.iter()).into_iter().map(|(_, b)| b).collect();
        found.sort();
        found
    };
    for p in PREFIXES {
        for mark in MARKS {
            // what isn't the diffusion model's keeps its name
            assert_eq!(bare(&[&format!("{p}{mark}"), &format!("{p}x.weight"), "first_stage_model.x"]), {
                let mut want = vec![mark.to_string(), "x.weight".to_string()];
                want.sort();
                want
            });
        }
    }
    // text encoders, LoRAs, a model without a prefix, and a file with both names of a tensor
    assert!(bare(&["model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight", "model.visual.x"]).is_empty());
    assert!(bare(&["model.diffusion_model.blocks.0.lora_A.weight", "net.blocks.0.lora_A.weight"]).is_empty());
    assert!(bare(&[MARKS[0], "model.x"]).is_empty());
    assert!(bare(&["net.x", "x", &format!("net.{}", MARKS[1])]).is_empty());
}

/// Rows up to 16384 wide, FLUX.2 klein 9B's widest, as the same steps on the CPU quantize them.
#[test]
fn wide_rows_become_int8_convrot() {
    let st = &Stream::new().unwrap();
    for cols in [256, 4096, 12288, 16384] {
        let rows = 3;
        // the largest value is at a different place in each row, the first ones included
        let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 10007) as f32 / 5003.5 - 1.0) * (1.0 + (i / cols) as f32)).collect();
        let (xb, q, sc) = (DevBuf::alloc(x.len() * 4).unwrap(), DevBuf::alloc(x.len()).unwrap(), DevBuf::alloc(rows * 4).unwrap());
        xb.upload(0, &crate::st::f32_bytes(&x), st).unwrap();
        k!(gpu_convrot_requant(DT_F32, xb.ptr(), q.ptr(), sc.ptr(), rows as i64, cols as i32, 0, s(st))).unwrap();
        let (mut got, mut scales) = (vec![0u8; x.len()], vec![0u8; rows * 4]);
        q.download(0, &mut got, st).unwrap();
        sc.download(0, &mut scales, st).unwrap();
        for r in 0..rows {
            let mut row = x[r * cols..][..cols].to_vec();
            rotate(&mut row, 256);
            let want = row.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
            let scale = f32::from_le_bytes(scales[r * 4..][..4].try_into().unwrap());
            assert!((scale - want).abs() <= want * 1e-5, "{cols} wide, row {r}: scale {scale}, not {want}");
            let off = (0..cols).filter(|&c| (got[r * cols + c] as i8 as f32 - row[c] / want).abs() > 0.51).count();
            assert_eq!(off, 0, "{cols} wide, row {r}");
        }
    }
}
