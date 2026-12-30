use super::*;
use super::ffmpeg::{run_ffmpeg, path_str, TempFiles};
use super::video::{parse_video_stream_info, write_frames};
use super::audio::write_wav;
use image::ImageFormat;
use std::sync::Arc;
use swarm_engine_api::{AudioData, ImageBatch};

#[test]
fn unsupported_animation_settings_and_failed_encoders_do_not_change_format() {
    let options = AnimationOptions { format: "webp", fps: 24., lossless: true, quality: 80, method: "default" };
    assert!(options.validate(true).is_err());
    assert!((AnimationOptions { format: "unknown", ..options }).validate(false).is_err());
    assert!((AnimationOptions { quality: 101, ..options }).validate(false).is_err());
    assert!((AnimationOptions { method: "unknown", ..options }).validate(false).is_err());
    assert!((AnimationOptions { fps: f64::NAN, ..options }).validate(false).is_err());
    assert!((AnimationOptions { format: "gif", quality: 42, ..options }).validate(false).is_err());
    let dir = std::env::temp_dir();
    let missing = dir.join(uuid::Uuid::new_v4().to_string());
    let frames = ImageBatch::from_u8(2, 2, 2, 3, vec![0; 24]);
    assert!(encode_video(missing.to_str().unwrap(), &dir, &frames, options, None).is_err());
    let a = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.0; 16])] };
    assert!(encode_audio(missing.to_str().unwrap(), &dir, &a, "flac").is_err());
}

#[test]
fn image_encoders_reject_invalid_indices_and_shapes() {
    let mut batch = ImageBatch::from_u8(1, 1, 1, 3, vec![0; 3]);
    assert!(png8(&batch, 1).is_err());
    assert!(png16(&batch, u32::MAX).is_err());
    assert!(gif_animated(&batch, f64::NAN).is_err());
    batch.count = 2;
    assert!(jpeg(&batch, 0, 80).is_err());
    assert!(gif_animated(&batch, 24.0).is_err());
    batch.count = 0;
    assert!(gif_animated(&batch, 24.0).is_err());
}

#[test]
fn invalid_wav_headers_and_truncated_samples() {
    let data = wav(&AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.5])] });
    for field in [24..28, 32..34, 34..36] {
        let mut bad = data.clone();
        bad[field].fill(0);
        assert!(decode_wav(&bad).is_err());
    }
    assert!(decode_wav(&data[..data.len() - 1]).is_err());
}

#[test]
fn streamed_rgb_matches_batch_conversion_and_stops_on_write_failure() {
    let rgb = ImageBatch::from_u8(2, 1, 2, 3, (0..12).collect());
    let rgba = ImageBatch::from_u8(2, 1, 2, 4, (0..16).collect());
    let floats = ImageBatch::from_f32(2, 1, 1, 4, vec![-0.2, 0.5, 1.2, 0.0, 1.0, 0.0, 0.2, 1.0]);
    for frames in [rgb, rgba, floats.to_rgb(), floats] {
        let mut out = Vec::new();
        write_frames(&mut out, &frames, false).unwrap();
        assert_eq!(out, frames.to_rgb().all_u8().as_ref());
        assert!(write_frames(&mut &mut out[..1], &frames, false).is_err());
    }
}

#[test]
fn wav_checks_lengths_before_writing_and_fits_the_video() {
    let mut audio = AudioData { sample_rate: 48000, channels: vec![Arc::new(vec![0.5, -0.5])] }.to_stereo();
    let mut out = Vec::new();
    for frames in [usize::MAX, u32::MAX as usize / 4] {
        assert!(write_wav(&mut out, &audio, frames).is_err());
        assert!(out.is_empty());
    }
    for frames in [1, 2, 3000] {
        out.clear();
        write_wav(&mut out, &audio, frames).unwrap();
        let back = decode_wav(&out).unwrap();
        assert_eq!(back.num_samples(), frames);
        assert_eq!(back.channels[0], back.channels[1]);
        assert!((back.channels[0][0] - 0.5).abs() < 0.001);
        assert!(back.channels[0].iter().skip(2).all(|v| *v == 0.0));
    }
    audio.sample_rate = u32::MAX;
    assert!(try_wav(&audio).is_err());
    audio.sample_rate = 48000;
    audio.channels[0] = Arc::new(vec![]);
    assert!(try_wav(&audio).is_err());
    audio.channels.clear();
    assert!(try_wav(&audio).is_err());
}

#[test]
fn extensible_wav_requires_the_full_subtype() {
    let mut data = wav(&AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.5])] });
    data[16..20].copy_from_slice(&40u32.to_le_bytes());
    data[20..22].copy_from_slice(&0xfffeu16.to_le_bytes());
    data.splice(36..36, [
        22, 0, 16, 0, 4, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
    ]);
    let size = data.len() as u32 - 8;
    data[4..8].copy_from_slice(&size.to_le_bytes());
    let decoded = decode_wav(&data).unwrap();
    assert!((decoded.channels[0][0] - 0.5).abs() < 0.0001);
    for offset in [36, 38, 59] {
        let mut bad = data.clone();
        bad[offset] ^= 0xff;
        assert!(decode_wav(&bad).is_err());
    }
    data[16..20].copy_from_slice(&26u32.to_le_bytes());
    data.drain(46..60);
    assert!(decode_wav(&data).is_err());
}

#[test]
fn wav_roundtrip() {
    let a = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.0, 0.5, -0.5, 1.0])] };
    let back = decode_wav(&wav(&a)).unwrap();
    assert_eq!(back.sample_rate, 16000);
    assert_eq!(back.num_samples(), 4);
    assert!((back.channels[0][1] - 0.5).abs() < 0.001);
}

#[test]
fn image_roundtrip_and_resize() {
    let b = ImageBatch::from_u8(1, 2, 3, 3, vec![255; 18]);
    let (img, mask) = decode_image(&png8(&b, 0).unwrap()).unwrap();
    assert_eq!((img.width, img.height, mask.data[0]), (3, 2, 0.0));
    let r = resize(&img, 8, 4, "lanczos", "center").unwrap();
    assert_eq!((r.width, r.height, r.count), (8, 4, 1));
}

#[test]
#[ignore = "requires ffmpeg with display_rotation, MPEG-4 and libwebp_anim"]
fn rotated_video_and_webp_roundtrip() {
    let dir = std::env::temp_dir();
    let tmp = TempFiles::new(&dir);
    let base = tmp.path("pattern.mp4");
    let rotated = tmp.path("rotated.mp4");
    run_ffmpeg("ffmpeg", &["-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x32:rate=30000/1001",
        "-frames:v", "4", "-c:v", "mpeg4", path_str(&base).unwrap()], None).unwrap();
    run_ffmpeg("ffmpeg", &["-v", "error", "-display_rotation", "90", "-i", path_str(&base).unwrap(),
        "-c", "copy", path_str(&rotated).unwrap()], None).unwrap();
    let clip = decode_video("ffmpeg", &dir, &std::fs::read(rotated).unwrap()).unwrap();
    assert_eq!((clip.frames.width, clip.frames.height, clip.frames.count), (32, 64, 4));
    assert!((clip.fps - 29.97).abs() < 0.001);
    assert!(clip.audio.is_none());

    // Make the second stream larger. Automatic selection would choose it over the first.
    let multi = tmp.path("multi.mkv");
    run_ffmpeg("ffmpeg", &["-v", "error", "-i", path_str(&base).unwrap(),
        "-f", "lavfi", "-i", "color=size=128x64:duration=0.15", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.15",
        "-map", "0:v", "-map", "1:v", "-map", "2:a", "-c:v", "mpeg4", "-c:a", "pcm_s16le", path_str(&multi).unwrap()], None).unwrap();
    let selected = decode_video("ffmpeg", &dir, &std::fs::read(multi).unwrap()).unwrap();
    assert_eq!((selected.frames.width, selected.frames.height), (64, 32));
    let audio = selected.audio.unwrap();
    assert_eq!(audio.sample_rate, 16000);
    assert!(audio.num_samples() > 0);

    for (lossless, method) in [(true, "fastest"), (false, "slowest")] {
        let options = AnimationOptions { format: "webp", fps: clip.fps, lossless, quality: 73, method };
        let (code, bytes) = encode_video("ffmpeg", &dir, &clip.frames, options, None).unwrap();
        assert_eq!(code, 3);
        assert_eq!(&bytes[8..12], b"WEBP");
        assert!(bytes.windows(4).any(|tag| tag == b"ANIM"));
        if lossless {
            let first = image::load_from_memory_with_format(&bytes, ImageFormat::WebP).unwrap().to_rgb8();
            assert_eq!(first.as_raw().as_slice(), clip.frames.frame_u8(0).as_ref());
        }
    }
}

#[test]
#[ignore = "requires ffmpeg with libwebp_anim"]
fn animated_webp_preserves_partial_alpha() {
    let dir = std::env::temp_dir();
    let pixels = vec![255, 0, 0, 255, 0, 255, 0, 64, 0, 0, 255, 128, 0, 0, 0, 0];
    let frames = ImageBatch::from_u8(2, 2, 2, 4, [pixels, vec![255; 16]].concat());
    for lossless in [true, false] {
        let options = AnimationOptions { format: "webp", fps: 12., lossless, quality: 95, method: "default" };
        let (_, bytes) = encode_video("ffmpeg", &dir, &frames, options, None).unwrap();
        assert!(bytes.windows(4).any(|tag| tag == b"ANIM"));
        let first = image::load_from_memory_with_format(&bytes, ImageFormat::WebP).unwrap().to_rgba8();
        assert_eq!(first.pixels().map(|p| p[3]).collect::<Vec<_>>(), [255, 64, 128, 0]);
    }
}

#[test]
fn ffmpeg_banner_parse() {
    let s = "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 640x360 [SAR 1:1 DAR 16:9], 1203 kb/s, 24 fps, 24 tbr";
    assert_eq!(parse_video_stream_info(s), Some((640, 360, 24.0)));
}

/// These recorded ComfyUI tensors have four channels. Interleave them to
/// exercise the image path with exactly the inputs used by the latent tests.
#[test]
fn image_interpolation_matches_recorded_comfy_tensors() {
    fn interleave(tensor: &serde_json::Value) -> ImageBatch {
        let [n, c, h, w]: [u32; 4] = serde_json::from_value(tensor["shape"].clone()).unwrap();
        let data: Vec<f32> = serde_json::from_value(tensor["data"].clone()).unwrap();
        let pixels = (h * w) as usize;
        let mut out = Vec::with_capacity(data.len());
        for frame in data.chunks_exact(pixels * c as usize) {
            for i in 0..pixels {
                out.extend((0..c as usize).map(|ch| frame[ch * pixels + i]));
            }
        }
        ImageBatch::from_f32(n, h, w, c, out)
    }
    let golden: serde_json::Value = serde_json::from_str(include_str!("../../../../../tests/latent_ops_golden.json")).unwrap();
    for method in ["nearest-exact", "area", "bilinear", "bicubic"] {
        let mut tested = false;
        for case in golden["cases"].as_array().unwrap().iter().filter(|c| c["op"] == "upscale_by" && c["method"] == method) {
            let input = interleave(&case["x"]);
            let expected = interleave(&case["out"]);
            let got = resize(&input, expected.width, expected.height, method, "disabled").unwrap();
            assert_eq!((got.count, got.channels, got.data.len()), (expected.count, expected.channels, expected.data.len()));
            for i in 0..got.count {
                for (a, b) in got.frame_f32(i).iter().zip(expected.frame_f32(i).iter()) {
                    assert!((a - b).abs() < 1e-5, "{method} frame {i}: {a} vs {b}");
                }
            }
            tested = true;
        }
        assert!(tested, "missing {method} reference");
    }
}

#[test]
fn resize_checks_layout_and_keeps_crops_inside_the_source() {
    use swarm_engine_api::Mask;
    let b = ImageBatch::from_f32(1, 1, 4, 1, vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(&*resize(&b, 2, 1, "area", "center").unwrap().frame_f32(0), &[1.0, 2.0]);
    assert_eq!(&*resize(&b, 2, 1, "area", "disabled").unwrap().frame_f32(0), &[0.5, 2.5]);
    assert!(resize(&b, 0, 1, "area", "center").is_err());
    assert!(resize(&b, u32::MAX, u32::MAX, "area", "disabled").is_err());
    assert!(resize(&b, 4, 1, "unknown", "disabled").is_err());
    assert!(resize(&b, 4, 1, "area", "unknown").is_err());
    let empty = ImageBatch::from_f32(0, 1, 1, 3, vec![]);
    assert_eq!(resize(&empty, u32::MAX, 1, "area", "disabled").unwrap().count, 0);
    assert!(resize(&empty, 2, 1, "unknown", "disabled").is_err());
    let mask = Mask { width: 2, height: 1, count: 2, data: Arc::new(vec![0., 1., 1., 0.]) };
    assert_eq!(&*resize_mask(&mask, 3, 1).unwrap().data, &[0., 0.5, 1., 1., 0.5, 0.]);
    assert!(resize_mask(&Mask { count: 3, ..mask }, 3, 1).is_err());
}

#[test]
fn batching_preserves_order_storage_and_alpha() {
    let rgb = ImageBatch::from_u8(2, 1, 1, 3, vec![255, 0, 0, 0, 255, 0]);
    let inputs = vec![&rgb; 50];
    let limit = crate::env::FrameLimit::new(1).unwrap();
    let joined = batch_images(&inputs, limit).unwrap();
    assert!(matches!(joined.data, swarm_engine_api::PixelData::U8(_)));
    assert_eq!(joined.count, 100);
    assert_eq!(&*joined.frame_u8(99), &[0, 255, 0]);

    let rgba = ImageBatch::from_f32(1, 1, 1, 4, vec![0., 0., 1., 0.5]);
    let wide = ImageBatch::from_u8(1, 1, 3, 3, vec![0, 0, 0, 255, 0, 255, 0, 0, 0]);
    let joined = batch_images(&[&rgb, &rgba, &wide], limit).unwrap();
    assert_eq!((joined.width, joined.height, joined.count, joined.channels), (1, 1, 4, 4));
    assert_eq!(&*joined.frame_f32(0), &[1., 0., 0., 1.]);
    assert_eq!(&*joined.frame_f32(1), &[0., 1., 0., 1.]);
    assert_eq!(&*joined.frame_f32(2), &[0., 0., 1., 0.5]);
    assert_eq!(&*joined.frame_f32(3), &[1., 0., 1., 1.]);
    assert!(batch_images(&[], limit).is_err());
}
