use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use swarm_engine_api::AudioData;

use super::ffmpeg::{path_str, run_ffmpeg, TempFiles};

/// Write 16-bit PCM. For a video, trim or pad the channels as we interleave
/// them. This avoids allocating a second planar clip.
pub(super) fn write_wav(out: &mut impl Write, audio: &AudioData, frames: usize) -> Result<()> {
    let channels = u16::try_from(audio.channels.len()).context("too many WAV channels")?;
    if channels == 0 || audio.sample_rate == 0 {
        bail!("WAV needs at least one channel and a positive sample rate");
    }
    let available = audio.num_samples();
    if audio.channels.iter().any(|c| c.len() != available) {
        bail!("WAV channels have different lengths");
    }
    let alignment = channels.checked_mul(2).context("too many WAV channels")?;
    let byte_rate = audio.sample_rate.checked_mul(u32::from(alignment)).context("WAV byte rate too high")?;
    let data_len = u32::try_from(frames).ok().and_then(|n| n.checked_mul(u32::from(alignment))).context("WAV data too long")?;
    let riff_len = data_len.checked_add(36).context("WAV file too long")?;
    out.write_all(b"RIFF")?;
    out.write_all(&riff_len.to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?;
    out.write_all(&channels.to_le_bytes())?;
    out.write_all(&audio.sample_rate.to_le_bytes())?;
    out.write_all(&byte_rate.to_le_bytes())?;
    out.write_all(&alignment.to_le_bytes())?;
    out.write_all(&16u16.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&data_len.to_le_bytes())?;
    for i in 0..frames.min(available) {
        for channel in &audio.channels {
            let sample = (channel[i].clamp(-1.0, 1.0) * 32767.0) as i16;
            out.write_all(&sample.to_le_bytes())?;
        }
    }
    if frames > available {
        let padding = (frames - available) * usize::from(alignment);
        let zeros = [0u8; 8192];
        for start in (0..padding).step_by(zeros.len()) {
            out.write_all(&zeros[..zeros.len().min(padding - start)])?;
        }
    }
    Ok(())
}

/// Encode well-formed audio as 16-bit PCM. For unvalidated inputs use [`try_wav`].
///
/// # Panics
/// Panics if the sample layout or size cannot be represented by PCM WAV.
pub fn wav(audio: &AudioData) -> Vec<u8> {
    try_wav(audio).expect("invalid PCM WAV input")
}

pub fn try_wav(audio: &AudioData) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    write_wav(&mut out, audio, audio.num_samples())?;
    Ok(out)
}

pub(super) fn wav_file(path: &Path, audio: &AudioData, frames: usize) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    write_wav(&mut out, audio, frames)?;
    out.flush()?;
    Ok(())
}

/// Parses PCM (8/16/24/32-bit int) or IEEE float WAV.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioData> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("not a WAV file");
    }
    let mut pos = 12;
    let mut alignment = 0;
    let (mut fmt, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        let body = &bytes[pos + 8..(pos + 8 + len).min(bytes.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt = u16::from_le_bytes(body[0..2].try_into()?);
            channels = u16::from_le_bytes(body[2..4].try_into()?);
            rate = u32::from_le_bytes(body[4..8].try_into()?);
            alignment = u16::from_le_bytes(body[12..14].try_into()?);
            bits = u16::from_le_bytes(body[14..16].try_into()?);
            if fmt == 0xFFFE {
                // WAVEFORMATEXTENSIBLE carries a full subtype GUID. Only the
                // standard PCM/float family encodes a format tag in its first word.
                const GUID_SUFFIX: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71];
                if body.len() < 40 || body.len() != len {
                    bail!("truncated extensible WAV format");
                }
                let extra = u16::from_le_bytes(body[16..18].try_into()?) as usize;
                let valid = u16::from_le_bytes(body[18..20].try_into()?);
                if extra < 22 || extra + 18 > body.len() || valid > bits || body[26..40] != GUID_SUFFIX {
                    bail!("invalid or unsupported extensible WAV format");
                }
                fmt = u16::from_le_bytes(body[24..26].try_into()?);
            }
        } else if id == b"data" {
            if channels == 0 {
                bail!("WAV data before fmt chunk");
            }
            if rate == 0 || !matches!((fmt, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
                bail!("invalid WAV format {fmt} / {bits} bits at {rate} Hz");
            }
            let bps = (bits / 8) as usize;
            let frame = bps * channels as usize;
            if frame != alignment as usize || body.len() % frame != 0 || (len != u32::MAX as usize && len != body.len()) {
                bail!("truncated or misaligned WAV data");
            }
            let n = body.len() / frame;
            let mut chans = (0..channels).map(|_| Vec::with_capacity(n)).collect::<Vec<_>>();
            for i in 0..n {
                for (c, chan) in chans.iter_mut().enumerate() {
                    let s = &body[i * frame + c * bps..i * frame + (c + 1) * bps];
                    let v = match (fmt, bits) {
                        (3, 32) => f32::from_le_bytes(s.try_into()?),
                        (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                        (1, 16) => i16::from_le_bytes(s.try_into()?) as f32 / 32768.0,
                        (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
                        (1, 32) => i32::from_le_bytes(s.try_into()?) as f32 / 2147483648.0,
                        _ => bail!("unsupported WAV format {fmt} / {bits} bits"),
                    };
                    chan.push(v);
                }
            }
            return Ok(AudioData { sample_rate: rate, channels: chans.into_iter().map(Arc::new).collect() });
        }
        pos += 8 + len + (len & 1);
    }
    bail!("WAV has no data chunk")
}

/// Decodes any audio container: WAV natively, everything else through ffmpeg.
pub fn decode_audio(ffmpeg: &str, temp_dir: &Path, bytes: &[u8]) -> Result<AudioData> {
    if let Ok(a) = decode_wav(bytes) {
        return Ok(a);
    }
    let tmp = TempFiles::new(temp_dir);
    let input = tmp.path("in.bin");
    std::fs::write(&input, bytes)?;
    let out = tmp.path("out.wav");
    run_ffmpeg(ffmpeg, &["-v", "error", "-y", "-i", path_str(&input)?, "-vn", "-acodec", "pcm_f32le", path_str(&out)?], None)?;
    decode_wav(&std::fs::read(&out)?)
}

/// Encodes audio like `SwarmSaveAudioWS`. Returns `(format code, bytes)`.
pub fn encode_audio(ffmpeg: &str, temp_dir: &Path, audio: &AudioData, format: &str) -> Result<(u32, Vec<u8>)> {
    let (ext, code, codec_args): (&str, u32, &[&str]) = match format {
        "wav" => return Ok((9, try_wav(audio)?)),
        "mp3" => ("mp3", 8, &["-c:a", "libmp3lame", "-q:a", "1"]),
        "flac" => ("flac", 10, &["-c:a", "flac"]),
        "ogg" => ("ogg", 11, &["-c:a", "libopus", "-b:a", "128k", "-ar", "48000"]),
        other => bail!("unknown audio format '{other}'"),
    };
    Ok((code, ffmpeg_audio(ffmpeg, temp_dir, audio, ext, codec_args)?))
}

/// Encodes audio to a file of extension `ext` with the given ffmpeg codec arguments.
pub fn ffmpeg_audio(ffmpeg: &str, temp_dir: &Path, audio: &AudioData, ext: &str, codec_args: &[&str]) -> Result<Vec<u8>> {
    let tmp = TempFiles::new(temp_dir);
    let input = tmp.path("in.wav");
    let out = tmp.path(&format!("out.{ext}"));
    wav_file(&input, audio, audio.num_samples())?;
    let mut args = vec!["-v", "error", "-y", "-i", path_str(&input)?];
    args.extend_from_slice(codec_args);
    args.push(path_str(&out)?);
    run_ffmpeg(ffmpeg, &args, None)?;
    Ok(std::fs::read(&out)?)
}
