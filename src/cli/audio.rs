//! H3 uses the first two source channels without mixing in surround channels.
use std::io::{self, Read};
use std::path::Path;
use std::process::{ChildStdin, Command};

use anyhow::{ensure, Context, Result};
use super::media_process;

pub(crate) fn read_channels(path: &Path) -> Result<(u32, Vec<Vec<f32>>)> {
    let probe = media_process::capture(Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0"])
        .arg(path))
        .context("running ffprobe")?;
    ensure!(probe.status.success(), "ffprobe failed on {}: {}", path.display(), String::from_utf8_lossy(&probe.stderr).trim());
    let found = String::from_utf8_lossy(&probe.stdout);
    let (rate, channels) = found.trim().split_once(',').with_context(|| format!("{}: no sound", path.display()))?;
    let (rate, channels): (u32, usize) = (rate.trim().parse()?, channels.trim().parse()?);
    ensure!(rate > 0 && channels > 0, "invalid audio stream in {}", path.display());
    let mut split = Vec::new();
    let result = media_process::run_with_reader(
        Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-xerror", "-i"]).arg(path)
            .args(["-map", "0:a:0", "-f", "f32le", "pipe:1"]),
        None::<fn(ChildStdin) -> io::Result<()>>,
        || false,
        |pipe| {
            split = decode(pipe, channels, 4 << 30)?;
            Ok(Vec::new())
        },
    ).with_context(|| format!("decoding audio from {}", path.display()))?;
    ensure!(result.status.success(), "ffmpeg failed on {}: {}", path.display(), String::from_utf8_lossy(&result.stderr).trim());
    ensure!(!split[0].is_empty(), "no decoded audio from {}", path.display());
    Ok((rate, split))
}

// Pipe reads can split an f32 or a frame. Carry up to three bytes and the
// current channel into the next read, keeping memory independent of channel count.
fn decode(mut pipe: impl Read, channels: usize, limit: u64) -> io::Result<Vec<Vec<f32>>> {
    let mut output = vec![Vec::new(); channels.min(2)];
    let mut bytes = [0u8; 32768];
    let (mut carry, mut channel, mut total) = (0, 0, 0u64);
    loop {
        let n = match pipe.read(&mut bytes[carry..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > limit {
            return Err(io::Error::other(format!("decoded audio exceeds {limit} bytes")));
        }
        let end = carry + n;
        for sample in bytes[..end].chunks_exact(4) {
            if let Some(out) = output.get_mut(channel) {
                out.push(f32::from_le_bytes(sample.try_into().unwrap()));
            }
            channel += 1;
            if channel == channels {
                channel = 0;
            }
        }
        carry = end % 4;
        bytes.copy_within(end - carry..end, 0);
    }
    if carry != 0 || channel != 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "incomplete audio frame"));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_reads_keep_channel_order_and_enforce_limits() {
        let bytes: Vec<_> = (0..12).flat_map(|i| (i as f32).to_le_bytes()).collect();
        for split in 0..bytes.len() {
            let input = bytes[..split].chain(&bytes[split..]);
            assert_eq!(decode(input, 3, 48).unwrap(), [vec![0., 3., 6., 9.], vec![1., 4., 7., 10.]]);
        }
        assert_eq!(decode(&bytes[..8], 1, 8).unwrap(), [vec![0., 1.]]);
        assert!(decode(&bytes[..], 2, 47).is_err());
        assert!(decode(&bytes[..47], 2, 48).is_err());
        assert!(decode(&bytes[..44], 2, 48).is_err());
    }

    #[test]
    #[ignore = "requires ffmpeg and ffprobe"]
    fn reference_audio_round_trip() {
        let path = std::env::temp_dir().join(format!("h3-audio-{}.wav", std::process::id()));
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i", "aevalsrc=0.25|-0.5:s=32000:d=0.01", "-c:a", "pcm_f32le"])
            .arg(&path).status().unwrap();
        assert!(status.success());
        let result = read_channels(&path);
        std::fs::remove_file(path).unwrap();
        let (rate, samples) = result.unwrap();
        assert_eq!(rate, 32000);
        assert_eq!(samples, [vec![0.25; 320], vec![-0.5; 320]]);
    }
}
