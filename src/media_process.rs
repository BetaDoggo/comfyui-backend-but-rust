//! Supervise FFmpeg and FFprobe while draining both output pipes. The caller
//! polls for interruption on the worker thread, even during a blocked write.
use std::io::{self, Read};
use std::process::{ChildStdin, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn collect(reader: impl Read, limit: u64) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    reader.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(io::Error::other(format!("media process output exceeds {limit} bytes")));
    }
    Ok(data)
}

#[allow(dead_code)] // Only the CLI uses the non-interruptible convenience wrapper.
pub fn capture(command: &mut Command) -> io::Result<Output> {
    run(command, None::<fn(ChildStdin) -> io::Result<()>>, || false)
}

pub fn run(
    command: &mut Command,
    writer: Option<impl FnOnce(ChildStdin) -> io::Result<()> + Send>,
    cancelled: impl Fn() -> bool,
) -> io::Result<Output> {
    run_with_reader(command, writer, cancelled, |stdout| collect(stdout, 4 << 30))
}

pub fn run_with_reader(
    command: &mut Command,
    writer: Option<impl FnOnce(ChildStdin) -> io::Result<()> + Send>,
    cancelled: impl Fn() -> bool,
    read: impl FnOnce(std::process::ChildStdout) -> io::Result<Vec<u8>> + Send,
) -> io::Result<Output> {
    let seconds = std::env::var("COMFY_FFMPEG_TIMEOUT_SECS").ok()
        .and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or(1800);
    let mut child = command.stdin(if writer.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let start = Instant::now();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    std::thread::scope(|scope| {
        let out = scope.spawn(move || read(stdout));
        let err = scope.spawn(move || collect(stderr, 16 << 20));
        let input = writer.map(|write| {
            let pipe = child.stdin.take().unwrap();
            scope.spawn(move || write(pipe))
        });
        let status = loop {
            let failure = match child.try_wait() {
                Ok(Some(status)) => break status,
                Err(e) => e,
                Ok(None) if cancelled() => io::Error::new(io::ErrorKind::Interrupted, "media operation interrupted"),
                Ok(None) if start.elapsed() >= Duration::from_secs(seconds) =>
                    io::Error::new(io::ErrorKind::TimedOut, format!("media operation exceeded {seconds}s")),
                Ok(None) => {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
            };
            let _ = child.kill();
            let _ = child.wait();
            return Err(failure);
        };
        let panic = |_| io::Error::other("media pipe worker panicked");
        let stdout = out.join().map_err(panic)??;
        let stderr = err.join().map_err(panic)??;
        if let Some(handle) = input {
            let written = handle.join().map_err(panic)?;
            if status.success() {
                written?;
            }
        }
        Ok(Output { status, stdout, stderr })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_excess_output() {
        assert_eq!(collect(&b"abc"[..], 3).unwrap(), b"abc");
        assert!(collect(&b"abcd"[..], 3).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn interruption_reaps_child_with_open_pipes() {
        let start = Instant::now();
        let err = run(Command::new("sleep").arg("30"), None::<fn(ChildStdin) -> io::Result<()>>, || true).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
