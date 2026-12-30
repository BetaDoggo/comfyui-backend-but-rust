//! Supervise FFmpeg and FFprobe while draining both output pipes. The caller
//! polls for interruption on the worker thread, even during a blocked write.
use std::io::{self, Read};
use std::process::{ChildStdin, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

// A failed reader can leave an encoder waiting for input or ignoring a
// closed pipe. Signal the supervisor before it waits for the process to exit.
fn pipe_worker<T>(failed: &AtomicBool, work: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(io::Error::other("media pipe worker panicked")));
    if result.is_err() {
        failed.store(true, Ordering::Relaxed);
    }
    result
}

// Keep this guard inside the thread scope so early returns close the pipes
// before the scope tries to join any blocked workers.
struct Running(std::process::Child);

impl Drop for Running {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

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
    let failed = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut child = Running(child);
        let failed = &failed;
        let out = std::thread::Builder::new().spawn_scoped(scope, move || pipe_worker(failed, || read(stdout)))?;
        let err = std::thread::Builder::new().spawn_scoped(scope, move || pipe_worker(failed, || collect(stderr, 16 << 20)))?;
        let input = if let Some(write) = writer {
            let pipe = child.0.stdin.take().unwrap();
            Some(std::thread::Builder::new().spawn_scoped(scope, move || pipe_worker(failed, || write(pipe)))?)
        } else {
            None
        };
        let status = loop {
            if let Some(status) = child.0.try_wait()? {
                break Some(status);
            }
            if cancelled() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "media operation interrupted"));
            }
            if failed.load(Ordering::Relaxed) {
                break None;
            }
            if start.elapsed() >= Duration::from_secs(seconds) {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("media operation exceeded {seconds}s")));
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        drop(child);
        let panic = |_| io::Error::other("media pipe worker panicked");
        let stdout = out.join().map_err(panic)??;
        let stderr = err.join().map_err(panic)??;
        if let Some(handle) = input {
            let written = handle.join().map_err(panic)?;
            // An encoder that already exited unsuccessfully can close stdin
            // early. Preserve its own exit status and stderr in this case.
            if status.is_none_or(|s| s.success()) {
                written?;
            }
        }
        let status = status.ok_or_else(|| io::Error::other("media pipe failed"))?;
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
    fn failed_pipes_stop_a_child_that_keeps_running() {
        let start = Instant::now();
        let timeout = || start.elapsed() > Duration::from_secs(3);
        let err = run_with_reader(Command::new("sleep").arg("30"), None::<fn(ChildStdin) -> io::Result<()>>, timeout,
            |_| Err(io::Error::other("decoder failed"))).unwrap_err();
        assert_eq!(err.to_string(), "decoder failed");
        let err = run(Command::new("sleep").arg("30"), Some(|_| Err(io::Error::other("encoder failed"))), timeout).unwrap_err();
        assert_eq!(err.to_string(), "encoder failed");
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
