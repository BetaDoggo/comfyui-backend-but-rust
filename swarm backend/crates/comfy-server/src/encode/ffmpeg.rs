use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use swarm_engine_api::ImageBatch;

use super::media_process;
use super::video::write_frames;

thread_local! {
    static ACTIVE_QUEUE: std::cell::RefCell<std::sync::Weak<crate::queue::PromptQueue>> = Default::default();
}

/// Bind cancellation to this worker for the duration of one graph, including
/// any custom nodes that call the public encoding functions.
pub(crate) fn with_queue<T>(queue: &std::sync::Arc<crate::queue::PromptQueue>, f: impl FnOnce() -> T) -> T {
    struct Restore(std::sync::Weak<crate::queue::PromptQueue>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_QUEUE.set(std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(ACTIVE_QUEUE.replace(std::sync::Arc::downgrade(queue)));
    f()
}

/// Deletes its files on drop.
pub(super) struct TempFiles {
    dir: PathBuf,
    stem: String,
    made: std::cell::RefCell<Vec<PathBuf>>,
}

impl TempFiles {
    pub(super) fn new(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf(), stem: format!("swarm_tmp_{}", uuid::Uuid::new_v4().simple()), made: Default::default() }
    }

    pub(super) fn path(&self, suffix: &str) -> PathBuf {
        let p = self.dir.join(format!("{}_{suffix}", self.stem));
        self.made.borrow_mut().push(p.clone());
        p
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        for p in self.made.borrow().iter() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub(super) fn path_str(p: &Path) -> Result<&str> {
    p.to_str().ok_or_else(|| anyhow!("non-UTF8 temp path"))
}

/// Runs ffmpeg, optionally feeding video frames and returning `(stdout, stderr)`.
pub(super) fn run_ffmpeg(ffmpeg: &str, args: &[&str], stdin: Option<(&ImageBatch, bool)>) -> Result<(Vec<u8>, String)> {
    let writer = stdin.map(|(data, alpha)| move |mut pipe: std::process::ChildStdin| write_frames(&mut pipe, data, alpha));
    let queue = ACTIVE_QUEUE.with_borrow(|q| q.upgrade());
    let out = media_process::run(Command::new(ffmpeg).args(args), writer, || queue.as_ref().is_some_and(|q| q.is_interrupted()))
        .with_context(|| format!("running ffmpeg ('{ffmpeg}')"))?;
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        bail!("ffmpeg failed ({}): {}", out.status, stderr.trim());
    }
    Ok((out.stdout, stderr))
}
