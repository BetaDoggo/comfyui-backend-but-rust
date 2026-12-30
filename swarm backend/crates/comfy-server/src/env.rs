use std::path::{Path, PathBuf};

use crate::config::Config;
use crate::models::ModelPaths;

/// Filesystem / tool configuration shared by nodes and HTTP routes.
#[derive(Clone, Debug)]
pub struct ServerEnv {
    pub models: ModelPaths,
    pub output_dir: PathBuf,
    pub input_dir: PathBuf,
    pub temp_dir: PathBuf,
    pub ffmpeg: String,
    pub frame_limit: FrameLimit,
    /// See `Config::advertise_todo_nodes`.
    pub advertise_todo_nodes: bool,
    /// From `EngineInfo::attention_backends` (filled in by `build`).
    pub attention_backends: Vec<String>,
}

impl ServerEnv {
    pub fn for_schema(&self) -> Self {
        Self { models: self.models.for_schema(), ..self.clone() }
    }

    pub fn snapshot(&self) -> Self {
        Self { models: self.models.snapshot(), ..self.clone() }
    }

    pub fn from_config(cfg: &Config) -> std::io::Result<Self> {
        let frame_limit = FrameLimit::new(cfg.max_frame_batch_mib)?;
        for d in [&cfg.output_dir, &cfg.input_dir, &cfg.temp_dir] {
            std::fs::create_dir_all(d)?;
        }
        Ok(Self {
            models: ModelPaths::with_configs(cfg.models_roots.clone(), &cfg.extra_model_paths)?,
            output_dir: cfg.output_dir.clone(),
            input_dir: cfg.input_dir.clone(),
            temp_dir: cfg.temp_dir.clone(),
            ffmpeg: cfg.ffmpeg.clone(),
            frame_limit,
            advertise_todo_nodes: cfg.advertise_todo_nodes,
            attention_backends: Vec::new(),
        })
    }

    /// The directory for a `/view` / upload `type` (`output`, `input`, `temp`).
    pub fn dir_for_type(&self, ty: &str) -> Option<&Path> {
        match ty {
            "output" => Some(&self.output_dir),
            "input" => Some(&self.input_dir),
            "temp" => Some(&self.temp_dir),
            _ => None,
        }
    }

    /// Joins `dir/subfolder/filename`, refusing anything that escapes `dir`.
    pub fn safe_join(dir: &Path, subfolder: &str, filename: &str) -> Option<PathBuf> {
        let mut p = dir.to_path_buf();
        for part in subfolder.split(['/', '\\']).chain(filename.split(['/', '\\'])) {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." || part.contains(':') {
                return None;
            }
            p.push(part);
        }
        if p == dir {
            return None;
        }
        Some(p)
    }
}

/// Bound the size of one expanded frame buffer before allocating it.
#[derive(Clone, Copy, Debug)]
pub struct FrameLimit(usize);

impl FrameLimit {
    pub fn new(mib: usize) -> std::io::Result<Self> {
        mib.checked_mul(1 << 20).filter(|&b| b > 0 && b <= isize::MAX as usize).map(Self)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("--max-frame-batch-mib must be between 1 and {}", isize::MAX >> 20)))
    }

    pub fn elements<T>(&self, shape: [usize; 4]) -> Result<usize, String> {
        let count = shape.into_iter().try_fold(1usize, usize::checked_mul);
        count.filter(|&n| n.checked_mul(size_of::<T>()).is_some_and(|bytes| bytes <= self.0)).ok_or_else(|| {
            format!("frame batch {shape:?} exceeds --max-frame-batch-mib {}", self.0 >> 20)
        })
    }
}
