//! Generation order shared by image, video and text commands.
use super::Args;
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};

pub(crate) struct Jobs {
    prompts: Vec<String>,
    count: usize,
    batch: usize,
    seed: u64,
    outputs: usize,
    batches: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Batch<'a> {
    pub prompt: &'a str,
    pub len: usize,
    pub seed: u64,
    /// First output across the entire run. Seeds restart for each prompt.
    pub index: usize,
    number: usize,
}

impl Batch<'_> {
    pub fn seed_at(self, i: usize) -> u64 {
        self.seed.wrapping_add(i as u64)
    }
}

impl Jobs {
    pub fn new(args: &Args) -> Result<Self> {
        let prompts = args.prompts()?;
        ensure!(!prompts.is_empty(), "--prompt-file has no non-empty prompts");
        let (count, batch) = (args.count, args.batch);
        ensure!(count > 0 && batch > 0, "--count and --batch must be positive");
        let outputs = prompts.len().checked_mul(count).context("too many prompts for --count")?;
        let batches = prompts.len() * count.div_ceil(batch);
        Ok(Self { prompts, count, batch, seed: args.seed, outputs, batches })
    }

    /// Generate batches on demand so a large count doesn't allocate a list of jobs.
    pub fn iter(&self) -> impl Iterator<Item = Batch<'_>> {
        self.prompts.iter().enumerate().flat_map(move |(p, prompt)| {
            (0..self.count).step_by(self.batch).map(move |first| Batch {
                prompt,
                len: self.batch.min(self.count - first),
                seed: self.seed.wrapping_add(first as u64),
                index: p * self.count + first,
                number: p * self.count.div_ceil(self.batch) + first / self.batch,
            })
        })
    }

    pub fn output(&self, base: &Path, i: usize) -> PathBuf {
        numbered(base, i, self.outputs, "png")
    }

    /// A diagnostic file describes the entire batch, even when it contains several images.
    pub fn dump(&self, base: &Path, batch: Batch<'_>) -> PathBuf {
        numbered(base, batch.number, self.batches, "safetensors")
    }
}

fn numbered(base: &Path, i: usize, count: usize, default_ext: &str) -> PathBuf {
    if count == 1 {
        return base.to_path_buf();
    }
    let mut name = base.file_stem().unwrap_or_default().to_owned();
    name.push(format!("_{i}."));
    name.push(base.extension().unwrap_or_else(|| default_ext.as_ref()));
    base.with_file_name(name)
}
