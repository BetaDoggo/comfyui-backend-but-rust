//! SnapRef Moss ([SnapRef-Moss-PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1), and
//! [v4](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4)): one to four pictures of a character, of an art style or of
//! both, read by MOSS Image as the `SnapRef Moss` ComfyUI nodes do it (wiring "TA", node 4.1). A v4 file holds a style
//! arm, the character base inside it and a group branch ([`Branch`]); [`readings`] settles which read takes which
//! picture, as the node's `_apply` does.
//!
//! Each picture is shrunk to at most 0.5 megapixels and encoded alone at t = 0 through MOSS Image's blocks, with the
//! adapter's reading-side LoRA on q, k, v, o, ffn_up_gate and ffn_down and its role vector added to the time
//! embedding. Every block's keys (at f = 0 on the RoPE's f axis) and values are kept for the picture's foreground
//! tokens. While an image is sampled, each block's image queries, with the drawing-side LoRA on q, run one more
//! softmax over those keys alone (turned to the f of the image, its text length); the result times a learned gain per
//! block and head (`lam`, times Strength) is added to the block's own attention output before the output projection,
//! and the drawing-side LoRA on o adds its term of the result. Only the positive reads, unless Fidelity is below 1:
//! then the negative reads too, its result times 1 - Fidelity. Picture weights are a log bias per picture's keys in
//! that softmax. Everything else is the base model.

use crate::cuda::{DevBuf, PinnedBuf, Stream};
use crate::ffi::{off, PM};
use crate::st::{Dt, SafeTensors};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Pictures one node reads.
pub const MAX_REFERENCES: usize = 4;
/// Largest reference, pixels: 0.5 MP, 2,048 tokens.
pub const REF_MAX_PIXELS: usize = 524_288;
/// Pixels per latent token side.
pub const TOKEN: usize = 16;
/// A token is foreground when the mean of its 16 x 16 mask block is at least this.
pub const MASK_THRESHOLD: f64 = 0.5;
/// An alpha channel whose least value is at least this counts as no transparency.
pub const OPAQUE_FROM: u8 = 250;
/// Adapter formats the node reads.
const FORMATS: [&str; 2] = ["snapref-moss-train/1", "snapref-moss/1"];
/// The reading side's projections, then the drawing side's.
pub const READ_TARGETS: [&str; 6] = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"];
pub const DRAW_TARGETS: [&str; 2] = ["q", "o"];

/// Which side of the adapter a LoRA belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Side {
    /// On while a reference is encoded.
    Read,
    /// The image's queries and output projection in a read.
    Draw,
}

/// One LoRA matrix pair in the adapter's buffer: delta(x) = scale * B(A(x)), A [rank][input], B [output][rank].
#[derive(Clone, Copy, Debug)]
pub struct Delta {
    pub a: usize,
    pub b: usize,
    pub rank: usize,
    pub input: usize,
    pub output: usize,
    pub scale: f32,
}

/// The adapter's matrices on the device, bf16 as the node computes with them.
pub struct Adapter {
    pub path: PathBuf,
    pub branch: Branch,
    pub layers: usize,
    pub heads: usize,
    pub dim: usize,
    buf: DevBuf,
    deltas: HashMap<(Side, usize, &'static str), Delta>,
    /// [layers][heads], float32 as stored
    pub lam: Vec<f32>,
    /// bf16 [dim] added to the reference's time embedding; zeros when the file has none
    role: DevBuf,
    pub max_rank: usize,
    /// Streamed, as the node does when ComfyUI streams the model: every matrix stays in page-locked host memory and
    /// `buf` holds one block's share, copied up by [`Self::stage`] before a block runs. [`Delta`] offsets are then
    /// from that share.
    pub streamed: bool,
    host: Option<PinnedBuf>,
    /// Where each block's matrices start in the host memory, and the largest block's size.
    block_at: Vec<usize>,
}

/// The adapter description in the file's `snapref` metadata entry.
fn description(path: &Path) -> Result<serde_json::Value> {
    let meta = crate::snapref::metadata(path)?;
    let text = meta.get("snapref").and_then(|v| v.as_str())
        .with_context(|| format!("{}: no SnapRef description in the file: this is not a SnapRef Moss adapter", path.display()))?;
    let d: serde_json::Value = serde_json::from_str(text).with_context(|| format!("{}: the SnapRef description isn't JSON", path.display()))?;
    let name = path.display();
    match d.get("format").and_then(|v| v.as_str()) {
        Some("anima_ref_kv/1") => bail!("{name} is a SnapRef adapter for Anima. SnapRef Moss needs a SnapRef Moss adapter."),
        Some(f) if FORMATS.contains(&f) => {}
        f => bail!("{name} is not a SnapRef Moss adapter (format {f:?}; this engine reads {})", FORMATS.join(", ")),
    }
    if d.get("wiring").and_then(|v| v.as_str()) != Some("TA") {
        bail!("{name} uses the wiring {:?}; only TA adapters are read", d.get("wiring"));
    }
    for key in ["layers", "rank", "alpha", "dim", "heads"] {
        if d.get(key).is_none() {
            bail!("{name}: the description has no '{key}'");
        }
    }
    Ok(d)
}

/// True if `path` holds a SnapRef Moss adapter (by its description, without reading a tensor).
pub fn is_adapter(path: &Path) -> bool {
    description(path).is_ok()
}

/// One reader's weights in an adapter file. A v4 file ([SnapRef-Moss-v4](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4))
/// holds three: its matrices, rank 128, end in a style branch and are the style read's; the character base they were
/// trained from is their first `character_rank` (64) ranks; and a group branch of its own (`multi.*`) reads several
/// different people.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Branch {
    /// The file's own matrices and gain: all of PRE1, or v4's style arm.
    Whole,
    /// The character base inside a v4 file: the first `character_rank` ranks of its matrices, and `character.lam`.
    Character,
    /// v4's group branch for separate characters (`multi.*`, its own description under `multi`).
    Multi,
}

/// What an adapter file holds, from its description alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Contents {
    /// A v4 file (`arm` v4_style with the base it names): its whole matrices are the style read's.
    pub style: bool,
    /// A character base inside a style file.
    pub character: bool,
    /// A group branch for separate characters.
    pub multi: bool,
}

/// What `path` holds: the node's `_style_file` and the branches its `Adapter` looks for.
pub fn contents(path: &Path) -> Result<Contents> {
    let d = description(path)?;
    let base = || d.get("branch").and_then(|b| b.get("base_sha256")).and_then(|s| s.as_str()).is_some_and(|s| !s.is_empty());
    Ok(Contents {
        style: d.get("arm").and_then(|a| a.as_str()) == Some("v4_style") && base(),
        character: d.get("character_rank").and_then(|r| r.as_f64()).is_some_and(|r| r > 0.0),
        multi: d.get("multi").is_some_and(|m| m.is_object()),
    })
}

/// The node's `Adapter.__init__` for one branch: its description (the file's own; the group branch's under `multi`;
/// or the file's with the character ranks kept), the reading and drawing key prefixes, the gain's and the role's keys,
/// and for [`Branch::Character`] the ranks kept.
type Selection = (serde_json::Value, &'static str, &'static str, &'static str, &'static str, Option<usize>);

fn selection(whole: &serde_json::Value, branch: Branch, path: &Path) -> Result<Selection> {
    let num = |k: &str| whole.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    Ok(match branch {
        Branch::Whole => (whole.clone(), "read", "draw", "lam", "role", None),
        Branch::Multi => (
            whole.get("multi").with_context(|| format!("{}: no separate-character branch (multi); this is not a SnapRef Moss v4 file", path.display()))?.clone(),
            "multi.read", "multi.draw", "multi.lam", "multi.role", None),
        Branch::Character => {
            // the node's embedded character: the first character_rank ranks, at scale 1 as the whole file's are
            let (rank, kept) = (num("rank"), num("character_rank"));
            if !(0.0..rank).contains(&kept) || num("alpha") / rank != 1.0 {
                bail!("{}: invalid embedded character weights", path.display());
            }
            (whole.clone(), "read", "draw", "character.lam", "role", Some(kept as usize))
        }
    })
}

impl Adapter {
    /// The matrices' size in bytes as the node holds them (bf16), from the file's header alone.
    pub fn bytes(path: &Path, branch: Branch) -> Result<usize> {
        let whole = description(path)?;
        let (d, rp, dp, _, _, cut) = selection(&whole, branch, path)?;
        let file = SafeTensors::open(path)?;
        let kept = cut.map_or(1.0, |n| n as f64 / d.get("rank").and_then(|r| r.as_f64()).unwrap_or(1.0));
        Ok(file.tensors.iter().filter(|(k, _)| k.starts_with(rp) || k.starts_with(dp))
            .map(|(k, t)| if k.ends_with(".B") { t.numel() * 2 } else { ((t.numel() * 2) as f64 * kept) as usize }).sum())
    }

    /// Read an adapter's `branch` for a model of `layers` blocks, `heads` heads and width `dim`. Streamed, its
    /// matrices stay on the host and one block's share is on the device at a time.
    pub fn load(path: &Path, branch: Branch, layers: usize, heads: usize, dim: usize, stream: bool, st: &Stream) -> Result<Self> {
        let whole = description(path)?;
        let num = |d: &serde_json::Value, k: &str| d.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let (d, rp, dp, lam, role, cut) = selection(&whole, branch, path)?;
        if !matches!(d.get("ref_rope_step").and_then(|s| s.as_i64()), None | Some(0)) {
            bail!("{}: a reference RoPE step of {:?}, which this engine doesn't read", path.display(), d["ref_rope_step"]);
        }
        let (fl, fh, fd) = (num(&d, "layers") as usize, num(&d, "heads") as usize, num(&d, "dim") as usize);
        let mut problems = Vec::new();
        if fl != layers {
            problems.push(format!("{fl} layers (the model has {layers})"));
        }
        if fh != heads {
            problems.push(format!("{fh} heads (the model has {heads})"));
        }
        if fd != dim {
            problems.push(format!("width {fd} (the model has {dim})"));
        }
        if !problems.is_empty() {
            bail!("SnapRef Moss: {} was trained for a model with {}. Use it with the MOSS Image model it was made for.", path.display(),
                problems.join(", "));
        }
        let scale = if cut.is_some() { 1.0 } else { (num(&d, "alpha") / num(&d, "rank")) as f32 };
        let file = SafeTensors::open(path)?;
        let mut host: Vec<u8> = Vec::new();
        let mut deltas = HashMap::new();
        let mut max_rank = 0;
        // the first `cut` ranks of a matrix already rounded to bf16, as the node slices the stored tensors
        let keep = cut;
        let cut_to = move |v: Vec<f32>, cols: usize, by_rows: bool| -> Vec<f32> {
            match (keep, by_rows) {
                (Some(n), true) => v[..n * cols].to_vec(),
                (Some(n), false) => v.chunks_exact(cols).flat_map(|r| r[..n].iter().copied()).collect(),
                _ => v,
            }
        };
        let mut block_at = Vec::with_capacity(layers + 1);
        // a block at a time, so a streamed adapter copies up one contiguous share before each block
        for i in 0..layers {
            block_at.push(host.len());
            for (side, prefix, targets) in [(Side::Read, rp, &READ_TARGETS[..]), (Side::Draw, dp, &DRAW_TARGETS[..])] {
                for &t in targets {
                    let key = |ab: &str| format!("{prefix}.layers.{i}.{t}.{ab}");
                    if !file.has(&key("A")) || !file.has(&key("B")) {
                        bail!("{}: {} missing; the file is damaged or incomplete", path.display(), key("A"));
                    }
                    let (a, rank, input) = crate::snapref::matrix(&file, &key("A")).map(|(v, r, c)| (cut_to(v, c, true), r, c))?;
                    let (b, output, rank_b) = crate::snapref::matrix(&file, &key("B")).map(|(v, r, c)| (cut_to(v, c, false), r, c))?;
                    let (rank, rank_b) = (cut.unwrap_or(rank), cut.unwrap_or(rank_b));
                    if rank_b != rank {
                        bail!("{}: {} is {output}x{rank_b}, its A has rank {rank}", path.display(), key("B"));
                    }
                    let at = host.len();
                    host.extend(a.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
                    let bt = host.len();
                    host.extend(b.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
                    max_rank = max_rank.max(rank);
                    deltas.insert((side, i, t), Delta { a: at, b: bt, rank, input, output, scale });
                }
            }
        }
        block_at.push(host.len());
        let block_bytes = block_at.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        if let Some(q) = deltas.get(&(Side::Read, 0, "q")) {
            if q.input != dim {
                bail!("{}: matrices of width {}, the description says {dim}", path.display(), q.input);
            }
        }
        let lam_info = file.info(lam).with_context(|| format!("{}: no {lam}", path.display()))?;
        if lam_info.shape != [layers, heads] {
            bail!("{}: {lam} is {:?}, expected [{layers}, {heads}]", path.display(), lam_info.shape);
        }
        let lam = file.f32_vec(lam, false)?;
        let role = if file.has(role) {
            let r = file.f32_vec(role, false)?;
            if r.len() != dim {
                bail!("{}: role has {} values, expected {dim}", path.display(), r.len());
            }
            r
        } else {
            vec![0.0; dim]
        };
        // streamed: one block's share, filled by `stage` before any block reads it
        let (buf, host) = if stream {
            (DevBuf::alloc(block_bytes.max(2))?, Some(pin(host)?))
        } else {
            let buf = DevBuf::alloc(host.len().max(2))?;
            buf.upload(0, &host, st)?;
            (buf, None)
        };
        let role_d = DevBuf::alloc(dim * 2)?;
        role_d.upload(0, &crate::st::bf16_bytes(&role), st)?;
        st.sync()?;
        let stored: Vec<Dt> = file.tensors.values().map(|t| t.dtype).collect();
        eprintln!("SnapRef Moss adapter ({branch:?}): {} layers, rank {max_rank}, {}", layers, if stored.contains(&Dt::F8) { "FP8 file, read as bf16" } else { "bf16" });
        Ok(Adapter { path: path.to_path_buf(), branch, layers, heads, dim, buf, deltas, lam, role: role_d, max_rank, streamed: stream, host, block_at })
    }

    /// The LoRA of `side` on projection `target` of block `layer`. Streamed, its offsets are from the block's share
    /// that [`Self::stage`] put on the device: call that first.
    pub fn delta(&self, side: Side, layer: usize, target: &str) -> Option<Delta> {
        let t = READ_TARGETS.iter().chain(&DRAW_TARGETS).find(|x| **x == target)?;
        self.deltas.get(&(side, layer, *t)).map(|d| if self.streamed { Delta { a: d.a - self.block_at[layer], b: d.b - self.block_at[layer], ..*d } } else { *d })
    }

    /// Streamed: copy block `layer`'s matrices up, in order on `st`. Nothing otherwise.
    pub fn stage(&self, layer: usize, st: &Stream) -> Result<()> {
        if self.streamed {
            let (from, to) = (self.block_at[layer], self.block_at[layer + 1]);
            self.buf.upload_pinned(0, self.host.as_ref().unwrap(), from, to - from, st)?;
        }
        Ok(())
    }

    /// VRAM the adapter holds.
    pub fn vram_bytes(&self) -> usize {
        self.buf.size() + self.role.size()
    }

    pub fn at(&self, offset: usize) -> PM {
        off(self.buf.ptr(), offset)
    }

    /// bf16 [dim]
    pub fn role(&self) -> PM {
        self.role.ptr()
    }

    /// The read's gain of every block and head at `strength`: lam * strength in float32, rounded to bf16 as the node
    /// casts it to the activations' dtype; float32 [layers][heads].
    pub fn gains(&self, strength: f32) -> Vec<f32> {
        self.lam.iter().map(|l| bf16::from_f32(if strength == 1.0 { *l } else { l * strength }).to_f32()).collect()
    }
}

/// Every block's reference keys (at f = 0) and values: bf16 [blocks][rows][k | v], the references' kept tokens one
/// after another.
pub struct RefKv {
    /// Resident: every block's, [blocks][rows][k | v]. Streamed: one block's, which [`Self::stage`] fills.
    pub kv: DevBuf,
    /// Streamed: every block's, in page-locked host memory.
    host: Option<PinnedBuf>,
    pub blocks: usize,
    pub rows: usize,
    pub sizes: Vec<usize>,
    pub row_bytes: usize,
}

impl RefKv {
    /// `streamed`, as the node does when ComfyUI streams the model: the keys and values stay on the host and each
    /// block's share is copied up when the block runs.
    pub fn alloc(blocks: usize, sizes: Vec<usize>, row_bytes: usize, streamed: bool) -> Result<Self> {
        let (rows, stride, total) = crate::snapref::kv_layout(blocks, &sizes, row_bytes)?;
        let host = if streamed { Some(PinnedBuf::alloc(total.max(2))?) } else { None };
        let device_bytes = if streamed { stride } else { total };
        let kv = DevBuf::alloc(device_bytes.max(2))?;
        Ok(RefKv { kv, host, blocks, rows, sizes, row_bytes })
    }

    /// Where block `b`'s keys and values are written and read on the device: the whole cache's block, or the one
    /// block's share once [`Self::stage`] has filled it.
    pub fn block(&self, b: usize) -> PM {
        assert!(b < self.blocks);
        if self.host.is_some() { self.kv.ptr() } else { self.kv.at(b * self.rows * self.row_bytes) }
    }

    fn stride(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// Streamed: rows `row0`.. of block `b`'s share have just been written on `st`; keep them on the host, the one
    /// place that holds every block. The share's other rows belong to other pictures, encoded before or after.
    pub fn keep(&self, b: usize, row0: usize, rows: usize, st: &Stream) -> Result<()> {
        anyhow::ensure!(b < self.blocks && row0 <= self.rows && rows <= self.rows - row0, "invalid SnapRef block or rows");
        if let Some(h) = &self.host {
            let at = row0 * self.row_bytes;
            self.kv.download_pinned(at, h, b * self.stride() + at, rows * self.row_bytes, st)?;
        }
        Ok(())
    }

    /// Streamed: copy block `b`'s keys and values up, in order on `st`.
    pub fn stage(&self, b: usize, st: &Stream) -> Result<()> {
        anyhow::ensure!(b < self.blocks, "invalid SnapRef block");
        if let Some(h) = &self.host {
            self.kv.upload_pinned(0, h, b * self.stride(), self.stride(), st)?;
        }
        Ok(())
    }

    /// Block `b`'s keys and values as stored, for the dumps.
    pub fn read_block(&self, b: usize, dst: &mut [u8], st: &Stream) -> Result<()> {
        anyhow::ensure!(b < self.blocks && dst.len() == self.stride(), "invalid SnapRef dump block or length");
        let offset = b * self.stride();
        match &self.host {
            Some(h) => h.copy_to(offset, dst),
            None => self.kv.download(offset, dst, st),
        }
    }

    pub fn start(&self, i: usize) -> usize {
        self.sizes[..i].iter().sum()
    }
}

/// Bytes in page-locked host memory, the DMA source of a streamed adapter or reference cache.
fn pin(bytes: Vec<u8>) -> Result<PinnedBuf> {
    let mut h = PinnedBuf::alloc(bytes.len().max(1))?;
    h.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    Ok(h)
}

/// The read's picture weights as groups of adjacent references of equal weight: (first row, rows, natural log bias).
/// One group with bias 0 when every weight is the same, as the node then reads with no bias.
pub fn groups(sizes: &[usize], weights: &[f32]) -> Vec<(usize, usize, f32)> {
    let same = weights.windows(2).all(|w| w[0] == w[1]);
    let mut out: Vec<(usize, usize, f32)> = Vec::new();
    let mut at = 0;
    for (&n, &w) in sizes.iter().zip(weights) {
        let bias = if same { 0.0 } else { w.ln() };
        match out.last_mut() {
            Some(g) if g.2 == bias && g.0 + g.1 == at => g.1 += n,
            _ if n > 0 => out.push((at, n, bias)),
            _ => {}
        }
        at += n;
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// v4's modes (nodes.py's `_apply`)

/// The node's modes, and its default `mix_roles` on the Advanced node.
pub const MODES: [&str; 5] = ["Auto", "Character", "Style", "Character & Style", "Mix"];
pub const DEFAULT_ROLES: &str = "char,style,char,char";

/// One read: the pictures it takes, each with its weight, and its gain (Strength already in it).
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// (slot from 1, weight), in slot order.
    pub pictures: Vec<(usize, f32)>,
    /// lam's factor: Strength, the read's branch strength and its pictures' largest weight.
    pub strength: f32,
}

/// The node's `_branch_strengths`: the character's and the style's factor in `mode`.
fn branch_strengths(mode: &str, chars: bool, styles: bool, style_share: Option<f64>, character: Option<f64>, style: Option<f64>) -> Result<(f64, f64)> {
    if mode != "Character & Style" && mode != "Mix" {
        return Ok((chars as u64 as f64, styles as u64 as f64));
    }
    // graphs without the appended inputs predate the independent controls
    let share = style_share.unwrap_or(if character.is_none() && style.is_none() { 0.5 } else { -1.0 });
    if !(-1.0..=1.0).contains(&share) {
        bail!("SnapRef Moss: style_share must be between -1 and 1");
    }
    if share >= 0.0 {
        let both = chars && styles;
        return Ok((if both { 1.0 - share } else { chars as u64 as f64 }, if both { share } else { styles as u64 as f64 }));
    }
    let (c, s) = (character.unwrap_or(1.0), style.unwrap_or(1.0));
    if !(0.0..=2.0).contains(&c) || !(0.0..=2.0).contains(&s) {
        bail!("SnapRef Moss: character and style strengths must be between 0 and 2");
    }
    Ok((if chars { c } else { 0.0 }, if styles { s } else { 0.0 }))
}

/// Which reads the node makes (`_apply`): the character's and the style's, either left out when its factor is 0 or it
/// has no picture, and the branch the character read uses. `pictures` are those of weight above 0 as (slot from 1,
/// weight); `style_file` and `multi` say what the adapter holds. The style read takes every key of its pictures, the
/// character read their foreground.
#[allow(clippy::too_many_arguments)]
pub fn readings(mode: &str, style_share: Option<f64>, mix_roles: Option<&str>, multi_character: bool, character_strength: Option<f64>,
    style_strength: Option<f64>, strength: f64, pictures: &[(usize, f64)], style_file: bool, multi: bool)
    -> Result<(Option<Reading>, Option<Reading>, Branch)> {
    // old workflows may have stored the upload button in this slot
    let mode = if mode == "image" { "Auto" } else { mode };
    if !MODES.contains(&mode) {
        bail!("SnapRef Moss: unknown mode {mode:?}");
    }
    let mode = match mode {
        "Auto" if style_file => "Style",
        "Auto" => "Character",
        m => m,
    };
    // `_roles`: Mix's per-slot roles, the others one role everywhere
    let parts: Vec<&str> = mix_roles.unwrap_or("").split(',').map(|s| s.trim()).collect();
    let roles: Vec<&str> = if mode == "Mix" {
        (0..8).map(|i| match parts.get(i) {
            Some(r) if ["cs", "char", "style"].contains(r) => *r,
            _ if i == 0 => "char",
            _ => "style",
        }).collect()
    } else {
        vec![match mode { "Character & Style" => "cs", "Style" => "style", _ => "char" }; 8]
    };
    let chars: Vec<(usize, f64)> = pictures.iter().filter(|(i, _)| roles[i - 1] != "style").copied().collect();
    let styles: Vec<(usize, f64)> = pictures.iter().filter(|(i, _)| roles[i - 1] != "char").copied().collect();
    let (char_gain, style_gain) = branch_strengths(mode, !chars.is_empty(), !styles.is_empty(), style_share, character_strength, style_strength)?;
    if char_gain == 0.0 && style_gain == 0.0 {
        return Ok((None, None, Branch::Whole));
    }
    if style_gain > 0.0 && !style_file {
        bail!("SnapRef Moss: this mode needs a style adapter. Select SnapRef Moss v4.");
    }
    // with roles given (the Advanced node always sends its default), the pictures' largest weight scales the read
    let scaled = mix_roles.is_some_and(|r| !r.is_empty() && r != "image");
    let reading = |ps: &[(usize, f64)], gain: f64| Reading {
        pictures: ps.iter().map(|(i, w)| (*i, *w as f32)).collect(),
        strength: ((strength as f64) * gain * if scaled { ps.iter().map(|p| p.1).fold(0.0, f64::max) } else { 1.0 }) as f32,
    };
    let character = (char_gain > 0.0).then(|| {
        let branch = if !style_file {
            Branch::Whole
        } else if multi_character && chars.len() > 1 && multi {
            Branch::Multi
        } else {
            Branch::Character
        };
        (reading(&chars, char_gain), branch)
    });
    Ok((character.as_ref().map(|(r, _)| r.clone()), (style_gain > 0.0).then(|| reading(&styles, style_gain)), character.map_or(Branch::Whole, |(_, b)| b)))
}

// ---------------------------------------------------------------------------------------------------------------------
// Pictures, as the node prepares them (core/imaging.py)

/// The reference size of a `w` x `h` picture: at most 0.5 MP, aspect kept, both sides floored to multiples of 16.
pub fn ref_size(w: usize, h: usize) -> (usize, usize) {
    let s0 = (REF_MAX_PIXELS as f64 / (w * h) as f64).sqrt().min(1.0);
    let side = |n: usize| ((n as f64 * s0) as usize / TOKEN * TOKEN).max(TOKEN);
    (side(w), side(h))
}

/// Where `fit` puts the picture: resized to (nw, nh), then the box (x0, y0) of (rw, rh) cut out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub nw: usize,
    pub nh: usize,
    pub x0: usize,
    pub y0: usize,
    pub rw: usize,
    pub rh: usize,
}

/// `fit_ref`'s geometry: scaled to cover the reference size, then a centre crop of at most 15 pixels.
pub fn fit(w: usize, h: usize) -> Fit {
    let (rw, rh) = ref_size(w, h);
    let s = (rw as f64 / w as f64).max(rh as f64 / h as f64);
    let (nw, nh) = (rw.max((w as f64 * s).ceil() as usize), rh.max((h as f64 * s).ceil() as usize));
    Fit { nw, nh, x0: (nw - rw) / 2, y0: (nh - rh) / 2, rw, rh }
}

/// 8-bit pixels with `ch` channels through Pillow's LANCZOS resize and the crop of `f`.
pub fn fit_pixels(px: &[u8], w: usize, h: usize, ch: usize, f: &Fit) -> Vec<u8> {
    let big = crate::pixal3d::pil_lanczos(px, w, h, ch, f.nw, f.nh);
    let mut out = Vec::with_capacity(f.rw * f.rh * ch);
    for y in f.y0..f.y0 + f.rh {
        out.extend_from_slice(&big[(y * f.nw + f.x0) * ch..(y * f.nw + f.x0 + f.rw) * ch]);
    }
    out
}

/// The foreground tokens of a [rh][rw] mask in [0, 1]: a token is kept when its 16 x 16 block's mean is at least the
/// threshold. Row-major, the latent's flatten order.
pub fn token_mask(mask: &[f32], rw: usize, rh: usize) -> Vec<u32> {
    let (th, tw) = (rh / TOKEN, rw / TOKEN);
    let mut keep = Vec::new();
    for ty in 0..th {
        for tx in 0..tw {
            let mut s = 0f64;
            for y in 0..TOKEN {
                for x in 0..TOKEN {
                    s += mask[(ty * TOKEN + y) * rw + tx * TOKEN + x] as f64;
                }
            }
            if s / (TOKEN * TOKEN) as f64 >= MASK_THRESHOLD {
                keep.push((ty * tw + tx) as u32);
            }
        }
    }
    keep
}

/// ComfyUI's IMAGE values ([h][w][3], 0 to 1) as 8 bits, recovered exactly from x / 255 (`image_to_pil`).
pub fn image_to_u8(rgb: &[f32]) -> Vec<u8> {
    rgb.iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect()
}

/// A ComfyUI MASK ([h][w], 1 = transparent or painted out) as an alpha channel, or None when there is none: no mask,
/// a mask of another size (Load Image gives 64 x 64 zeros for an opaque picture; anything else is a warning), or
/// nothing masked. `alpha_from_mask`.
pub fn alpha_from_mask(mask: Option<(&[f32], usize, usize)>, w: usize, h: usize) -> (Option<Vec<u8>>, Option<String>) {
    let Some((m, mw, mh)) = mask else { return (None, None) };
    if (mw, mh) != (w, h) {
        let blank = mw * mh <= 64 * 64 && m.iter().all(|v| *v == 0.0);
        return (None, (!blank).then(|| format!("mask {mw}x{mh} does not match the picture {w}x{h}: ignored")));
    }
    let alpha: Vec<u8> = m.iter().map(|v| ((1.0 - v) * 255.0).round().clamp(0.0, 255.0) as u8).collect();
    let opaque = alpha.iter().all(|a| *a >= OPAQUE_FROM);
    (if opaque { None } else { Some(alpha) }, None)
}

/// Fully transparent pixels painted white, as training put transparency on white (`whiten_transparent`).
pub fn whiten_transparent(px: &mut [u8], alpha: &[u8]) {
    for (p, a) in px.chunks_exact_mut(3).zip(alpha) {
        if *a == 0 {
            p.fill(255);
        }
    }
}

/// Which part of a picture is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Background {
    /// The character only: the mask or transparency when there is one, else isnetis.
    Auto,
    /// As auto, but an error when no mask can be made.
    Remove,
    /// The whole picture.
    Keep,
}

impl Background {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "auto" => Background::Auto,
            "remove" => Background::Remove,
            "keep" => Background::Keep,
            _ => bail!("SnapRef Moss: background must be auto, remove or keep, not {s:?}"),
        })
    }
}

/// One picture, ready to encode: 8-bit RGB of the reference size, and the tokens whose keys are read (None for all).
pub struct Prepared {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub keep: Option<Vec<u32>>,
    /// What decided the kept tokens, for the log.
    pub source: String,
}

/// A picture as the node prepares it (`_prepare`): `px` 8-bit RGB with transparent pixels already on white, `alpha` its
/// alpha channel if it has transparency. `matte` computes a foreground mask in [0, 1] of the fitted picture
/// (isnetis); None means none can be made here, with the reason.
pub fn prepare(px: &[u8], w: usize, h: usize, alpha: Option<&[u8]>, background: Background,
    matte: &mut dyn FnMut(&[u8], usize, usize) -> Result<std::result::Result<Vec<f32>, String>>) -> Result<Prepared> {
    let f = fit(w, h);
    let rgb = fit_pixels(px, w, h, 3, &f);
    let mut keep = None;
    let mut source = "every key".to_string();
    if background != Background::Keep {
        let fg = match alpha {
            Some(a) => {
                source = "alpha".into();
                Some(fit_pixels(a, w, h, 1, &f).iter().map(|v| *v as f32 / 255.0).collect::<Vec<f32>>())
            }
            None => match matte(&rgb, f.rw, f.rh)? {
                Ok(m) => {
                    source = "isnetis".into();
                    Some(m)
                }
                Err(why) if background == Background::Remove => bail!("SnapRef Moss: background 'remove' needs a foreground mask. {why}"),
                Err(why) => {
                    eprintln!("SnapRef Moss: background not removed, every key of the picture is read: {why}");
                    source = "every key, no background removal".into();
                    None
                }
            },
        };
        if let Some(m) = fg {
            let k = token_mask(&m, f.rw, f.rh);
            if k.is_empty() {
                source += " found nothing, every key";
            } else {
                keep = Some(k);
            }
        }
    }
    Ok(Prepared { rgb, width: f.rw, height: f.rh, keep, source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_like_the_node() {
        // s0 = sqrt(524288 / (2048 * 1024)) = 0.5: 1024 x 512
        assert_eq!(ref_size(2048, 1024), (1024, 512));
        // smaller pictures aren't enlarged, only floored to whole tokens
        assert_eq!(ref_size(500, 300), (496, 288));
        let f = fit(500, 300);
        // s = max(496 / 500, 288 / 300) = 0.992; ceil(500 * 0.992) = 496, ceil(300 * 0.992) = 298
        assert_eq!(f, Fit { nw: 496, nh: 298, x0: 0, y0: 5, rw: 496, rh: 288 });
    }

    #[test]
    fn masks_keep_tokens_at_half() {
        let (w, h) = (32, 16);
        let mut m = vec![0f32; w * h];
        // the right token's left half set: a mean of exactly 0.5 is kept
        for y in 0..h {
            for x in 16..24 {
                m[y * w + x] = 1.0;
            }
        }
        assert_eq!(token_mask(&m, w, h), vec![1]);
    }

    #[test]
    fn weights_group_like_one_softmax() {
        assert_eq!(groups(&[3, 4], &[1.0, 1.0]), vec![(0, 7, 0.0)]);
        let g = groups(&[3, 4, 2], &[1.0, 0.25, 0.25]);
        assert_eq!(g.len(), 2);
        assert_eq!((g[1].0, g[1].1), (3, 6));
        assert!((g[1].2 - 0.25f32.ln()).abs() < 1e-7);
    }

    fn pics(n: usize) -> Vec<(usize, f64)> {
        (1..=n).map(|i| (i, 1.0)).collect()
    }

    #[test]
    fn pre1_reads_one_character_whatever_the_mode() {
        // no style in the file: Character & Style and Character read the whole file, and Style is refused
        let (c, s, b) = readings("Auto", None, None, false, None, None, 1.0, &pics(2), false, false).unwrap();
        assert_eq!((c.unwrap().pictures.len(), s, b), (2, None, Branch::Whole));
        let (c, _, b) = readings("Character", None, None, false, None, None, 1.0, &pics(2), false, false).unwrap();
        assert_eq!((c.unwrap().strength, b), (1.0, Branch::Whole));
        // a mode that needs a style read is refused, as the node refuses it (the extension sends none with PRE1)
        assert!(readings("Character & Style", None, None, false, None, None, 1.0, &pics(2), false, false).is_err());
        assert!(readings("Style", None, None, false, None, None, 1.0, &pics(1), false, false).is_err());
        // separate characters do nothing without the group branch
        let (_, _, b) = readings("Character", None, None, true, None, None, 1.0, &pics(3), false, false).unwrap();
        assert_eq!(b, Branch::Whole);
    }

    #[test]
    fn v4_reads_character_and_style() {
        let cs = |n| readings("Character & Style", Some(-1.0), Some("char,style,char,char"), false, Some(1.0), Some(0.6), 1.0, &pics(n), true, true);
        // both reads take both pictures; the weights are 1, so nothing is scaled
        let (c, s, b) = cs(2).unwrap();
        let (c, s) = (c.unwrap(), s.unwrap());
        assert_eq!((c.pictures.len(), c.strength, b), (2, 1.0, Branch::Character));
        assert_eq!((s.pictures.len(), s.strength), (2, 0.6));
        // Style at 0 is Character mode; Character at 0 is Style mode
        assert!(readings("Character & Style", Some(-1.0), None, false, Some(1.0), Some(0.0), 1.0, &pics(1), true, true).unwrap().1.is_none());
        assert!(readings("Character & Style", Some(-1.0), None, false, Some(0.0), Some(1.0), 1.0, &pics(1), true, true).unwrap().0.is_none());
        // a style share from 0 to 1 overrides both: 0.6 is Character 0.4, Style 0.6
        let (c, s, _) = readings("Character & Style", Some(0.6), None, false, None, None, 2.0, &pics(2), true, true).unwrap();
        assert_eq!((c.unwrap().strength, s.unwrap().strength), (0.8, 1.2));
        // the other modes don't use the branch strengths
        let (c, s, _) = readings("Character", None, None, false, None, Some(0.0), 1.0, &pics(1), true, true).unwrap();
        assert_eq!((c.unwrap().strength, s), (1.0, None));
    }

    #[test]
    fn v4_mix_separates_the_pictures() {
        // the first two are the character, the last two the style, as the extension sends it with two character images
        let p = vec![(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)];
        let (c, s, b) = readings("Mix", Some(-1.0), Some("char,char,style,style"), false, Some(1.0), Some(1.0), 1.0, &p, true, true).unwrap();
        assert_eq!(c.unwrap().pictures, vec![(1, 1.0), (2, 1.0)]);
        assert_eq!(s.unwrap().pictures, vec![(3, 1.0), (4, 1.0)]);
        assert_eq!(b, Branch::Character);
        // cs cards go to both reads; a slot past the roles is a style picture, as the node's default
        let (c, s, _) = readings("Mix", Some(-1.0), Some("cs,char"), false, Some(1.0), Some(1.0), 1.0, &p, true, true).unwrap();
        assert_eq!(c.unwrap().pictures, vec![(1, 1.0), (2, 1.0)]);
        assert_eq!(s.unwrap().pictures, vec![(1, 1.0), (3, 1.0), (4, 1.0)]);
    }

    #[test]
    fn separate_characters_use_the_group_branch() {
        let (_, _, b) = readings("Character", None, None, true, None, None, 1.0, &pics(3), true, true).unwrap();
        assert_eq!(b, Branch::Multi);
        // one picture, or the switch off: the character base
        for (n, on) in [(1, true), (3, false)] {
            let (_, _, b) = readings("Character", None, None, on, None, None, 1.0, &pics(n), true, true).unwrap();
            assert_eq!(b, Branch::Character);
        }
    }

    #[test]
    fn weights_scale_the_read() {
        // the Advanced node always sends mix_roles, so the largest weight scales the read
        let p = vec![(1, 0.5), (2, 0.25)];
        let (c, _, _) = readings("Character", None, Some(DEFAULT_ROLES), false, None, None, 2.0, &p, true, true).unwrap();
        assert_eq!(c.unwrap().strength, 1.0);
        let (c, _, _) = readings("Character", None, None, false, None, None, 2.0, &p, true, true).unwrap();
        assert_eq!(c.unwrap().strength, 2.0);
    }

    #[test]
    fn opaque_masks_are_none() {
        let (a, note) = alpha_from_mask(Some((&[0.0; 64 * 64], 64, 64)), 100, 80);
        assert!(a.is_none() && note.is_none());
        let (a, _) = alpha_from_mask(Some((&[0.0, 1.0], 2, 1)), 2, 1);
        assert_eq!(a, Some(vec![255, 0]));
    }
}
