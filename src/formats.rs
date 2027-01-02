//! The formats ComfyUI stores weights in, told apart layer by layer as its `comfy_quant` metadata says, and read as what
//! the kernels run: int8 ConvRot with 256-wide groups and a scale per row ([`to_int8`]), or bf16 ([`to_bf16`]). A family
//! names its int8 layers and gets them in that form whatever its file holds, so one file can mix formats.
//!
//! Weights already rotated in groups of 256 keep their exact values: int8 ones as they are, and grouped W3A8 to W6A8 and
//! W4A4 ones widened to int8, as ComfyUI widens them on every step. Others are decoded to float32 and quantized as
//! convert_to_quant does. The file itself is only read; converted weights are held in RAM.

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, s, DT_BF16, DT_F32};
use crate::lora::Unsupported;
use crate::st::{Dt, SafeTensors};
use anyhow::{Context, Result};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// The rotation the int8 kernels undo.
const GROUP: usize = 256;
/// The values a chunk of rows holds at most while converting, which bounds the RAM and VRAM a large table (an embedding)
/// needs.
const CHUNK: usize = 1 << 26;
/// RAM left for everything else when weights are converted.
const RAM_MARGIN: u64 = 2 << 30;
/// The widest rows `gpu_convrot_requant` takes: one fills the shared memory of a block. Wider ones (FLUX.2 dev's and its text
/// encoder's) are quantized on the CPU.
const GPU_COLS: usize = 16384;
/// What [`to_int8`] leaves beside a weight, as ComfyUI would write it.
const CONFIG: &str = r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#;
/// The tensors beside a quantized `weight`.
const SIDES: [&str; 8] = ["weight_scale", "weight_scale_2", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant",
    "input_scale", "pre_quant_scale"];

fn unsupported(m: String) -> anyhow::Error {
    Unsupported(m).into()
}

/// `r`, with the file's path before a refusal.
pub fn at<T>(path: &Path, r: Result<T>) -> Result<T> {
    r.map_err(|e| match e.downcast::<Unsupported>() {
        Ok(u) => unsupported(format!("{}: {}", path.display(), u.0)),
        Err(e) => e,
    })
}

/// How a tensor is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// float64, float32, fp16 or bf16
    Float,
    /// float8_e4m3fn or float8_e5m2, with a scale for all of it or each row, or none
    Fp8,
    /// float8_e4m3fn with a power of two for every 32 values of a row
    Mxfp8,
    /// float4_e2m1 with an fp8 scale for every 16 values of a row, and one for all of it
    Nvfp4,
    /// int8 with a scale for all of it or each row, rotated in groups of `rot` (0: not rotated)
    Int8 { rot: usize },
    /// ComfyUI's W3A8 to W6A8: codes of `bits` bits with an fp8 scale for every `group` values of a row, and a scale per row
    Grouped { bits: usize, group: usize, rot: usize },
    /// int4 with a scale per row
    W4a4 { rot: usize },
}

impl Kind {
    fn rot(self) -> usize {
        match self {
            Kind::Int8 { rot } | Kind::Grouped { rot, .. } | Kind::W4a4 { rot } => rot,
            _ => 0,
        }
    }
}

/// A tensor and what decoding it needs.
struct Weight {
    /// Its name in the file, `.weight` included.
    name: String,
    kind: Kind,
    dtype: Dt,
    rows: usize,
    cols: usize,
    /// One, or one per row.
    scales: Vec<f32>,
    /// [`Kind::Nvfp4`], [`Kind::Mxfp8`]: the block scales, tiled as cuBLASLt has them. [`Kind::Grouped`]: one per group.
    blocks: Vec<f32>,
    /// [`Kind::Grouped`]: the value of each code.
    codebook: Vec<f32>,
    /// A factor for each input, which ComfyUI multiplies them by before the layer (AWQ).
    inputs: Vec<f32>,
}

/// The tensor `side` beside the weight `name`.
fn beside(name: &str, side: &str) -> Option<String> {
    name.strip_suffix("weight").filter(|p| p.is_empty() || p.ends_with('.')).map(|p| format!("{p}{side}"))
}

/// The layer's `comfy_quant` configuration.
fn config(st: &SafeTensors, name: &str) -> Result<Option<Value>> {
    let Some(key) = beside(name, "comfy_quant") else { return Ok(None) };
    if st.has(&key) {
        return Ok(Some(serde_json::from_slice(st.bytes(&key)?).with_context(|| key)?));
    }
    Ok(name.strip_suffix(".weight").and_then(|stem| st.quant.get(stem)).cloned())
}

fn e4m3(b: u8) -> f32 {
    let (e, m) = ((b >> 3 & 15) as i32, (b & 7) as f32);
    let v = match (e, b & 7) {
        (0, _) => m * 2f32.powi(-9),
        (15, 7) => f32::NAN,
        _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
    };
    if b & 0x80 != 0 { -v } else { v }
}

fn e5m2(b: u8) -> f32 {
    f16::from_bits((b as u16) << 8).to_f32()
}

/// The values of a scale tensor; fp8 ones are U8 in some files.
fn scale_values(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    match st.info(name)?.dtype {
        Dt::F8 | Dt::U8 => {
            let values: [f32; 256] = std::array::from_fn(|b| e4m3(b as u8));
            Ok(st.bytes(name)?.iter().map(|&b| values[b as usize]).collect())
        }
        _ => st.f32_vec(name, false),
    }
}

/// Where the block scale of (`row`, `block`) is among `per_row` blocks a row (`from_blocked`).
fn tile(row: usize, block: usize, per_row: usize) -> usize {
    let (across, inside) = (per_row.div_ceil(4), row % 128);
    (row / 128 * across + block / 4) * 512 + inside % 32 * 16 + inside / 32 * 4 + block % 4
}

/// Multiply each `g`-wide group of `row` by the normalized regular Hadamard matrix, its own inverse. `g` is a power of 4.
fn rotate(row: &mut [f32], g: usize) {
    for x in row.chunks_exact_mut(g) {
        let mut step = 1;
        while step < g {
            for base in (0..g).step_by(step * 4) {
                for i in base..base + step {
                    let (a, b, c, d) = (x[i], x[i + step], x[i + 2 * step], x[i + 3 * step]);
                    let half = (a + b + c + d) * 0.5;
                    (x[i], x[i + step], x[i + 2 * step], x[i + 3 * step]) = (half - d, half - c, half - b, half - a);
                }
            }
            step *= 4;
        }
    }
}

impl Weight {
    fn read(st: &SafeTensors, name: &str) -> Result<Self> {
        let i = st.info(name)?;
        let refuse = |m: String| Err(unsupported(format!("{name}: {m}")));
        let side = |x: &str| beside(name, x).filter(|n| st.has(n));
        let conf = config(st, name)?;
        // ComfyUI takes a setting from the layer's configuration or its `params`
        let setting = |key: &str| conf.as_ref().and_then(|c| c.get(key).or_else(|| c["params"].get(key))).cloned();
        let number = |key: &str, default: usize| setting(key).and_then(|v| v.as_u64()).map_or(default, |v| v as usize);
        let format = conf.as_ref().and_then(|c| c["format"].as_str()).map(str::to_string);
        let rot = number("convrot_groupsize", GROUP);
        let grouped = |bits| Kind::Grouped { bits, group: number("group_size", 16), rot };
        let kind = match (format.as_deref(), i.dtype) {
            (_, Dt::F64 | Dt::F32 | Dt::F16 | Dt::BF16) => Kind::Float,
            (Some("mxfp8"), Dt::F8) => Kind::Mxfp8,
            (Some("float8_e4m3fn") | None, Dt::F8) | (Some("float8_e5m2") | None, Dt::F8E5) => Kind::Fp8,
            (Some("nvfp4"), Dt::U8) => Kind::Nvfp4,
            (Some("int8_tensorwise"), Dt::I8) => Kind::Int8 { rot: if setting("convrot") == Some(Value::Bool(true)) { rot } else { 0 } },
            // older files leave the configuration out
            (None, Dt::I8) if side("weight_s_rel").is_none() => Kind::Int8 { rot: GROUP },
            (Some("convrot_w4a4"), Dt::I8 | Dt::U8) => Kind::W4a4 { rot },
            (Some("w3a8_int8"), Dt::I8 | Dt::U8) => grouped(3),
            (Some("asym_w4a8_int8"), Dt::I8 | Dt::U8) => grouped(4),
            (Some("w5a8_int8"), Dt::I8 | Dt::U8) => grouped(5),
            (Some("w6a8_int8"), Dt::I8 | Dt::U8) => grouped(6),
            (f, dt) => return refuse(format!("{dt:?} weights in the format {}, which this backend doesn't read", f.unwrap_or("of an unknown quantizer"))),
        };
        let rows = i.shape.first().copied().unwrap_or(1);
        let stored = if rows == 0 { 0 } else { i.numel() / rows };
        let cols = match kind {
            Kind::Nvfp4 | Kind::W4a4 { .. } => stored * 2,
            Kind::Grouped { bits, .. } => stored * 8 / bits,
            _ => stored,
        };
        if !matches!(kind, Kind::Float | Kind::Fp8) && i.shape.len() != 2 {
            return refuse(format!("a quantized {:?} tensor", i.shape));
        }
        let rot = kind.rot();
        if rot > 0 && (rot < 4 || !rot.is_power_of_two() || rot.trailing_zeros() % 2 != 0 || cols % rot != 0) {
            return refuse(format!("ConvRot groups of {rot} in rows of {cols}"));
        }
        let read = |x: &str| side(x).map(|n| scale_values(st, &n)).transpose();
        let need = |x: &str| read(x)?.ok_or_else(|| unsupported(format!("{name}: no {x} beside it")));
        let mut w = Weight { name: name.into(), kind, dtype: i.dtype, rows, cols, scales: vec![1.0], blocks: Vec::new(), codebook: Vec::new(),
            inputs: Vec::new() };
        let mut blocks = 0;
        match kind {
            Kind::Float => return Ok(w),
            Kind::Fp8 => w.scales = side("weight_scale").map_or(Ok(vec![1.0]), |n| st.f32_vec(&n, false))?,
            Kind::Int8 { .. } | Kind::W4a4 { .. } => w.scales = need("weight_scale")?,
            Kind::Mxfp8 => {
                let n = side("weight_scale").ok_or_else(|| unsupported(format!("{name}: no weight_scale beside it")))?;
                // a biased exponent
                w.blocks = st.bytes(&n)?.iter().map(|&b| f32::from_bits((b as u32) << 23)).collect();
                blocks = rows.next_multiple_of(128) * (cols / 32).next_multiple_of(4);
            }
            Kind::Nvfp4 => {
                (w.scales, w.blocks) = (need("weight_scale_2")?, need("weight_scale")?);
                blocks = rows.next_multiple_of(128) * (cols / 16).next_multiple_of(4);
            }
            Kind::Grouped { bits, group, .. } => {
                if group == 0 || cols % group != 0 {
                    return refuse(format!("groups of {group} in rows of {cols}"));
                }
                (w.scales, w.blocks) = (need("weight_s_channel")?, need("weight_s_rel")?);
                w.codebook = read("weight_codebook")?.unwrap_or_else(|| (0..1 << bits).map(|c| (c - (1 << (bits - 1))) as f32).collect());
                blocks = rows * (cols / group);
                if w.codebook.len() != 1 << bits {
                    return refuse(format!("a codebook of {} for {bits}-bit weights", w.codebook.len()));
                }
            }
        }
        w.inputs = read("pre_quant_scale")?.unwrap_or_default();
        if w.inputs.len() == 1 {
            w.inputs = vec![w.inputs[0]; cols];
        }
        let block = match kind { Kind::Nvfp4 => 16, Kind::Mxfp8 => 32, _ => 1 };
        if !(w.scales.len() == 1 || w.scales.len() == rows) || w.blocks.len() != blocks || !(w.inputs.is_empty() || w.inputs.len() == cols)
            || cols % block != 0 {
            return refuse(format!("{rows}x{cols} {kind:?} weights with {} scales, {} block scales and {} input scales", w.scales.len(),
                w.blocks.len(), w.inputs.len()));
        }
        Ok(w)
    }

    /// Whether the kernels read it as it is.
    fn ready(&self, st: &SafeTensors) -> bool {
        self.kind == Kind::Int8 { rot: GROUP } && self.scales.len() == self.rows && self.inputs.is_empty()
            && beside(&self.name, "weight_scale").and_then(|n| st.info(&n).ok()).is_some_and(|i| i.dtype == Dt::F32)
    }

    /// Whether [`Weight::codes`] and the row scales are its exact values in the kernels' rotation.
    fn exact(&self) -> bool {
        self.kind.rot() == GROUP && self.inputs.is_empty()
    }

    fn scale(&self, row: usize) -> f32 {
        self.scales[if self.scales.len() == 1 { 0 } else { row }]
    }

    /// Row `r` of an int8, grouped or W4A4 weight on the int8 grid.
    fn codes(&self, src: &[u8], r: usize, out: &mut [i8]) {
        let row = &src[r * (src.len() / self.rows)..][..src.len() / self.rows];
        match self.kind {
            Kind::W4a4 { .. } => {
                for (o, &b) in out.chunks_exact_mut(2).zip(row) {
                    (o[0], o[1]) = ((b << 4) as i8 >> 4, b as i8 >> 4);
                }
            }
            Kind::Grouped { bits, group, .. } => {
                let kk = self.cols;
                // planes of bits: the low 4 (2 of 3-bit codes) of every column, then the rest
                let low = if bits == 3 { 2 } else { 4 };
                let field = |plane: &[u8], c: usize, width: usize| plane[c * width / 8] >> (c * width % 8) & ((1 << width) - 1);
                let (a, b) = row.split_at(kk * low / 8);
                let scales = &self.blocks[r * (kk / group)..];
                for (c, o) in out.iter_mut().enumerate() {
                    let high = if bits > low { field(b, c, bits - low) << low } else { 0 };
                    let v = self.codebook[(field(a, c, low) | high) as usize] * scales[c / group];
                    *o = v.round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
            _ => out.iter_mut().zip(row).for_each(|(o, &b)| *o = b as i8),
        }
    }

    /// Row `r` in float32, in its original basis.
    fn decode(&self, src: &[u8], r: usize, out: &mut [f32]) {
        let bytes = src.len() / self.rows;
        let row = &src[r * bytes..][..bytes];
        let scale = self.scale(r);
        match self.kind {
            Kind::Float => match self.dtype {
                Dt::F64 => out.iter_mut().zip(row.chunks_exact(8)).for_each(|(o, b)| *o = f64::from_le_bytes(b.try_into().unwrap()) as f32),
                Dt::F32 => out.iter_mut().zip(row.chunks_exact(4)).for_each(|(o, b)| *o = f32::from_le_bytes(b.try_into().unwrap())),
                Dt::F16 => out.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = f16::from_le_bytes([b[0], b[1]]).to_f32()),
                _ => out.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = bf16::from_le_bytes([b[0], b[1]]).to_f32()),
            },
            Kind::Fp8 => {
                let value = if self.dtype == Dt::F8E5 { e5m2 } else { e4m3 };
                out.iter_mut().zip(row).for_each(|(o, &b)| *o = value(b) * scale);
            }
            Kind::Mxfp8 => {
                for (c, (o, &b)) in out.iter_mut().zip(row).enumerate() {
                    *o = e4m3(b) * self.blocks[tile(r, c / 32, self.cols / 32)];
                }
            }
            Kind::Nvfp4 => {
                const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let value = |b: u8| if b & 8 != 0 { -VALUES[(b & 7) as usize] } else { VALUES[(b & 7) as usize] };
                for (block, (o, b)) in out.chunks_exact_mut(16).zip(row.chunks_exact(8)).enumerate() {
                    let total = scale * self.blocks[tile(r, block, self.cols / 16)];
                    for (o, &b) in o.chunks_exact_mut(2).zip(b) {
                        // the first of two in the high bits
                        (o[0], o[1]) = (value(b >> 4) * total, value(b & 15) * total);
                    }
                }
            }
            Kind::Int8 { .. } | Kind::Grouped { .. } | Kind::W4a4 { .. } => {
                let mut codes = vec![0i8; self.cols];
                self.codes(src, r, &mut codes);
                out.iter_mut().zip(&codes).for_each(|(o, &c)| *o = c as f32 * scale);
                if self.kind.rot() > 0 {
                    rotate(out, self.kind.rot());
                }
            }
        }
        out.iter_mut().zip(&self.inputs).for_each(|(o, f)| *o *= f);
    }

    /// The int8 ConvRot weight of the stored bytes `src` into `dst`, on the CPU, and its rows' scales as little-endian f32:
    /// its exact values, or rounded as `gpu_convrot_requant` rounds them without a seed.
    fn convert(&self, src: &[u8], dst: &mut [u8]) -> Vec<u8> {
        // the bytes of an int8 matrix, whose values are all valid as either type
        let codes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<i8>(), dst.len()) };
        if self.exact() {
            each_row(codes, self.cols, 0, |r, o| self.codes(src, r, o));
            return (0..self.rows).flat_map(|r| self.scale(r).to_le_bytes()).collect();
        }
        let scales: Vec<OnceLock<f32>> = (0..self.rows).map(|_| OnceLock::new()).collect();
        each_row(codes, self.cols, 0, |r, o| {
            let mut row = vec![0f32; self.cols];
            self.decode(src, r, &mut row);
            rotate(&mut row, GROUP);
            let scale = (row.iter().fold(0f32, |a, v| a.max(v.abs())).min(f32::MAX) * (1.0 / 127.0)).max(1e-30);
            o.iter_mut().zip(&row).for_each(|(o, v)| *o = (v / scale).round_ties_even().clamp(-128.0, 127.0) as i8);
            let _ = scales[r].set(scale);
        });
        scales.iter().flat_map(|s| s.get().copied().unwrap_or(0.0).to_le_bytes()).collect()
    }
}

/// An int8 ConvRot weight, or its row scales, that is converted from the file each time it is read: [`int8_within`].
#[derive(Clone)]
pub(crate) struct Made {
    /// The file with its tensors as they are stored
    file: Arc<SafeTensors>,
    weight: String,
    /// The rows' scales, kept from the first conversion on. They are small, and the weight is read before them
    scales: Arc<OnceLock<Vec<u8>>>,
    is_scales: bool,
}

impl Made {
    fn convert(&self, dst: &mut [u8]) -> Result<()> {
        // read again each time: the block scales of a whole NVFP4 model would take gigabytes
        let w = Weight::read(&self.file, &self.weight)?;
        let scales = w.convert(self.file.bytes(&self.weight)?, dst);
        let _ = self.scales.set(scales);
        Ok(())
    }

    pub(crate) fn read_into(&self, dst: &mut [u8]) -> Result<()> {
        if !self.is_scales {
            return self.convert(dst);
        }
        if self.scales.get().is_none() {
            let w = Weight::read(&self.file, &self.weight)?;
            self.convert(&mut vec![0; w.rows * w.cols])?;
        }
        dst.copy_from_slice(self.scales.get().context("a weight without scales")?);
        Ok(())
    }

    pub(crate) fn evict(&self) {
        self.file.evict(&self.weight);
    }
}

/// `f(row, its values)` for the rows of `out` from `first`, on every core.
fn each_row<T: Send>(out: &mut [T], per_row: usize, first: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if out.is_empty() || per_row == 0 {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows = (out.len() / per_row).div_ceil(threads);
    std::thread::scope(|scope| {
        for (i, part) in out.chunks_mut(rows * per_row).enumerate() {
            let f = &f;
            scope.spawn(move || {
                // the rows come from the file's mapping
                crate::st::read_in_background();
                part.chunks_exact_mut(per_row).enumerate().for_each(|(j, o)| f(first + i * rows + j, o))
            });
        }
    });
}

/// Refuse a conversion that would drive the machine to swap.
fn check_room(bytes: usize) -> Result<()> {
    match crate::offload::available_ram() {
        Some(free) if free < bytes as u64 + RAM_MARGIN => Err(unsupported(format!(
            "its weights take {:.1} GB of RAM once converted, and {:.1} GB is free. Load an int8 ConvRot file, which needs no conversion",
            bytes as f64 / 1e9, free as f64 / 1e9))),
        _ => Ok(()),
    }
}

fn drop_sides(st: &mut SafeTensors, name: &str, keep: &[&str]) {
    for side in SIDES.iter().filter(|x| !keep.contains(x)) {
        if let Some(n) = beside(name, side) {
            st.tensors.remove(&n);
        }
    }
    if let Some(stem) = name.strip_suffix(".weight") {
        st.quant.remove(stem);
    }
}

/// The weights of the layers `names` that the kernels can't read as they are, without their block scales.
fn unready(st: &SafeTensors, names: &[String]) -> Result<Vec<Weight>> {
    let mut todo = Vec::new();
    for n in names {
        let w = Weight::read(st, &format!("{n}.weight"))?;
        if w.ready(st) {
            continue;
        }
        if w.cols % GROUP != 0 || st.info(&w.name)?.shape.len() != 2 {
            return Err(unsupported(format!("{}: {:?}, not a matrix ConvRot can rotate", w.name, st.info(&w.name)?.shape)));
        }
        todo.push(Weight { blocks: Vec::new(), ..w });
    }
    Ok(todo)
}

/// [`to_int8`] if what it converts fits in `room` bytes of RAM. Otherwise nothing is held: each weight is converted on the CPU
/// whenever its unit is read, from the file's mapping, whose pages the system can drop. That costs time on every pass, and
/// patches ([`crate::lora`]) can't read such weights. `STREAM_INT8=1` always does so, to test it on a small model.
pub fn int8_within(st: &mut SafeTensors, label: &str, names: &[String], room: u64, s0: &Stream) -> Result<()> {
    let todo = unready(st, names)?;
    let bytes: usize = todo.iter().map(|w| w.rows * w.cols).sum();
    let always = std::env::var("STREAM_INT8").is_ok_and(|v| v == "1");
    if todo.is_empty() || bytes as u64 <= room && !always {
        return to_int8(st, label, names, s0);
    }
    let file = Arc::new(st.overlaid());
    for w in &todo {
        let made = Made { file: file.clone(), weight: w.name.clone(), scales: Default::default(), is_scales: false };
        drop_sides(st, &w.name, &[]);
        st.make(beside(&w.name, "weight_scale").unwrap(), Dt::F32, vec![w.rows], Made { is_scales: true, ..made.clone() })?;
        st.make(w.name.clone(), Dt::I8, vec![w.rows, w.cols], made)?;
        if let Some(stem) = w.name.strip_suffix(".weight") {
            st.quant.insert(stem.to_string(), serde_json::from_str(CONFIG)?);
        }
    }
    eprintln!("[{label}] {} weights, {:.1} GB as int8 ConvRot, are converted as they are read, to save RAM", todo.len(), bytes as f64 / 1e9);
    Ok(())
}

/// Hold the weights of the layers `names` as int8 ConvRot in RAM, but for those the file holds so. Quantizing is
/// convert_to_quant's `--int8 --scaling_mode row --convrot --simple`, which most published int8 ConvRot files use: rotated
/// in groups of 256 in float32, scaled by each row's absmax / 127, rounded to nearest.
pub fn to_int8(st: &mut SafeTensors, label: &str, names: &[String], s0: &Stream) -> Result<()> {
    let t0 = std::time::Instant::now();
    let todo = unready(st, names)?;
    if todo.is_empty() {
        return Ok(());
    }
    check_room(todo.iter().map(|w| w.rows * w.cols).sum())?;
    let mut tensors = Vec::new();
    for w in &todo {
        tensors.push((w.name.clone(), Dt::I8, vec![w.rows, w.cols]));
        tensors.push((beside(&w.name, "weight_scale").unwrap(), Dt::F32, vec![w.rows]));
        tensors.push((beside(&w.name, "comfy_quant").unwrap(), Dt::U8, vec![CONFIG.len()]));
    }
    let step = |w: &Weight| (CHUNK / w.cols).max(1).min(w.rows);
    let on_cpu = |w: &Weight| w.exact() || w.cols > GPU_COLS;
    let floats: Vec<&Weight> = todo.iter().filter(|w| !on_cpu(w)).collect();
    let largest = floats.iter().map(|w| step(w) * w.cols).max().unwrap_or(0);
    let packed = DevBuf::alloc((largest * 2).max(4))?;
    let wf = DevBuf::alloc((largest * 4).max(4))?;
    let q = DevBuf::alloc(largest.max(4))?;
    let sc = DevBuf::alloc(floats.iter().map(|w| step(w)).max().unwrap_or(1) * 4)?;
    let of: HashMap<&str, &Weight> = todo.iter().map(|w| (w.name.as_str(), w)).collect();
    // each weight comes before its scales
    let mut scales = Vec::new();
    let mut host: Vec<f32> = Vec::new();
    st.add_memory(tensors, |st, name, dst| {
        if !of.contains_key(name) {
            dst.copy_from_slice(if name.ends_with("comfy_quant") { CONFIG.as_bytes() } else { &scales });
            return Ok(());
        }
        // still the file's weight: the new tensors replace it once all are filled
        let (w, src) = (&Weight::read(st, name)?, st.bytes(name)?);
        if on_cpu(w) {
            scales = w.convert(src, dst);
            st.evict(name);
            return Ok(());
        }
        scales.resize(w.rows * 4, 0);
        // these two are decoded on the device
        let bf16_file = w.dtype == Dt::BF16;
        let fp8_file = w.kind == Kind::Fp8 && w.dtype == Dt::F8 && w.scales.len() == 1 && w.inputs.is_empty();
        for r0 in (0..w.rows).step_by(step(w)) {
            let rows = step(w).min(w.rows - r0);
            let len = rows * w.cols;
            if bf16_file {
                packed.upload(0, &src[r0 * w.cols * 2..][..len * 2], s0)?;
                k!(gpu_bf16_to_f32(packed.ptr(), wf.ptr(), len as i64, s(s0)))?;
            } else if fp8_file {
                packed.upload(0, &src[r0 * w.cols..][..len], s0)?;
                k!(gpu_e4m3_to_f32(packed.ptr(), wf.ptr(), len as i64, w.scales[0], s(s0)))?;
            } else {
                host.resize(len, 0.0);
                each_row(&mut host, w.cols, r0, |r, o| w.decode(src, r, o));
                wf.upload(0, unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), len * 4) }, s0)?;
            }
            // seed 0: round to nearest
            k!(gpu_convrot_requant(DT_F32, wf.ptr(), q.ptr(), sc.ptr(), rows as i64, w.cols as i32, 0, s(s0)))?;
            q.download(0, &mut dst[r0 * w.cols..][..len], s0)?;
            sc.download(0, &mut scales[r0 * 4..][..rows * 4], s0)?;
        }
        st.evict(name);
        Ok(())
    })?;
    for w in &todo {
        drop_sides(st, &w.name, &["weight_scale", "comfy_quant"]);
    }
    let exact = todo.iter().filter(|w| w.exact()).count();
    let how = match (todo.len() - exact, exact) {
        (n, 0) => format!("{n} weights quantized to int8 ConvRot"),
        (0, n) => format!("{n} weights widened to int8 ConvRot"),
        (n, m) => format!("{n} weights quantized and {m} widened to int8 ConvRot"),
    };
    eprintln!("[{label}] {how} in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Hold the tensors `names` as bf16 in RAM, but for those the file holds so, dequantized as ComfyUI does for layers it
/// runs in bf16.
pub fn to_bf16(st: &mut SafeTensors, label: &str, names: &[String], s0: &Stream) -> Result<()> {
    let t0 = std::time::Instant::now();
    let mut todo = Vec::new();
    for n in names {
        let w = Weight::read(st, n)?;
        if w.dtype != Dt::BF16 {
            let mut shape = st.info(n)?.shape.clone();
            if w.kind != Kind::Float && shape.len() == 2 {
                shape = vec![w.rows, w.cols];
            }
            todo.push((w, shape));
        }
    }
    if todo.is_empty() {
        return Ok(());
    }
    check_room(todo.iter().map(|(w, _)| w.rows * w.cols * 2).sum())?;
    let tensors = todo.iter().map(|(w, shape)| (w.name.clone(), Dt::BF16, shape.clone())).collect();
    let on_device = |w: &Weight| w.kind == Kind::Int8 { rot: GROUP } && w.inputs.is_empty();
    let largest = todo.iter().filter(|(w, _)| on_device(w)).map(|(w, _)| w.rows * w.cols).max().unwrap_or(0);
    let most = todo.iter().filter(|(w, _)| on_device(w)).map(|(w, _)| w.rows).max().unwrap_or(1);
    let (q, sc, d) = (DevBuf::alloc(largest.max(4))?, DevBuf::alloc(most * 4)?, DevBuf::alloc((largest * 2).max(4))?);
    let of: HashMap<&str, &Weight> = todo.iter().map(|(w, _)| (w.name.as_str(), w)).collect();
    st.add_memory(tensors, |st, name, dst| {
        let (w, src) = (of[name], st.bytes(name)?);
        if on_device(w) {
            q.upload(0, src, s0)?;
            sc.upload(0, &(0..w.rows).flat_map(|r| w.scale(r).to_le_bytes()).collect::<Vec<u8>>(), s0)?;
            k!(gpu_convrot_dequant(DT_BF16, q.ptr(), sc.ptr(), d.ptr(), w.rows as i64, w.cols as i32, s(s0)))?;
            return d.download(0, dst, s0);
        }
        each_row(dst, w.cols * 2, 0, |r, o| {
            let mut row = vec![0f32; w.cols];
            w.decode(src, r, &mut row);
            o.chunks_exact_mut(2).zip(&row).for_each(|(o, v)| o.copy_from_slice(&bf16::from_f32(*v).to_le_bytes()));
        });
        Ok(())
    })?;
    for (w, _) in &todo {
        drop_sides(st, &w.name, &[]);
    }
    eprintln!("[{label}] {} tensors read as bf16 in {:.1}s", todo.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// [`to_bf16`] for every quantized or fp8 tensor that `scope` takes, but for the layers `keep`: what a family reads as
/// floats. Float tensors stay as they are.
pub fn rest_to_bf16(st: &mut SafeTensors, label: &str, scope: impl Fn(&str) -> bool, keep: &[String], s0: &Stream) -> Result<()> {
    let keep: HashSet<&str> = keep.iter().map(String::as_str).collect();
    let side = |n: &str| SIDES.iter().any(|x| n.strip_suffix(x).is_some_and(|p| p.is_empty() || p.ends_with('.')));
    let mut names: Vec<String> = st.tensors.iter().filter(|(n, i)| {
        let quantized = match i.dtype {
            Dt::F8 | Dt::F8E5 => true,
            Dt::I8 | Dt::U8 => n.strip_suffix(".weight").is_some_and(|stem| {
                st.quant.contains_key(stem) || ["comfy_quant", "weight_scale", "weight_s_rel"].iter().any(|x| st.has(&format!("{stem}.{x}")))
            }),
            _ => false,
        };
        quantized && !side(n) && scope(n) && !keep.contains(n.strip_suffix(".weight").unwrap_or(n))
    }).map(|(n, _)| n.clone()).collect();
    names.sort();
    to_bf16(st, label, &names, s0)
}

/// The parts of an all-in-one checkpoint beside its diffusion model. Whatever loads them reads them from the file itself.
const OTHER_PARTS: [&str; 2] = ["text_encoders.", "vae."];

/// Ready a file for a family whose layers `names` run in int8 alone: those in int8 ConvRot, everything else of the model in
/// floats.
pub fn int8_model(st: &mut SafeTensors, label: &str, names: &[String], s0: &Stream) -> Result<()> {
    int8_model_within(st, label, names, u64::MAX, s0)
}

/// [`int8_model`], with the layers converted as they are read if they don't fit in `room` bytes ([`int8_within`]).
pub fn int8_model_within(st: &mut SafeTensors, label: &str, names: &[String], room: u64, s0: &Stream) -> Result<()> {
    int8_within(st, label, names, room, s0)?;
    rest_to_bf16(st, label, |n| !OTHER_PARTS.iter().any(|p| n.starts_with(p)), names, s0)
}

/// Whether the layer `name` is stored in floats or fp8, which bf16 holds without its values changing much.
pub fn is_float(st: &SafeTensors, name: &str) -> Result<bool> {
    Ok(matches!(Weight::read(st, &format!("{name}.weight"))?.kind, Kind::Float | Kind::Fp8 | Kind::Mxfp8))
}

/// Whether the file has the layer `name` in a format this module reads.
pub fn readable(st: &SafeTensors, name: &str) -> bool {
    st.has(&format!("{name}.weight")) && Weight::read(st, &format!("{name}.weight")).is_ok()
}

/// ComfyUI's name of the format of the tensor `name`, if the file gives one.
pub fn name_of(st: &SafeTensors, name: &str) -> Result<Option<String>> {
    Ok(config(st, name)?.and_then(|c| c["format"].as_str().map(str::to_string)))
}

/// Why weights of `dtype` can't be read, from a file's header alone: `side(x)` tells whether the tensor `x` is beside them.
/// The rest is checked as the file loads.
pub fn refused(dtype: &str, side: impl Fn(&str) -> bool) -> Option<String> {
    let known = match dtype {
        "F64" | "F32" | "F16" | "BF16" | "F8_E4M3" | "F8_E5M2" => true,
        "I8" | "U8" => side("weight_scale") || side("weight_s_rel"),
        _ => false,
    };
    (!known).then(|| format!("{dtype} weights that aren't in one of ComfyUI's quantized formats"))
}

/// Ready the layers `names` for a family that runs int8 or bf16 blocks, and tell which: int8, unless `int8_weights` is off
/// (`--no-quant`) and the file holds floats.
pub fn blocks(st: &mut SafeTensors, label: &str, names: &[String], int8_weights: bool, s0: &Stream) -> Result<bool> {
    if !int8_weights {
        let kinds = names.iter().map(|n| is_float(st, n)).collect::<Result<Vec<_>>>()?;
        let floats = kinds.iter().filter(|f| **f).count();
        if floats == names.len() {
            to_bf16(st, label, &names.iter().map(|n| format!("{n}.weight")).collect::<Vec<_>>(), s0)?;
            return Ok(false);
        }
        if floats > 0 {
            return Err(unsupported("--no-quant (No Quant) on blocks that mix quantized and float weights, which run with the float ones \
                quantized to int8: turn it off, or load an all-float file".into()));
        }
    }
    to_int8(st, label, names, s0)?;
    Ok(true)
}

/// The rows `which` of the tensor `name` in float32, whatever its format: for weights that are expanded as they are used,
/// since a converted copy of them would take RAM.
pub(crate) fn rows(st: &SafeTensors, name: &str, which: &[usize]) -> Result<Vec<f32>> {
    let w = Weight::read(st, name)?;
    if let Some(r) = which.iter().find(|r| **r >= w.rows) {
        return Err(unsupported(format!("{name}: row {r} of {}", w.rows)));
    }
    let src = st.bytes(name)?;
    let mut out = vec![0f32; which.len() * w.cols];
    each_row(&mut out, w.cols, 0, |i, o| w.decode(src, which[i], o));
    Ok(out)
}

/// The layers the file has of `{pre}{i}.{m}` for every number `i` and `m` in `of`, in order.
pub fn layers(st: &SafeTensors, pre: &str, of: &[&str]) -> Vec<String> {
    let mut found: Vec<(usize, usize, String)> = st.tensors.keys().filter_map(|k| {
        let stem = k.strip_suffix(".weight")?;
        let (i, m) = stem.strip_prefix(pre)?.split_once('.')?;
        Some((i.parse().ok()?, of.iter().position(|x| *x == m)?, stem.to_string()))
    }).collect();
    found.sort();
    found.into_iter().map(|(_, _, n)| n).collect()
}

/// What a file can put before the names of a diffusion model's tensors, in ComfyUI's order (`unet_prefix_from_state_dict`).
const PREFIXES: [&str; 4] = ["model.diffusion_model.", "model.model.", "net.", "model."];
/// A tensor of each family of diffusion models. A prefix is only one if it is before one of these: text encoders, VAEs and
/// LoRAs, whose own names can start alike, stay as they are. A new family adds its own.
const MARKS: [&str; 17] = ["shared_block_modulation.weight", "llm_adapter.blocks.0.cross_attn.q_proj.weight", "txtfusion.projector.weight",
    "video_patch_proj.weight", "transformer_blocks.0.attn.norm_q.weight", "llm_cond_proj.weight", "cap_embedder.1.weight",
    "fm_modules.fm_head.conv1.weight", "blocks.0.attn.proj_qkv.vid.weight", "lq_proj_in.conv1.weight", "input_blocks.0.0.weight",
    "shared.net.blocks.0.mlp.layer1.weight", "double_blocks.0.img_attn.norm.key_norm.scale", "double_blocks.0.img_attn.norm.key_norm.weight",
    "content_mode_blocks.image.0.attn_out.weight", "joint_blocks.0.context_block.attn.qkv.weight", "audio_patchify_proj.weight"];

/// The tensors that a file names with a prefix, and the names the models' code reads them by: without it, as ComfyUI strips
/// it for every model. The rest of a checkpoint, such as its VAE, isn't among them.
pub fn unprefixed<'a>(names: impl Iterator<Item = &'a String>) -> Vec<(String, String)> {
    let names: HashSet<&str> = names.map(String::as_str).collect();
    let model = |p: &str| MARKS.iter().any(|m| names.contains(format!("{p}{m}").as_str()));
    let Some(prefix) = PREFIXES.into_iter().find(|p| model(p)).filter(|_| !model("")) else { return Vec::new() };
    let found: Vec<(&str, &str)> = names.iter().filter_map(|k| Some((*k, k.strip_prefix(prefix)?))).collect();
    if found.iter().any(|(_, bare)| names.contains(bare)) {
        // which of the two is meant can't be told
        return Vec::new();
    }
    found.into_iter().map(|(k, bare)| (k.to_string(), bare.to_string())).collect()
}

/// Name a file's tensors as the models' code does ([`unprefixed`]), and its quantization as ComfyUI's newer files do (`convert_old_quants`): the `scaled_fp8` files' scales, and the
/// configurations that the header's metadata holds in place of `comfy_quant` tensors.
pub(crate) fn canonical(st: &mut SafeTensors) {
    for (k, bare) in unprefixed(st.tensors.keys()) {
        let i = st.tensors.remove(&k).unwrap();
        st.tensors.insert(bare, i);
    }
    let metadata = st.metadata.get("_quantization_metadata").and_then(|m| serde_json::from_str::<Value>(m).ok());
    if let Some(layers) = metadata.as_ref().and_then(|m| m["layers"].as_object()) {
        st.quant = layers.iter().map(|(k, v)| {
            // some name the layers with the tensors' prefix and some without, whichever the tensors now have
            let bare = PREFIXES.into_iter().filter_map(|p| k.strip_prefix(p)).map(str::to_string);
            let name = std::iter::once(k.clone()).chain(bare).chain(PREFIXES.map(|p| format!("{p}{k}"))).find(|n| st.has(&format!("{n}.weight")));
            (name.unwrap_or_else(|| k.clone()), v.clone())
        }).collect();
    }
    let marks: Vec<String> = st.tensors.keys().filter(|k| *k == "scaled_fp8" || k.ends_with(".scaled_fp8")).cloned().collect();
    for mark in marks {
        let pre = mark.strip_suffix("scaled_fp8").unwrap_or("").to_string();
        let old: Vec<String> = st.tensors.keys().filter(|k| k.starts_with(&pre) && k.ends_with(".scale_weight")).cloned().collect();
        for k in old {
            let i = st.tensors.remove(&k).unwrap();
            st.tensors.insert(format!("{}.weight_scale", k.strip_suffix(".scale_weight").unwrap()), i);
        }
        st.tensors.remove(&mark);
    }
}

#[cfg(test)]
mod tests;
