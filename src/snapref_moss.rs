//! SnapRef Moss ([SnapRef-Moss-PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1)): one to four pictures of a
//! character read by MOSS Image, as the `SnapRef Moss` ComfyUI nodes do it (wiring "TA").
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

use crate::cuda::{DevBuf, Stream};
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

impl Adapter {
    /// Read an adapter for a model of `layers` blocks, `heads` heads and width `dim`.
    pub fn load(path: &Path, layers: usize, heads: usize, dim: usize, st: &Stream) -> Result<Self> {
        let d = description(path)?;
        let num = |k: &str| d.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let (fl, fh, fd) = (num("layers") as usize, num("heads") as usize, num("dim") as usize);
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
        let scale = (num("alpha") / num("rank")) as f32;
        let file = SafeTensors::open(path)?;
        let mut host: Vec<u8> = Vec::new();
        let mut deltas = HashMap::new();
        let mut max_rank = 0;
        for (side, prefix, targets) in [(Side::Read, "read", &READ_TARGETS[..]), (Side::Draw, "draw", &DRAW_TARGETS[..])] {
            for i in 0..layers {
                for &t in targets {
                    let key = |ab: &str| format!("{prefix}.layers.{i}.{t}.{ab}");
                    if !file.has(&key("A")) || !file.has(&key("B")) {
                        bail!("{}: {} missing; the file is damaged or incomplete", path.display(), key("A"));
                    }
                    let (a, rank, input) = crate::snapref::matrix(&file, &key("A"))?;
                    let (b, output, rank_b) = crate::snapref::matrix(&file, &key("B"))?;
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
        if let Some(q) = deltas.get(&(Side::Read, 0, "q")) {
            if q.input != dim {
                bail!("{}: matrices of width {}, the description says {dim}", path.display(), q.input);
            }
        }
        let lam_info = file.info("lam").with_context(|| format!("{}: no lam", path.display()))?;
        if lam_info.shape != [layers, heads] {
            bail!("{}: lam is {:?}, expected [{layers}, {heads}]", path.display(), lam_info.shape);
        }
        let lam = file.f32_vec("lam", false)?;
        let role = if file.has("role") {
            let r = file.f32_vec("role", false)?;
            if r.len() != dim {
                bail!("{}: role has {} values, expected {dim}", path.display(), r.len());
            }
            r
        } else {
            vec![0.0; dim]
        };
        let buf = DevBuf::alloc(host.len().max(2))?;
        buf.upload(0, &host, st)?;
        let role_d = DevBuf::alloc(dim * 2)?;
        role_d.upload(0, &crate::st::bf16_bytes(&role), st)?;
        st.sync()?;
        let stored: Vec<Dt> = file.tensors.values().map(|t| t.dtype).collect();
        eprintln!("SnapRef Moss adapter: {} layers, rank {max_rank}, {}", layers, if stored.contains(&Dt::F8) { "FP8 file, read as bf16" } else { "bf16" });
        Ok(Adapter { path: path.to_path_buf(), layers, heads, dim, buf, deltas, lam, role: role_d, max_rank })
    }

    /// The LoRA of `side` on projection `target` of block `layer`.
    pub fn delta(&self, side: Side, layer: usize, target: &str) -> Option<Delta> {
        let t = READ_TARGETS.iter().chain(&DRAW_TARGETS).find(|x| **x == target)?;
        self.deltas.get(&(side, layer, *t)).copied()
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
    pub kv: DevBuf,
    pub rows: usize,
    pub sizes: Vec<usize>,
    pub row_bytes: usize,
}

impl RefKv {
    pub fn alloc(blocks: usize, sizes: Vec<usize>, row_bytes: usize) -> Result<Self> {
        let rows: usize = sizes.iter().sum();
        Ok(RefKv { kv: DevBuf::alloc((blocks * rows * row_bytes).max(2))?, rows, sizes, row_bytes })
    }

    pub fn block(&self, b: usize) -> PM {
        self.kv.at(b * self.rows * self.row_bytes)
    }

    pub fn start(&self, i: usize) -> usize {
        self.sizes[..i].iter().sum()
    }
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

    #[test]
    fn opaque_masks_are_none() {
        let (a, note) = alpha_from_mask(Some((&[0.0; 64 * 64], 64, 64)), 100, 80);
        assert!(a.is_none() && note.is_none());
        let (a, _) = alpha_from_mask(Some((&[0.0, 1.0], 2, 1)), 2, 1);
        assert_eq!(a, Some(vec![255, 0]));
    }
}
