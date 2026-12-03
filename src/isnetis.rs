//! isnetis ([skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg), Apache-2.0): the anime character segmentation
//! model SnapRef Moss's training masked its reference pictures with, and its node runs through ONNX Runtime.
//!
//! The released `isnetis.onnx` (ISNet with its BatchNorms folded into the convolutions) is read in place and its graph
//! run as ONNX Runtime runs it, in float32 on one 1024 x 1024 image in NHWC: Conv (3 x 3, with strides, pads and
//! dilations), Relu, MaxPool (2 x 2, ceil_mode), Resize (bilinear, pytorch_half_pixel, to fixed sizes), Concat on the
//! channels, Add and Sigmoid. The picture goes in and the mask comes out as `get_isnetis_mask` of dghs-imgutils
//! prepares them: scaled (bilinear, as cv2.resize) to fit 1024 on its longer side, centred on zeros.

use crate::cuda::{self, DevBuf, Stream};
use crate::ffi::{k, off, s, DT_F32, P, PM};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The model's input side.
pub const SCALE: usize = 1024;
/// Largest im2col chunk, bytes.
const COL_BUDGET: usize = 256 << 20;
/// Device memory a run needs, weights included: about 420 MB was measured between steps, and an im2col chunk comes on
/// top of that.
pub const PEAK_BYTES: usize = 420 * (1 << 20) + COL_BUDGET;

// ---------------------------------------------------------------------------------------------------------------------
// A minimal protobuf reader for ONNX's ModelProto: the graph's nodes, attributes and initializers.

struct Pb<'a> {
    b: &'a [u8],
    at: usize,
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
    Fixed64,
}

impl<'a> Pb<'a> {
    fn new(b: &'a [u8]) -> Self {
        Pb { b, at: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.b.get(self.at).context("ONNX: truncated varint")?;
            self.at += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("ONNX: varint too long")
    }

    fn next(&mut self) -> Result<Option<(u32, Field<'a>)>> {
        if self.at >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let take = |this: &mut Self, n: usize| -> Result<&'a [u8]> {
            let end = this.at.checked_add(n).filter(|e| *e <= this.b.len()).context("ONNX: field past the end")?;
            let out = &this.b[this.at..end];
            this.at = end;
            Ok(out)
        };
        let f = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                take(self, 8)?;
                Field::Fixed64
            }
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(take(self, n)?)
            }
            5 => Field::Fixed32(u32::from_le_bytes(take(self, 4)?.try_into().unwrap())),
            t => bail!("ONNX: wire type {t}"),
        };
        Ok(Some((field, f)))
    }
}

/// Repeated int64 values, packed or not.
fn ints(f: &Field, out: &mut Vec<i64>) -> Result<()> {
    match f {
        Field::Varint(v) => out.push(*v as i64),
        Field::Bytes(b) => {
            let mut p = Pb::new(b);
            while p.at < b.len() {
                out.push(p.varint()? as i64);
            }
        }
        _ => bail!("ONNX: ints of an unexpected wire type"),
    }
    Ok(())
}

#[derive(Default, Debug, Clone)]
struct Tensor {
    name: String,
    dims: Vec<i64>,
    dtype: i32,
    floats: Vec<f32>,
    ints: Vec<i64>,
}

fn tensor(b: &[u8]) -> Result<Tensor> {
    let mut t = Tensor::default();
    let mut raw: &[u8] = &[];
    let mut p = Pb::new(b);
    while let Some((field, f)) = p.next()? {
        match (field, &f) {
            (1, _) => ints(&f, &mut t.dims)?,
            (2, Field::Varint(v)) => t.dtype = *v as i32,
            (4, Field::Bytes(b)) => t.floats.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
            (4, Field::Fixed32(v)) => t.floats.push(f32::from_bits(*v)),
            (7, _) => ints(&f, &mut t.ints)?,
            (8, Field::Bytes(b)) => t.name = String::from_utf8_lossy(b).into_owned(),
            (9, Field::Bytes(b)) => raw = b,
            (13 | 14, _) => bail!("ONNX: tensors with external data aren't read"),
            _ => {}
        }
    }
    if !raw.is_empty() {
        match t.dtype {
            1 => t.floats = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            7 => t.ints = raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            d => bail!("ONNX: {}: raw data of type {d}", t.name),
        }
    }
    Ok(t)
}

#[derive(Default, Debug, Clone)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, Vec<i64>>,
}

fn node(b: &[u8]) -> Result<Node> {
    let mut n = Node::default();
    let mut p = Pb::new(b);
    while let Some((field, f)) = p.next()? {
        match (field, f) {
            (1, Field::Bytes(b)) => n.inputs.push(String::from_utf8_lossy(b).into_owned()),
            (2, Field::Bytes(b)) => n.outputs.push(String::from_utf8_lossy(b).into_owned()),
            (4, Field::Bytes(b)) => n.op = String::from_utf8_lossy(b).into_owned(),
            (5, Field::Bytes(b)) => {
                let (mut name, mut vals) = (String::new(), Vec::new());
                let mut a = Pb::new(b);
                while let Some((field, f)) = a.next()? {
                    match (field, &f) {
                        (1, Field::Bytes(b)) => name = String::from_utf8_lossy(b).into_owned(),
                        (3, Field::Varint(v)) => vals.push(*v as i64),
                        (4, Field::Bytes(b)) => vals.extend(b.iter().map(|c| *c as i64)),
                        (8, _) => ints(&f, &mut vals)?,
                        _ => {}
                    }
                }
                n.attrs.insert(name, vals);
            }
            _ => {}
        }
    }
    Ok(n)
}

/// The graph of an ONNX file: its nodes in order, its initializers, its input and output names.
fn graph(bytes: &[u8]) -> Result<(Vec<Node>, HashMap<String, Tensor>, Vec<String>, Vec<String>)> {
    let mut p = Pb::new(bytes);
    let mut g: &[u8] = &[];
    while let Some((field, f)) = p.next()? {
        if let (7, Field::Bytes(b)) = (field, f) {
            g = b;
        }
    }
    if g.is_empty() {
        bail!("not an ONNX model (no graph)");
    }
    let (mut nodes, mut inits, mut inputs, mut outputs) = (Vec::new(), HashMap::new(), Vec::new(), Vec::new());
    let name_of = |b: &[u8]| -> Result<String> {
        let mut p = Pb::new(b);
        while let Some((field, f)) = p.next()? {
            if let (1, Field::Bytes(n)) = (field, f) {
                return Ok(String::from_utf8_lossy(n).into_owned());
            }
        }
        Ok(String::new())
    };
    let mut p = Pb::new(g);
    while let Some((field, f)) = p.next()? {
        match (field, f) {
            (1, Field::Bytes(b)) => nodes.push(node(b)?),
            (5, Field::Bytes(b)) => {
                let t = tensor(b)?;
                inits.insert(t.name.clone(), t);
            }
            (11, Field::Bytes(b)) => inputs.push(name_of(b)?),
            (12, Field::Bytes(b)) => outputs.push(name_of(b)?),
            _ => {}
        }
    }
    let inputs = inputs.into_iter().filter(|n| !inits.contains_key(n)).collect();
    Ok((nodes, inits, inputs, outputs))
}

// ---------------------------------------------------------------------------------------------------------------------
// The model

/// One step of the graph, its tensors named by slot.
enum Op {
    /// 3 x 3 (or k x k) convolution: input, output, weight offset ([cout][ky][kx][cin]), bias offset, cin, cout, k,
    /// stride, pad, dilation.
    Conv { x: usize, y: usize, w: usize, b: usize, cin: usize, cout: usize, k: usize, stride: usize, pad: usize, dil: usize },
    Relu { x: usize, y: usize },
    MaxPool { x: usize, y: usize },
    Resize { x: usize, y: usize, h: usize, w: usize },
    Concat { xs: Vec<usize>, y: usize },
    Add { a: usize, b: usize, y: usize },
    Sigmoid { x: usize, y: usize },
}

pub struct Isnetis {
    pub path: PathBuf,
    weights: DevBuf,
    ops: Vec<Op>,
    slots: usize,
    input: usize,
    output: usize,
    /// The step after which each slot is read no more.
    last_use: Vec<usize>,
}

impl Isnetis {
    pub fn load(path: &Path, st: &Stream) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let (nodes, inits, inputs, outputs) = graph(&bytes).with_context(|| format!("{}", path.display()))?;
        let (Some(input), Some(output)) = (inputs.first(), outputs.first()) else { bail!("{}: no input or output", path.display()) };
        let mut slot_of: HashMap<String, usize> = HashMap::new();
        let slot = |name: &str, slot_of: &mut HashMap<String, usize>| -> usize {
            let n = slot_of.len();
            *slot_of.entry(name.to_string()).or_insert(n)
        };
        let x0 = slot(input, &mut slot_of);
        let mut host: Vec<f32> = Vec::new();
        let mut ops = Vec::new();
        let attr = |n: &Node, name: &str| n.attrs.get(name).cloned().unwrap_or_default();
        let init = |name: &str| inits.get(name).with_context(|| format!("isnetis: {name} isn't an initializer"));
        for n in &nodes {
            let get = |i: usize, slot_of: &HashMap<String, usize>| -> Result<usize> {
                let name = n.inputs.get(i).context("isnetis: missing input")?;
                slot_of.get(name).copied().with_context(|| format!("isnetis: {name} used before it is made"))
            };
            let out = n.outputs.first().context("isnetis: a node without output")?.clone();
            let op = match n.op.as_str() {
                "Conv" => {
                    let wt = init(&n.inputs[1])?;
                    let &[cout, cin, kh, kw] = wt.dims.as_slice() else { bail!("isnetis: conv weight {:?}", wt.dims) };
                    let (cout, cin, kk) = (cout as usize, cin as usize, kh as usize);
                    let (strides, pads, dils, group) = (attr(n, "strides"), attr(n, "pads"), attr(n, "dilations"), attr(n, "group"));
                    let uniform = |v: &[i64], d: i64| v.iter().all(|x| *x == v.first().copied().unwrap_or(d));
                    if kh != kw || !uniform(&strides, 1) || !uniform(&pads, 0) || !uniform(&dils, 1) || group.first().is_some_and(|g| *g != 1) {
                        bail!("isnetis: a convolution this engine doesn't run");
                    }
                    // [cout][cin][ky][kx] to [cout][ky][kx][cin], the im2col's order
                    let w = host.len();
                    for o in 0..cout {
                        for t in 0..kk * kk {
                            for c in 0..cin {
                                host.push(wt.floats[(o * cin + c) * kk * kk + t]);
                            }
                        }
                    }
                    let b = host.len();
                    match n.inputs.get(2) {
                        Some(name) => host.extend(&init(name)?.floats),
                        None => host.extend(std::iter::repeat_n(0.0, cout)),
                    }
                    let x = get(0, &slot_of)?;
                    Op::Conv { x, y: slot(&out, &mut slot_of), w, b, cin, cout, k: kk, stride: strides.first().copied().unwrap_or(1) as usize,
                        pad: pads.first().copied().unwrap_or(0) as usize, dil: dils.first().copied().unwrap_or(1) as usize }
                }
                "Relu" => Op::Relu { x: get(0, &slot_of)?, y: slot(&out, &mut slot_of) },
                "Sigmoid" => Op::Sigmoid { x: get(0, &slot_of)?, y: slot(&out, &mut slot_of) },
                "MaxPool" => {
                    if attr(n, "kernel_shape") != [2, 2] || attr(n, "strides") != [2, 2] || attr(n, "ceil_mode") != [1] {
                        bail!("isnetis: a max pooling this engine doesn't run");
                    }
                    Op::MaxPool { x: get(0, &slot_of)?, y: slot(&out, &mut slot_of) }
                }
                "Resize" => {
                    let sizes = init(n.inputs.get(3).context("isnetis: Resize without sizes")?)?;
                    let &[_, _, h, w] = sizes.ints.as_slice() else { bail!("isnetis: Resize to {:?}", sizes.ints) };
                    Op::Resize { x: get(0, &slot_of)?, y: slot(&out, &mut slot_of), h: h as usize, w: w as usize }
                }
                "Concat" => {
                    if attr(n, "axis") != [1] {
                        bail!("isnetis: a concatenation this engine doesn't run");
                    }
                    let xs = (0..n.inputs.len()).map(|i| get(i, &slot_of)).collect::<Result<_>>()?;
                    Op::Concat { xs, y: slot(&out, &mut slot_of) }
                }
                "Add" => Op::Add { a: get(0, &slot_of)?, b: get(1, &slot_of)?, y: slot(&out, &mut slot_of) },
                op => bail!("isnetis: the ONNX operator {op} isn't run by this engine"),
            };
            ops.push(op);
        }
        let output = *slot_of.get(output).context("isnetis: the output isn't made")?;
        let slots = slot_of.len();
        let mut last_use = vec![0; slots];
        for (i, op) in ops.iter().enumerate() {
            let reads: Vec<usize> = match op {
                Op::Conv { x, .. } | Op::Relu { x, .. } | Op::MaxPool { x, .. } | Op::Resize { x, .. } | Op::Sigmoid { x, .. } => vec![*x],
                Op::Concat { xs, .. } => xs.clone(),
                Op::Add { a, b, .. } => vec![*a, *b],
            };
            for r in reads {
                last_use[r] = i;
            }
        }
        let weights = DevBuf::alloc(host.len() * 4)?;
        weights.upload(0, &crate::st::f32_bytes(&host), st)?;
        st.sync()?;
        Ok(Isnetis { path: path.to_path_buf(), weights, ops, slots, input: x0, output, last_use })
    }

    /// The model on one [1024][1024][3] float image (NHWC): its foreground logits through the final sigmoid,
    /// [1024][1024].
    pub fn run(&self, img: &[f32], st: &Stream) -> Result<Vec<f32>> {
        if img.len() != SCALE * SCALE * 3 {
            bail!("isnetis takes a {SCALE}x{SCALE} picture");
        }
        let mut vals: Vec<Option<(DevBuf, usize, usize, usize)>> = (0..self.slots).map(|_| None).collect();
        let x = DevBuf::alloc_async(img.len() * 4, st)?;
        x.upload(0, &crate::st::f32_bytes(img), st)?;
        vals[self.input] = Some((x, SCALE, SCALE, 3));
        let wp = |o: usize| off(self.weights.ptr(), o * 4);
        for (i, op) in self.ops.iter().enumerate() {
            let shape = |v: &Vec<Option<(DevBuf, usize, usize, usize)>>, s: usize| -> Result<(P, usize, usize, usize)> {
                let (b, h, w, c) = v[s].as_ref().context("isnetis: a value freed too early")?;
                Ok((b.ptr() as P, *h, *w, *c))
            };
            let (y, made) = match op {
                Op::Conv { x, y, w, b, cin, cout, k: kk, stride, pad, dil } => {
                    let (xp, h, wd, c) = shape(&vals, *x)?;
                    if c != *cin {
                        bail!("isnetis: a convolution of {cin} channels gets {c}");
                    }
                    let oh = (h + 2 * pad - dil * (kk - 1) - 1) / stride + 1;
                    let ow = (wd + 2 * pad - dil * (kk - 1) - 1) / stride + 1;
                    let kd = kk * kk * cin;
                    let out = DevBuf::alloc_async(oh * ow * cout * 4, st)?;
                    let rows = (COL_BUDGET / (ow * kd * 4)).clamp(1, oh);
                    let col = DevBuf::alloc_async(rows * ow * kd * 4, st)?;
                    for y0 in (0..oh).step_by(rows) {
                        let r = rows.min(oh - y0);
                        k!(gpu_im2col_nhwc(xp, h as i32, wd as i32, c as i32, *kk as i32, *stride as i32, *pad as i32, *dil as i32, ow as i32,
                            y0 as i32, r as i32, col.ptr(), s(st)))?;
                        k!(gpu_gemm(col.ptr(), kd as i64, wp(*w), kd as i64, off(out.ptr(), y0 * ow * cout * 4), *cout as i64, wp(*b),
                            (r * ow) as i64, *cout as i64, kd as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
                    }
                    (*y, (out, oh, ow, *cout))
                }
                Op::Relu { x, y } | Op::Sigmoid { x, y } => {
                    let (xp, h, w, c) = shape(&vals, *x)?;
                    let out = DevBuf::alloc_async(h * w * c * 4, st)?;
                    cuda::memcpy_d2d(out.ptr(), xp as PM, h * w * c * 4, st)?;
                    let mode = if matches!(op, Op::Relu { .. }) { 0 } else { 1 };
                    k!(gpu_act_rows(out.ptr(), c as i64, c as i32, (h * w) as i64, mode, s(st)))?;
                    (*y, (out, h, w, c))
                }
                Op::MaxPool { x, y } => {
                    let (xp, h, w, c) = shape(&vals, *x)?;
                    let (oh, ow) = (h.div_ceil(2), w.div_ceil(2));
                    let out = DevBuf::alloc_async(oh * ow * c * 4, st)?;
                    k!(gpu_maxpool2_nhwc(xp, h as i32, w as i32, c as i32, out.ptr(), s(st)))?;
                    (*y, (out, oh, ow, c))
                }
                Op::Resize { x, y, h: oh, w: ow } => {
                    let (xp, h, w, c) = shape(&vals, *x)?;
                    let out = DevBuf::alloc_async(oh * ow * c * 4, st)?;
                    k!(gpu_resize_hp_nhwc(xp, h as i32, w as i32, c as i32, out.ptr(), *oh as i32, *ow as i32, s(st)))?;
                    (*y, (out, *oh, *ow, c))
                }
                Op::Concat { xs, y } => {
                    let parts = xs.iter().map(|x| shape(&vals, *x)).collect::<Result<Vec<_>>>()?;
                    let (h, w) = (parts[0].1, parts[0].2);
                    if parts.iter().any(|p| (p.1, p.2) != (h, w)) {
                        bail!("isnetis: concatenated maps of different sizes");
                    }
                    let ct: usize = parts.iter().map(|p| p.3).sum();
                    let out = DevBuf::alloc_async(h * w * ct * 4, st)?;
                    let mut at = 0;
                    for (xp, _, _, c) in parts {
                        cuda::memcpy_2d_d2d(off(out.ptr(), at * 4), ct * 4, xp, c * 4, c * 4, h * w, st)?;
                        at += c;
                    }
                    (*y, (out, h, w, ct))
                }
                Op::Add { a, b, y } => {
                    let (ap, h, w, c) = shape(&vals, *a)?;
                    let (bp, bh, bw, bc) = shape(&vals, *b)?;
                    if (h, w, c) != (bh, bw, bc) {
                        bail!("isnetis: added maps of different shapes");
                    }
                    let out = DevBuf::alloc_async(h * w * c * 4, st)?;
                    cuda::memcpy_d2d(out.ptr(), ap as PM, h * w * c * 4, st)?;
                    k!(gpu_add_f32(out.ptr(), bp, (h * w * c) as i64, s(st)))?;
                    (*y, (out, h, w, c))
                }
            };
            vals[y] = Some(made);
            for (slot, last) in self.last_use.iter().enumerate() {
                if *last == i && slot != self.output {
                    vals[slot] = None;
                }
            }
        }
        let (out, h, w, c) = vals[self.output].take().context("isnetis: no output")?;
        if (h, w, c) != (SCALE, SCALE, 1) {
            bail!("isnetis: output of {h}x{w}x{c}");
        }
        let mut bytes = vec![0u8; h * w * 4];
        out.download(0, &mut bytes, st)?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// The foreground of an 8-bit RGB picture in [0, 1], [h][w]: `get_isnetis_mask` (dghs-imgutils 0.19, scale 1024).
    pub fn mask(&self, rgb: &[u8], w0: usize, h0: usize, st: &Stream) -> Result<Vec<f32>> {
        let image: Vec<f32> = rgb.iter().map(|v| (*v as f64 / 255.0) as f32).collect();
        let (h, w) = if h0 > w0 { (SCALE, (SCALE as f64 * w0 as f64 / h0 as f64) as usize) } else { ((SCALE as f64 * h0 as f64 / w0 as f64) as usize, SCALE) };
        let (h, w) = (h.max(1), w.max(1));
        let (ph, pw) = (SCALE - h, SCALE - w);
        let small = cv2_resize(&image, w0, h0, 3, w, h);
        let mut inp = vec![0f32; SCALE * SCALE * 3];
        for y in 0..h {
            let dst = ((ph / 2 + y) * SCALE + pw / 2) * 3;
            inp[dst..dst + w * 3].copy_from_slice(&small[y * w * 3..(y + 1) * w * 3]);
        }
        let out = self.run(&inp, st)?;
        let mut crop = vec![0f32; h * w];
        for y in 0..h {
            crop[y * w..(y + 1) * w].copy_from_slice(&out[(ph / 2 + y) * SCALE + pw / 2..(ph / 2 + y) * SCALE + pw / 2 + w]);
        }
        Ok(cv2_resize(&crop, w, h, 1, w0, h0))
    }
}

/// isnetis as SnapRef Moss's matte ([`crate::snapref_moss::prepare`]), loaded on its first use. A model file that
/// isn't there is a matte that fails, which `prepare` refuses or warns about as the background setting says.
pub struct Matte {
    path: Option<PathBuf>,
    model: Option<Isnetis>,
}

impl Matte {
    /// `path`: the model file, None when there is none.
    pub fn new(path: Option<PathBuf>) -> Self {
        Matte { path, model: None }
    }

    pub fn mask(&mut self, rgb: &[u8], w: usize, h: usize, st: &Stream) -> Result<std::result::Result<Vec<f32>, String>> {
        if self.model.is_none() {
            match &self.path {
                Some(p) if p.is_file() => self.model = Some(Isnetis::load(p, st)?),
                Some(p) => return Ok(Err(format!("isnetis isn't at {}", p.display()))),
                None => return Ok(Err("isnetis.onnx isn't in the models' background_removal folder".into())),
            }
        }
        self.model.as_ref().unwrap().mask(rgb, w, h, st).map(Ok)
    }
}

/// Compares each stage with a dump of `tools/isnetis_ref.py`: the 1024 x 1024 input, the model's output, the mask and
/// the tokens SnapRef Moss keeps from it.
pub fn check(model: &Path, ref_path: &Path) -> Result<()> {
    use crate::pixal3d::report;
    let r = crate::st::SafeTensors::open(ref_path)?;
    let shape = r.info("image")?.shape.clone();
    let (h, w) = (shape[0], shape[1]);
    let rgb: Vec<u8> = r.f32_vec("image", false)?.iter().map(|v| *v as u8).collect();
    crate::ffi::ok(unsafe { crate::ffi::gpu_blas_init(64 << 20) }, "cublasLt init")?;
    let st = Stream::new()?;
    let net = Isnetis::load(model, &st)?;
    // the model on ONNX Runtime's own input first, so the network is judged apart from the resizing
    let t0 = std::time::Instant::now();
    let out = net.run(&r.f32_vec("input", false)?, &st)?;
    eprintln!("forward {:.2} s", t0.elapsed().as_secs_f64());
    report("output", &out, &r.f32_vec("output", false)?);
    let mask = net.mask(&rgb, w, h, &st)?;
    let theirs = r.f32_vec("mask", false)?;
    report("mask", &mask, &theirs);
    let (a, b) = (crate::snapref_moss::token_mask(&mask, w, h), crate::snapref_moss::token_mask(&theirs, w, h));
    let same = a.iter().filter(|t| b.contains(t)).count();
    eprintln!("kept tokens {} vs {}, {same} in both", a.len(), b.len());
    Ok(())
}

/// cv2.resize with INTER_LINEAR on float32 values ([h][w][c]): half-pixel centres, the border replicated, no
/// antialiasing; a horizontal pass, then the rows mixed.
pub fn cv2_resize(src: &[f32], w: usize, h: usize, c: usize, ow: usize, oh: usize) -> Vec<f32> {
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    let taps = |n: usize, on: usize| -> Vec<(usize, usize, f32)> {
        let scale = 1.0 / (on as f64 / n as f64);
        (0..on).map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut s = f.floor() as i64;
            let mut fr = f - s as f32;
            if s < 0 {
                s = 0;
                fr = 0.0;
            }
            if s >= n as i64 - 1 {
                s = n as i64 - 1;
                fr = 0.0;
            }
            let s = s as usize;
            (s, (s + 1).min(n - 1), fr)
        }).collect()
    };
    let (tx, ty) = (taps(w, ow), taps(h, oh));
    let mut rows = vec![0f32; h * ow * c];
    for y in 0..h {
        for (x, &(a, b, f)) in tx.iter().enumerate() {
            for k in 0..c {
                rows[(y * ow + x) * c + k] = src[(y * w + a) * c + k] * (1.0 - f) + src[(y * w + b) * c + k] * f;
            }
        }
    }
    let mut out = vec![0f32; oh * ow * c];
    for (y, &(a, b, f)) in ty.iter().enumerate() {
        for x in 0..ow * c {
            out[y * ow * c + x] = rows[a * ow * c + x] * (1.0 - f) + rows[b * ow * c + x] * f;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizes_like_cv2() {
        // 4 -> 2: centres at 0.5 and 2.5, the means of the pairs
        let r = cv2_resize(&[0.0, 1.0, 2.0, 3.0], 4, 1, 1, 2, 1);
        assert_eq!(r, vec![0.5, 2.5]);
        // 2 -> 4: -0.25 clamps to the first pixel, 1.25 past the last to the last
        let r = cv2_resize(&[0.0, 1.0], 2, 1, 1, 4, 1);
        assert_eq!(r, vec![0.0, 0.25, 0.75, 1.0]);
    }

    #[test]
    fn reads_packed_and_plain_ints() {
        // field 1 packed [3, 300], then field 1 plain 5
        let mut out = Vec::new();
        let mut p = Pb::new(&[0x0a, 0x03, 0x03, 0xac, 0x02, 0x08, 0x05]);
        while let Some((_, f)) = p.next().unwrap() {
            ints(&f, &mut out).unwrap();
        }
        assert_eq!(out, vec![3, 300, 5]);
    }
}
