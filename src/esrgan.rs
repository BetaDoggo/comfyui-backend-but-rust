//! ESRGAN and Real-ESRGAN RRDBNet. The original sequential layout and both named
//! layouts run the same convolutions. Check every shape before launching a kernel.
use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, s};
use crate::pipeline::feedback;
use crate::st::{f16_bytes, Dt, SafeTensors};
use crate::unet::{conv_krsc_f16, vec_f16};
use anyhow::{ensure, Result};
use half::f16;

struct Layer {
    key: String,
    input: usize,
    output: usize,
}

struct Plan {
    layers: Vec<Layer>,
    blocks: usize,
    up: usize,
    shuffle: usize,
}

impl Plan {
    fn read(t: &SafeTensors) -> Result<Self> {
        let sequential = t.has("model.0.weight");
        let original = t.has("trunk_conv.weight");
        let first = if sequential { "model.0" } else { "conv_first" };
        let shape = &t.info(&format!("{first}.weight"))?.shape;
        ensure!(shape.len() == 4 && matches!(shape[0], 32 | 64) && matches!(shape[1], 3 | 12), "expected RGB RRDBNet input");
        let (width, channels) = (shape[0], shape[1]);
        let shuffle = if channels == 12 { 2 } else { 1 };
        let dense = |i, r, c| {
            if sequential {
                format!("model.1.sub.{i}.RDB{r}.conv{c}.0")
            } else if original {
                format!("RRDB_trunk.{i}.RDB{r}.conv{c}")
            } else {
                format!("body.{i}.rdb{r}.conv{c}")
            }
        };
        let blocks = (0..).take_while(|&i| t.has(&format!("{}.weight", dense(i, 1, 1)))).count();
        ensure!(blocks > 0, "missing RRDB dense blocks");
        let growth = t.info(&format!("{}.weight", dense(0, 1, 1)))?.shape.first().copied().unwrap_or(0);
        ensure!(matches!(growth, 16 | 32), "unsupported dense block width {growth}");
        let mut layers = Vec::new();
        let mut add = |key: String, input, output| -> Result<()> {
            for (suffix, dims) in [("weight", vec![output, input, 3, 3]), ("bias", vec![output])] {
                let info = t.info(&format!("{key}.{suffix}"))?;
                ensure!(
                    info.shape == dims && matches!(info.dtype, Dt::F16 | Dt::BF16 | Dt::F32),
                    "expected floating point {key}.{suffix} of shape {dims:?}"
                );
            }
            layers.push(Layer { key, input, output });
            Ok(())
        };
        add(first.into(), channels, width)?;
        for i in 0..blocks {
            for r in 1..=3 {
                for j in 0..5 {
                    add(dense(i, r, j + 1), width + j * growth, if j == 4 { width } else { growth })?;
                }
            }
        }
        add(
            if sequential {
                format!("model.1.sub.{blocks}")
            } else if original {
                "trunk_conv".into()
            } else {
                "conv_body".into()
            },
            width,
            width,
        )?;
        let up_key = |i| {
            if sequential {
                format!("model.{}", i * 3)
            } else if original {
                format!("upconv{i}")
            } else {
                format!("conv_up{i}")
            }
        };
        let up = (1..=3).take_while(|&i| t.has(&format!("{}.weight", up_key(i)))).count();
        ensure!(up > 0 && (1 << up) > shuffle, "expected nearest-neighbor RRDB upsampling");
        for i in 1..=up {
            add(up_key(i), width, width)?;
        }
        add(
            if sequential {
                format!("model.{}", up * 3 + 2)
            } else if original {
                "HRconv".into()
            } else {
                "conv_hr".into()
            },
            width,
            width,
        )?;
        add(if sequential { format!("model.{}", up * 3 + 4) } else { "conv_last".into() }, width, 3)?;
        ensure!(t.tensors.len() == layers.len() * 2, "extra weights in RRDBNet (ESRGAN+ and other variants are unsupported)");
        Ok(Self { layers, blocks, up, shuffle })
    }
}

struct Conv {
    weights: DevBuf,
    bias: DevBuf,
    input: usize,
    output: usize,
}

impl Conv {
    fn load(t: &SafeTensors, layer: &Layer, st: &Stream) -> Result<Self> {
        let (kernel, output, input, _) =
            conv_krsc_f16(t, &format!("{}.weight", layer.key), layer.input.next_multiple_of(8), layer.output.next_multiple_of(8))?;
        let b = vec_f16(t, &format!("{}.bias", layer.key), output)?;
        let weights = DevBuf::alloc(kernel.len())?;
        weights.upload(0, &kernel, st)?;
        let bias = DevBuf::alloc(b.len())?;
        bias.upload(0, &b, st)?;
        Ok(Self { weights, bias, input, output })
    }

    fn run(&self, x: &DevBuf, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        ensure!(x.size() == h * w * self.input * 2, "RRDB convolution input size");
        let y = DevBuf::alloc_async(h * w * self.output * 2, st)?;
        k!(gpu_conv2d_f16(
            x.ptr(),
            self.weights.ptr(),
            self.bias.ptr(),
            y.ptr(),
            1,
            h as i32,
            w as i32,
            self.input as i32,
            self.output as i32,
            3,
            1,
            s(st)
        ))?;
        Ok(y)
    }
}

fn activate(x: &DevBuf, skip: Option<&DevBuf>, st: &Stream) -> Result<()> {
    let ptr = if let Some(v) = skip {
        ensure!(v.size() == x.size(), "RRDB skip size");
        v.ptr() as *const _
    } else {
        null()
    };
    k!(gpu_rrdb_activate(x.ptr(), ptr, (x.size() / 2) as i64, s(st)))
}

/// Three residual dense blocks inside another residual connection. Each of
/// the first four convolutions appends its features to all previous ones.
fn dense(convs: &[Conv], x: &DevBuf, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
    let mut joined = None;
    for conv in &convs[..4] {
        let input = joined.as_ref().unwrap_or(x);
        let y = conv.run(input, h, w, st)?;
        activate(&y, None, st)?;
        let (a, b) = (conv.input * 2, conv.output * 2);
        let z = DevBuf::alloc_async(h * w * (a + b), st)?;
        memcpy_2d_d2d(z.ptr(), a + b, input.ptr(), a, a, h * w, st)?;
        memcpy_2d_d2d(z.at(a), a + b, y.ptr(), b, b, h * w, st)?;
        joined = Some(z);
    }
    let y = convs[4].run(joined.as_ref().unwrap(), h, w, st)?;
    activate(&y, Some(x), st)?;
    Ok(y)
}

pub struct Rrdb {
    convs: Vec<Conv>,
    blocks: usize,
    up: usize,
    shuffle: usize,
    st: Stream,
}

/// The server can cache this mapping without holding VRAM between jobs.
pub struct Checkpoint {
    tensors: SafeTensors,
    plan: Plan,
}

impl Checkpoint {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let tensors = SafeTensors::open(path)?;
        let plan = Plan::read(&tensors)?;
        Ok(Self { tensors, plan })
    }

    pub fn scale(&self) -> usize {
        (1 << self.plan.up) / self.plan.shuffle
    }

    pub fn load(&self) -> Result<Rrdb> {
        let plan = &self.plan;
        let st = Stream::new()?;
        let mut convs = Vec::new();
        for (i, layer) in plan.layers.iter().enumerate() {
            if i % 15 == 0 {
                feedback::update("load_model", i, plan.layers.len())?;
            }
            convs.push(Conv::load(&self.tensors, layer, &st)?);
        }
        Ok(Rrdb { convs, blocks: plan.blocks, up: plan.up, shuffle: plan.shuffle, st })
    }
}

impl Rrdb {
    pub fn scale(&self) -> usize {
        (1 << self.up) / self.shuffle
    }

    fn tile(&self, input: &[f32], mut h: usize, mut w: usize, done: usize, total: usize) -> Result<Vec<f32>> {
        let st = &self.st;
        let buf = DevBuf::alloc_async(input.len() * 2, st)?;
        buf.upload(0, &f16_bytes(input), st)?;
        let first = self.convs[0].run(&buf, h, w, st)?;
        let mut trunk = None;
        let end = 1 + self.blocks * 15;
        for (i, block) in self.convs[1..end].chunks_exact(15).enumerate() {
            feedback::update("upscale", done + i, total)?;
            let skip = trunk.as_ref().unwrap_or(&first);
            let a = dense(&block[..5], skip, h, w, st)?;
            let b = dense(&block[5..10], &a, h, w, st)?;
            let c = dense(&block[10..], &b, h, w, st)?;
            activate(&c, Some(skip), st)?;
            trunk = Some(c);
        }
        let mut x = self.convs[end].run(trunk.as_ref().unwrap(), h, w, st)?;
        k!(gpu_sd_add(x.ptr(), first.ptr(), (x.size() / 2) as i64, s(st)))?;
        drop((first, trunk, buf));
        for conv in &self.convs[end + 1..end + 1 + self.up] {
            let large = DevBuf::alloc_async(x.size() * 4, st)?;
            k!(gpu_sd_upsample(x.ptr(), large.ptr(), 1, h as i32, w as i32, (2 * h) as i32, (2 * w) as i32, conv.input as i32, s(st)))?;
            h *= 2;
            w *= 2;
            x = conv.run(&large, h, w, st)?;
            activate(&x, None, st)?;
        }
        x = self.convs[end + 1 + self.up].run(&x, h, w, st)?;
        activate(&x, None, st)?;
        let y = self.convs[end + 2 + self.up].run(&x, h, w, st)?;
        let mut bytes = vec![0; y.size()];
        y.download(0, &mut bytes, st)?;
        let mut rgb = Vec::with_capacity(h * w * 3);
        for px in bytes.chunks_exact(16) {
            for i in [0, 2, 4] {
                rgb.push(f16::from_le_bytes([px[i], px[i + 1]]).to_f32());
            }
        }
        Ok(rgb)
    }

    /// RGB floats, NHWC. Real-ESRGAN x2 uses pixel_unshuffle before the trunk.
    pub fn frame(&self, pixels: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        let f = self.shuffle;
        let scale = self.scale();
        ensure!(height > 0 && width > 0 && pixels.len() == height * width * 3, "expected an RGB image");
        let tile = 192.min(768 / scale);
        let mut done = 0;
        let total = self.blocks * crate::tiled::upscale_tiles(height, width, tile);
        let mut out = crate::tiled::upscale(height, width, scale, tile, &mut |y, x, h, w| {
            let (ih, iw) = (h.div_ceil(f), w.div_ceil(f));
            let channels = self.convs[0].input;
            let mut input = vec![0.; ih * iw * channels];
            for i in 0..ih {
                for j in 0..iw {
                    for dy in 0..f {
                        for dx in 0..f {
                            // A 2x pixel unshuffle needs even sides. Reflect one pixel at
                            // the boundary, then crop the extra output after inference.
                            let reflect = |i, n: usize| if i < n { i } else { n.saturating_sub(2) };
                            let row = y + reflect(i * f + dy, h);
                            let col = x + reflect(j * f + dx, w);
                            for c in 0..3 {
                                input[(i * iw + j) * channels + c * f * f + dy * f + dx] = pixels[(row * width + col) * 3 + c];
                            }
                        }
                    }
                }
            }
            let mut result = self.tile(&input, ih, iw, done, total)?;
            done += self.blocks;
            feedback::update("upscale", done, total)?;
            if ih * f == h && iw * f == w {
                return Ok(result);
            }
            let pitch = iw * f * scale * 3;
            for r in 0..h * scale {
                result.copy_within(r * pitch..r * pitch + w * scale * 3, r * w * scale * 3);
            }
            result.truncate(h * w * scale * scale * 3);
            Ok(result)
        })?;
        for v in &mut out {
            ensure!(v.is_finite(), "nonfinite output from ESRGAN");
            *v = v.clamp(0., 1.);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::st::TensorInfo;

    // Header only. Validation must reject a bad convolution before uploading weights.
    fn header(channels: usize) -> SafeTensors {
        let mut t = SafeTensors::default();
        let mut add = |key: &str, input, output| {
            for (suffix, shape) in [("weight", vec![output, input, 3, 3]), ("bias", vec![output])] {
                t.tensors.insert(format!("{key}.{suffix}"), TensorInfo { dtype: Dt::F32, shape, file: 0, start: 0, len: 0 });
            }
        };
        add("conv_first", channels, 64);
        for r in 1..=3 {
            for j in 0..5 {
                add(&format!("body.0.rdb{r}.conv{}", j + 1), 64 + j * 32, if j == 4 { 64 } else { 32 });
            }
        }
        for key in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
            add(key, 64, 64);
        }
        add("conv_last", 64, 3);
        t
    }

    #[test]
    fn rrdb_scale_and_incompatible_weights() {
        for (channels, factor) in [(3, 4), (12, 2)] {
            let p = Plan::read(&header(channels)).unwrap();
            assert_eq!((1usize << p.up) / p.shuffle, factor);
        }
        let mut t = header(3);
        let key = "body.0.rdb3.conv5.weight";
        let info = t.tensors[key].clone();
        t.tensors.insert("body.0.rdb1.conv1x1.weight".into(), info);
        assert!(Plan::read(&t).is_err());
        t.tensors.remove("body.0.rdb1.conv1x1.weight");
        t.tensors.get_mut(key).unwrap().shape[1] -= 1;
        assert!(Plan::read(&t).is_err());
        t.tensors.remove(key);
        assert!(Plan::read(&t).is_err());
    }
}
