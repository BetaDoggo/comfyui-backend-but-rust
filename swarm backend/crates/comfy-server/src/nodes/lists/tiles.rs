//! ComfyUI tile placement and weighted reconstruction.
use super::{count, images, input_err, ExecContext, NodeInputs, NodeOutput, NodeResult, Pixels};

#[derive(Clone, Copy)]
struct Axis {
    size: usize,
    tile: usize,
    stride: usize,
}

impl Axis {
    fn new(size: usize, tile: usize, overlap: usize) -> Self {
        let stride = (tile as f64 * 0.25).max(tile as f64 - overlap as f64).round_ties_even().max(1.0) as usize;
        Self { size, tile, stride }
    }

    fn count(self) -> usize {
        self.size.saturating_sub(self.tile).div_ceil(self.stride) + 1
    }

    fn spans(self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.count()).map(move |k| {
            let end = (k * self.stride + self.tile).min(self.size);
            (end.saturating_sub(self.tile), end)
        })
    }
}

fn positions(x: Axis, y: Axis) -> impl Iterator<Item = [usize; 4]> {
    y.spans().flat_map(move |(y, y2)| x.spans().map(move |(x, x2)| [x, y, x2, y2]))
}

pub(super) fn split(i: &NodeInputs, ctx: &ExecContext) -> NodeResult {
    let image = i.image("image")?;
    let overlap = i.int("overlap")?.max(0) as usize;
    let x = Axis::new(image.width as usize, count(i, "tile_width")?, overlap);
    let y = Axis::new(image.height as usize, count(i, "tile_height")?, overlap);
    let n = x.count().checked_mul(y.count()).and_then(|k| k.checked_mul(image.count as usize))
        .ok_or_else(|| input_err("too many image tiles"))?;
    ctx.env.frame_limit.elements::<f32>([n, y.tile.min(y.size), x.tile.min(x.size), image.channels as usize]).map_err(input_err)?;
    let p = Pixels::of(image);
    let mut parts = Vec::new();
    for [x, y, right, bottom] in positions(x, y) {
        ctx.check_interrupt()?;
        parts.push(p.crop(y, x, bottom - y, right - x)?);
    }
    images(parts)
}

pub(super) fn merge(i: &NodeInputs, ctx: &ExecContext) -> NodeResult {
    let parts = super::image_inputs(i, "image_list")?;
    let (w, h, overlap) = (count(i, "final_width")?, count(i, "final_height")?, i.int("overlap")?.max(0) as usize);
    let first = parts.first().ok_or_else(|| input_err("no tile is connected"))?;
    let (n, th, tw, c) = (first.count as usize, first.height as usize, first.width as usize, first.channels as usize);
    if n == 0 || th == 0 || tw == 0 || c == 0 {
        return Err(input_err("cannot merge empty tiles"));
    }
    if parts.iter().any(|p| (p.count as usize, p.channels as usize) != (n, c)) {
        return Err(input_err("the tiles have different batch sizes or channels"));
    }
    let len = ctx.env.frame_limit.elements::<f32>([n, h, w, c]).map_err(input_err)?;
    let (x, y) = (Axis::new(w, tw, overlap), Axis::new(h, th, overlap));
    let expected = x.count() * y.count();
    if parts.len() < expected {
        return Err(input_err(format!("expected {expected} tiles, received {}", parts.len())));
    }
    // ComfyUI accepts surplus tiles when re-merging with a smaller overlap.
    if parts.len() > expected {
        tracing::warn!(expected, received = parts.len(), "only the first tiles fit the requested canvas");
    }
    let sine = |size: usize| -> Vec<f32> {
        (0..size).map(|k| if overlap == 0 { 1.0 } else { (std::f64::consts::PI * k as f64 / (size - 1).max(1) as f64).sin().max(1e-5) as f32 }).collect()
    };
    let (wy, wx) = (sine(th), sine(tw));
    let mut canvas = vec![0f32; len];
    let mut weights = vec![0f32; h * w];
    for ([x0, y0, x1, y1], tile) in positions(x, y).zip(parts) {
        ctx.check_interrupt()?;
        let (rh, rw) = (y1 - y0, x1 - x0);
        if (tile.height as usize) < rh || (tile.width as usize) < rw {
            return Err(input_err("a tile is smaller than its assigned window"));
        }
        for f in 0..n {
            let frame = tile.frame_f32(f as u32);
            for y in 0..rh {
                for x in 0..rw {
                    let weight = wy[y] * wx[x];
                    let at = (y + y0) * w + x + x0;
                    if f == 0 {
                        weights[at] += weight;
                    }
                    let px = &frame[(y * tile.width as usize + x) * c..][..c];
                    canvas[(f * h * w + at) * c..][..c].iter_mut().zip(px).for_each(|(o, v)| *o += v * weight);
                }
            }
        }
    }
    canvas.chunks_exact_mut(c).enumerate().for_each(|(k, px)| {
        let weight = weights[k % (h * w)];
        if weight != 0.0 {
            px.iter_mut().for_each(|v| *v /= weight);
        }
    });
    Ok(NodeOutput::one(Pixels::new(n, h, w, c, canvas).image()))
}

#[test]
fn tile_windows_end_at_the_edge() {
    assert_eq!(Axis::new(52, 20, 6).spans().collect::<Vec<_>>(), [(0, 20), (14, 34), (28, 48), (32, 52)]);
    assert_eq!(Axis::new(12, 20, 6).spans().collect::<Vec<_>>(), [(0, 12)]);
    assert_eq!(Axis::new(32, 16, 0).count(), 2);
    assert_eq!(Axis::new(32, 16, 60).count(), 5);
}
