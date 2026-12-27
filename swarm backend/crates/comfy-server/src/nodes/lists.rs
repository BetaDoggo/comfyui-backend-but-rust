//! ComfyUI's nodes that build, cut and join lists and batches.

use serde_json::Value as Json;
use swarm_engine_api::{Latent, LatentOp, Mask};

use super::pixels::{side, Pixels};
use super::stock::add;
use super::{input_err, ExecContext, NodeError, NodeInputs, NodeOutput, NodeRegistry, NodeResult};
use crate::env::ServerEnv;
use crate::resample::{from_u8, pil_lanczos, to_u8};
use crate::value::Value;

/// A list output, which may be empty: `placeholder` fills the slot then.
fn list(items: Vec<Value>, placeholder: Value) -> NodeResult {
    Ok(NodeOutput::one(placeholder).with_list(0, items))
}

fn images(items: Vec<Pixels>) -> NodeResult {
    list(items.into_iter().map(Pixels::image).collect(), Value::Str(String::new()))
}

/// Every image of a list, each as a batch of its own.
fn singles(i: &NodeInputs, name: &str) -> Result<Vec<Pixels>, NodeError> {
    let mut out = Vec::new();
    for v in i.list(name)? {
        let Value::Image(b) = v else { return Err(input_err(format!("input '{name}' expected Image but got {}", v.type_name()))) };
        let p = Pixels::of(&b);
        out.extend((0..p.n).map(|k| p.one(k)));
    }
    Ok(out)
}

fn count(i: &NodeInputs, name: &str) -> Result<usize, NodeError> {
    Ok(i.int(name)?.max(1) as usize)
}

/// Where `SplitImageToTileList` puts its tiles: `(x, y, right, bottom)`.
fn tiles(w: usize, h: usize, tw: usize, th: usize, overlap: usize) -> Vec<[usize; 4]> {
    let along = |size: usize, tile: usize| {
        let stride = (tile as f64 * 0.25).max(tile as f64 - overlap as f64).round_ties_even().max(1.0) as usize;
        let mut spans = Vec::new();
        for at in (0..size).step_by(stride) {
            let end = (at + tile).min(size);
            spans.push((end.saturating_sub(tile), end));
            if end >= size {
                break;
            }
        }
        spans
    };
    let across = along(w, tw);
    along(h, th).into_iter().flat_map(|(y, y2)| across.iter().map(move |&(x, x2)| [x, y, x2, y2])).collect()
}

fn merge_tiles(i: &NodeInputs) -> NodeResult {
    let mut parts = Vec::new();
    for v in i.list("image_list")? {
        let Value::Image(b) = v else { return Err(input_err("image_list must hold images")) };
        parts.push(Pixels::of(&b));
    }
    let (w, h, overlap) = (count(i, "final_width")?, count(i, "final_height")?, i.int("overlap")?.max(0) as usize);
    let first = parts.first().ok_or_else(|| input_err("no tile is connected"))?;
    let (n, th, tw, c) = (first.n, first.h, first.w, first.c);
    if parts.iter().any(|p| (p.n, p.c) != (n, c)) {
        return Err(input_err("the tiles have different batch sizes or channels"));
    }
    let sine = |size: usize| -> Vec<f32> {
        (0..size).map(|k| if overlap == 0 { 1.0 } else { (std::f64::consts::PI * k as f64 / (size - 1).max(1) as f64).sin().max(1e-5) as f32 }).collect()
    };
    let (wy, wx) = (sine(th), sine(tw));
    let mut canvas = vec![0f32; n * h * w * c];
    let mut weights = vec![0f32; h * w];
    for ([x0, y0, x1, y1], tile) in tiles(w, h, tw, th, overlap).into_iter().zip(&parts) {
        let (rh, rw) = ((y1 - y0).min(tile.h), (x1 - x0).min(tile.w));
        for y in 0..rh {
            for x in 0..rw {
                let weight = wy[y] * wx[x];
                let at = (y + y0) * w + x + x0;
                weights[at] += weight;
                for f in 0..n {
                    let px = &tile.frame(f)[(y * tile.w + x) * c..][..c];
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

fn grid(i: &NodeInputs) -> NodeResult {
    let all = singles(i, "images")?;
    if all.is_empty() {
        return Err(input_err("Cannot create grid from empty image list"));
    }
    let (columns, cw, ch, padding) = (count(i, "columns")?, count(i, "cell_width")?, count(i, "cell_height")?, i.int("padding")?.max(0) as usize);
    let rows = all.len().div_ceil(columns);
    let (w, h) = (columns * (cw + padding) - padding, rows * (ch + padding) - padding);
    let mut out = vec![0u8; w * h * 3];
    for (k, p) in all.iter().enumerate() {
        let cell = pil_lanczos(&to_u8(&p.data), [p.h, p.w, p.c], cw, ch);
        let (x, y) = (k % columns * (cw + padding), k / columns * (ch + padding));
        for (row, line) in cell.chunks_exact(cw * p.c).enumerate() {
            let dst = &mut out[((y + row) * w + x) * 3..][..cw * 3];
            dst.chunks_exact_mut(3).zip(line.chunks_exact(p.c)).for_each(|(d, s)| (0..3).for_each(|c| d[c] = s[c.min(p.c - 1)]));
        }
    }
    Ok(NodeOutput::one(Pixels::new(1, h, w, 3, from_u8(&out)).image()))
}

/// Which of 8x8 grey pixels are above their mean.
fn hash(p: &Pixels) -> u64 {
    let small = pil_lanczos(&to_u8(&p.data), [p.h, p.w, p.c], 8, 8);
    let grey: Vec<u32> = small
        .chunks_exact(p.c)
        .map(|s| if p.c < 3 { s[0] as u32 } else { (s[0] as u32 * 19595 + s[1] as u32 * 38470 + s[2] as u32 * 7471 + 0x8000) >> 16 })
        .collect();
    let sum: u32 = grey.iter().sum();
    grey.iter().fold(0, |h, v| h << 1 | (v * 64 > sum) as u64)
}

/// `RebatchLatents`: latents of one size are joined and cut again, in batches of `size`.
fn rebatch(latents: Vec<Latent>, size: usize, ctx: &ExecContext) -> Result<Vec<Value>, NodeError> {
    let mut out = Vec::new();
    let mut offset = 0i64;
    let mut rest = latents.into_iter().map(|mut l| {
        let n = l.pixel.batch_size.max(1) as i64;
        l.batch_index.get_or_insert_with(|| (offset..offset + n).collect());
        offset += n;
        l
    });
    let mut next = rest.next();
    while let Some(mut joined) = next.take() {
        for l in rest.by_ref() {
            if (l.pixel.width, l.pixel.height) != (joined.pixel.width, joined.pixel.height) {
                next = Some(l);
                break;
            }
            let indices = [&joined, &l].map(|l| l.batch_index.clone().unwrap_or_default()).concat();
            let mask = match (&joined.noise_mask, &l.noise_mask) {
                (None, None) => None,
                (a, b) => Some(join_masks((a, joined.pixel.batch_size), (b, l.pixel.batch_size))?),
            };
            joined = Latent { batch_index: Some(indices), noise_mask: mask, ..ctx.engine.latent_op(&LatentOp::Batch { a: joined, b: l })? };
        }
        let n = joined.pixel.batch_size.max(1);
        for index in (0..n).step_by(size) {
            let length = (size as u32).min(n - index);
            let part = if length == n { joined.clone() } else { ctx.engine.latent_op(&LatentOp::FromBatch { latent: joined.clone(), index, length })? };
            out.push(Value::Latent(part));
        }
    }
    Ok(out)
}

/// Two noise masks, one per latent, with 1 where there is none.
fn join_masks((a, na): (&Option<Mask>, u32), (b, nb): (&Option<Mask>, u32)) -> Result<Mask, NodeError> {
    let like = a.as_ref().or(b.as_ref()).expect("one of them is a mask");
    let (h, w) = (like.height, like.width);
    let mut data = Vec::new();
    for (m, n) in [(a, na.max(1)), (b, nb.max(1))] {
        match m {
            None => data.resize(data.len() + (n * h * w) as usize, 1.0),
            Some(m) if (m.height, m.width) != (h, w) => return Err(input_err("the latents' noise masks have different sizes")),
            Some(m) => (0..n).for_each(|k| data.extend_from_slice(&m.data[(k % m.count * h * w) as usize..][..(h * w) as usize])),
        }
    }
    Ok(Mask { count: na.max(1) + nb.max(1), height: h, width: w, data: data.into() })
}

fn crop_by_boxes(i: &NodeInputs) -> NodeResult {
    let img = Pixels::of(i.image("image")?);
    let boxes = i.get("bboxes").and_then(Value::as_json).ok_or_else(|| input_err("bboxes must be a bounding box"))?;
    // one box, or a list of boxes for each frame
    let frames: Vec<Vec<&Json>> = match boxes {
        Json::Array(all) => all.iter().map(|f| f.as_array().map_or_else(|| vec![f], |f| f.iter().collect())).collect(),
        one => vec![vec![one]],
    };
    let (ow, oh) = (count(i, "output_width")?, count(i, "output_height")?);
    let (padding, pad) = (i.int("padding")?.max(0), i.string("keep_aspect")? == "pad");
    let (iw, ih) = (img.w as i64, img.h as i64);
    let mut crops = Vec::new();
    for f in 0..img.n {
        let Some(boxes) = frames.get(f.min(frames.len().saturating_sub(1))).filter(|b| !b.is_empty()) else { continue };
        let (mut x1, mut y1, mut x2, mut y2) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for b in boxes {
            let at = |name: &str| side(b, name).ok_or_else(|| input_err(format!("a bounding box has no '{name}'")));
            let (x, y) = (at("x")?, at("y")?);
            (x1, y1, x2, y2) = (x1.min(x), y1.min(y), x2.max(x + at("width")?), y2.max(y + at("height")?));
        }
        (x1, y1, x2, y2) = ((x1 - padding).max(0), (y1 - padding).max(0), (x2 + padding).min(iw), (y2 + padding).min(ih));
        if x2 <= x1 || y2 <= y1 {
            let size = (iw.min(ih) as f64 * 0.3) as i64;
            (x1, y1) = (((iw - size) / 2).max(0), (ih as f64 * 0.1) as i64);
            (x2, y2) = ((x1 + size).min(iw), (y1 + size).min(ih));
            if x2 <= x1 || y2 <= y1 {
                crops.push(Pixels::full(1, oh, ow, &vec![0.0; img.c]));
                continue;
            }
        }
        let crop = img.one(f).crop(y1 as usize, x1 as usize, (y2 - y1) as usize, (x2 - x1) as usize)?;
        crops.push(if pad {
            let by = (ow as f64 / crop.w as f64).min(oh as f64 / crop.h as f64);
            let fit = |v: usize| ((v as f64 * by).round_ties_even() as usize).max(1);
            let small = crop.upscale(fit(crop.w), fit(crop.h), "area", false)?;
            let (x, y) = ((ow - small.w) / 2, (oh - small.h) / 2);
            small.pad([x, y, ow - small.w - x, oh - small.h - y], &[0.0; 4])
        } else {
            crop.upscale(ow, oh, "area", false)?
        });
    }
    Ok(NodeOutput::one(if crops.is_empty() { img.image() } else { Pixels::concat(&crops)?.image() }))
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    add(r, env, "CreateList", |i, _| {
        let mut items = Vec::new();
        for (k, _) in i.group("inputs") {
            items.extend(i.list(&format!("inputs.input{k}"))?);
        }
        list(items, Value::Str(String::new()))
    });
    add(r, env, "GetItemFromList", |i, _| {
        let (items, index) = (i.list("list")?, i.int("index")?);
        let at = if index < 0 { index + items.len() as i64 } else { index };
        let item = usize::try_from(at).ok().and_then(|k| items.get(k).cloned());
        Ok(NodeOutput::one(item.ok_or_else(|| input_err(format!("there is no item {index} in a list of {}", items.len())))?))
    });
    add(r, env, "RebatchImages", |i, _| {
        let all = singles(i, "images")?;
        images(all.chunks(count(i, "batch_size")?).map(Pixels::concat).collect::<Result<_, _>>()?)
    });
    add(r, env, "RebatchLatents", |i, ctx| {
        let mut latents = Vec::new();
        for v in i.list("latents")? {
            let Value::Latent(l) = v else { return Err(input_err("latents must hold latents")) };
            latents.push(l);
        }
        list(rebatch(latents, count(i, "batch_size")?, ctx)?, Value::Str(String::new()))
    });
    add(r, env, "MergeImageLists", |i, _| images(singles(i, "images")?));
    add(r, env, "MergeTextLists", |i, _| list(i.list("texts")?, Value::Str(String::new())));
    add(r, env, "ImageGrid", |i, _| grid(i));
    add(r, env, "ImageDeduplication", |i, _| {
        let threshold = i.float("similarity_threshold")?;
        let mut kept: Vec<(u64, Pixels)> = Vec::new();
        for p in singles(i, "images")? {
            let h = hash(&p);
            if !kept.iter().any(|(k, _)| 1.0 - (k ^ h).count_ones() as f64 / 64.0 >= threshold) {
                kept.push((h, p));
            }
        }
        images(kept.into_iter().map(|(_, p)| p).collect())
    });
    add(r, env, "SplitImageToTileList", |i, _| {
        let p = Pixels::of(i.image("image")?);
        let all = tiles(p.w, p.h, count(i, "tile_width")?, count(i, "tile_height")?, i.int("overlap")?.max(0) as usize);
        images(all.into_iter().map(|[x, y, x2, y2]| p.crop(y, x, y2 - y, x2 - x)).collect::<Result<_, _>>()?)
    });
    add(r, env, "ImageMergeTileList", |i, _| merge_tiles(i));
    add(r, env, "CropByBBoxes", |i, _| crop_by_boxes(i));
}
