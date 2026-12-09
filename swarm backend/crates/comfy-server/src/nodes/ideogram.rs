//! Ideogram 4.6's own nodes, as ComfyUI PR 18322's `comfy_extras/nodes_ideogram4.py` has them:
//! `Ideogram46MagicPrompt`, which writes the JSON caption the model reads with the magic prompt LoRA on its text encoder,
//! and `Ideogram46Snapback`, which puts back the pixels an edit left alone. The schedule is the `ideogram46` scheduler.

use std::io::Cursor;

use serde_json::{Map, Value as Json};
use swarm_engine_api::{ChatRole, ChatTurn, EngineError, ImageBatch, TextGenerateRequest, TextSampling};

use super::ideogram_prompts::{EDIT, T2I_BRIEF, T2I_CAPTION};
use super::{input_err, NodeError, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// Key orders of the captions the DiT was trained on; the LLM sometimes writes keys in another order.
const ELEMENT_KEYS: [&str; 4] = ["type", "text", "desc", "color_palette"];
const INSTRUCTION_KEYS: [&str; 5] =
    ["high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions", "style_that_stay_the_same"];
/// The longest side of a reference the magic prompt sees, as in its training.
const REFERENCE_SIDE: u32 = 1024;

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |_| {
            let names: Vec<String> = (1..=50).map(|i| format!("image{i}")).collect();
            NodeSchema::new("Ideogram46MagicPrompt", "Ideogram 4.6 Magic Prompt", "text")
                .describe("Expands a prompt into the JSON caption Ideogram 4.6 reads, prompted the way the magic prompt LoRA was trained. With reference images it writes an edit instruction caption.")
                .input(link("clip", "CLIP").tooltip("Qwen3-VL-8B with the magic prompt LoRA applied. Encode the caption with the text encoder without the LoRA."))
                .input(string("prompt", "", true))
                .input(int_step("width", 1024, 16, MAX_RESOLUTION, 16).optional().force_input().tooltip("Output size, only its aspect ratio is used and only without reference images. Without width and height the magic prompt picks the framing itself."))
                .input(int_step("height", 1024, 16, MAX_RESOLUTION, 16).optional().force_input())
                .input(int("seed", 0, 0, MAX_SEED))
                .input(int("max_length", 2048, 1, 32768).advanced())
                .input(float("temperature", 0.7, 0.0, 2.0, 0.01).advanced().tooltip("0 is greedy decoding. The defaults are the LoRA's sampling settings."))
                .input(int("top_k", 20, 0, 1000).advanced())
                .input(float("top_p", 0.8, 0.0, 1.0, 0.01).advanced())
                .input(autogrow_names("images", names, link("image", "IMAGE")).optional().tooltip("Reference images, the first is the image being edited. Same order as the ReferenceLatent chain."))
                .output("STRING", "caption")
        },
        |i, ctx| {
            let engine = ctx.engine;
            let clip = i.clip("clip")?;
            let [model] = clip.sources.as_slice() else {
                return Err(input_err(format!("Ideogram46MagicPrompt: the clip should be one text encoder file, not {}", clip.sources.len())));
            };
            if !engine.writes_text(model) {
                return Err(EngineError::Unsupported(format!("the magic prompt with {}: it needs a text encoder that writes text, the int8 Qwen3-VL 8B", model.name)).into());
            }
            let prompt = i.string("prompt")?.to_string();
            let sampling = TextSampling {
                temperature: i.float("temperature")?,
                top_k: i.int("top_k")?.clamp(0, u32::MAX as i64) as u32,
                top_p: i.float("top_p")?,
                // clip.generate's defaults, which the node leaves
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                seed: i.int("seed")? as u64,
            };
            let max_length = i.int("max_length")?;
            if !(1..=32768).contains(&max_length) {
                return Err(input_err(format!("Ideogram46MagicPrompt: max_length must be 1 to 32768, not {max_length}")));
            }
            // every frame of every input, in order
            let images: Vec<ImageBatch> = i.group("images").into_iter()
                .filter_map(|(_, v)| if let Value::Image(b) = v { Some(b) } else { None })
                .flat_map(|b| (0..b.count).map(move |k| b.slice(k, 1)))
                .collect();
            let mut generate = |system: &str, text: String, references: Vec<ImageBatch>| -> Result<Json, NodeError> {
                let req = TextGenerateRequest {
                    model: model.clone(),
                    turns: vec![ChatTurn { role: ChatRole::System, text: system.to_string() }, ChatTurn { role: ChatRole::User, text }],
                    max_tokens: max_length as u32,
                    thinking: false,
                    sampling,
                    patches: clip.patches.clone(),
                    images: references,
                };
                let reply = engine.generate_text(&req, ctx)?;
                let out = reply.text.trim();
                serde_json::from_str(out).map_err(|_| {
                    let start: String = out.chars().take(500).collect();
                    input_err(format!("The magic prompt returned no valid JSON, try another seed or a higher max_length: {start}"))
                })
            };

            let caption = if !images.is_empty() {
                let ratios: Vec<String> = images.iter().enumerate().map(|(n, im)| format!("  image {}: {}", n + 1, aspect_ratio(im.width, im.height))).collect();
                let text = format!("REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{prompt}", ratios.join("\n"));
                let references = images.iter().map(reference).collect::<Result<Vec<_>, _>>()?;
                let out = generate(EDIT, text, references)?;
                // target_canvas is not read, the output size comes from the latent
                let Some(Json::Object(instruction)) = out.get("instruction_caption") else {
                    return Err(input_err(format!("The magic prompt wrote no instruction_caption: {}", start_of(&out))));
                };
                let mut kept = Map::new();
                for k in INSTRUCTION_KEYS {
                    let Some(v) = instruction.get(k) else { continue };
                    let v = match v {
                        Json::Array(entries) => Json::Array(entries.iter().map(|entry| {
                            let Json::Object(entry) = entry else {
                                return Err(input_err(format!("The magic prompt wrote a {k} entry that isn't an object: {entry}")));
                            };
                            Ok(Json::Object(["type", "desc"].iter().filter_map(|e| Some((e.to_string(), entry.get(*e)?.clone()))).collect()))
                        }).collect::<Result<_, NodeError>>()?),
                        other => other.clone(),
                    };
                    kept.insert(k.to_string(), v);
                }
                let mut caption = Map::new();
                caption.insert("instruction_caption".into(), Json::Object(kept));
                Json::Object(caption)
            } else {
                let ratio = match (i.get("width"), i.get("height")) {
                    (Some(_), Some(_)) => aspect_ratio(i.uint("width")?, i.uint("height")?),
                    _ => "auto".to_string(),
                };
                let brief = generate(T2I_BRIEF, format!("Aspect ratio: {ratio}\nPrompt: {prompt}"), Vec::new())?;
                let brief = match brief.get("prompt") {
                    Some(Json::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => return Err(input_err(format!("The magic prompt's brief has no prompt: {}", start_of(&brief)))),
                };
                let Json::Object(mut caption) = generate(T2I_CAPTION, format!("Aspect ratio: {ratio}\nPrompt: {brief}"), Vec::new())? else {
                    return Err(input_err("The magic prompt's caption isn't a JSON object"));
                };
                caption.shift_remove("aspect_ratio");
                if let Some(Json::Object(composition)) = caption.get_mut("compositional_deconstruction") {
                    if let Some(Json::Array(elements)) = composition.get_mut("elements") {
                        for e in elements.iter_mut() {
                            let Json::Object(fields) = e else {
                                return Err(input_err(format!("The magic prompt wrote an element that isn't an object: {e}")));
                            };
                            // the trained key order first, then the rest as written; no boxes
                            let mut ordered = Map::new();
                            for k in ELEMENT_KEYS.iter().copied().chain(fields.keys().map(String::as_str)) {
                                if k != "bbox" && !ordered.contains_key(k) {
                                    if let Some(v) = fields.get(k) {
                                        ordered.insert(k.to_string(), v.clone());
                                    }
                                }
                            }
                            *fields = ordered;
                        }
                    }
                }
                Json::Object(caption)
            };
            // json.dumps(ensure_ascii=False, separators=(",", ":"))
            let text = serde_json::to_string(&caption).map_err(|e| NodeError::Other(e.into()))?;
            Ok(NodeOutput::one(Value::Str(text)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("Ideogram46Snapback", "Ideogram 4.6 Snapback", "image/postprocessing")
                .describe("Restores the pixels an edit did not change from the reference, so they don't drift over repeated edits. An edit that changes the whole image only slightly, such as a subtle restyle, can be partly reverted. An image generated at the reference size floored to multiples of 32 is first resized back to the reference size; images of any other size pass through unchanged.")
                .input(link("image", "IMAGE").tooltip("The decoded edit."))
                .input(link("reference", "IMAGE").tooltip("The image being edited (the first reference)."))
                .input(link("mask", "MASK").optional().tooltip("Areas that always keep the edited pixels."))
                .input(float("change_threshold", 15.0, 0.0, 255.0, 0.5).advanced().tooltip("Mean RGB difference (0-255), after blurring, from which a pixel counts as changed."))
                .input(float("blur", 8.0, 0.0, 64.0, 0.5).advanced().tooltip("Gaussian sigma of the difference before the threshold."))
                .input(float("feather", 60.0, 0.0, 512.0, 1.0).advanced().tooltip("Width in pixels of the blend from the changed areas to the reference."))
                .input(boolean("shade_match", true).advanced().tooltip("Shift the edit's colors to match the reference just outside the changed areas."))
                .output("IMAGE", "IMAGE")
        },
        |i, _ctx| {
            let image = i.image("image")?;
            let reference = i.image("reference")?;
            let opts = Snapback {
                threshold: i.float("change_threshold")? as f32,
                blur: i.float("blur")?,
                feather: i.float("feather")? as f32,
                shade_match: i.boolean("shade_match")?,
            };
            let (h, w) = (reference.height as usize, reference.width as usize);
            let (ih, iw) = (image.height as usize, image.width as usize);
            let mut frames: Vec<Vec<f32>> = (0..image.count).map(|k| rgb(image, k)).collect();
            if (ih, iw) == (h / 32 * 32, w / 32 * 32) && (ih, iw) != (h, w) {
                // generated on the 32 px reference grid: back to the reference size, as Ideogram does before snapback
                for f in &mut frames {
                    *f = bicubic(f, ih, iw, h, w);
                }
            } else if (ih, iw) != (h, w) {
                return Ok(NodeOutput::one(Value::Image(image.clone())));
            }
            let masks: Vec<Vec<f32>> = match i.opt_mask("mask")? {
                Some(m) => (0..m.count as usize).map(|k| {
                    let (mh, mw) = (m.height as usize, m.width as usize);
                    let plane = &m.data[k * mh * mw..(k + 1) * mh * mw];
                    if (mh, mw) == (h, w) { plane.to_vec() } else { nearest(plane, mh, mw, h, w) }
                }).collect(),
                None => Vec::new(),
            };
            let reference = rgb(reference, 0);
            let mut data = Vec::with_capacity(frames.len() * h * w * 3);
            for (k, f) in frames.iter().enumerate() {
                let mask = (!masks.is_empty()).then(|| masks[k.min(masks.len() - 1)].as_slice());
                data.extend(snapback(f, &reference, mask, h, w, &opts));
            }
            Ok(NodeOutput::one(Value::Image(ImageBatch::from_f32(frames.len() as u32, h as u32, w as u32, 3, data))))
        },
    );
}

/// The start of a reply, for an error.
fn start_of(v: &Json) -> String {
    v.to_string().chars().take(500).collect()
}

/// Lowest terms, clamped to 1:6..6:1 as in training.
fn aspect_ratio(width: u32, height: u32) -> String {
    if width > 6 * height {
        return "6:1".into();
    }
    if height > 6 * width {
        return "1:6".into();
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let d = a.max(1);
    format!("{}:{}", width / d, height / d)
}

/// A frame's first three channels, f32 [h][w][3].
fn rgb(b: &ImageBatch, k: u32) -> Vec<f32> {
    let c = b.channels as usize;
    b.frame_f32(k).chunks_exact(c).flat_map(|px| [0, 1, 2].map(|j| px[j.min(c - 1)])).collect()
}

/// A reference as the magic prompt was trained on it: shrunk to at most 1024 pixels on its long side with PIL's
/// `thumbnail` and re-encoded as JPEG at quality 90. The resize follows PIL's bicubic; the JPEG is this server's codec, so
/// its pixels are close to PIL's, not the same.
fn reference(b: &ImageBatch) -> Result<ImageBatch, NodeError> {
    let (w, h) = (b.width, b.height);
    if w.max(h) <= REFERENCE_SIDE {
        return Ok(b.clone());
    }
    let u8s: Vec<u8> = rgb(b, 0).iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect();
    let (tw, th) = thumbnail_size(w, h, REFERENCE_SIDE);
    let small = pil_bicubic(&u8s, w as usize, h as usize, tw as usize, th as usize);
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(Cursor::new(&mut jpeg), 90)
        .encode(&small, tw, th, image::ExtendedColorType::Rgb8)
        .map_err(|e| NodeError::Other(e.into()))?;
    let back = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg).map_err(|e| NodeError::Other(e.into()))?.to_rgb8();
    let data = back.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
    Ok(ImageBatch::from_f32(1, back.height(), back.width(), 3, data))
}

/// `Image.thumbnail((side, side))`'s size: the aspect kept, each side rounded the way that keeps it best.
fn thumbnail_size(w: u32, h: u32, side: u32) -> (u32, u32) {
    let (x, y) = (side as f64, side as f64);
    let aspect = w as f64 / h as f64;
    let pick = |n: f64, err: &dyn Fn(f64) -> f64| -> u32 {
        let (lo, hi) = (n.floor(), n.ceil());
        // min() keeps the first of equals: the floor
        let best = if err(hi) < err(lo) { hi } else { lo };
        best.max(1.0) as u32
    };
    if x / y >= aspect {
        (pick(y * aspect, &|n| (aspect - n / y).abs()), side)
    } else {
        (side, pick(x / aspect, &|n| if n == 0.0 { 0.0 } else { (aspect - x / n).abs() }))
    }
}

/// PIL's `Image.resize` with `BICUBIC` (a = -0.5) on RGB bytes: its fixed-point convolution, widened by the scale when
/// shrinking, horizontal then vertical, each pass rounded to bytes. For a shrink of 4 times or more (a picture 4096 pixels
/// or more on a side), PIL's `reducing_gap` first averages blocks of pixels, which this leaves out: there it differs more.
fn pil_bicubic(src: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    const BITS: u32 = 22;
    let filter = |x: f64| {
        let (a, x) = (-0.5, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    // per output pixel: the first input and the fixed-point weights
    let coeffs = |n_in: usize, n_out: usize| -> Vec<(usize, Vec<i64>)> {
        let scale = n_in as f64 / n_out as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        (0..n_out).map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
            let k: Vec<f64> = (lo..hi).map(|x| filter((x as f64 - center + 0.5) * ss)).collect();
            let total: f64 = k.iter().sum();
            let k = k.iter().map(|v| {
                let v = if total != 0.0 { v / total } else { *v };
                (v * (1i64 << BITS) as f64 + if v < 0.0 { -0.5 } else { 0.5 }) as i64
            }).collect();
            (lo, k)
        }).collect()
    };
    let clip8 = |v: i64| (v >> BITS).clamp(0, 255) as u8;
    let horizontal = coeffs(w, tw);
    let mut mid = vec![0u8; h * tw * 3];
    for y in 0..h {
        for (x, (lo, k)) in horizontal.iter().enumerate() {
            for c in 0..3 {
                let mut ss: i64 = 1 << (BITS - 1);
                for (j, kk) in k.iter().enumerate() {
                    ss += src[(y * w + lo + j) * 3 + c] as i64 * kk;
                }
                mid[(y * tw + x) * 3 + c] = clip8(ss);
            }
        }
    }
    let vertical = coeffs(h, th);
    let mut out = vec![0u8; th * tw * 3];
    for (y, (lo, k)) in vertical.iter().enumerate() {
        for x in 0..tw {
            for c in 0..3 {
                let mut ss: i64 = 1 << (BITS - 1);
                for (j, kk) in k.iter().enumerate() {
                    ss += mid[((lo + j) * tw + x) * 3 + c] as i64 * kk;
                }
                out[(y * tw + x) * 3 + c] = clip8(ss);
            }
        }
    }
    out
}

/// torch's `F.interpolate(mode="bicubic", align_corners=False)` of an RGB frame, then clamped to 0..1.
fn bicubic(src: &[f32], h: usize, w: usize, th: usize, tw: usize) -> Vec<f32> {
    const A: f32 = -0.75;
    let weights = |t: f32| {
        let (x1, x2) = (t + 1.0, 1.0 - t);
        let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
        let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        [far(x1), near(t), near(x2), far(2.0 - t)]
    };
    let taps = |n_in: usize, n_out: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out).map(|o| {
            let real = scale * (o as f32 + 0.5) - 0.5;
            let i = real.floor();
            let idx = [-1i64, 0, 1, 2].map(|d| (i as i64 + d).clamp(0, n_in as i64 - 1) as usize);
            (idx, weights(real - i))
        }).collect()
    };
    let (ys, xs) = (taps(h, th), taps(w, tw));
    let mut out = vec![0f32; th * tw * 3];
    for (y, (yi, yw)) in ys.iter().enumerate() {
        for (x, (xi, xw)) in xs.iter().enumerate() {
            for c in 0..3 {
                let mut v = 0f32;
                for (a, wy) in yi.iter().zip(yw) {
                    let row: f32 = xi.iter().zip(xw).map(|(b, wx)| src[(a * w + b) * 3 + c] * wx).sum();
                    v += row * wy;
                }
                out[(y * tw + x) * 3 + c] = v.clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// torch's `F.interpolate(mode="nearest")` of a plane.
fn nearest(src: &[f32], h: usize, w: usize, th: usize, tw: usize) -> Vec<f32> {
    let pick = |o: usize, n_in: usize, n_out: usize| ((o as f32 * (n_in as f32 / n_out as f32)).floor() as usize).min(n_in - 1);
    (0..th).flat_map(|y| (0..tw).map(move |x| src[pick(y, h, th) * w + pick(x, w, tw)])).collect()
}

struct Snapback {
    /// On the 0..255 scale.
    threshold: f32,
    blur: f64,
    feather: f32,
    shade_match: bool,
}

/// Ideogram's diff snapback of one RGB frame against the reference, both [h][w][3] in 0..1.
fn snapback(image: &[f32], reference: &[f32], mask: Option<&[f32]>, h: usize, w: usize, o: &Snapback) -> Vec<f32> {
    let n = h * w;
    let mut diff: Vec<f32> = (0..n).map(|p| {
        let d: f32 = (0..3).map(|c| (image[p * 3 + c] - reference[p * 3 + c]).abs()).sum();
        d / 3.0 * 255.0
    }).collect();
    if o.blur > 0.0 {
        // the kernel size OpenCV picks for a float sigma
        let k = ((o.blur * 8.0 + 1.0).round_ties_even() as usize) | 1;
        diff = gaussian_blur(&diff, h, w, k, o.blur);
    }
    let mut core: Vec<bool> = diff.iter().map(|&d| d >= o.threshold).collect();
    if let Some(m) = mask {
        for (c, &v) in core.iter_mut().zip(m) {
            *c |= v > 0.5;
        }
    }
    if !core.iter().any(|&c| c) {
        return reference.to_vec();
    }
    let dist = distance_to(&core, h, w);
    let a: Vec<f32> = if o.feather > 0.0 {
        dist.iter().map(|&d| {
            let a = (1.0 - d / o.feather).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        }).collect()
    } else {
        core.iter().map(|&c| c as u8 as f32).collect()
    };
    let mut edit = image.to_vec();
    if o.shade_match {
        let reach = ((o.feather as f64).round_ties_even() as f32).max(1.0);
        let ring: Vec<usize> = (0..n).filter(|&p| dist[p] > 0.0 && dist[p] <= reach).collect();
        if ring.len() > 50 {
            let lab: Vec<[f32; 3]> = (0..n).map(|p| rgb_to_lab([edit[p * 3], edit[p * 3 + 1], edit[p * 3 + 2]])).collect();
            let mut shift = [0f64; 3];
            for &p in &ring {
                let r = rgb_to_lab([reference[p * 3], reference[p * 3 + 1], reference[p * 3 + 2]]);
                for c in 0..3 {
                    shift[c] += (r[c] - lab[p][c]) as f64;
                }
            }
            let shift = shift.map(|s| (s / ring.len() as f64) as f32);
            for (p, l) in lab.iter().enumerate() {
                let v = lab_to_rgb([l[0] + shift[0], l[1] + shift[1], l[2] + shift[2]]);
                edit[p * 3..p * 3 + 3].copy_from_slice(&v);
            }
        }
    }
    (0..n * 3).map(|i| reference[i] + a[i / 3] * (edit[i] - reference[i])).collect()
}

/// kornia's `gaussian_blur2d(border_type="reflect")` of a plane: a normalized `k`-tap kernel, rows then columns, the
/// border mirrored without repeating its edge.
fn gaussian_blur(src: &[f32], h: usize, w: usize, k: usize, sigma: f64) -> Vec<f32> {
    let half = (k / 2) as i64;
    let g: Vec<f64> = (0..k as i64).map(|i| (-((i - half) as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let total: f64 = g.iter().sum();
    let g: Vec<f32> = g.iter().map(|v| (v / total) as f32).collect();
    let reflect = |mut i: i64, n: usize| -> usize {
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let period = 2 * (n - 1);
        i = i.rem_euclid(period);
        (if i >= n { period - i } else { i }) as usize
    };
    let mut mid = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            mid[y * w + x] = g.iter().enumerate().map(|(j, gj)| src[y * w + reflect(x as i64 + j as i64 - half, w)] * gj).sum();
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = g.iter().enumerate().map(|(j, gj)| mid[reflect(y as i64 + j as i64 - half, h) * w + x] * gj).sum();
        }
    }
    out
}

/// scipy's `distance_transform_edt(~core)`: each pixel's Euclidean distance to the nearest core pixel, 0 on the core.
/// Felzenszwalb and Huttenlocher's exact transform, columns then rows.
fn distance_to(core: &[bool], h: usize, w: usize) -> Vec<f32> {
    const FAR: f64 = 1e20;
    let mut d: Vec<f64> = core.iter().map(|&c| if c { 0.0 } else { FAR }).collect();
    let line = |f: &[f64]| -> Vec<f64> {
        let n = f.len();
        let (mut v, mut z) = (vec![0usize; n], vec![0f64; n + 1]);
        let mut k = 0usize;
        z[0] = f64::NEG_INFINITY;
        z[1] = f64::INFINITY;
        for q in 1..n {
            // z[0] is minus infinity, so k never goes below 0
            let s = loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
                if s > z[k] {
                    break s;
                }
                k -= 1;
            };
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
        }
        k = 0;
        (0..n).map(|q| {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            ((q as f64 - p as f64).powi(2) + f[p]).min(FAR)
        }).collect()
    };
    for x in 0..w {
        let col: Vec<f64> = (0..h).map(|y| d[y * w + x]).collect();
        for (y, v) in line(&col).into_iter().enumerate() {
            d[y * w + x] = v;
        }
    }
    for y in 0..h {
        let row = line(&d[y * w..(y + 1) * w]);
        d[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    d.iter().map(|v| v.sqrt() as f32).collect()
}

/// D65 white, kornia's.
const WHITE: [f32; 3] = [0.95047, 1.0, 1.08883];

/// kornia's `rgb_to_lab` of one pixel.
fn rgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let lin = rgb.map(|v| if v > 0.04045 { ((v + 0.055) / 1.055).powf(2.4) } else { v / 12.92 });
    let [r, g, b] = lin;
    let xyz = [
        0.412453 * r + 0.357580 * g + 0.180423 * b,
        0.212671 * r + 0.715160 * g + 0.072169 * b,
        0.019334 * r + 0.119193 * g + 0.950227 * b,
    ];
    let f = |i: usize| {
        let v = xyz[i] / WHITE[i];
        if v > 0.008856 { v.max(0.008856).powf(1.0 / 3.0) } else { 7.787 * v + 4.0 / 29.0 }
    };
    let (x, y, z) = (f(0), f(1), f(2));
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

/// kornia's `lab_to_rgb(clip=True)` of one pixel.
fn lab_to_rgb(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = lab[1] / 500.0 + fy;
    let fz = (fy - lab[2] / 200.0).max(0.0);
    let xyz: Vec<f32> = [fx, fy, fz].iter().zip(WHITE).map(|(&f, white)| (if f > 0.2068966 { f.powi(3) } else { (f - 4.0 / 29.0) / 7.787 }) * white).collect();
    let (x, y, z) = (xyz[0], xyz[1], xyz[2]);
    let lin = [
        3.2404813432005266 * x - 1.5371515162713185 * y - 0.4985363261688878 * z,
        -0.9692549499965682 * x + 1.8759900014898907 * y + 0.0415559265582928 * z,
        0.0556466391351772 * x - 0.2040413383665112 * y + 1.0573110696453443 * z,
    ];
    lin.map(|v| {
        let v = if v > 0.0031308 { 1.055 * v.max(0.0031308).powf(1.0 / 2.4) - 0.055 } else { 12.92 * v };
        v.clamp(0.0, 1.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_ratios_are_in_lowest_terms_and_clamped() {
        assert_eq!(aspect_ratio(1024, 768), "4:3");
        assert_eq!(aspect_ratio(1000, 100), "6:1");
        assert_eq!(aspect_ratio(100, 1000), "1:6");
    }

    #[test]
    fn thumbnails_keep_the_aspect() {
        assert_eq!(thumbnail_size(2048, 1536, 1024), (1024, 768));
        assert_eq!(thumbnail_size(1500, 3000, 1024), (512, 1024));
    }

    #[test]
    fn distances_are_euclidean() {
        let (h, w) = (5, 7);
        let mut core = vec![false; h * w];
        core[2 * w + 3] = true;
        let d = distance_to(&core, h, w);
        for y in 0..h {
            for x in 0..w {
                let want = (((y as f32 - 2.0).powi(2) + (x as f32 - 3.0).powi(2)) as f32).sqrt();
                assert!((d[y * w + x] - want).abs() < 1e-5, "{y},{x}: {} vs {want}", d[y * w + x]);
            }
        }
    }

    #[test]
    fn lab_goes_there_and_back() {
        for px in [[0.2f32, 0.5, 0.8], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.9, 0.1, 0.3]] {
            let back = lab_to_rgb(rgb_to_lab(px));
            for c in 0..3 {
                assert!((back[c] - px[c]).abs() < 1e-3, "{px:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn an_unchanged_edit_is_the_reference() {
        let (h, w) = (8, 8);
        let reference: Vec<f32> = (0..h * w * 3).map(|i| (i % 7) as f32 / 7.0).collect();
        let o = Snapback { threshold: 15.0, blur: 1.0, feather: 4.0, shade_match: true };
        assert_eq!(snapback(&reference, &reference, None, h, w, &o), reference);
    }

    #[test]
    fn bicubic_keeps_a_flat_image() {
        let src = vec![0.25f32; 4 * 6 * 3];
        assert!(bicubic(&src, 4, 6, 5, 7).iter().all(|v| (v - 0.25).abs() < 1e-6));
    }
}
