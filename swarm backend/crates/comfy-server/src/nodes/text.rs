//! ComfyUI's value, logic and text nodes, and SwarmUI's `SwarmInput*`.

use serde_json::{json, Value as Json};

use super::output::output_slot;
use super::stock::{add, read_annotated};
use super::{input_err, NodeError, NodeInputs, NodeOutput, NodeRegistry, NodeResult};
use crate::encode;
use crate::env::ServerEnv;
use crate::python::{self, Arg, Num};
use crate::value::Value;

fn text(s: impl Into<String>) -> NodeResult {
    Ok(NodeOutput::one(Value::Str(s.into())))
}

fn boolean(b: bool) -> NodeResult {
    Ok(NodeOutput::one(Value::Bool(b)))
}

/// A value as Python's `str.format` would take it.
fn arg(v: &Value) -> Result<Arg, NodeError> {
    Ok(match v {
        Value::Int(v) => Arg::Int(*v),
        Value::Float(v) => Arg::Float(*v),
        Value::Bool(v) => Arg::Bool(*v),
        Value::Str(v) => Arg::Str(v.clone()),
        v => Arg::Data(v.as_json().cloned().ok_or_else(|| input_err(format!("a {} has no text form", v.type_name())))?),
    })
}

/// Python's `bool(value)`.
fn truthy(v: &Value) -> Result<bool, NodeError> {
    Ok(match v {
        Value::Int(v) => *v != 0,
        Value::Float(v) => *v != 0.0,
        Value::Bool(v) => *v,
        Value::Str(v) => !v.is_empty(),
        v => match v.as_json() {
            Some(Json::Array(a)) => !a.is_empty(),
            Some(Json::Object(o)) => !o.is_empty(),
            Some(other) => !other.is_null(),
            None => return Err(input_err(format!("a {} is neither true nor false", v.type_name()))),
        },
    })
}

/// What `PreviewAny` shows. ComfyUI prints tensors, for which this gives their size instead.
fn preview(v: Option<&Value>) -> String {
    match v {
        None => "None".into(),
        Some(Value::Image(i)) => format!("IMAGE [{}, {}, {}, {}]", i.count, i.height, i.width, i.channels),
        Some(Value::Mask(m)) => format!("MASK [{}, {}, {}]", m.count, m.height, m.width),
        Some(Value::Audio(a)) => format!("AUDIO [{}, {}], {} Hz", a.channels.len(), a.num_samples(), a.sample_rate),
        Some(Value::Latent(l)) => format!("LATENT for {}x{}, batch of {}", l.pixel.width, l.pixel.height, l.pixel.batch_size),
        Some(v) => match (v.as_json(), arg(v)) {
            (Some(j), _) => python::dumps(j, 4),
            (_, Ok(a)) => a.text(),
            _ => v.type_name().to_string(),
        },
    }
}

fn regex(i: &NodeInputs) -> Result<fancy_regex::Regex, NodeError> {
    python::regex(i.string("regex_pattern")?, i.boolean("case_insensitive")?, i.boolean("multiline")?, i.boolean("dotall")?).map_err(input_err)
}

/// `(text, every result)` of `RegexExtract`.
fn regex_extract(i: &NodeInputs) -> Result<(String, Vec<String>), NodeError> {
    let (re, string, mode) = (regex(i)?, i.string("string")?, i.string("mode")?);
    let index = i.int("group_index")?.max(0) as usize;
    let all = mode.starts_with("All");
    let found = python::find_all(&re, string, if all { usize::MAX } else { 1 }).map_err(input_err)?;
    let has_group = re.captures_len() > index && re.captures_len() > 1;
    let results: Vec<String> = found
        .into_iter()
        .filter_map(|(_, g)| match mode {
            "First Match" => g[0].clone(),
            // `re.findall` gives the groups of a pattern that has some
            "All Matches" => Some(g.get(1).unwrap_or(&g[0]).clone().unwrap_or_default()),
            "First Group" if re.captures_len() > index => Some(g[index].clone().unwrap_or_default()),
            "All Groups" if has_group => Some(g[index].clone().unwrap_or_default()),
            _ => None,
        })
        .collect();
    Ok((results.join("\n"), results))
}

/// The first JSON object found anywhere in `text`.
fn first_object(text: &str) -> Option<Json> {
    text.match_indices('{').find_map(|(at, _)| serde_json::Deserializer::from_str(&text[at..]).into_iter::<Json>().next()?.ok())
}

fn number_convert(v: &Value) -> Result<(f64, i64), NodeError> {
    let whole = |f: f64| if f.abs() < 9.2e18 { Ok(f as i64) } else { Err(input_err(format!("{} is too large for an integer", python::float_repr(f)))) };
    Ok(match v {
        Value::Bool(b) => (*b as i64 as f64, *b as i64),
        Value::Int(v) => (*v as f64, *v),
        Value::Float(v) if v.is_finite() => (*v, whole(*v)?),
        Value::Float(v) => return Err(input_err(format!("Cannot convert non-finite value to number: {}", python::float_repr(*v)))),
        Value::Str(s) => {
            let t = s.trim_matches(python::is_space);
            if t.is_empty() {
                return Err(input_err("Cannot convert empty string to number."));
            }
            let plain = t.replace('_', "");
            let f: f64 = plain.parse().map_err(|_| input_err(format!("Cannot convert string to number: '{s}'")))?;
            if !f.is_finite() {
                return Err(input_err(format!("Cannot convert non-finite value to number: {}", python::float_repr(f))));
            }
            (f, plain.parse().map_or_else(|_| whole(f), Ok)?)
        }
        v => return Err(input_err(format!("Unsupported input type: {}", v.type_name()))),
    })
}

fn math(i: &NodeInputs) -> NodeResult {
    let expression = i.string("expression")?;
    if expression.trim().is_empty() {
        return Err(input_err("Expression cannot be empty."));
    }
    let mut names = Vec::new();
    for name in 'a'..='z' {
        match i.get(&format!("values.{name}")) {
            None => {}
            Some(Value::Int(v)) => names.push((name, Num::Int(*v as i128))),
            Some(Value::Float(v)) => names.push((name, Num::Float(*v))),
            Some(Value::Bool(v)) => names.push((name, Num::Bool(*v))),
            Some(v) => return Err(input_err(format!("input '{name}' is a {}, not a number", v.type_name()))),
        }
    }
    let list = Num::List(names.iter().map(|(_, v)| v.clone()).collect());
    let lookup = |n: &str| if n == "values" { Some(list.clone()) } else { names.iter().find(|(k, _)| k.to_string() == n).map(|(_, v)| v.clone()) };
    let failed = |e: String| input_err(format!("Math Expression '{expression}': {e}"));
    let v = python::evaluate(expression, &lookup).map_err(failed)?;
    let float = v.float().map_err(failed)?;
    if !float.is_finite() {
        return Err(failed("the result is not finite".into()));
    }
    let int = i64::try_from(v.truncated().map_err(failed)?).map_err(|_| failed("the result is too large for an integer".into()))?;
    Ok(NodeOutput::values(vec![Value::Float(float), Value::Int(int), Value::Bool(v.truthy())]))
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    for class in ["PrimitiveInt", "PrimitiveFloat", "PrimitiveString", "PrimitiveStringMultiline", "PrimitiveBoolean"] {
        add(r, env, class, |i, _| Ok(NodeOutput::one(i.get("value").cloned().ok_or_else(|| input_err("required input 'value' is missing"))?)));
    }
    add(r, env, "SeedNode", |i, _| Ok(NodeOutput::one(Value::Int(i.int("seed")?))));
    add(r, env, "PrimitiveBoundingBox", |i, _| {
        Ok(NodeOutput::one(Value::json("BOUNDING_BOX", json!({ "x": i.int("x")?, "y": i.int("y")?, "width": i.int("width")?, "height": i.int("height")? }))))
    });
    add(r, env, "CustomCombo", |i, _| {
        Ok(NodeOutput::values(vec![Value::Str(i.string("choice")?.into()), Value::Int(i.get("index").map_or(Ok(0), |_| i.int("index"))?)]))
    });
    add(r, env, "ResolutionSelector", |i, _| {
        let ratio = i.string("aspect_ratio")?;
        let (w, h) = ratio.split_once(' ').and_then(|(r, _)| r.split_once(':')).and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?))).ok_or_else(|| input_err("bad aspect ratio"))?;
        let multiple = i.int("multiple")?.max(1);
        let scale = (i.float("megapixels")? * 1024.0 * 1024.0 / (w * h)).sqrt();
        let side = |r: f64| Value::Int((r * scale / multiple as f64).round_ties_even() as i64 * multiple);
        Ok(NodeOutput::values(vec![side(w), side(h)]))
    });
    add(r, env, "ColorToRGBInt", |i, _| {
        let color = i.string("color")?;
        let rgba = color.strip_prefix('#').filter(|h| [6, 8].contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit()));
        let hex = rgba.ok_or_else(|| input_err("Color must be in format #RRGGBB or #RRGGBBAA"))?;
        let part = |s: &str| i64::from_str_radix(s, 16).unwrap();
        let alpha = if hex.len() == 8 { part(&hex[6..]) as f64 / 255.0 } else { 1.0 };
        Ok(NodeOutput::values(vec![Value::Int(part(&hex[..6])), Value::Str(color[..7].into()), Value::Float(alpha)]))
    });

    // ------------------------------------------------------------- logic
    add(r, env, "ComfySwitchNode", |i, _| {
        let side = if i.boolean("switch")? { "on_true" } else { "on_false" };
        Ok(NodeOutput::one(i.get(side).cloned().ok_or_else(|| input_err(format!("the switch chose '{side}', which isn't connected")))?))
    });
    add(r, env, "BranchNode", |i, _| {
        let branch = i.string("branch")?;
        let names = i.get("branch_names").and_then(Value::as_json).and_then(Json::as_array).ok_or_else(|| input_err("branch_names must be a list"))?;
        let at = names.iter().position(|n| n == branch).ok_or_else(|| input_err(format!("{branch} is not included in available inputs: {}", python::json_repr(&names.clone().into()))))?;
        Ok(NodeOutput::one(i.get(&format!("autogrow.branch{at}")).cloned().ok_or_else(|| input_err(format!("Selected input {branch} is not connected")))?))
    });
    add(r, env, "ComfyAndNode", |i, _| {
        for (_, v) in i.group("values") {
            if !truthy(v)? {
                return boolean(false);
            }
        }
        boolean(true)
    });
    add(r, env, "ComfyOrNode", |i, _| {
        for (_, v) in i.group("values") {
            if truthy(v)? {
                return boolean(true);
            }
        }
        boolean(false)
    });
    add(r, env, "ComfyNotNode", |i, _| boolean(!truthy(i.get("value").ok_or_else(|| input_err("required input 'value' is missing"))?)?));
    add(r, env, "ComfyNumberConvert", |i, _| {
        let (f, n) = number_convert(i.get("value").ok_or_else(|| input_err("required input 'value' is missing"))?)?;
        Ok(NodeOutput::values(vec![Value::Float(f), Value::Int(n)]))
    });
    add(r, env, "ComfyMathExpression", |i, _| math(i));

    // ------------------------------------------------------------- text
    add(r, env, "StringConcatenate", |i, _| text([i.string("string_a")?, i.string("string_b")?].join(i.string("delimiter")?)));
    add(r, env, "StringSubstring", |i, _| text(python::slice(i.string("string")?, i.int("start")?, i.int("end")?)));
    add(r, env, "StringLength", |i, _| Ok(NodeOutput::one(Value::Int(i.string("string")?.chars().count() as i64))));
    add(r, env, "CaseConverter", |i, _| {
        let s = i.string("string")?;
        text(match i.string("mode")? {
            "UPPERCASE" => s.to_uppercase(),
            "lowercase" => s.to_lowercase(),
            "Capitalize" => python::capitalize(s),
            "Title Case" => python::title(s),
            _ => s.to_string(),
        })
    });
    add(r, env, "StringTrim", |i, _| {
        let s = i.string("string")?;
        text(match i.string("mode")? {
            "Both" => s.trim_matches(python::is_space),
            "Left" => s.trim_start_matches(python::is_space),
            "Right" => s.trim_end_matches(python::is_space),
            _ => s,
        })
    });
    add(r, env, "StringReplace", |i, _| text(i.string("string")?.replace(i.string("find")?, i.string("replace")?)));
    add(r, env, "StringContains", |i, _| {
        let (s, part) = (i.string("string")?, i.string("substring")?);
        boolean(if i.boolean("case_sensitive")? { s.contains(part) } else { s.to_lowercase().contains(&part.to_lowercase()) })
    });
    add(r, env, "StringCompare", |i, _| {
        let fold = |s: &str| Ok::<_, NodeError>(if i.boolean("case_sensitive")? { s.to_string() } else { s.to_lowercase() });
        let (a, b) = (fold(i.string("string_a")?)?, fold(i.string("string_b")?)?);
        boolean(match i.string("mode")? {
            "Starts With" => a.starts_with(&b),
            "Ends With" => a.ends_with(&b),
            _ => a == b,
        })
    });
    add(r, env, "StringFormat", |i, _| {
        for name in 'a'..='z' {
            if let Some(v) = i.get(&format!("values.{name}")) {
                arg(v)?;
            }
        }
        text(python::format(i.string("f_string")?, &|n| arg(i.get(&format!("values.{n}"))?).ok()).map_err(input_err)?)
    });
    // ComfyUI's regex nodes take a pattern that doesn't compile as one that doesn't match. Here it is an error, as it may
    // be one that only this server can't run.
    add(r, env, "RegexMatch", |i, _| boolean(!python::find_all(&regex(i)?, i.string("string")?, 1).map_err(input_err)?.is_empty()));
    add(r, env, "RegexExtract", |i, _| {
        let (first, all) = regex_extract(i)?;
        let mut out = NodeOutput::values(vec![Value::Str(first), Value::Str(String::new())]);
        out.lists.insert(1, all.into_iter().map(Value::Str).collect());
        Ok(out)
    });
    add(r, env, "RegexReplace", |i, _| {
        text(python::substitute(&regex(i)?, i.string("replace")?, i.string("string")?, i.int("count")?.max(0) as usize).map_err(input_err)?)
    });
    add(r, env, "JsonExtractString", |i, _| {
        let found = first_object(i.string("json_string")?).and_then(|o| o.get(i.string("key").ok()?).cloned()).filter(|v| !v.is_null());
        text(found.map(|v| python::json_str(&v)).unwrap_or_default())
    });
    for (class, name) in [("ConvertDictionaryToString", "dictionary"), ("ConvertArrayToString", "array")] {
        add(r, env, class, move |i, _| {
            let data = i.get(name).and_then(Value::as_json).ok_or_else(|| input_err(format!("input '{name}' holds no plain data")))?;
            text(python::dumps(data, i.int("indent")?.max(0) as usize))
        });
    }

    // ComfyUI returns a list with the text in these, though it declares plain text, which is what this gives
    add(r, env, "TextToLowercase", |i, _| text(i.string("texts")?.to_lowercase()));
    add(r, env, "TextToUppercase", |i, _| text(i.string("texts")?.to_uppercase()));
    add(r, env, "StripWhitespace", |i, _| text(i.string("texts")?.trim_matches(python::is_space)));
    add(r, env, "TruncateText", |i, _| text(python::slice(i.string("texts")?, 0, i.int("max_length")?)));
    add(r, env, "AddTextPrefix", |i, _| text(format!("{}{}", i.string("prefix")?, i.string("texts")?)));
    add(r, env, "AddTextSuffix", |i, _| text(format!("{}{}", i.string("texts")?, i.string("suffix")?)));
    add(r, env, "ReplaceText", |i, _| text(i.string("texts")?.replace(i.string("find")?, i.string("replace")?)));

    add(r, env, "PreviewAny", |i, _| {
        let shown = preview(i.get("source"));
        Ok(NodeOutput { ui: Some(json!({ "text": [shown] })), ..NodeOutput::one(Value::Str(shown)) })
    });
    add(r, env, "SaveText", |i, ctx| {
        let (content, format) = (i.string("text")?, i.string("format")?);
        let (dir, subfolder, stem, counter) = output_slot(&ctx.env.output_dir, i.string("filename_prefix")?)?;
        let filename = format!("{stem}_{counter:05}.{format}");
        let pretty = (format == "json").then(|| serde_json::from_str::<Json>(content).ok()).flatten().map(|v| python::dumps(&v, 2));
        std::fs::write(dir.join(&filename), pretty.as_deref().unwrap_or(content)).map_err(anyhow::Error::from)?;
        let ui = json!({ "text": [content], "files": [{ "filename": filename, "subfolder": subfolder, "type": "output" }] });
        Ok(NodeOutput { ui: Some(ui), ..NodeOutput::one(Value::Str(content.into())) })
    });

    // ------------------------------------------------------------- SwarmUI's workflow inputs
    add(r, env, "SwarmInputGroup", |_, _| Ok(NodeOutput::one(Value::json("GROUP", Json::Null))));
    for class in ["SwarmInputInteger", "SwarmInputFloat", "SwarmInputText", "SwarmInputModelName", "SwarmInputBoolean", "SwarmInputDropdown"] {
        add(r, env, class, move |i, _| {
            let v = i.get("value").cloned().ok_or_else(|| input_err("required input 'value' is missing"))?;
            Ok(NodeOutput::values(vec![v; if class == "SwarmInputDropdown" { 2 } else { 1 }]))
        });
    }
    let loader = r.get("CheckpointLoaderSimple").expect("the loaders are registered first");
    add(r, env, "SwarmInputCheckpoint", move |i, ctx| {
        let values = [("ckpt_name".to_string(), Value::Str(i.string("value")?.into()))].into();
        (loader.exec)(&NodeInputs { node_id: i.node_id.clone(), class_type: "CheckpointLoaderSimple".into(), values, lists: Default::default() }, ctx)
    });
    // SwarmUI puts the file in `value`. A run straight from the editor has the one chosen there.
    let bytes = |i: &NodeInputs, env: &ServerEnv, file: &str| match i.opt_string("value")? {
        Some(v) if !v.is_empty() && v != "(Do Not Set Me)" => super::media::b64(v),
        _ => match i.opt_string(file)? {
            Some(name) if !name.is_empty() => read_annotated(env, name),
            _ => Err(input_err(format!("no {file} was given"))),
        },
    };
    add(r, env, "SwarmInputImage", move |i, ctx| {
        let (img, mask) = encode::decode_image(&bytes(i, ctx.env, "image")?)?;
        Ok(NodeOutput::values(vec![Value::Image(img), Value::Mask(mask)]))
    });
    add(r, env, "SwarmInputAudio", move |i, ctx| {
        Ok(NodeOutput::one(Value::Audio(encode::decode_audio(&ctx.env.ffmpeg, &ctx.env.temp_dir, &bytes(i, ctx.env, "audio")?)?)))
    });
    add(r, env, "SwarmInputVideo", move |i, ctx| {
        Ok(NodeOutput::one(Value::Video(encode::decode_video(&ctx.env.ffmpeg, &ctx.env.temp_dir, &bytes(i, ctx.env, "video")?)?)))
    });
}
