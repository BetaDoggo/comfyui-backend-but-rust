//! The bits of Python that ComfyUI's text and logic nodes show through: how values print, `json.dumps`, `str.format`,
//! regular expressions, and the arithmetic of `simpleeval` for `ComfyMathExpression`.

use serde_json::Value as Json;

type Res<T> = Result<T, String>;

/// `repr(float)`: the shortest digits, in exponent form below 1e-4 and from 1e16.
pub fn float_repr(f: f64) -> String {
    if !f.is_finite() {
        return if f.is_nan() { "nan".into() } else if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if f != 0.0 && !(-4..16).contains(&exp) {
        return format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let plain = format!("{f}");
    if plain.contains('.') { plain } else { format!("{plain}.0") }
}

fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => out.extend(['\\', c]),
            c if (c as u32) < 32 || c as u32 == 127 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `repr` of JSON data as Python holds it.
pub fn json_repr(v: &Json) -> String {
    match v {
        Json::Null => "None".into(),
        Json::Bool(b) => if *b { "True" } else { "False" }.into(),
        Json::Number(n) if n.is_f64() => float_repr(n.as_f64().unwrap()),
        Json::Number(n) => n.to_string(),
        Json::String(s) => str_repr(s),
        Json::Array(a) => format!("[{}]", a.iter().map(json_repr).collect::<Vec<_>>().join(", ")),
        Json::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", str_repr(k), json_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// `str(value)` of JSON data.
pub fn json_str(v: &Json) -> String {
    v.as_str().map(str::to_string).unwrap_or_else(|| json_repr(v))
}

/// `json.dumps(v, ensure_ascii=False, indent=indent)`, with 0 for no indent.
pub fn dumps(v: &Json, indent: usize) -> String {
    fn go(v: &Json, indent: usize, depth: usize, out: &mut String) {
        let line = |out: &mut String, depth: usize| {
            if indent > 0 {
                out.push('\n');
                out.push_str(&" ".repeat(indent * depth));
            }
        };
        let comma = if indent > 0 { "," } else { ", " };
        match v {
            Json::Number(n) if n.is_f64() => out.push_str(&float_repr(n.as_f64().unwrap())),
            Json::Array(a) if !a.is_empty() => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    out.push_str(if i > 0 { comma } else { "" });
                    line(out, depth + 1);
                    go(x, indent, depth + 1, out);
                }
                line(out, depth);
                out.push(']');
            }
            Json::Object(o) if !o.is_empty() => {
                out.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    out.push_str(if i > 0 { comma } else { "" });
                    line(out, depth + 1);
                    out.push_str(&Json::from(k.as_str()).to_string());
                    out.push_str(": ");
                    go(x, indent, depth + 1, out);
                }
                line(out, depth);
                out.push('}');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut out = String::new();
    go(v, indent, 0, &mut out);
    out
}

/// What `str.strip()` takes off.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `str.title()`
pub fn title(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        if inside { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
        inside = c.is_lowercase() || c.is_uppercase();
    }
    out
}

/// `str.capitalize()`
pub fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map(|c| c.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()).unwrap_or_default()
}

/// `s[start:end]`, by character, negative from the end.
pub fn slice(s: &str, start: i64, end: i64) -> String {
    let n = s.chars().count() as i64;
    let at = |i: i64| if i < 0 { (i + n).max(0) } else { i.min(n) };
    let (a, b) = (at(start), at(end));
    s.chars().skip(a as usize).take((b - a).max(0) as usize).collect()
}

mod formatting;
mod math;
mod regex;

pub use formatting::{format, Arg};
pub use math::{evaluate, Num};
pub use regex::{find_all, regex, substitute, Groups};
