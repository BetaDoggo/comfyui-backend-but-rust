//! The bits of Python that ComfyUI's text and logic nodes show through: how values print, `json.dumps`, `str.format`,
//! regular expressions, and the arithmetic of `simpleeval` for `ComfyMathExpression`.

use fancy_regex::Regex;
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

// ------------------------------------------------------------------ str.format ---

/// A value `str.format` can take.
#[derive(Clone, Debug)]
pub enum Arg {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Data(Json),
}

impl Arg {
    pub fn text(&self) -> String {
        match self {
            Arg::Int(v) => v.to_string(),
            Arg::Float(v) => float_repr(*v),
            Arg::Bool(v) => if *v { "True" } else { "False" }.into(),
            Arg::Str(v) => v.clone(),
            Arg::Data(v) => json_str(v),
        }
    }
}

/// `template.format(**args)`, for plain names, `!r`, `!s` and the standard format specs.
pub fn format(template: &str, args: &dyn Fn(&str) -> Option<Arg>) -> Res<String> {
    let mut out = String::new();
    let mut rest = template.chars().peekable();
    while let Some(c) = rest.next() {
        match c {
            '{' | '}' if rest.peek() == Some(&c) => {
                rest.next();
                out.push(c);
            }
            '}' => return Err("Single '}' encountered in format string".into()),
            '{' => {
                let mut field = String::new();
                loop {
                    match rest.next() {
                        Some('}') => break,
                        Some('{') => return Err("a format spec made of other values isn't supported".into()),
                        Some(c) => field.push(c),
                        None => return Err("expected '}' before end of string".into()),
                    }
                }
                let (name, spec) = field.split_once(':').unwrap_or((&field, ""));
                let (name, conversion) = name.split_once('!').map(|(n, c)| (n, Some(c))).unwrap_or((name, None));
                if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return Err(format!("'{{{field}}}' isn't supported, name one of the inputs"));
                }
                let mut arg = args(name).ok_or_else(|| format!("no input '{name}' is connected"))?;
                match conversion {
                    None => {}
                    Some("s") => arg = Arg::Str(arg.text()),
                    Some("r") => arg = Arg::Str(if let Arg::Str(s) = &arg { str_repr(s) } else if let Arg::Data(v) = &arg { json_repr(v) } else { arg.text() }),
                    Some(c) => return Err(format!("the conversion '!{c}' isn't supported")),
                }
                out.push_str(&format_spec(&arg, spec)?);
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

fn exponent(f: f64, precision: usize) -> String {
    let s = format!("{f:.precision$e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

fn format_spec(arg: &Arg, spec: &str) -> Res<String> {
    if spec.is_empty() {
        return Ok(arg.text());
    }
    let bad = || format!("the format '{spec}' isn't supported for '{}'", arg.text());
    let mut s: Vec<char> = spec.chars().collect();
    let is_align = |c: Option<&char>| c.is_some_and(|c| "<>=^".contains(*c));
    let (mut fill, mut align) = (' ', None);
    if is_align(s.get(1)) {
        (fill, align) = (s[0], Some(s[1]));
        s.drain(..2);
    } else if is_align(s.first()) {
        align = Some(s.remove(0));
    }
    let mut take = |options: &str| (!s.is_empty() && options.contains(s[0])).then(|| s.remove(0));
    let sign = take("+- ").unwrap_or('-');
    let alternate = take("#").is_some();
    if take("0").is_some() && align.is_none() {
        (fill, align) = ('0', Some('='));
    }
    let number = |s: &mut Vec<char>| -> Option<usize> {
        let n = s.iter().take_while(|c| c.is_ascii_digit()).count();
        s.drain(..n).collect::<String>().parse().ok()
    };
    let width = number(&mut s).unwrap_or(0);
    let group = if s.first().is_some_and(|c| ",_".contains(*c)) { Some(s.remove(0)) } else { None };
    let precision = if s.first() == Some(&'.') {
        s.remove(0);
        Some(number(&mut s).ok_or_else(bad)?)
    } else {
        None
    };
    if width > 10_000 || precision.is_some_and(|p| p > 1_000) || s.len() > 1 {
        return Err(bad());
    }
    let kind = s.first().copied();
    let (negative, mut digits, is_text) = match (arg, kind) {
        (Arg::Str(t), None | Some('s')) => (false, t.chars().take(precision.unwrap_or(usize::MAX)).collect::<String>(), true),
        (Arg::Str(_) | Arg::Data(_), _) => return Err(bad()),
        (Arg::Int(_) | Arg::Bool(_), None | Some('d' | 'n' | 'x' | 'X' | 'o' | 'b')) => {
            let v = match arg {
                Arg::Int(v) => *v,
                Arg::Bool(b) => *b as i64,
                _ => unreachable!(),
            };
            let m = v.unsigned_abs();
            if precision.is_some() {
                return Err(bad());
            }
            let text = match kind {
                Some('x') => format!("{}{m:x}", if alternate { "0x" } else { "" }),
                Some('X') => format!("{}{m:X}", if alternate { "0X" } else { "" }),
                Some('o') => format!("{}{m:o}", if alternate { "0o" } else { "" }),
                Some('b') => format!("{}{m:b}", if alternate { "0b" } else { "" }),
                _ => m.to_string(),
            };
            if group.is_some() && !matches!(kind, None | Some('d' | 'n')) {
                return Err(bad());
            }
            (v < 0, text, false)
        }
        (_, kind) => {
            let v = match arg {
                Arg::Int(v) => *v as f64,
                Arg::Bool(b) => *b as i64 as f64,
                Arg::Float(v) => *v,
                _ => unreachable!(),
            };
            let m = v.abs();
            let p = precision.unwrap_or(6);
            let general = |p: usize| {
                let p = p.max(1);
                let e: i32 = if m == 0.0 { 0 } else { format!("{m:.*e}", p - 1).split_once('e').unwrap().1.parse().unwrap() };
                let trim = |s: String| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
                if e < -4 || e >= p as i32 {
                    let s = exponent(m, p - 1);
                    let (a, b) = s.split_once('e').unwrap();
                    format!("{}e{b}", trim(a.to_string()))
                } else {
                    trim(format!("{m:.*}", (p as i32 - 1 - e) as usize))
                }
            };
            let text = match kind {
                _ if alternate || !v.is_finite() => return Err(bad()),
                Some('f' | 'F') => format!("{m:.p$}"),
                Some('%') => format!("{:.p$}%", m * 100.0),
                Some('e') => exponent(m, p),
                Some('E') => exponent(m, p).to_uppercase(),
                Some('g' | 'n') => general(p),
                Some('G') => general(p).to_uppercase(),
                None if precision.is_none() => float_repr(m),
                _ => return Err(bad()),
            };
            (v.is_sign_negative(), text, false)
        }
    };
    if let (Some(sep), false) = (group, is_text) {
        let n = digits.chars().take_while(|c| c.is_ascii_digit()).count();
        let grouped: String = digits[..n].chars().enumerate().flat_map(|(i, c)| [(i > 0 && (n - i) % 3 == 0).then_some(sep), Some(c)]).flatten().collect();
        digits = grouped + &digits[n..];
    }
    let sign = if is_text { "" } else if negative { "-" } else if sign == '+' { "+" } else if sign == ' ' { " " } else { "" };
    let pad = width.saturating_sub(digits.chars().count() + sign.len());
    if fill == '0' && align == Some('=') && group.is_some() && pad > 0 {
        return Err(bad());
    }
    let fill = |n: usize| fill.to_string().repeat(n);
    Ok(match align.unwrap_or(if is_text { '<' } else { '>' }) {
        '<' => format!("{sign}{digits}{}", fill(pad)),
        '^' => format!("{}{sign}{digits}{}", fill(pad / 2), fill(pad - pad / 2)),
        '=' if is_text => return Err(bad()),
        '=' => format!("{sign}{}{digits}", fill(pad)),
        _ => format!("{}{sign}{digits}", fill(pad)),
    })
}

// ---------------------------------------------------------- regular expressions ---

/// Python's `re.compile`, on `fancy-regex`: `\Z`, `$` before a final newline and unescaped `[` in a class are
/// rewritten to mean the same.
pub fn regex(pattern: &str, ignore_case: bool, multiline: bool, dotall: bool) -> Res<Regex> {
    let mut out = String::from("(?");
    out.extend([(ignore_case, 'i'), (multiline, 'm'), (dotall, 's')].iter().filter(|f| f.0).map(|f| f.1));
    out = if out.len() > 2 { out + ")" } else { String::new() };
    let mut chars = pattern.chars().peekable();
    let mut class = 0; // 0 outside a class, 1 at its start, 2 further in
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                let next = chars.next().ok_or("bad escape at the end of the pattern")?;
                out.push('\\');
                out.push(if next == 'Z' && class == 0 { 'z' } else { next });
                class = class.min(1) * 2;
            }
            '[' if class == 0 => {
                out.push(c);
                if chars.peek() == Some(&'^') {
                    out.push(chars.next().unwrap());
                }
                class = 1;
            }
            // Python reads a `]` that comes first as a plain character
            ']' if class == 1 => {
                out.push_str("\\]");
                class = 2;
            }
            ']' if class == 2 => {
                out.push(c);
                class = 0;
            }
            c if class > 0 => {
                if "[&~".contains(c) {
                    out.push('\\');
                }
                out.push(c);
                class = 2;
            }
            '$' if !multiline => out.push_str(r"(?=\n?\z)"),
            c => out.push(c),
        }
    }
    Regex::new(&out).map_err(|e| format!("the pattern '{pattern}' is wrong, or uses something this server's regular expressions don't have: {e}"))
}

/// The groups of a match: `None` for one that took no part.
pub type Groups = Vec<Option<String>>;

/// `re.finditer`, with the byte range of each match.
pub fn find_all(re: &Regex, text: &str, limit: usize) -> Res<Vec<(std::ops::Range<usize>, Groups)>> {
    let mut out = Vec::new();
    let mut at = 0;
    // after an empty match, one may not be found again at the same place
    let mut empty_at = None;
    while out.len() < limit && at <= text.len() {
        let Some(m) = re.captures_from_pos(text, at).map_err(|e| e.to_string())? else { break };
        let range = m.get(0).unwrap().range();
        if range.is_empty() && empty_at == Some(range.start) {
            empty_at = None;
            match text[at..].chars().next() {
                Some(c) => at += c.len_utf8(),
                None => break,
            }
            continue;
        }
        out.push((range.clone(), (0..m.len()).map(|i| m.get(i).map(|g| g.as_str().to_string())).collect()));
        at = range.end;
        empty_at = range.is_empty().then_some(range.end);
    }
    Ok(out)
}

/// `re.sub`, with `count` 0 for every match.
pub fn substitute(re: &Regex, template: &str, text: &str, count: usize) -> Res<String> {
    enum Part {
        Text(String),
        Group(usize),
    }
    let names: Vec<Option<&str>> = re.capture_names().collect();
    let group = |name: &str| -> Res<Part> {
        let i = name.parse().ok().or_else(|| names.iter().position(|n| *n == Some(name)));
        i.filter(|i| *i < names.len()).map(Part::Group).ok_or_else(|| format!("the pattern has no group '{name}'"))
    };
    let mut parts = Vec::new();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            parts.push(Part::Text(c.into()));
            continue;
        }
        let next = chars.next().ok_or("bad escape at the end of the replacement")?;
        parts.push(match next {
            'g' => {
                let rest: String = chars.by_ref().take_while(|c| *c != '>').collect();
                group(rest.strip_prefix('<').ok_or("missing group name after \\g")?)?
            }
            '1'..='9' => {
                let mut name = next.to_string();
                if chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    name.push(chars.next().unwrap());
                }
                group(&name)?
            }
            'n' => Part::Text("\n".into()),
            't' => Part::Text("\t".into()),
            'r' => Part::Text("\r".into()),
            '\\' => Part::Text("\\".into()),
            c if c.is_ascii_alphanumeric() => return Err(format!("bad escape \\{c} in the replacement")),
            c => Part::Text(format!("\\{c}")),
        });
    }
    let mut out = String::new();
    let mut last = 0;
    for (range, groups) in find_all(re, text, if count == 0 { usize::MAX } else { count })? {
        out.push_str(&text[last..range.start]);
        for p in &parts {
            match p {
                Part::Text(t) => out.push_str(t),
                Part::Group(i) => out.push_str(groups[*i].as_deref().unwrap_or("")),
            }
        }
        last = range.end;
    }
    Ok(out + &text[last..])
}

// ------------------------------------------------------------- math expressions ---

#[derive(Clone, Debug, PartialEq)]
pub enum Num {
    Int(i128),
    Float(f64),
    Bool(bool),
    List(Vec<Num>),
}

use Num::{Bool, Float, Int, List};

impl Num {
    fn int(&self) -> Option<i128> {
        match self {
            Int(v) => Some(*v),
            Bool(b) => Some(*b as i128),
            _ => None,
        }
    }

    pub fn float(&self) -> Res<f64> {
        match self {
            Float(v) => Ok(*v),
            List(_) => Err("a list isn't a number".into()),
            v => Ok(v.int().unwrap() as f64),
        }
    }

    pub fn truthy(&self) -> bool {
        match self {
            Int(v) => *v != 0,
            Float(v) => *v != 0.0,
            Bool(b) => *b,
            List(l) => !l.is_empty(),
        }
    }

    /// `int(value)`
    pub fn truncated(&self) -> Res<i128> {
        match self {
            Float(v) if !v.is_finite() || v.abs() > 1e38 => Err(format!("cannot convert {} to an integer", float_repr(*v))),
            Float(v) => Ok(*v as i128),
            List(_) => Err("a list isn't a number".into()),
            v => Ok(v.int().unwrap()),
        }
    }
}

const TOO_LARGE: &str = "the numbers get too large";

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Num(Num),
    Name(String),
    Op(&'static str),
}

fn tokens(text: &str) -> Res<Vec<Token>> {
    const OPS: [&str; 26] = ["**", "//", "<<", ">>", "<=", ">=", "==", "!=", "+", "-", "*", "/", "%", "(", ")", "[", "]", ",", "<", ">", "&", "|", "^", "~", ":", "="];
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            rest = &rest[c.len_utf8()..];
        } else if c.is_ascii_digit() || (c == '.' && rest[1..].starts_with(|d: char| d.is_ascii_digit())) {
            let b = rest.as_bytes();
            let hex = b.len() > 1 && b[0] == b'0' && b"xX".contains(&b[1]);
            let mut n = 0;
            while n < b.len() && (b[n].is_ascii_alphanumeric() || b[n] == b'_' || b[n] == b'.' || (!hex && b"+-".contains(&b[n]) && b"eE".contains(&b[n - 1]))) {
                n += 1;
            }
            let word = rest[..n].replace('_', "");
            let int = if hex { i128::from_str_radix(&word[2..], 16).ok() } else { word.parse().ok() };
            let num = int.map(Int).or_else(|| word.parse().ok().map(Float)).ok_or_else(|| format!("'{}' isn't a number", &rest[..n]))?;
            out.push(Token::Num(num));
            rest = &rest[n..];
        } else if c.is_alphabetic() || c == '_' {
            let n = rest.find(|c: char| !c.is_alphanumeric() && c != '_').unwrap_or(rest.len());
            out.push(match &rest[..n] {
                "True" => Token::Num(Bool(true)),
                "False" => Token::Num(Bool(false)),
                w => match ["and", "or", "not", "if", "else"].iter().find(|k| **k == w) {
                    Some(k) => Token::Op(k),
                    None => Token::Name(w.to_string()),
                },
            });
            rest = &rest[n..];
        } else {
            let op = OPS.iter().find(|o| rest.starts_with(**o)).ok_or_else(|| format!("'{c}' isn't supported"))?;
            out.push(Token::Op(op));
            rest = &rest[op.len()..];
        }
    }
    Ok(out)
}

enum Expr {
    Num(Num),
    Name(String),
    Unary(&'static str, Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(&'static str, Expr)>),
    If { condition: Box<Expr>, then: Box<Expr>, other: Box<Expr> },
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    depth: usize,
}

/// `simple_eval(text, names, functions=MATH_FUNCTIONS)`
pub fn evaluate(text: &str, names: &dyn Fn(&str) -> Option<Num>) -> Res<Num> {
    let mut p = Parser { tokens: tokens(text)?, at: 0, depth: 0 };
    let e = p.ternary()?;
    match p.tokens.get(p.at) {
        None => e.eval(names),
        Some(t) => Err(format!("unexpected {t:?}")),
    }
}

impl Parser {
    fn eat(&mut self, op: &str) -> bool {
        let hit = matches!(self.tokens.get(self.at), Some(Token::Op(o)) if *o == op);
        self.at += hit as usize;
        hit
    }

    fn eat_any(&mut self, ops: &[&'static str]) -> Option<&'static str> {
        ops.iter().find(|o| self.eat(o)).copied()
    }

    fn expect(&mut self, op: &str) -> Res<()> {
        if self.eat(op) { Ok(()) } else { Err(format!("'{op}' is missing")) }
    }

    fn nested(&mut self, f: impl FnOnce(&mut Self) -> Res<Expr>) -> Res<Expr> {
        self.depth += 1;
        if self.depth > 100 {
            return Err("the expression is nested too deep".into());
        }
        let e = f(self);
        self.depth -= 1;
        e
    }

    fn ternary(&mut self) -> Res<Expr> {
        self.nested(|p| {
            let then = p.logic("or")?;
            if !p.eat("if") {
                return Ok(then);
            }
            let condition = p.logic("or")?;
            p.expect("else")?;
            Ok(Expr::If { condition: condition.into(), then: then.into(), other: p.ternary()?.into() })
        })
    }

    fn logic(&mut self, op: &'static str) -> Res<Expr> {
        let next = |p: &mut Self| if op == "or" { p.logic("and") } else { p.not() };
        let mut left = next(self)?;
        while self.eat(op) {
            left = Expr::Binary(op, left.into(), next(self)?.into());
        }
        Ok(left)
    }

    fn not(&mut self) -> Res<Expr> {
        if self.eat("not") {
            return self.nested(|p| Ok(Expr::Unary("not", p.not()?.into())));
        }
        let left = self.binary(0)?;
        let mut rest = Vec::new();
        while let Some(op) = self.eat_any(&["<=", ">=", "==", "!=", "<", ">"]) {
            rest.push((op, self.binary(0)?));
        }
        Ok(if rest.is_empty() { left } else { Expr::Compare(left.into(), rest) })
    }

    fn binary(&mut self, level: usize) -> Res<Expr> {
        const LEVELS: [&[&str]; 6] = [&["|"], &["^"], &["&"], &["<<", ">>"], &["+", "-"], &["//", "*", "/", "%"]];
        if level == LEVELS.len() {
            return self.unary();
        }
        let mut left = self.binary(level + 1)?;
        while let Some(op) = self.eat_any(LEVELS[level]) {
            left = Expr::Binary(op, left.into(), self.binary(level + 1)?.into());
        }
        Ok(left)
    }

    fn unary(&mut self) -> Res<Expr> {
        self.nested(|p| {
            if let Some(op) = p.eat_any(&["-", "+", "~"]) {
                return Ok(Expr::Unary(op, p.unary()?.into()));
            }
            let base = p.atom()?;
            Ok(if p.eat("**") { Expr::Binary("**", base.into(), p.unary()?.into()) } else { base })
        })
    }

    fn atom(&mut self) -> Res<Expr> {
        let token = self.tokens.get(self.at).cloned().ok_or("the expression ends too early")?;
        self.at += 1;
        let mut e = match token {
            Token::Num(n) => Expr::Num(n),
            Token::Op("(") => {
                let e = self.ternary()?;
                self.expect(")")?;
                e
            }
            Token::Name(name) if self.eat("(") => {
                let mut args = Vec::new();
                while !self.eat(")") {
                    args.push(self.ternary()?);
                    if !self.eat(",") {
                        self.expect(")")?;
                        break;
                    }
                }
                Expr::Call(name, args)
            }
            Token::Name(name) => Expr::Name(name),
            t => return Err(format!("unexpected {t:?}")),
        };
        while self.eat("[") {
            e = Expr::Index(e.into(), self.ternary()?.into());
            self.expect("]")?;
        }
        Ok(e)
    }
}

impl Expr {
    fn eval(&self, names: &dyn Fn(&str) -> Option<Num>) -> Res<Num> {
        let eval = |e: &Expr| e.eval(names);
        Ok(match self {
            Expr::Num(n) => n.clone(),
            Expr::Name(n) => names(n).ok_or_else(|| format!("'{n}' is not defined"))?,
            Expr::If { condition, then, other } => eval(if eval(condition)?.truthy() { then } else { other })?,
            Expr::Call(name, args) => call(name, args.iter().map(eval).collect::<Res<_>>()?)?,
            Expr::Binary("or", a, b) => {
                let a = eval(a)?;
                if a.truthy() { a } else { eval(b)? }
            }
            Expr::Binary("and", a, b) => {
                let a = eval(a)?;
                if a.truthy() { eval(b)? } else { a }
            }
            Expr::Binary("**", a, b) => power(&eval(a)?, &eval(b)?, 4e6)?,
            Expr::Binary(op, a, b) => arithmetic(op, &eval(a)?, &eval(b)?)?,
            Expr::Unary(op, v) => {
                let v = eval(v)?;
                match (*op, v.int()) {
                    ("not", _) => Bool(!v.truthy()),
                    ("~", Some(i)) => Int(!i),
                    ("~", None) => return Err("~ takes a whole number".into()),
                    ("-", Some(i)) => Int(i.checked_neg().ok_or(TOO_LARGE)?),
                    ("-", None) => Float(-v.float()?),
                    (_, Some(i)) => Int(i),
                    _ => Float(v.float()?),
                }
            }
            Expr::Compare(first, rest) => {
                let mut left = eval(first)?;
                for (op, right) in rest {
                    let right = eval(right)?;
                    let order = match (left.int(), right.int()) {
                        (Some(a), Some(b)) => a.partial_cmp(&b),
                        _ => left.float()?.partial_cmp(&right.float()?),
                    };
                    let hit = match *op {
                        "<=" => order.is_some_and(|o| o.is_le()),
                        ">=" => order.is_some_and(|o| o.is_ge()),
                        "==" => order.is_some_and(|o| o.is_eq()),
                        "!=" => !order.is_some_and(|o| o.is_eq()),
                        "<" => order.is_some_and(|o| o.is_lt()),
                        _ => order.is_some_and(|o| o.is_gt()),
                    };
                    if !hit {
                        return Ok(Bool(false));
                    }
                    left = right;
                }
                Bool(true)
            }
            Expr::Index(list, i) => match (eval(list)?, eval(i)?.int()) {
                (List(l), Some(i)) => l.get(if i < 0 { i + l.len() as i128 } else { i } as usize).cloned().ok_or("list index out of range")?,
                _ => return Err("only 'values' can be indexed, with whole numbers".into()),
            },
        })
    }
}

fn arithmetic(op: &str, a: &Num, b: &Num) -> Res<Num> {
    if let (Some(x), Some(y)) = (a.int(), b.int()) {
        if y == 0 && ["/", "//", "%"].contains(&op) {
            return Err("division by zero".into());
        }
        let v = match op {
            "+" => x.checked_add(y),
            "-" => x.checked_sub(y),
            "*" => x.checked_mul(y),
            "//" => Some(x.div_euclid(y) - (y < 0 && x.rem_euclid(y) != 0) as i128),
            "%" => {
                let r = x.rem_euclid(y);
                Some(if y < 0 && r != 0 { r + y } else { r })
            }
            "/" => return Ok(Float(x as f64 / y as f64)),
            "&" | "|" | "^" if matches!((a, b), (Bool(_), Bool(_))) => {
                return Ok(Bool(match op {
                    "&" => x & y,
                    "|" => x | y,
                    _ => x ^ y,
                } != 0))
            }
            "&" => Some(x & y),
            "|" => Some(x | y),
            "^" => Some(x ^ y),
            _ if y < 0 => return Err("negative shift count".into()),
            "<<" => (y < 127).then(|| x.checked_mul(1 << y)).flatten(),
            _ => Some(x >> y.min(127)),
        };
        return v.map(Int).ok_or_else(|| TOO_LARGE.into());
    }
    let (x, y) = (a.float()?, b.float()?);
    let divmod = || {
        let mut m = x % y;
        let mut d = (x - m) / y;
        if m != 0.0 && (y < 0.0) != (m < 0.0) {
            m += y;
            d -= 1.0;
        }
        let floor = d.floor();
        (floor + (d - floor > 0.5) as u8 as f64, m)
    };
    Ok(Float(match op {
        "+" => x + y,
        "-" => x - y,
        "*" => x * y,
        "/" | "//" | "%" if y == 0.0 => return Err("division by zero".into()),
        "/" => x / y,
        "//" => divmod().0,
        "%" => divmod().1,
        op => return Err(format!("{op} takes whole numbers")),
    }))
}

fn power(a: &Num, b: &Num, limit: f64) -> Res<Num> {
    let (x, y) = (a.float()?, b.float()?);
    if y.abs() > limit || (limit > 1e5 && x.abs() > limit) {
        return Err(TOO_LARGE.into());
    }
    if let (Some(base), Some(e @ 0..)) = (a.int(), b.int()) {
        return base.checked_pow(e as u32).map(Int).ok_or_else(|| TOO_LARGE.into());
    }
    if x == 0.0 && y < 0.0 {
        return Err("0.0 cannot be raised to a negative power".into());
    }
    let v = x.powf(y);
    if v.is_nan() || v.is_infinite() {
        return Err("the power isn't a real number that fits".into());
    }
    Ok(Float(v))
}

fn call(name: &str, args: Vec<Num>) -> Res<Num> {
    let one = || if let [v] = args.as_slice() { v.float() } else { Err(format!("{name}() takes one number")) };
    let real = |v: f64| if v.is_nan() || v.is_infinite() { Err(format!("math domain error in {name}()")) } else { Ok(Float(v)) };
    let whole = |v: f64| Float(v).truncated().map(Int);
    let items = || match args.as_slice() {
        [List(l)] => Ok(l.clone()),
        [_] if name != "sum" => Err(format!("{name}() takes 'values' or several numbers")),
        l => Ok(l.to_vec()),
    };
    match name {
        "sum" => items()?.iter().try_fold(Int(0), |a, b| arithmetic("+", &a, b)),
        "min" | "max" => {
            let mut l = items()?.into_iter();
            let mut best = l.next().ok_or_else(|| format!("{name}() has nothing to compare"))?;
            for v in l {
                let better = if name == "min" { v.float()? < best.float()? } else { v.float()? > best.float()? };
                if better {
                    best = v;
                }
            }
            Ok(best)
        }
        "abs" => match args.as_slice() {
            [v] if v.int().is_some() => v.int().unwrap().checked_abs().map(Int).ok_or_else(|| TOO_LARGE.into()),
            _ => Ok(Float(one()?.abs())),
        },
        "round" => match args.as_slice() {
            [v] if v.int().is_some() => Ok(Int(v.int().unwrap())),
            [v] => whole(v.float()?.round_ties_even()),
            [v, n] => {
                let n = n.int().ok_or("round() takes a whole number of digits")?;
                if n < 0 {
                    return Err("round() to tens or hundreds isn't supported".into());
                }
                match v {
                    Float(f) if n < 300 => Ok(Float(format!("{f:.*}", n as usize).parse().unwrap())),
                    v => Ok(v.clone()),
                }
            }
            _ => Err("round() takes a number, and how many digits".into()),
        },
        "pow" => match args.as_slice() {
            [a, b] => power(a, b, 4000.0),
            _ => Err("pow() takes two numbers".into()),
        },
        "log" => match args.as_slice() {
            [a, b] => real(a.float()?.ln() / b.float()?.ln()),
            _ => real(one()?.ln()),
        },
        "sqrt" => real(one()?.sqrt()),
        "log2" => real(one()?.log2()),
        "log10" => real(one()?.log10()),
        "sin" => real(one()?.sin()),
        "cos" => real(one()?.cos()),
        "tan" => real(one()?.tan()),
        "ceil" => match args.as_slice() {
            [v] if v.int().is_some() => Ok(Int(v.int().unwrap())),
            _ => whole(one()?.ceil()),
        },
        "floor" => match args.as_slice() {
            [v] if v.int().is_some() => Ok(Int(v.int().unwrap())),
            _ => whole(one()?.floor()),
        },
        "int" => match args.as_slice() {
            [v] => v.truncated().map(Int),
            _ => Err("int() takes one number".into()),
        },
        "float" => Ok(Float(one()?)),
        _ => Err(format!("there is no function '{name}'")),
    }
}
