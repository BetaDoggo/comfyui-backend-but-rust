use super::{float_repr, json_repr, json_str, str_repr, Json, Res};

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
    let explicit_fill = is_align(s.get(1));
    if explicit_fill {
        (fill, align) = (s[0], Some(s[1]));
        s.drain(..2);
    } else if is_align(s.first()) {
        align = Some(s.remove(0));
    }
    let mut take = |options: &str| (!s.is_empty() && options.contains(s[0])).then(|| s.remove(0));
    let sign = take("+- ");
    let alternate = take("#").is_some();
    if take("0").is_some() && !explicit_fill {
        fill = '0';
        if align.is_none() && !matches!(arg, Arg::Str(_)) {
            align = Some('=');
        }
    }
    let number = |s: &mut Vec<char>| -> Res<Option<usize>> {
        let n = s.iter().take_while(|c| c.is_ascii_digit()).count();
        if n == 0 {
            return Ok(None);
        }
        s.drain(..n).collect::<String>().parse().map(Some).map_err(|_| bad())
    };
    let width = number(&mut s)?.unwrap_or(0);
    let group = if s.first().is_some_and(|c| ",_".contains(*c)) { Some(s.remove(0)) } else { None };
    let precision = if s.first() == Some(&'.') {
        s.remove(0);
        Some(number(&mut s)?.ok_or_else(bad)?)
    } else {
        None
    };
    if width > 10_000 || precision.is_some_and(|p| p > 1_000) || s.len() > 1 {
        return Err(bad());
    }
    let kind = s.first().copied();
    if matches!(arg, Arg::Str(_)) && (sign.is_some() || alternate || group.is_some()) {
        return Err(bad());
    }
    let sign = sign.unwrap_or('-');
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
        '=' if alternate && matches!(kind, Some('x' | 'X' | 'o' | 'b')) => {
            let (prefix, number) = digits.split_at(2);
            format!("{sign}{prefix}{}{number}", fill(pad))
        }
        '=' => format!("{sign}{}{digits}", fill(pad)),
        _ => format!("{}{sign}{digits}", fill(pad)),
    })
}

#[test]
fn overflowing_width_is_not_ignored() {
    assert!(format_spec(&Arg::Int(7), "18446744073709551616d").is_err());
    assert_eq!(format_spec(&Arg::Int(7), "03d").unwrap(), "007");
}

#[test]
fn padding_respects_prefixes_and_text_alignment() {
    assert_eq!(format_spec(&Arg::Int(-42), "#08x").unwrap(), "-0x0002a");
    assert_eq!(format_spec(&Arg::Int(42), "+#08X").unwrap(), "+0X0002A");
    assert_eq!(format_spec(&Arg::Int(-42), ">05").unwrap(), "00-42");
    let text = Arg::Str("ab".into());
    assert_eq!(format_spec(&text, "05s").unwrap(), "ab000");
    assert_eq!(format_spec(&text, "*>05").unwrap(), "***ab");
    for invalid in ["+s", "-s", "#s", ",s", "=5s"] {
        assert!(format_spec(&text, invalid).is_err());
    }
}
