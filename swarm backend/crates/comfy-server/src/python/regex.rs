use super::Res;
use fancy_regex::Regex;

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
