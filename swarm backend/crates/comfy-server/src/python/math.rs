use super::{float_repr, Res};
use std::cmp::Ordering;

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

    // Converting a seed to f64 first collapses adjacent integers above 2^53.
    fn compare(&self, other: &Self) -> Res<Option<Ordering>> {
        fn mixed(i: i128, f: f64) -> Option<Ordering> {
            if f.is_nan() {
                return None;
            }
            if f >= -(i128::MIN as f64) {
                return Some(Ordering::Less);
            }
            if f < i128::MIN as f64 {
                return Some(Ordering::Greater);
            }
            match i.cmp(&(f as i128)) {
                Ordering::Equal => 0.0_f64.partial_cmp(&f.fract()),
                order => Some(order),
            }
        }
        Ok(match (self.int(), other.int()) {
            (Some(a), Some(b)) => Some(a.cmp(&b)),
            (Some(a), None) => mixed(a, other.float()?),
            (None, Some(b)) => mixed(b, self.float()?).map(Ordering::reverse),
            (None, None) => self.float()?.partial_cmp(&other.float()?),
        })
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
    // Flat sequences avoid recursion in both evaluation and destruction.
    Chain(Box<Expr>, Vec<(&'static str, Expr)>),
    Power(Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(&'static str, Expr)>),
    If { condition: Box<Expr>, then: Box<Expr>, other: Box<Expr> },
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Vec<Expr>),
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
        let left = next(self)?;
        let mut rest = Vec::new();
        while self.eat(op) {
            rest.push((op, next(self)?));
        }
        Ok(if rest.is_empty() { left } else { Expr::Chain(left.into(), rest) })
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
        let left = self.binary(level + 1)?;
        let mut rest = Vec::new();
        while let Some(op) = self.eat_any(LEVELS[level]) {
            rest.push((op, self.binary(level + 1)?));
        }
        Ok(if rest.is_empty() { left } else { Expr::Chain(left.into(), rest) })
    }

    fn unary(&mut self) -> Res<Expr> {
        self.nested(|p| {
            if let Some(op) = p.eat_any(&["-", "+", "~"]) {
                return Ok(Expr::Unary(op, p.unary()?.into()));
            }
            let base = p.atom()?;
            Ok(if p.eat("**") { Expr::Power(base.into(), p.unary()?.into()) } else { base })
        })
    }

    fn atom(&mut self) -> Res<Expr> {
        let token = self.tokens.get(self.at).cloned().ok_or("the expression ends too early")?;
        self.at += 1;
        let e = match token {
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
        let mut indices = Vec::new();
        while self.eat("[") {
            indices.push(self.ternary()?);
            self.expect("]")?;
        }
        Ok(if indices.is_empty() { e } else { Expr::Index(e.into(), indices) })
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
            Expr::Power(a, b) => power(&eval(a)?, &eval(b)?, 4e6)?,
            Expr::Chain(first, rest) => {
                let mut value = eval(first)?;
                for (op, right) in rest {
                    match *op {
                        "or" if value.truthy() => break,
                        "and" if !value.truthy() => break,
                        "and" | "or" => value = eval(right)?,
                        _ => value = arithmetic(op, &value, &eval(right)?)?,
                    }
                }
                value
            }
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
                    let order = left.compare(&right)?;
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
            Expr::Index(list, indices) => {
                let mut value = eval(list)?;
                for index in indices {
                    let (List(items), Some(i)) = (value, eval(index)?.int()) else {
                        return Err("only 'values' can be indexed, with whole numbers".into());
                    };
                    let i = if i < 0 { i + items.len() as i128 } else { i };
                    value = usize::try_from(i).ok().and_then(|n| items.get(n)).cloned().ok_or("list index out of range")?;
                }
                value
            }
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
            "//" if x == i128::MIN && y == -1 => None,
            "%" if y == -1 => Some(0),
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
            "<<" if x == 0 => Some(0),
            "<<" if x == -1 && y == 127 => Some(i128::MIN),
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
                let wanted = if name == "min" { Ordering::Less } else { Ordering::Greater };
                let better = v.compare(&best)? == Some(wanted);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_chains_keep_precedence_and_short_circuit() {
        let eval = |s: &str| evaluate(s, &|_| None).unwrap();
        assert_eq!(eval(&format!("1{}", "+1".repeat(20_000))), Int(20_001));
        assert_eq!(eval("18 - 3 * 2 - 4"), Int(8));
        assert_eq!(eval("2 ** 3 ** 2"), Int(512));
        assert_eq!(eval("0 or 4 and 3 or missing"), Int(3));
        assert_eq!(eval("1 and 0 and missing"), Int(0));
    }

    #[test]
    fn comparisons_and_extrema_keep_large_seeds_distinct() {
        let eval = |s: &str| evaluate(s, &|_| None).unwrap();
        assert_eq!(eval("max(9007199254740992, 9007199254740993)"), Int(9007199254740993));
        assert_eq!(eval("min(9007199254740993, 9007199254740992)"), Int(9007199254740992));
        assert_eq!(eval("9007199254740992.0 < 9007199254740993"), Bool(true));
        assert_eq!(eval("-2 < -1.5 < -1"), Bool(true));
        assert_eq!(eval("1.25 > 1"), Bool(true));
    }

    #[test]
    fn integer_boundaries_are_checked_before_narrowing_or_division() {
        let lookup = |n: &str| match n {
            "low" => Some(Int(i128::MIN)),
            "values" => Some(List(vec![Int(7)])),
            _ => None,
        };
        assert_eq!(evaluate("-1 << 127", &lookup).unwrap(), Int(i128::MIN));
        assert!(evaluate("1 << 127", &lookup).is_err());
        assert_eq!(evaluate("0 << 200", &lookup).unwrap(), Int(0));
        assert!(evaluate("low // -1", &lookup).is_err());
        assert_eq!(evaluate("low % -1", &lookup).unwrap(), Int(0));
        assert_eq!(evaluate("values[-1]", &lookup).unwrap(), Int(7));
        assert!(evaluate("values[2 ** 64]", &lookup).is_err());
        assert!(evaluate("values[-2 ** 64 - 1]", &lookup).is_err());
    }
}
