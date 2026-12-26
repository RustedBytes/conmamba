//! Rewrites the generated Rust code: replaces the quadratic Mamba-2 scan of every layer by a
//! call to `ssd_chunked` (`src/ssd_chunked.rs`, appended to the module), which is linear in
//! the sequence length.
//!
//! The ONNX export computes the scan as `y = (C Bᵀ ∘ L ∘ Δ) x + D x` with a full `T × T`
//! matrix per head (`L = exp(segsum(Δ A))`, masked to `t ≥ s`). burn-onnx turns it into
//! these statements in a layer's `forward` (names vary):
//!
//! ```text
//! let u27: Tensor<4> = dt.clone().unsqueeze_dims::<4>(&[1]);
//! let m30 = dt.mul((a).unsqueeze_dims(&[0isize, 1isize]));
//! let cs = m30.cumsum(1);   let u29 = cs.unsqueeze_dims::<4>(&[2]);   let u28 = ...(&[1]);
//! let sub = u29.sub(u28);
//! let w13 = neg_inf.unsqueeze_dims(..).mask_where(causal, sub);
//! let ex = w13.exp();
//! let m40 = (d).unsqueeze_dims(&[0isize, 1isize]).mul(x.clone());
//! let e3: Tensor<4> = Tensor::einsum("bthn,bshn->btsh", [c_h.into(), b_h.into()]);
//!     (c_h, b_h: the single-group C and B, unsqueezed, expanded to all heads, reshaped)
//! let m41 = e3.mul(ex);
//! let m42 = m41.mul(u27);
//! let e4: Tensor<4> = Tensor::einsum("btsh,bshp->bthp", [m42.into(), x.into()]);
//! let out = e4.add(m40);
//! ```
//!
//! The pass follows that dataflow back from the second einsum, checks every link, replaces
//! `out`'s statement by `let out = ssd_chunked(x, dt, a, b, c, d);` and deletes the
//! statements nothing reads any more. It fails rather than guess if the code differs.
//!
//! burn-onnx splits large graphs into submodules, and in one layer the boundary falls inside
//! the scan: the decay matrix `ex` and `u27` are computed in one submodule and passed to the
//! next. There the producer is changed to return the decay rate `a` (one value per head)
//! instead of the `T × T` matrix, and the consumer takes `dt` back out of `u27`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::LazyLock;

use anyhow::{Context, Result, bail};
use regex::Regex;

/// Source of the function the rewritten layers call; appended to the generated module.
const SSD_CHUNKED: &str = include_str!("ssd_chunked.rs");

/// Rewrites every layer of `code`; returns the new code and the number of layers rewritten.
pub(crate) fn rewrite(code: &str) -> Result<(String, usize)> {
    let mut pieces = parse(code)?;
    let mut count = 0;
    for i in 0..pieces.len() {
        let Piece::Func(func) = &pieces[i] else {
            continue;
        };
        if !func
            .stmts
            .iter()
            .any(|s| s.compact.contains("\"btsh,bshp->bthp\""))
        {
            continue;
        }
        let scan = trace_scan(func)?;
        let (dt, a) = match scan.decay {
            Decay::Local { dt, a } => (dt, a),
            Decay::Passed { ex, u27 } => {
                let a = return_decay_rate(&mut pieces, &ex)?;
                (format!("{u27}.squeeze_dim::<3>(1)"), a)
            }
        };
        let Piece::Func(func) = &mut pieces[i] else {
            unreachable!()
        };
        let call = format!(
            "let {} = ssd_chunked({}, {dt}, {a}, {}, {}, {});",
            scan.out, scan.x, scan.b, scan.c, scan.d
        );
        func.replace(&scan.out, call);
        func.remove_dead();
        count += 1;
    }
    if count == 0 {
        bail!("no quadratic SSD scan found in the generated code");
    }
    let mut out = String::with_capacity(code.len() + SSD_CHUNKED.len());
    for piece in &pieces {
        match piece {
            Piece::Text(text) => out.push_str(text),
            Piece::Func(func) => {
                out.push_str(&func.head);
                func.stmts.iter().for_each(|s| out.push_str(&s.raw));
            }
        }
    }
    out.push_str(SSD_CHUNKED);
    Ok((out, count))
}

/// The names one quadratic scan is built from.
struct Scan {
    out: String,
    x: String,
    b: String,
    c: String,
    d: String,
    decay: Decay,
}

enum Decay {
    /// `dt` and the decay rate `a` are in this function.
    Local { dt: String, a: String },
    /// The decay matrix `ex` and `u27 = dt.unsqueeze(1)` are parameters of this function.
    Passed { ex: String, u27: String },
}

const CLONE: &str = r"(?:\.clone\(\))?";

/// Compiles a fixed pattern once, on first use.
macro_rules! static_regex {
    ($name:ident = $pattern:expr) => {
        static $name: LazyLock<Regex> =
            LazyLock::new(|| Regex::new($pattern).expect("valid pattern"));
    };
}

// `let e4: Tensor<4> = Tensor::einsum("btsh,bshp->bthp", [m42.into(), x.into()]);`, compacted.
static_regex!(
    EINSUM4 = r#"^let(\w+):Tensor<4>=Tensor::einsum\("btsh,bshp->bthp",\[(\w+)\.into\(\),(\w+)\.into\(\)\],?\);$"#
);
// A tuple return type at the end of a function signature.
static_regex!(TUPLE_RETURN = r"->\s*\(([^)]*)\)\s*\{$");
static_regex!(WORD = r"\w+");
static_regex!(LET_NAME = r"^let\s+(?:mut\s+)?(\w+)");

fn trace_scan(func: &Func<'_>) -> Result<Scan> {
    let (e4, m42, x) = func
        .stmts
        .iter()
        .find_map(|s| EINSUM4.captures(&s.compact))
        .map(|c| (c[1].to_string(), c[2].to_string(), c[3].to_string()))
        .context("second SSD einsum not in the expected form")?;

    let [m41, u27] = func.expect(&m42, r"NAMEID\.mul\(ID\)")?;
    let [e3, ex] = func.expect(&m41, r"NAMEID\.mul\(ID\)")?;
    let [c_h, b_h] = func.expect(
        &e3,
        r#"NAMETensor::einsum\("bthn,bshn->btsh",\[ID\.into\(\),ID\.into\(\)\],?\)"#,
    )?;
    let c = group_input(func, &c_h)?;
    let b = group_input(func, &b_h)?;

    let decay = match (func.defines(&ex), func.defines(&u27)) {
        (true, true) => {
            let [dt] = func.expect(
                &u27,
                &format!(r"NAMEID{CLONE}\.unsqueeze_dims::<4>\(&\[1\]\)"),
            )?;
            let (dt2, a) = trace_decay(func, &ex)?;
            if dt2 != dt {
                bail!("SSD decay of {e4} does not come from its dt");
            }
            Decay::Local { dt, a }
        }
        (false, false) => Decay::Passed { ex, u27 },
        _ => bail!("SSD of {e4}: only one of {ex}, {u27} is computed here"),
    };

    let add = Regex::new(&format!(
        r"^let(\w+)={}\.add\((\w+)\);$",
        regex::escape(&e4)
    ))
    .expect("valid pattern");
    let (out, m40) = func
        .stmts
        .iter()
        .find_map(|s| add.captures(&s.compact))
        .map(|c| (c[1].to_string(), c[2].to_string()))
        .with_context(|| format!("{e4} is not followed by the D skip"))?;
    let [d, x2] = func.expect(
        &m40,
        &format!(r"NAME\(ID\)\.unsqueeze_dims\(&\[0isize,1isize\]\)\.mul\(ID{CLONE}\)"),
    )?;
    if x2 != x {
        bail!("D skip of {out} does not use the scan input {x}");
    }
    Ok(Scan {
        out,
        x,
        b,
        c,
        d,
        decay,
    })
}

/// Follows `ex = exp(where(causal, cumsum(dt * a)_t - cumsum(dt * a)_s, -inf))` back to
/// `(dt, a)`.
fn trace_decay(func: &Func<'_>, ex: &str) -> Result<(String, String)> {
    let [w13] = func.expect(ex, r"NAMEID\.exp\(\)")?;
    let [_fill, _mask, sub] = func.expect(
        &w13,
        &format!(
            r"NAMEID{CLONE}\.unsqueeze_dims\(&\[0isize,1isize,2isize\]\)\.mask_where\(ID{CLONE},ID\)"
        ),
    )?;
    let [u29, u28] = func.expect(&sub, r"NAMEID\.sub\(ID\)")?;
    let [cs] = func.expect(
        &u29,
        &format!(r"NAMEID{CLONE}\.unsqueeze_dims::<4>\(&\[2\]\)"),
    )?;
    let [cs2] = func.expect(
        &u28,
        &format!(r"NAMEID{CLONE}\.unsqueeze_dims::<4>\(&\[1\]\)"),
    )?;
    if cs2 != cs {
        bail!("SSD decay {ex} is not a segment sum");
    }
    let [m30] = func.expect(&cs, r"NAMEID\.cumsum\(1\)")?;
    let [dt, a] = func.expect(
        &m30,
        &format!(r"NAMEID{CLONE}\.mul\(\(ID\)\.unsqueeze_dims\(&\[0isize,1isize\]\)\)"),
    )?;
    Ok((dt, a))
}

/// The scan's decay matrix `ex` is computed in another submodule and passed in. Changes that
/// submodule to return the decay rate `a` (a `Tensor<1>`) in its place, renames `ex` to `a`
/// in every other function, and returns the name.
fn return_decay_rate(pieces: &mut [Piece<'_>], ex: &str) -> Result<String> {
    let word = Regex::new(&format!(r"\b{}\b", regex::escape(ex))).expect("valid pattern");
    let producer = pieces
        .iter()
        .position(|p| matches!(p, Piece::Func(f) if f.defines(ex)))
        .with_context(|| format!("no function computes {ex}"))?;
    let Piece::Func(func) = &mut pieces[producer] else {
        unreachable!()
    };
    let (_, a) = trace_decay(func, ex)?;

    // Return `a` instead of `ex`: the tail tuple and the return type.
    let tail = func.stmts.last_mut().context("empty function")?;
    let items: Vec<String> = tail
        .raw
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .map(|i| i.trim().to_string())
        .filter(|i| !i.is_empty())
        .collect();
    let index = items
        .iter()
        .position(|i| i == ex)
        .with_context(|| format!("{ex} is not returned"))?;
    tail.raw = Cow::Owned(word.replace(&tail.raw, a.as_str()).into_owned());
    let ret = &*TUPLE_RETURN;
    let types = ret
        .captures(&func.head)
        .context("the function computing the decay does not return a tuple")?;
    let mut types: Vec<String> = types[1]
        .split(',')
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    if types.len() != items.len() || types[index] != "Tensor<4>" {
        bail!("unexpected return type of the function computing {ex}");
    }
    types[index] = "Tensor<1>".to_string();
    func.head = ret
        .replace(&func.head, format!("-> ({}) {{", types.join(", ")).as_str())
        .into_owned();
    func.remove_dead();

    // Everywhere else `ex` is now `a`, and the consumer's parameter changes type.
    let param =
        Regex::new(&format!(r"\b{}:\s*Tensor<4>", regex::escape(ex))).expect("valid pattern");
    for (i, piece) in pieces.iter_mut().enumerate() {
        let Piece::Func(func) = piece else { continue };
        if i == producer {
            continue;
        }
        func.head = param
            .replace_all(&func.head, format!("{a}: Tensor<1>").as_str())
            .into_owned();
        func.head = word.replace_all(&func.head, a.as_str()).into_owned();
        for s in &mut func.stmts {
            if word.is_match(&s.raw) {
                s.raw = Cow::Owned(word.replace_all(&s.raw, a.as_str()).into_owned());
                s.compact = compact(&s.raw);
            }
        }
    }
    Ok(a)
}

/// Follows `reshape(expand(unsqueeze(input)))` from a per-head copy of `B` or `C` back to the
/// single-group input `[b, T, 1, N]`.
fn group_input(func: &Func<'_>, per_head: &str) -> Result<String> {
    let [expanded, _shape] = func.expect(
        per_head,
        // Newer burn-onnx wraps runtime shapes in `ZeroDimPlaceholders` (ONNX `0` = keep the dim).
        r"NAMEID\.reshape\((?:burn::tensor::ZeroDimPlaceholders\()?ID\)?\)",
    )?;
    let [unsqueezed] = func.expect(&expanded, r"NAME\{.*?ID\.expand\(shape\)\}")?;
    let [input] = func.expect(&unsqueezed, r"NAMEID\.unsqueeze_dims::<5>\(&\[3\]\)")?;
    Ok(input)
}

enum Piece<'a> {
    Text(&'a str),
    Func(Func<'a>),
}

/// A `forward` function: its signature and the top-level statements of its body.
struct Func<'a> {
    /// From `pub fn forward(` to the body's `{`, inclusive.
    head: String,
    /// The statements, then the tail expression with the body's closing whitespace.
    stmts: Vec<Stmt<'a>>,
}

/// One top-level statement of a function body.
struct Stmt<'a> {
    /// Text, including leading whitespace and the trailing `;` (if any).
    raw: Cow<'a, str>,
    /// The bound name, for `let name ... ;`.
    name: Option<String>,
    /// `raw` without whitespace, for matching.
    compact: String,
}

fn compact(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

impl Func<'_> {
    fn defines(&self, name: &str) -> bool {
        self.stmts.iter().any(|s| s.name.as_deref() == Some(name))
    }

    /// Matches the (whitespace-free) statement defining `name` against `pattern`, in which
    /// `NAME` stands for `let name[: type] =` and each `ID` captures a name.
    fn expect<const N: usize>(&self, name: &str, pattern: &str) -> Result<[String; N]> {
        let stmt = self
            .stmts
            .iter()
            .find(|s| s.name.as_deref() == Some(name))
            .with_context(|| format!("no statement defines {name}"))?;
        let pattern = pattern
            .replace(
                "NAME",
                &format!(r"^let{}(?::[A-Za-z<>0-9,]+)?=", regex::escape(name)),
            )
            .replace("ID", r"(\w+)");
        let re = Regex::new(&format!("{pattern};$")).expect("valid pattern");
        let caps = re
            .captures(&stmt.compact)
            .with_context(|| format!("unexpected code for {name}: {}", stmt.raw.trim()))?;
        let names: Vec<String> = caps
            .iter()
            .skip(1)
            .map(|c| c.expect("all groups match").as_str().to_string())
            .collect();
        Ok(names.try_into().expect("pattern has N captures"))
    }

    /// Replaces the statement that defines `name`, keeping its indentation.
    fn replace(&mut self, name: &str, code: String) {
        let stmt = self
            .stmts
            .iter_mut()
            .find(|s| s.name.as_deref() == Some(name))
            .expect("traced above");
        let indent = stmt.raw.len() - stmt.raw.trim_start().len();
        stmt.raw = Cow::Owned(format!("{}{code}", &stmt.raw[..indent]));
        stmt.compact = compact(&stmt.raw);
    }

    /// Drops `let` statements whose names nothing reads, until none is left. Generated code
    /// has no side effects in `let` initialisers, so this only removes dead computation.
    fn remove_dead(&mut self) {
        loop {
            let mut used = HashSet::new();
            for s in &self.stmts {
                let mut words = WORD.find_iter(&s.raw).map(|m| m.as_str());
                if s.name.is_some() {
                    words.by_ref().take(2).for_each(drop); // `let` and the bound name
                }
                used.extend(words.map(str::to_string));
            }
            let before = self.stmts.len();
            self.stmts
                .retain(|s| s.name.as_ref().is_none_or(|n| used.contains(n)));
            if self.stmts.len() == before {
                return;
            }
        }
    }
}

/// Splits the generated code into `forward` functions and the text between them.
fn parse(code: &str) -> Result<Vec<Piece<'_>>> {
    let mut pieces = Vec::new();
    let mut rest = code;
    while let Some(at) = rest.find("pub fn forward(") {
        pieces.push(Piece::Text(&rest[..at]));
        let from_fn = &rest[at..];
        let open = body_start(from_fn).context("forward without a body")?;
        let close = matching(from_fn, open, '{', '}').context("unbalanced forward body")?;
        pieces.push(Piece::Func(Func {
            head: from_fn[..=open].to_string(),
            stmts: split_statements(&from_fn[open + 1..close]),
        }));
        rest = &from_fn[close..];
    }
    pieces.push(Piece::Text(rest));
    Ok(pieces)
}

/// The `{` that opens the body: the first one after the parameter list.
fn body_start(text: &str) -> Option<usize> {
    let params_end = matching(text, text.find('(')?, '(', ')')?;
    Some(params_end + text[params_end..].find('{')?)
}

/// Index of the bracket closing the one at `open` (string literals skipped).
fn matching(text: &str, open: usize, left: char, right: char) -> Option<usize> {
    let (mut depth, mut in_str) = (0, false);
    for (i, ch) in text[open..].char_indices() {
        match ch {
            '"' => in_str = !in_str,
            _ if in_str => {}
            c if c == left => depth += 1,
            c if c == right => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Splits a function body into top-level statements (`;` outside brackets and strings).
fn split_statements(body: &str) -> Vec<Stmt<'_>> {
    let mut raws = Vec::new();
    let (mut depth, mut start, mut in_str) = (0i32, 0, false);
    for (i, ch) in body.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            _ if in_str => {}
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ';' if depth == 0 => {
                raws.push(&body[start..=i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    raws.push(&body[start..]); // the tail expression and closing whitespace
    raws.into_iter()
        .map(|raw| Stmt {
            name: LET_NAME
                .captures(raw.trim_start())
                .map(|c| c[1].to_string()),
            compact: compact(raw),
            raw: Cow::Borrowed(raw),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer in the shape burn-onnx generates (trimmed to the scan).
    const SCAN: &str = r#"
        let unsqueeze37_out1: Tensor<5> = reshape19_out1.unsqueeze_dims::<5>(&[3]);
        let expand16_out1 = {
            let shape = [1, 1, 1, 24, 1];
            unsqueeze37_out1.expand(shape)
        };
        let unsqueeze38_out1: Tensor<5> = reshape20_out1.unsqueeze_dims::<5>(&[3]);
        let expand17_out1 = {
            let shape = [1, 1, 1, 24, 1];
            unsqueeze38_out1.expand(shape)
        };
        let reshape21_out1 = expand16_out1.reshape(concat14_out1);
        let reshape22_out1 = expand17_out1.reshape(concat15_out1);
        let einsum3_out1: Tensor<4> = Tensor::einsum(
            "bthn,bshn->btsh",
            [reshape21_out1.into(), reshape22_out1.into()],
        );
        let mul41_out1 = einsum3_out1.mul(exp2_out1);
        let mul42_out1 = mul41_out1.mul(unsqueeze27_out1);
        let einsum4_out1: Tensor<4> = Tensor::einsum(
            "btsh,bshp->bthp",
            [mul42_out1.into(), x.into()],
        );
        let add24_out1 = einsum4_out1.add(mul40_out1);
        add24_out1
"#;

    const DECAY: &str = r#"
        let clip3_out1 = h.clamp_min(0f64);
        let unsqueeze27_out1: Tensor<4> = clip3_out1.clone().unsqueeze_dims::<4>(&[1]);
        let constant73_out1 = self.constant73.val();
        let mul30_out1 = clip3_out1
            .mul((constant73_out1).unsqueeze_dims(&[0isize, 1isize]));
        let cumsum2_out1 = mul30_out1.cumsum(1);
        let unsqueeze28_out1: Tensor<4> = cumsum2_out1.clone().unsqueeze_dims::<4>(&[1]);
        let unsqueeze29_out1: Tensor<4> = cumsum2_out1.unsqueeze_dims::<4>(&[2]);
        let sub15_out1 = unsqueeze29_out1.sub(unsqueeze28_out1);
        let where13_out1 = ninf
            .clone()
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .mask_where(mask9, sub15_out1);
        let exp2_out1 = where13_out1.exp();
"#;

    const INPUTS: &str = r#"
        let x = self.x.val();
        let reshape19_out1 = self.c.val();
        let reshape20_out1 = self.b.val();
        let constant13_out1 = self.constant13.val();
        let mul40_out1 = (constant13_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .mul(x.clone());
"#;

    fn body_of(code: &str) -> &str {
        &code[..code.find("fn ssd_chunked").expect("function appended")]
    }

    #[test]
    fn rewrites_a_layer_and_removes_the_quadratic_code() {
        let layer = format!(
            "    pub fn forward(&self, h: Tensor<3>, mask9: Tensor<4, Bool>, ninf: Tensor<1>) -> Tensor<4> {{{DECAY}{INPUTS}{SCAN}    }}\n"
        );
        let (code, n) = rewrite(&layer).unwrap();
        assert_eq!(n, 1);
        let body = body_of(&code);
        assert!(body.contains(
            "let add24_out1 = ssd_chunked(x, clip3_out1, constant73_out1, reshape20_out1, reshape19_out1, constant13_out1);"
        ));
        for gone in [
            "einsum",
            "exp2_out1",
            "cumsum2_out1",
            "mul40_out1",
            "unsqueeze27_out1",
            "expand16_out1",
        ] {
            assert!(!body.contains(gone), "{gone} left in:\n{body}");
        }
    }

    #[test]
    fn rewrites_a_scan_split_across_submodules() {
        let code = format!(
            "    pub fn forward(&self, h: Tensor<3>, mask9: Tensor<4, Bool>, ninf: Tensor<1>) -> (Tensor<3>, Tensor<4>, Tensor<4>) {{{DECAY}        (h, exp2_out1, unsqueeze27_out1)\n    }}\n\
             \x20   pub fn forward(&self, exp2_out1: Tensor<4>, unsqueeze27_out1: Tensor<4>) -> Tensor<4> {{{INPUTS}{SCAN}    }}\n\
             \x20   pub fn forward(&self, h: Tensor<3>) -> Tensor<4> {{\n        let (a, exp2_out1, u) = self.one.forward(h);\n        self.two.forward(exp2_out1, u)\n    }}\n"
        );
        let (code, n) = rewrite(&code).unwrap();
        assert_eq!(n, 1);
        let body = body_of(&code);
        assert!(
            body.contains("-> (Tensor<3>, Tensor<1>, Tensor<4>) {"),
            "{body}"
        );
        assert!(
            body.contains("(h, constant73_out1, unsqueeze27_out1)"),
            "{body}"
        );
        assert!(
            body.contains("constant73_out1: Tensor<1>, unsqueeze27_out1: Tensor<4>"),
            "{body}"
        );
        assert!(body.contains(
            "ssd_chunked(x, unsqueeze27_out1.squeeze_dim::<3>(1), constant73_out1, reshape20_out1, reshape19_out1, constant13_out1)"
        ));
        assert!(
            body.contains("let (a, constant73_out1, u) = self.one.forward(h);"),
            "{body}"
        );
        for gone in ["einsum", "exp2_out1", "cumsum2_out1", "mul30_out1"] {
            assert!(!body.contains(gone), "{gone} left in:\n{body}");
        }
    }

    #[test]
    fn rejects_code_without_a_scan() {
        assert!(rewrite("pub fn forward(&self) -> Tensor<1> {\n x\n}\n").is_err());
    }
}
