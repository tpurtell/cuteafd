//! Production code may select a launch's record only through the entry points, and may select
//! precision outside them, or make a raw manifest, only where listed here.
//!
//! The scan counts identifiers, not calls. A call, a function used as a value, a renamed import, a
//! re-export and a use inside a macro all contain the function's name, so each one counts. It ignores
//! comments, strings, the contents of attributes, and code that only test builds compile: `#[cfg(test)]`,
//! `#[test]` and `#[tokio::test]` code. Any other attribute leaves its code as production code.
//!
//! It first finds every file production code reaches, from each crate's roots through modules, `#[path]`
//! and `include!`, in or out of the folders it lists. A file is test code only if test code reaches it
//! and production code never does. A file that neither reaches is production code.
//!
//! It fails on what it cannot read or follow: an unfinished string or comment, unmatched brackets, a
//! module without a file, a conditional `#[path]`, a `#[path]` on an inline module, or a production
//! `include!` of an unknown path. If it is unsure where test code ends, it counts the rest as production
//! code, so it fails loudly.
//!
//! **Limits:** this is not a full parser. It does not see a name that a macro builds from pieces, or
//! expand any other macro. It does not read other packages, code generated in `OUT_DIR`, or a target
//! that a `Cargo.toml` puts outside Cargo's usual places.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const RECORD: [&str; 2] = ["select_mla_record_manifest", "with_mla_record"];
const PRECISION: [&str; 2] = ["select_sparse_mla_manifest", "with_sparse_mla_precision"];
/// Nothing calls these yet: planning and the daemon each get one call, listed when it is added.
const RAW: [&str; 2] = ["from_manifest_bytes", "from_planner_manifest"];

/// (file under `rust/crates`, enclosing function or "", name, count): the definitions and the entry points.
const ENTRY_POINTS: [(&str, &str, &str, usize); 16] = [
    ("cuteafd-core/src/attention.rs", "", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "select_mla_record_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "from_manifest_bytes", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "from_planner_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "from_manifest_bytes", "from_planner_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "launch_manifest", "select_mla_record_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "launch_manifest", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/mla_record.rs", "", "select_mla_record_manifest", 1),
    ("cuteafd-daemon/src/commands/plan.rs", "check_record_programs", "from_manifest_bytes", 1),
    ("cuteafd-daemon/src/families/glm5/mod.rs", "select_launch", "from_manifest_bytes", 1),
    ("cuteafd-daemon/src/families/glm5_flash/mod.rs", "select_launch", "from_manifest_bytes", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "for_launch", "with_mla_record", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "for_launch", "with_sparse_mla_precision", 1),
    ("cuteafd-loader/src/plan/layout/glm5.rs", "select_launch", "from_planner_manifest", 1),
    ("cuteafd-loader/src/plan/layout/glm5_flash.rs", "layout_with_native", "from_planner_manifest", 1),
];
/// The method definitions, inside `impl` blocks.
const METHODS: [(&str, &str, &str, usize); 2] = [
    ("cuteafd-ffi/src/shared/programs.rs", "", "with_mla_record", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "", "with_sparse_mla_precision", 1),
];
/// Precision calls that have not moved to the entry points. When one moves, remove it here in the same commit.
const PRECISION_CALLS: [(&str, &str, &str, usize); 4] = [
    ("cuteafd-daemon/src/families/deepseek_v4/mod.rs", "load", "select_sparse_mla_manifest", 1),
    ("cuteafd-daemon/src/families/deepseek_v4/mod.rs", "with_engine", "with_sparse_mla_precision", 1),
    ("cuteafd-loader/src/plan/layout.rs", "select_card_plans", "select_sparse_mla_manifest", 1),
    ("cuteafd-loader/src/plan/layout/glm5.rs", "native_layout_with_metadata", "select_sparse_mla_manifest", 1),
];

const TARGETS: [&str; 6] = [RECORD[0], RECORD[1], PRECISION[0], PRECISION[1], RAW[0], RAW[1]];

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token<'a> { Ident(&'a str), Text(&'a str), Punct(char) }

#[inline]
fn is_word_byte(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphanumeric()
}

/// Identifiers, string contents and punctuation, without comments, numbers or character literals.
fn lex(source: &str) -> Result<Vec<(Token<'_>, usize)>, String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let (mut out, mut at, mut line) = (Vec::with_capacity((len / 16).min(1024)), 0usize, 1usize);
    while at < len {
        let b = bytes[at];
        let start = line;
        if b == b'\n' { line += 1; at += 1; }
        else if b == b' ' || b == b'\t' || b == b'\r' { at += 1; }
        else if b == b'/' && bytes.get(at + 1) == Some(&b'/') {
            at += 2;
            while at < len && bytes[at] != b'\n' { at += 1; }
        } else if b == b'/' && bytes.get(at + 1) == Some(&b'*') {
            let mut depth = 0usize;
            loop {
                if at + 1 < len && bytes[at] == b'/' && bytes[at + 1] == b'*' {
                    depth += 1; at += 2;
                } else if at + 1 < len && bytes[at] == b'*' && bytes[at + 1] == b'/' {
                    depth -= 1; at += 2;
                    if depth == 0 { break; }
                } else if at < len {
                    line += usize::from(bytes[at] == b'\n');
                    at += 1;
                } else {
                    return Err(format!("line {start}: unfinished comment"));
                }
            }
        } else if is_word_byte(b) || b >= 0x80 {
            let first = at;
            let first_char = if b < 0x80 { b as char } else { source[at..].chars().next().unwrap() };
            if b >= 0x80 && !first_char.is_alphanumeric() {
                if first_char.is_whitespace() {
                    at += first_char.len_utf8();
                } else {
                    out.push((Token::Punct(first_char), start));
                    at += first_char.len_utf8();
                }
                continue;
            }
            while at < len {
                let cur = bytes[at];
                if cur < 0x80 {
                    if is_word_byte(cur) { at += 1; } else { break; }
                } else {
                    let ch = source[at..].chars().next().unwrap();
                    if ch == '_' || ch.is_alphanumeric() { at += ch.len_utf8(); } else { break; }
                }
            }
            let text = &source[first..at];
            let mut hashes = 0usize;
            while bytes.get(at + hashes) == Some(&b'#') { hashes += 1; }
            if matches!(text, "r" | "br" | "cr") && bytes.get(at + hashes) == Some(&b'"') {
                at += hashes + 1;
                let body = at;
                loop {
                    if at >= len { return Err(format!("line {start}: unfinished raw string")); }
                    if bytes[at] == b'"' && (1..=hashes).all(|i| bytes.get(at + i) == Some(&b'#')) {
                        break;
                    }
                    line += usize::from(bytes[at] == b'\n');
                    at += 1;
                }
                out.push((Token::Text(&source[body..at]), start));
                at += hashes + 1;
            } else if text == "r" && hashes == 1 && bytes.get(at + 1).is_some_and(|&nb| is_word_byte(nb) || nb >= 0x80) {
                at += 1; // a raw identifier (`r#name`): the name follows
            } else if matches!(text, "b" | "c") && bytes.get(at) == Some(&b'"')
                || text == "b" && bytes.get(at) == Some(&b'\'') {
                // The prefix of a byte or C string or a byte character; the literal follows.
            } else if !first_char.is_numeric() {
                out.push((Token::Ident(text), start));
            }
        } else if b == b'"' {
            at += 1;
            let body = at;
            loop {
                if at >= len { return Err(format!("line {start}: unfinished string")); }
                match bytes[at] {
                    b'"' => { out.push((Token::Text(&source[body..at]), start)); at += 1; break; }
                    b'\\' => {
                        if at + 1 >= len { return Err(format!("line {start}: unfinished string")); }
                        let next = bytes[at + 1];
                        if next < 0x80 {
                            line += usize::from(next == b'\n');
                            at += 2;
                        } else {
                            let ch = source[at + 1..].chars().next().unwrap();
                            at += 1 + ch.len_utf8();
                        }
                    }
                    b'\n' => { line += 1; at += 1; }
                    _ => { at += 1; }
                }
            }
        } else if b == b'\'' {
            if bytes.get(at + 1) == Some(&b'\\') {
                at += 2;
                if at < len {
                    let ch = source[at..].chars().next().unwrap();
                    at += ch.len_utf8();
                }
                while at < len && bytes[at] != b'\'' && bytes[at] != b'\n' { at += 1; }
                if bytes.get(at) != Some(&b'\'') { return Err(format!("line {start}: unfinished character")); }
                at += 1;
            } else if at + 1 < len {
                let ch = source[at + 1..].chars().next().unwrap();
                let after = at + 1 + ch.len_utf8();
                if bytes.get(after) == Some(&b'\'') {
                    at = after + 1;
                } else if ch == '_' || ch.is_alphanumeric() {
                    at = after;
                    while at < len {
                        let cur = bytes[at];
                        if cur < 0x80 {
                            if is_word_byte(cur) { at += 1; } else { break; }
                        } else {
                            let c2 = source[at..].chars().next().unwrap();
                            if c2 == '_' || c2.is_alphanumeric() { at += c2.len_utf8(); } else { break; }
                        }
                    }
                } else {
                    return Err(format!("line {start}: unfinished character"));
                }
            } else {
                return Err(format!("line {start}: unfinished character"));
            }
        } else {
            out.push((Token::Punct(b as char), start));
            at += 1;
        }
    }
    Ok(out)
}

/// Whether a `cfg` predicate is true only in test builds: `test`, or `all(...)` with one that is.
fn test_only(tokens: &[(Token<'_>, usize)]) -> bool {
    match tokens {
        [(Token::Ident(name), _)] => *name == "test",
        [(Token::Ident(all), _), (Token::Punct('('), _), inner @ .., (Token::Punct(')'), _)] if *all == "all" => {
            let (mut depth, mut first) = (0usize, 0);
            for (i, (token, _)) in inner.iter().enumerate() {
                match token {
                    Token::Punct('(') => depth += 1,
                    Token::Punct(')') => { let Some(less) = depth.checked_sub(1) else { return false }; depth = less; }
                    Token::Punct(',') if depth == 0 => { if test_only(&inner[first..i]) { return true; } first = i + 1; }
                    _ => {}
                }
            }
            test_only(&inner[first..])
        }
        _ => false,
    }
}

#[derive(Debug, Default)]
struct Scan {
    /// (enclosing function or "", name) -> count, outside test code.
    found: BTreeMap<(String, String), usize>,
    /// Files of child modules: (the path from this file's module folder, a `#[path]`, test code?).
    /// `include!("file")` is listed too, with no module path.
    modules: Vec<(Vec<String>, Option<String>, bool)>,
}

fn is(token: Option<&(Token<'_>, usize)>, c: char) -> bool { matches!(token, Some((Token::Punct(p), _)) if *p == c) }
fn ident<'a>(token: Option<&(Token<'a>, usize)>) -> Option<&'a str> {
    match token { Some((Token::Ident(name), _)) => Some(*name), _ => None }
}

/// The index after the bracket that closes the one at `open`.
fn close(tokens: &[(Token<'_>, usize)], open: usize) -> Result<usize, String> {
    let mut stack = Vec::new();
    for (i, (token, line)) in tokens.iter().enumerate().skip(open) {
        match token {
            Token::Punct(c @ ('(' | '[' | '{')) => stack.push(*c),
            Token::Punct(c @ (')' | ']' | '}')) => {
                if !matches!((stack.pop(), c), (Some('('), ')') | (Some('['), ']') | (Some('{'), '}')) {
                    return Err(format!("line {line}: unmatched `{c}`"));
                }
                if stack.is_empty() { return Ok(i + 1); }
            }
            _ => {}
        }
    }
    Err(format!("line {}: unclosed bracket", tokens[open].1))
}

/// Scans one file's production code. `test_file`: only test builds compile the whole file.
fn scan(source: &str, mut test_file: bool) -> Result<Scan, String> {
    let tokens = lex(source)?;
    let mut out = Scan::default();
    // Each open bracket: which one, the function whose body it starts, the inline module it starts.
    let mut open: Vec<(char, Option<&str>, Option<&str>)> = Vec::new();
    let mut function: Option<(usize, &str)> = None;
    let mut inline: Option<(usize, &str)> = None;
    // Where the current test-only item ends (exclusive), and the attributes before the next item.
    let (mut skip_until, mut at) = (0, 0);
    let (mut pending_test, mut pending_path): (bool, Option<&str>) = (false, None);
    while at < tokens.len() {
        let (token, line) = &tokens[at];
        let inner = is(tokens.get(at + 1), '!');
        if *token == Token::Punct('#') && is(tokens.get(at + 1 + usize::from(inner)), '[') {
            let start = at + 1 + usize::from(inner);
            let end = close(&tokens, start)?;
            let body = &tokens[start + 1..end - 1];
            let test = match body {
                [(Token::Ident(cfg), _), (Token::Punct('('), _), predicate @ .., (Token::Punct(')'), _)] if *cfg == "cfg" => test_only(predicate),
                // Only the test attributes this repo uses: `#[test]`, `#[tokio::test]` and `#[tokio::test(...)]`.
                [(Token::Ident(test), _)] => !inner && *test == "test",
                [(Token::Ident(tokio), _), (Token::Punct(':'), _), (Token::Punct(':'), _), (Token::Ident(test), _), rest @ ..] =>
                    !inner && *tokio == "tokio" && *test == "test" && (rest.is_empty() || is(rest.first(), '(')),
                _ => false,
            };
            if ident(body.first()) == Some("cfg_attr") && body.windows(2).any(|pair| ident(pair.first()) == Some("path") && is(pair.get(1), '=')) {
                return Err(format!("line {line}: cannot follow a conditional `#[path]`"));
            }
            if inner {
                // `#![cfg(test)]` covers the whole file only at its top; inside a module it is left as production code.
                if test && open.is_empty() { test_file = true; }
            } else {
                pending_test |= test;
                if let [(Token::Ident(path), _), (Token::Punct('='), _), (Token::Text(file), _)] = body {
                    if *path == "path" { pending_path = Some(*file); }
                }
            }
            at = end;
            continue;
        }
        let in_test = test_file || at < skip_until;
        // A child module in its own file: `mod name;`
        let mut item = at;
        if ident(tokens.get(item)) == Some("pub") {
            item += 1;
            if is(tokens.get(item), '(') { item = close(&tokens, item)?; }
        }
        if ident(tokens.get(item)) == Some("mod") && is(tokens.get(item + 2), ';') {
            if let Some(name) = ident(tokens.get(item + 1)) {
                let mut path: Vec<String> = open.iter().filter_map(|(_, _, module)| module.map(str::to_owned)).collect();
                path.push(name.to_owned());
                out.modules.push((path, pending_path.take().map(str::to_owned), in_test || pending_test));
                pending_test = false;
                at = item + 3;
                continue;
            }
        }
        if ident(tokens.get(item)) == Some("mod") && pending_path.is_some() {
            return Err(format!("line {line}: cannot follow a `#[path]` on an inline module"));
        }
        if pending_test && !in_test {
            // The test-only item ends at its first `;` or first `{...}`, or at a `,` in a list, or where the enclosing
            // bracket closes. Stopping early only counts more code as production code.
            let listed = !matches!(ident(tokens.get(item)), Some("fn" | "mod" | "impl" | "struct" | "enum" | "union"
                | "trait" | "macro_rules" | "use" | "static" | "const" | "type" | "extern" | "unsafe" | "async"));
            let mut end = at;
            while let Some((token, _)) = tokens.get(end) {
                match token {
                    Token::Punct('{') => { end = close(&tokens, end)?; break; }
                    Token::Punct('(' | '[') => end = close(&tokens, end)?,
                    Token::Punct(')' | ']' | '}') => break,
                    Token::Punct(';') => { end += 1; break; }
                    Token::Punct(',') if listed => { end += 1; break; }
                    _ => end += 1,
                }
            }
            skip_until = end;
        }
        // `pub` comes before the item it belongs to, so keep the item's attributes until the item itself.
        if !matches!(ident(tokens.get(at)), Some("pub")) { pending_test = false; pending_path = None; }
        let in_test = test_file || at < skip_until;
        match *token {
            Token::Ident(name) => {
                if name == "fn" {
                    if let Some(name) = ident(tokens.get(at + 1)) { function = Some((open.len(), name)); }
                } else if name == "mod" {
                    if let Some(name) = ident(tokens.get(at + 1)) { inline = Some((open.len(), name)); }
                }
                if name == "include" && is(tokens.get(at + 1), '!') && ['(', '[', '{'].iter().any(|c| is(tokens.get(at + 2), *c)) {
                    match &tokens[at + 3..close(&tokens, at + 2)? - 1] {
                        [(Token::Text(file), _)] | [(Token::Text(file), _), (Token::Punct(','), _)] =>
                            out.modules.push((Vec::new(), Some((*file).to_owned()), in_test)),
                        path if in_test || path.iter().any(|(token, _)| *token == Token::Text("OUT_DIR")) => {}
                        _ => return Err(format!("line {line}: cannot follow an `include!` of an unknown path")),
                    }
                }
                if !in_test && TARGETS.contains(&name) {
                    let around = open.iter().rev().find_map(|(_, function, _)| *function).unwrap_or_default();
                    *out.found.entry((around.to_owned(), name.to_owned())).or_default() += 1;
                }
            }
            Token::Punct(c @ ('(' | '[' | '{')) => {
                let body = |pending: &mut Option<(usize, &'static str)>| -> Option<&'static str> {
                    let _ = pending;
                    None
                };
                let _ = body;
                let func = match function {
                    Some((depth, name)) if c == '{' && depth == open.len() => { function = None; Some(name) }
                    _ => None,
                };
                let module = match inline {
                    Some((depth, name)) if c == '{' && depth == open.len() => { inline = None; Some(name) }
                    _ => None,
                };
                open.push((c, func, module));
            }
            Token::Punct(c @ (')' | ']' | '}')) => {
                if !matches!((open.pop().map(|(c, _, _)| c), c), (Some('('), ')') | (Some('['), ']') | (Some('{'), '}')) {
                    return Err(format!("line {line}: unmatched `{c}`"));
                }
            }
            Token::Punct(';') => {
                if function.is_some_and(|(depth, _)| depth == open.len()) { function = None; }
            }
            _ => {}
        }
        at += 1;
    }
    if !open.is_empty() { return Err("unclosed bracket at the end of the file".into()); }
    Ok(out)
}

/// A file, and whether it owns its folder: whether its child modules are beside it, not in a folder with
/// its name. None: nothing shows how the file is compiled, so its children may be in either place.
type Node = (PathBuf, Option<bool>);

/// The files that a declaration in `file` can mean. As in rustc, a crate root, a `mod.rs` and every
/// `#[path]` file own their folder, and a `name.rs` does not. An included file can be in any module.
fn child_files((file, owns): &Node, path: &[String], attribute: Option<&str>) -> Vec<Node> {
    let (Some(parent), Some(stem)) = (file.parent(), file.file_stem()) else { return Vec::new() };
    let mut options = BTreeSet::new();
    match (path.split_last(), attribute) {
        (None, Some(included)) => { options.insert((parent.join(included), None)); }
        (None, None) => {}
        (Some((name, inline)), attribute) => for own in [true, false] {
            if owns.is_some_and(|owns| owns != own) { continue; }
            let mut folder = if own { parent.to_path_buf() } else { parent.join(stem) };
            folder.extend(inline);
            match attribute {
                Some(file) => { options.insert((if inline.is_empty() { parent } else { folder.as_path() }.join(file), Some(true))); }
                None => options.extend([(folder.join(format!("{name}.rs")), Some(false)), (folder.join(name).join("mod.rs"), Some(true))]),
            }
        },
    }
    options.into_iter().filter(|(file, _)| file.is_file()).collect()
}

/// The files each declaration in a file can mean, and whether it is test code. Every one must have a file.
fn children(
    scans: &mut BTreeMap<PathBuf, Scan>,
    prescanned: &mut BTreeMap<PathBuf, Result<Scan, String>>,
    node: &Node,
    test_file: bool,
) -> Result<Vec<(Vec<Node>, bool)>, String> {
    let file = &node.0;
    let error = |error: String| format!("{}: {error}", file.display());
    if !scans.contains_key(file) {
        let scanned = if let Some(res) = prescanned.remove(file) {
            res?
        } else {
            let source = std::fs::read_to_string(file).map_err(|e| error(e.to_string()))?;
            scan(&source, false).map_err(error)?
        };
        scans.insert(file.clone(), scanned);
    }
    scans[file].modules.iter().map(|(path, attribute, test)| {
        let test = test_file || *test;
        let found = child_files(node, path, attribute.as_deref());
        if found.is_empty() {
            let name = if path.is_empty() { attribute.clone().unwrap_or_default() } else { path.join("::") };
            return Err(error(format!("no file for {} module {name}", if test { "test" } else { "production" })));
        }
        let real = |(child, owns): Node| Ok((child.canonicalize().map_err(|e| error(e.to_string()))?, owns));
        Ok((found.into_iter().map(real).collect::<Result<Vec<Node>, String>>()?, test))
    }).collect()
}

/// Whether `file` is a crate root in one of Cargo's usual places. It is production code, however else it is declared.
fn crate_root(crates: &Path, file: &Path) -> bool {
    let parts: Vec<_> = file.strip_prefix(crates).unwrap().iter().skip(1).filter_map(|part| part.to_str()).collect();
    matches!(parts[..], ["build.rs"] | ["src", "lib.rs" | "main.rs"] | ["src", "bin", _] | ["src", "bin", _, "main.rs"]
        | ["examples" | "benches", _] | ["examples" | "benches", _, "main.rs"])
}

fn rust_files(folder: &Path, out: &mut BTreeSet<PathBuf>) {
    for entry in std::fs::read_dir(folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display())) {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() { rust_files(&path, out); }
        else if path.extension().is_some_and(|e| e == "rs") { out.insert(path); }
    }
}

/// Every use in production code under `crates`, and in any other file it reaches, as (file, enclosing
/// function, name, count). A crate's `tests/` folder is test code unless production code reaches a file in it.
fn production_uses(crates: &Path) -> Result<Vec<(String, String, String, usize)>, String> {
    let crates = &crates.canonicalize().map_err(|e| format!("{}: {e}", crates.display()))?;
    let mut files = BTreeSet::new();
    for entry in std::fs::read_dir(crates).unwrap_or_else(|e| panic!("{}: {e}", crates.display())) {
        let folder = entry.unwrap().path();
        if !folder.is_dir() { continue; }
        for part in ["src", "examples", "benches"] {
            if folder.join(part).is_dir() { rust_files(&folder.join(part), &mut files); }
        }
        if folder.join("build.rs").is_file() { files.insert(folder.join("build.rs")); }
    }
    let file_list: Vec<PathBuf> = files.iter().cloned().collect();
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(file_list.len().max(1));
    let mut prescanned: BTreeMap<PathBuf, Result<Scan, String>> = if workers > 1 && file_list.len() >= 16 {
        let chunk_size = file_list.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = file_list.chunks(chunk_size).map(|chunk| {
                scope.spawn(move || {
                    chunk.iter().map(|file| {
                        let error = |error: String| format!("{}: {error}", file.display());
                        let res = std::fs::read_to_string(file)
                            .map_err(|e| error(e.to_string()))
                            .and_then(|source| scan(&source, false).map_err(error));
                        (file.clone(), res)
                    }).collect::<Vec<_>>()
                })
            }).collect();
            let mut map = BTreeMap::new();
            for handle in handles {
                for (file, res) in handle.join().unwrap() { map.insert(file, res); }
            }
            map
        })
    } else {
        BTreeMap::new()
    };
    let mut scans = BTreeMap::new();
    let mut pending: Vec<Node> = files.iter().filter(|file| crate_root(crates, file)).map(|file| (file.clone(), Some(true))).collect();
    let (mut production, mut test_roots) = (BTreeSet::new(), BTreeSet::new());
    let reached = loop {
        // Everything production code reaches comes first, whatever order the modules are declared in.
        while let Some(node) = pending.pop() {
            if !production.insert(node.clone()) { continue; }
            for (found, test) in children(&mut scans, &mut prescanned, &node, false)? {
                // If a test declaration can mean more than one file, they are all production code.
                if test && found.len() == 1 { test_roots.extend(found); } else { pending.extend(found); }
            }
        }
        let (mut tests, mut test_pending) = (BTreeSet::new(), Vec::from_iter(test_roots.iter().cloned()));
        while let Some(node) = test_pending.pop() {
            if !tests.insert(node.clone()) { continue; }
            for (found, _) in children(&mut scans, &mut prescanned, &node, true)? {
                if found.len() == 1 { test_pending.extend(found); } else { pending.extend(found); }
            }
        }
        // A file that production code reaches is never test code, even if test code reaches it too.
        let reached: BTreeSet<PathBuf> = production.iter().map(|(file, _)| file.clone()).collect();
        let tests: BTreeSet<PathBuf> = tests.into_iter().map(|(file, _)| file).collect();
        // Nothing explains the rest, so they and everything they declare are production code.
        pending.extend(files.iter().filter(|file| !reached.contains(*file) && !tests.contains(*file)).map(|file| (file.clone(), None)));
        pending.retain(|node| !production.contains(node));
        if pending.is_empty() { break reached; }
    };
    let mut out = Vec::new();
    for file in &reached {
        let name = file.strip_prefix(crates).unwrap_or(file).to_string_lossy().replace('\\', "/");
        for ((function, used), count) in &scans[file].found { out.push((name.clone(), function.clone(), used.clone(), *count)); }
    }
    Ok(out)
}

#[test]
fn only_the_entry_points_select_records_and_only_the_listed_calls_select_precision() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let found: BTreeSet<_> = production_uses(crates).unwrap().into_iter().collect();
    let expected: BTreeSet<_> = ENTRY_POINTS.iter().chain(&METHODS).chain(&PRECISION_CALLS)
        .map(|(file, function, name, count)| (file.to_string(), function.to_string(), name.to_string(), *count)).collect();
    let new: Vec<_> = found.difference(&expected).collect();
    let gone: Vec<_> = expected.difference(&found).collect();
    assert!(new.is_empty() && gone.is_empty(), "uses not on the list: {new:#?}\nlisted uses not found: {gone:#?}");
}

#[test]
fn every_way_of_using_a_function_counts_outside_test_code() {
    let uses = |source: &str| scan(source, false).unwrap().found.into_iter()
        .map(|((function, name), count)| (function, name, count)).collect::<Vec<_>>();
    let one = |function: &str| vec![(function.to_string(), "select_sparse_mla_manifest".to_string(), 1)];
    for (label, source, function) in [
        ("a call", "fn load() { attention::select_sparse_mla_manifest(&mut m, p); }", "load"),
        ("a call moved to another function", "fn other() { if x { select_sparse_mla_manifest(&mut m, p); } }", "other"),
        ("a renamed import", "use attention::{select_sparse_mla_manifest as pick, Other}; fn f() { pick(); }", ""),
        ("a re-export", "pub use attention::select_sparse_mla_manifest;", ""),
        ("a function value", "fn f() { let pick = select_sparse_mla_manifest; pick(m, p); }", "f"),
        ("a macro call", "fn f() { run!(select_sparse_mla_manifest(m, p)); }", "f"),
        ("a macro definition", "macro_rules! pick { () => { select_sparse_mla_manifest(m, p) } }", ""),
        ("a raw identifier", "fn f() { r#select_sparse_mla_manifest(m, p); }", "f"),
        ("a closure in a method", "impl A { pub async fn go<'a>(&'a self) -> [u8; 2] { x.map(|m| select_sparse_mla_manifest(m, 'x')); } }", "go"),
        ("a nested function", "fn outer() { fn inner() { select_sparse_mla_manifest(m, p); } }", "inner"),
        ("after a nested function", "fn outer() { fn inner() {} select_sparse_mla_manifest(m, p); }", "outer"),
        ("a trait method without a body, then a call", "trait T { fn no_body(x: [u8; 2]); } const X: F = select_sparse_mla_manifest;", ""),
        ("not(test)", "#[cfg(not(test))] fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("any(test, ...)", "#[cfg(any(test, feature = \"x\"))] fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("all(any(test), ...)", "#[cfg(all(any(test, unix), feature = \"x\"))] fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("cfg_attr(test)", "#[cfg_attr(test, allow(unused))] fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("after a test module", "#[cfg(test)] mod tests { fn t() { select_sparse_mla_manifest(m, p); } } fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("after a test import", "#[cfg(test)] use x::{select_sparse_mla_manifest}; fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("after a test field", "struct S { #[cfg(test)] a: A, b: B } fn f() { select_sparse_mla_manifest(m, p); }", "f"),
        ("after a test statement", "fn f() { #[cfg(test)] if x { y(); } select_sparse_mla_manifest(m, p); }", "f"),
        ("after a test statement without braces", "fn f() { #[cfg(test)] y(a, b); select_sparse_mla_manifest(m, p); }", "f"),
        ("after a commented-out use", "/* select_sparse_mla_manifest /* nested */ */ fn f() { // select_sparse_mla_manifest\n select_sparse_mla_manifest(m, p); }", "f"),
    ] { assert_eq!(uses(source), one(function), "{label}: {source}"); }
    assert_eq!(uses("fn f() { select_sparse_mla_manifest(m, p); select_sparse_mla_manifest(m, p); }"),
        vec![("f".to_string(), "select_sparse_mla_manifest".to_string(), 2)], "two calls in one function");
    for (label, source) in [
        ("a comment", "// select_sparse_mla_manifest\n/// with_mla_record\n//! x\n/* with_sparse_mla_precision */"),
        ("strings", r###"fn f() { a("with_mla_record \" x"); b(r#"with_mla_record " "#); c(b"with_mla_record"); d(c"with_mla_record"); e('"', '\'', '\u{41}', b'"', b'\\'); }"###),
        ("a test module", "#[cfg(test)] mod tests { use x::with_mla_record; #[test] fn t() { with_mla_record(); } }"),
        ("a test module with other attributes", "#[cfg(test)] #[allow(dead_code)] pub(crate) mod tests { fn t() { with_mla_record(); } }"),
        ("all(test, ...)", "#[cfg(all(test, target_os = \"linux\"))] fn t() { with_mla_record(); }"),
        ("a test function", "#[test] fn t() { with_mla_record(); } #[tokio::test(flavor = \"x\")] async fn u() { with_mla_record(); }"),
        ("a whole test file", "#![cfg(test)] fn f() { with_mla_record(); }"),
        ("a longer name", "fn f() { with_mla_records(); my_with_mla_record(); select_mla_record(); }"),
    ] { assert!(uses(source).is_empty(), "{label}: {source}"); }
    let method = "fn f() { x.with_mla_record(a, b); }";
    assert_eq!(uses(method), vec![("f".to_string(), "with_mla_record".to_string(), 1)]);
    assert!(scan(method, true).unwrap().found.is_empty(), "a file that only test builds compile");
}

#[test]
fn a_file_that_cannot_be_read_properly_fails_the_check() {
    for (source, reason) in [("fn f() {", "unclosed"), ("fn f() { ) }", "unmatched"), ("fn f() } ", "unmatched"), ("fn f() { (] }", "unmatched"),
        ("let x = \"abc", "unfinished string"), ("let x = r#\"abc\"", "unfinished raw string"), ("/* /* */", "unfinished comment"),
        ("let x = '\\n", "unfinished character"), ("#[cfg(test) fn f() {}", "un")] {
        let error = scan(source, false).unwrap_err();
        assert!(error.contains(reason), "{source}: {error}");
    }
}

#[test]
fn test_modules_in_their_own_files_are_found_or_fail_the_check() {
    /// A folder of this process's own, removed at the end.
    struct Folder(PathBuf);
    impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let folder = Folder(std::env::temp_dir().join(format!("cuteafd-source-check-{}", std::process::id())));
    std::fs::create_dir(&folder.0).unwrap();
    let write = |name: &str, text: &str| {
        let path = folder.0.join("one").join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    let use_it = "fn f() { with_mla_record(); }";
    write("src/lib.rs", "#[cfg(test)] mod tests; mod a; #[cfg(test)] #[path = \"odd_name.rs\"] mod odd; mod tests_by_name_only; mod both;\n\
        #[cfg(test)] #[path = \"both.rs\"] mod also; mod inline { #[cfg(test)] mod deep; }");
    write("src/tests.rs", &format!("mod child; {use_it}"));
    write("src/tests/child.rs", use_it);
    write("src/odd_name.rs", use_it);
    write("src/inline/deep.rs", use_it);
    write("src/a/mod.rs", "#[cfg(test)] pub(super) mod checks;");
    write("src/a/checks.rs", use_it);
    write("tests/integration.rs", use_it);
    let found = || production_uses(&folder.0).unwrap().into_iter().map(|(file, ..)| file).collect::<Vec<_>>();
    write("src/tests_by_name_only.rs", use_it);
    write("src/both.rs", use_it);
    write("examples/example.rs", use_it);
    write("build.rs", use_it);
    assert_eq!(found(), ["one/build.rs", "one/examples/example.rs", "one/src/both.rs", "one/src/tests_by_name_only.rs"]);
    std::fs::remove_file(folder.0.join("one/src/a/checks.rs")).unwrap();
    let error = production_uses(&folder.0).unwrap_err();
    assert!(error.contains("no file for test module checks"), "{error}");
    write("src/a/checks.rs", "fn broken() {");
    let error = production_uses(&folder.0).unwrap_err();
    assert!(error.contains("checks.rs") && error.contains("unclosed"), "{error}");
}

const USE: &str = "fn f() { with_mla_record(); }";

/// The files with production uses in a tree made of `files` (path under `crates`, source). The tree is
/// this test's own folder, removed at the end. `name` must be different for every call.
fn files_used(name: &str, files: &[(&str, &str)]) -> Result<Vec<String>, String> {
    struct Folder(PathBuf);
    impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let folder = Folder(std::env::temp_dir().join(format!("cuteafd-source-check-{name}-{}", std::process::id())));
    std::fs::create_dir(&folder.0).unwrap();
    for (file, source) in files {
        let path = folder.0.join("crates").join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    let outside = folder.0.canonicalize().unwrap().to_string_lossy().into_owned();
    Ok(production_uses(&folder.0.join("crates"))?.into_iter().map(|(file, ..)| file.replace(&outside, "outside")).collect())
}

/// A file that test code and production code both reach is production code, and so are its children,
/// however deep it is and whichever module is declared first.
#[test]
fn production_code_that_test_code_also_reaches_still_counts() {
    let used = [("test-first", "#[cfg(test)] mod checks; mod a;"), ("production-first", "mod a; #[cfg(test)] mod checks;")]
        .map(|(name, modules)| (name, files_used(&format!("shared-{name}"), &[
            ("one/src/lib.rs", modules),
            ("one/src/checks.rs", "mod one;"),
            ("one/src/checks/one.rs", "mod two;"),
            ("one/src/checks/one/two.rs", &format!("#[path = \"../../shared/inner.rs\"] mod inner; mod only; {USE}")),
            ("one/src/checks/one/two/only.rs", USE),
            ("one/src/a.rs", "mod b;"),
            ("one/src/a/b.rs", "#[path = \"../shared/inner.rs\"] mod inner;"),
            ("one/src/shared/inner.rs", &format!("mod leaf; {USE}")),
            ("one/src/shared/leaf.rs", USE),
        ]).unwrap()));
    let shared = || ["one/src/shared/inner.rs", "one/src/shared/leaf.rs"].map(String::from).to_vec();
    assert_eq!(used, [("test-first", shared()), ("production-first", shared())]);
}

#[test]
fn a_production_file_outside_the_usual_folders_is_scanned() {
    let used = files_used("outside", &[
        ("one/src/lib.rs", "#[path = \"../tests/helper.rs\"] mod helper; #[path = \"../../../elsewhere.rs\"] mod elsewhere;"),
        ("one/tests/helper.rs", &format!("mod inner; {USE}")),
        ("one/tests/inner.rs", USE),
        ("one/tests/integration.rs", USE),
        ("../elsewhere.rs", USE),
    ]);
    let mut used = used.unwrap();
    used.sort();
    assert_eq!(used, ["one/tests/helper.rs", "one/tests/inner.rs", "outside/elsewhere.rs"]);
}

#[test]
fn a_missing_production_module_fails_the_check() {
    let results = [("plain", "mod gone;"), ("inline", "mod inner { mod gone; }"), ("path", "#[path = \"gone.rs\"] mod gone;"),
        ("include", "include!(\"gone.rs\");")].map(|(name, source)| {
        let used = files_used(&format!("missing-{name}"), &[("one/src/lib.rs", "mod a;"), ("one/src/a.rs", source)]);
        (name, used.map_err(|error| error.rsplit('/').next().unwrap().to_string()))
    });
    let missing = |name: &str| -> Result<Vec<String>, String> { Err(format!("a.rs: no file for production module {name}")) };
    assert_eq!(results, [("plain", missing("gone")), ("inline", missing("inner::gone")), ("path", missing("gone")),
        ("include", missing("gone.rs"))]);
}

/// A child beside its parent, or in a folder with its parent's name, as rustc finds it. Test code also
/// declares each child here, so each is production code only if its production parent finds it.
#[test]
fn a_child_module_is_found_where_rustc_finds_it() {
    let path = files_used("owner-path", &[
        ("one/src/lib.rs", "#[path = \"x/odd.rs\"] mod odd; mod named; #[cfg(test)] #[path = \"x/kid.rs\"] mod kid; \
            #[cfg(test)] #[path = \"named/kid.rs\"] mod named_kid;"),
        ("one/src/x/odd.rs", "mod kid;"),
        ("one/src/x/kid.rs", USE),
        ("one/src/named.rs", "mod kid;"),
        ("one/src/named/kid.rs", USE),
    ]);
    assert_eq!(path.unwrap(), ["one/src/named/kid.rs", "one/src/x/kid.rs"]);
    let root = files_used("owner-root", &[
        ("one/src/lib.rs", "#[cfg(test)] #[path = \"bin/tool.rs\"] mod tool;"),
        ("one/src/bin/tool.rs", USE),
        ("one/examples/sample.rs", "mod part;"),
        ("one/examples/part/mod.rs", USE),
    ]);
    assert_eq!(root.unwrap(), ["one/examples/part/mod.rs", "one/src/bin/tool.rs"]);
}

/// Where nothing shows how a file is compiled, or which file a test declaration means, it is production code.
#[test]
fn anything_unclear_is_production_code() {
    let undeclared = files_used("undeclared", &[
        ("one/src/lib.rs", "#[cfg(test)] #[path = \"lost/kid.rs\"] mod kid;"),
        ("one/src/lost.rs", &format!("mod kid; {USE}")),
        ("one/src/lost/kid.rs", USE),
    ]);
    assert_eq!(undeclared.unwrap(), ["one/src/lost/kid.rs", "one/src/lost.rs"]);
    let two_files = files_used("two-files", &[
        ("one/src/lib.rs", "#[cfg(test)] #[path = \"x.rs\"] mod beside; #[cfg(test)] #[path = \"lost/x.rs\"] mod inside;"),
        ("one/src/lost.rs", "#[cfg(test)] mod x;"),
        ("one/src/x.rs", USE),
        ("one/src/lost/x.rs", USE),
    ]);
    assert_eq!(two_files.unwrap(), ["one/src/lost/x.rs", "one/src/x.rs"]);
    let two_test_files = files_used("two-test-files", &[
        ("one/src/lib.rs", "#[cfg(test)] mod t;"),
        ("one/src/t.rs", "include!(\"part.rs\");"),
        ("one/src/part.rs", "mod y;"),
        ("one/src/y.rs", USE),
        ("one/src/part/y.rs", USE),
    ]);
    assert_eq!(two_test_files.unwrap(), ["one/src/part/y.rs", "one/src/y.rs"]);
}

#[test]
fn an_included_file_is_followed_or_fails_the_check() {
    let used = [("plain", "include!(\"part.rs\");"), ("comma", "include!(\"part.rs\",);"), ("square", "include![\"part.rs\"];")]
        .map(|(name, include)| (name, files_used(&format!("include-{name}"), &[
            ("one/src/lib.rs", &format!("{include} #[cfg(test)] mod part;")), ("one/src/part.rs", USE)]).unwrap()));
    assert_eq!(used, ["plain", "comma", "square"].map(|name| (name, vec!["one/src/part.rs".to_string()])));
    let test = files_used("include-test", &[("one/src/lib.rs", "#[cfg(test)] include!(\"part.rs\");"), ("one/src/part.rs", USE)]);
    assert_eq!(test, Ok(Vec::new()), "included only by test code");
    let unknown = ["include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/x.rs\"));", "include!($file);", "include!(FILE);"];
    let error = |source: &str| scan(source, false).err();
    assert_eq!(unknown.map(error), [(); 3].map(|_| Some("line 1: cannot follow an `include!` of an unknown path".to_string())));
    assert_eq!(unknown.map(|source| error(&format!("#[cfg(test)] mod t {{ {source} }}"))), [None, None, None], "in test code");
    assert_eq!(error("include!(concat!(env!(\"OUT_DIR\"), \"/x.rs\"));"), None, "generated code");
}

#[test]
fn a_path_that_cannot_be_followed_fails_the_check() {
    let error = |source: &str| scan(source, false).err();
    let conditional = ["#[cfg_attr(unix, path = \"x.rs\")] mod x;", "#[cfg_attr(all(test, unix), path = \"x.rs\")] pub mod x;"];
    assert_eq!(conditional.map(error), [(); 2].map(|_| Some("line 1: cannot follow a conditional `#[path]`".to_string())));
    let inline = ["#[path = \"x\"] mod inner { mod y; }", "#[path = \"x\"] pub(crate) mod inner { mod y; }"];
    assert_eq!(inline.map(error), [(); 2].map(|_| Some("line 1: cannot follow a `#[path]` on an inline module".to_string())));
}

/// Only the test attributes this repo uses make code test code. Another attribute's name doesn't.
#[test]
fn an_unknown_attribute_leaves_its_code_as_production_code() {
    let uses = |attribute: &'static str| (attribute, scan(&format!("{attribute} fn f() {{ with_mla_record(); }}"), false).unwrap().found.len());
    let unknown = ["#[other::test]", "#[my::tokio::test]", "#[tokio::other::test]", "#[other::test(x)]", "#[tokio::test::other]",
        "#[test(x)]", "#[rstest]", "#[cfg_attr(unix, test)]"];
    assert_eq!(unknown.map(uses), unknown.map(|attribute| (attribute, 1)));
    let test = ["#[test]", "#[tokio::test]", "#[tokio::test(flavor = \"x\")]", "#[cfg(test)]"];
    assert_eq!(test.map(uses), test.map(|attribute| (attribute, 0)));
}
