//! Production code may select a launch's record only through the entry points, and may select
//! precision outside them, or make a raw manifest, only where listed here.
//!
//! The scan counts identifiers, not calls. A call, a function used as a value, a renamed import, a
//! re-export and a use inside a macro all contain the function's name, so each one counts. It ignores
//! comments, strings, and code that only test builds compile. It fails on a file it cannot read:
//! an unfinished string or comment, unmatched brackets, or a test module whose file is missing. If it
//! is unsure where test code ends, it counts the rest as production code, so it fails loudly.
//!
//! **Limit:** a macro that builds a name from pieces never contains the name, so it is not seen.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const RECORD: [&str; 2] = ["select_mla_record_manifest", "with_mla_record"];
const PRECISION: [&str; 2] = ["select_sparse_mla_manifest", "with_sparse_mla_precision"];
/// Nothing calls these yet: planning and the daemon each get one call, listed when it is added.
const RAW: [&str; 2] = ["from_manifest_bytes", "from_planner_manifest"];

/// (file under `rust/crates`, enclosing function or "", name, count): the definitions and the entry points.
const ENTRY_POINTS: [(&str, &str, &str, usize); 11] = [
    ("cuteafd-core/src/attention.rs", "", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "select_mla_record_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "from_manifest_bytes", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "", "from_planner_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "from_manifest_bytes", "from_planner_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "launch_manifest", "select_mla_record_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/launch.rs", "launch_manifest", "select_sparse_mla_manifest", 1),
    ("cuteafd-core/src/coordinator_programs/mla_record.rs", "", "select_mla_record_manifest", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "for_launch", "with_mla_record", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "for_launch", "with_sparse_mla_precision", 1),
];
/// The method definitions, inside `impl` blocks.
const METHODS: [(&str, &str, &str, usize); 2] = [
    ("cuteafd-ffi/src/shared/programs.rs", "", "with_mla_record", 1),
    ("cuteafd-ffi/src/shared/programs.rs", "", "with_sparse_mla_precision", 1),
];
/// Precision calls that have not moved to the entry points. When one moves, remove it here in the same commit.
const PRECISION_CALLS: [(&str, &str, &str, usize); 10] = [
    ("cuteafd-daemon/src/families/deepseek_v4/mod.rs", "load", "select_sparse_mla_manifest", 1),
    ("cuteafd-daemon/src/families/deepseek_v4/mod.rs", "with_engine", "with_sparse_mla_precision", 1),
    ("cuteafd-daemon/src/families/glm5/mod.rs", "with_resolved_engine_media", "select_sparse_mla_manifest", 1),
    ("cuteafd-daemon/src/families/glm5/mod.rs", "with_resolved_engine_media", "with_sparse_mla_precision", 1),
    ("cuteafd-daemon/src/families/glm5_flash/mod.rs", "with_engine_media", "select_sparse_mla_manifest", 1),
    ("cuteafd-daemon/src/families/glm5_flash/mod.rs", "with_engine_media", "with_sparse_mla_precision", 1),
    ("cuteafd-loader/src/plan/layout.rs", "select_card_plans", "select_sparse_mla_manifest", 1),
    ("cuteafd-loader/src/plan/layout/glm5.rs", "layout", "select_sparse_mla_manifest", 1),
    ("cuteafd-loader/src/plan/layout/glm5.rs", "native_layout_with_metadata", "select_sparse_mla_manifest", 1),
    ("cuteafd-loader/src/plan/layout/glm5_flash.rs", "layout_with_native", "select_sparse_mla_manifest", 1),
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token { Ident(String), Text(String), Punct(char) }

/// Identifiers, string contents and punctuation, without comments, numbers or character literals.
fn lex(source: &str) -> Result<Vec<(Token, usize)>, String> {
    let chars: Vec<char> = source.chars().collect();
    let (mut out, mut at, mut line) = (Vec::new(), 0, 1);
    let get = |i: usize| chars.get(i).copied();
    let word = |c: char| c == '_' || c.is_alphanumeric();
    while let Some(c) = get(at) {
        let start = line;
        if c == '\n' { line += 1; at += 1; }
        else if c.is_whitespace() { at += 1; }
        else if c == '/' && get(at + 1) == Some('/') { while get(at).is_some_and(|c| c != '\n') { at += 1; } }
        else if c == '/' && get(at + 1) == Some('*') {
            let mut depth = 0;
            loop {
                match (get(at), get(at + 1)) {
                    (Some('/'), Some('*')) => { depth += 1; at += 2; }
                    (Some('*'), Some('/')) => { depth -= 1; at += 2; if depth == 0 { break; } }
                    (Some(c), _) => { line += usize::from(c == '\n'); at += 1; }
                    (None, _) => return Err(format!("line {start}: unfinished comment")),
                }
            }
        } else if word(c) {
            let first = at;
            while get(at).is_some_and(word) { at += 1; }
            let text: String = chars[first..at].iter().collect();
            let mut hashes = 0;
            while get(at + hashes) == Some('#') { hashes += 1; }
            if matches!(text.as_str(), "r" | "br" | "cr") && get(at + hashes) == Some('"') {
                at += hashes + 1;
                let body = at;
                loop {
                    match get(at) {
                        None => return Err(format!("line {start}: unfinished raw string")),
                        Some('"') if (1..=hashes).all(|i| get(at + i) == Some('#')) => break,
                        Some(c) => { line += usize::from(c == '\n'); at += 1; }
                    }
                }
                out.push((Token::Text(chars[body..at].iter().collect()), start));
                at += hashes + 1;
            } else if text == "r" && hashes == 1 && get(at + 1).is_some_and(word) {
                at += 1; // a raw identifier (`r#name`): the name follows
            } else if matches!(text.as_str(), "b" | "c") && get(at) == Some('"')
                || text == "b" && get(at) == Some('\'') {
                // The prefix of a byte or C string or a byte character; the literal follows.
            } else if !c.is_numeric() { out.push((Token::Ident(text), start)); }
        } else if c == '"' {
            at += 1;
            let mut text = String::new();
            loop {
                match get(at) {
                    None => return Err(format!("line {start}: unfinished string")),
                    Some('"') => { at += 1; break; }
                    Some('\\') => {
                        let Some(next) = get(at + 1) else { return Err(format!("line {start}: unfinished string")) };
                        text.extend(['\\', next]); line += usize::from(next == '\n'); at += 2;
                    }
                    Some(c) => { text.push(c); line += usize::from(c == '\n'); at += 1; }
                }
            }
            out.push((Token::Text(text), start));
        } else if c == '\'' {
            if get(at + 1) == Some('\\') {
                at += 3;
                while get(at).is_some_and(|c| c != '\'' && c != '\n') { at += 1; }
                if get(at) != Some('\'') { return Err(format!("line {start}: unfinished character")); }
                at += 1;
            } else if get(at + 2) == Some('\'') { at += 3; }
            else if get(at + 1).is_some_and(word) {
                at += 1;
                while get(at).is_some_and(word) { at += 1; } // a lifetime or label
            } else { return Err(format!("line {start}: unfinished character")); }
        } else { out.push((Token::Punct(c), start)); at += 1; }
    }
    Ok(out)
}

/// Whether a `cfg` predicate is true only in test builds: `test`, or `all(...)` with one that is.
fn test_only(tokens: &[(Token, usize)]) -> bool {
    match tokens {
        [(Token::Ident(name), _)] => name == "test",
        [(Token::Ident(all), _), (Token::Punct('('), _), inner @ .., (Token::Punct(')'), _)] if all == "all" => {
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
    modules: Vec<(Vec<String>, Option<String>, bool)>,
}

fn is(token: Option<&(Token, usize)>, c: char) -> bool { matches!(token, Some((Token::Punct(p), _)) if *p == c) }
fn ident(token: Option<&(Token, usize)>) -> Option<&str> {
    match token { Some((Token::Ident(name), _)) => Some(name), _ => None }
}

/// The index after the bracket that closes the one at `open`.
fn close(tokens: &[(Token, usize)], open: usize) -> Result<usize, String> {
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
    let mut open: Vec<(char, Option<String>, Option<String>)> = Vec::new();
    let mut function: Option<(usize, String)> = None;
    let mut inline: Option<(usize, String)> = None;
    // Where the current test-only item ends (exclusive), and the attributes before the next item.
    let (mut skip_until, mut at) = (0, 0);
    let (mut pending_test, mut pending_path): (bool, Option<String>) = (false, None);
    while at < tokens.len() {
        let (token, line) = &tokens[at];
        let inner = is(tokens.get(at + 1), '!');
        if *token == Token::Punct('#') && is(tokens.get(at + 1 + usize::from(inner)), '[') {
            let start = at + 1 + usize::from(inner);
            let end = close(&tokens, start)?;
            let body = &tokens[start + 1..end - 1];
            let test = match body {
                [(Token::Ident(cfg), _), (Token::Punct('('), _), predicate @ .., (Token::Punct(')'), _)] if cfg == "cfg" => test_only(predicate),
                [.., (Token::Ident(name), _)] if name == "test" => !inner, // `#[test]` or `#[tokio::test]`
                [(Token::Ident(tokio), _), (Token::Punct(':'), _), (Token::Punct(':'), _), (Token::Ident(test), _), (Token::Punct('('), _), ..] => tokio == "tokio" && test == "test",
                _ => false,
            };
            if inner {
                // `#![cfg(test)]` covers the whole file only at its top; inside a module it is left as production code.
                if test && open.is_empty() { test_file = true; }
            } else {
                pending_test |= test;
                if let [(Token::Ident(path), _), (Token::Punct('='), _), (Token::Text(file), _)] = body {
                    if path == "path" { pending_path = Some(file.clone()); }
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
                let mut path: Vec<String> = open.iter().filter_map(|(_, _, module)| module.clone()).collect();
                path.push(name.to_owned());
                out.modules.push((path, pending_path.take(), in_test || pending_test));
                pending_test = false;
                at = item + 3;
                continue;
            }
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
        match token {
            Token::Ident(name) => {
                if name == "fn" {
                    if let Some(name) = ident(tokens.get(at + 1)) { function = Some((open.len(), name.to_owned())); }
                } else if name == "mod" {
                    if let Some(name) = ident(tokens.get(at + 1)) { inline = Some((open.len(), name.to_owned())); }
                }
                if !in_test && [RECORD, PRECISION, RAW].concat().contains(&name.as_str()) {
                    let around = open.iter().rev().find_map(|(_, function, _)| function.clone()).unwrap_or_default();
                    *out.found.entry((around, name.clone())).or_default() += 1;
                }
            }
            Token::Punct(c @ ('(' | '[' | '{')) => {
                let body = |pending: &mut Option<(usize, String)>| match pending {
                    Some((depth, _)) if *c == '{' && *depth == open.len() => pending.take().map(|(_, name)| name),
                    _ => None,
                };
                let (function, module) = (body(&mut function), body(&mut inline));
                open.push((*c, function, module));
            }
            Token::Punct(c @ (')' | ']' | '}')) => {
                if !matches!((open.pop().map(|(c, _, _)| c), c), (Some('('), ')') | (Some('['), ']') | (Some('{'), '}')) {
                    return Err(format!("line {line}: unmatched `{c}`"));
                }
            }
            Token::Punct(';') => {
                if function.as_ref().is_some_and(|(depth, _)| *depth == open.len()) { function = None; }
            }
            _ => {}
        }
        at += 1;
    }
    if !open.is_empty() { return Err("unclosed bracket at the end of the file".into()); }
    Ok(out)
}

/// The file of child module `path` of `file`: `#[path]`, `name.rs`, or `name/mod.rs`.
fn module_file(file: &Path, path: &[String], attribute: Option<&str>) -> Option<PathBuf> {
    let parent = file.parent()?;
    let stem = file.file_stem()?.to_str()?;
    let root = matches!(stem, "mod" | "lib" | "main");
    let mut folder = if root { parent.to_path_buf() } else { parent.join(stem) };
    if let Some(attribute) = attribute {
        let base = if path.len() == 1 { parent.to_path_buf() } else { folder.extend(&path[..path.len() - 1]); folder };
        return Some(base.join(attribute)).filter(|file| file.is_file());
    }
    folder.extend(&path[..path.len() - 1]);
    let name = path.last()?;
    [folder.join(format!("{name}.rs")), folder.join(name).join("mod.rs")].into_iter().find(|file| file.is_file())
}

fn rust_files(folder: &Path, out: &mut BTreeSet<PathBuf>) {
    for entry in std::fs::read_dir(folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display())) {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() { rust_files(&path, out); }
        else if path.extension().is_some_and(|e| e == "rs") { out.insert(path); }
    }
}

/// Every use in the files under `crates`, as (file, enclosing function, name, count). Each crate's `tests/`
/// folder is test code; everything else is production code, unless every declaration of a file is test-only.
fn production_uses(crates: &Path) -> Result<Vec<(String, String, String, usize)>, String> {
    let mut files = BTreeSet::new();
    for entry in std::fs::read_dir(crates).unwrap_or_else(|e| panic!("{}: {e}", crates.display())) {
        let folder = entry.unwrap().path();
        if !folder.is_dir() { continue; }
        for part in ["src", "examples", "benches"] {
            if folder.join(part).is_dir() { rust_files(&folder.join(part), &mut files); }
        }
        if folder.join("build.rs").is_file() { files.insert(folder.join("build.rs")); }
    }
    let read = |file: &Path| std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()));
    let at = |file: &Path, error: String| format!("{}: {error}", file.display());
    // Find the files only test builds compile. A file also declared outside test code stays production code.
    let (mut test, mut normal) = (BTreeSet::new(), BTreeSet::new());
    for file in &files {
        for (path, attribute, test_module) in scan(&read(file)?, false).map_err(|e| at(file, e))?.modules {
            match module_file(file, &path, attribute.as_deref()) {
                Some(child) => {
                    let child = child.canonicalize().map_err(|e| at(&child, e.to_string()))?;
                    if test_module { test.insert(child); } else { normal.insert(child); }
                }
                None if test_module => return Err(at(file, format!("no file for test module {}", path.join("::")))),
                None => {}
            }
        }
    }
    let mut pending: Vec<_> = test.difference(&normal).cloned().collect();
    let mut test_files = BTreeSet::new();
    while let Some(file) = pending.pop() {
        if !test_files.insert(file.clone()) { continue; }
        for (path, attribute, _) in scan(&read(&file)?, true).map_err(|e| at(&file, e))?.modules {
            let Some(child) = module_file(&file, &path, attribute.as_deref()) else {
                return Err(at(&file, format!("no file for test module {}", path.join("::"))));
            };
            pending.push(child.canonicalize().map_err(|e| at(&child, e.to_string()))?);
        }
    }
    let mut out = Vec::new();
    for file in &files {
        let real = file.canonicalize().map_err(|e| at(file, e.to_string()))?;
        let name = file.strip_prefix(crates).unwrap().to_string_lossy().replace('\\', "/");
        for ((function, used), count) in scan(&read(file)?, test_files.contains(&real)).map_err(|e| at(file, e))?.found {
            out.push((name.clone(), function, used, count));
        }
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
