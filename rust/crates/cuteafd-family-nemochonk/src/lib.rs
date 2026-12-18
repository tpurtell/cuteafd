//! Mistral 5 NemoChonk native shared-engine family runtime (#973 / #987).
pub use cuteafd_daemon_shared::shared;

pub mod families {
    pub mod nemochonk;
}

#[cfg(test)]
mod safety_audit_tests {
    use std::path::{Path, PathBuf};

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            paths.push(entry?.path());
        }
        paths.sort();
        for path in paths {
            let meta = std::fs::metadata(&path)?;
            if meta.is_dir() {
                collect_rs_files(&path, out)?;
            } else if meta.is_file() && path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
        Ok(())
    }

    fn is_ident_char(ch: char) -> bool {
        ch.is_alphanumeric() || ch == '_'
    }

    fn has_word_pair(code: &str, first: &str, second: &str) -> bool {
        let bytes = code.as_bytes();
        let first_bytes = first.as_bytes();
        let second_bytes = second.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += code[i..].chars().next().map_or(1, char::len_utf8);
                        }
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += code[i..].chars().next().map_or(1, char::len_utf8);
                }
                continue;
            }
            if bytes[i..].starts_with(first_bytes)
                && !code[..i].chars().next_back().is_some_and(is_ident_char)
            {
                let mut j = i + first_bytes.len();
                if !code[j..].chars().next().is_some_and(is_ident_char) {
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if bytes[j..].starts_with(second_bytes) {
                        let end = j + second_bytes.len();
                        if second == "{"
                            || !code[end..].chars().next().is_some_and(is_ident_char)
                        {
                            return true;
                        }
                    }
                }
            }
            i += code[i..].chars().next().map_or(1, char::len_utf8);
        }
        false
    }

    #[test]
    fn scanner_handles_non_ascii_identifiers_and_fails_on_unreadable_trees() {
        // Non-ASCII text before/inside/after `unsafe` must never panic on UTF-8 boundaries.
        assert!(has_word_pair("let naïve = 1; unsafe { foo() }", "unsafe", "{"));
        assert!(has_word_pair("let s = \"café\"; unsafe { bar() }", "unsafe", "{"));
        assert!(has_word_pair("let s = \"\\é\"; unsafe { baz() }", "unsafe", "{"));
        assert!(has_word_pair("pub unsafe fn café() {}", "unsafe", "fn"));
        assert!(has_word_pair("/* — */ unsafe { qux() }", "unsafe", "{"));
        assert!(!has_word_pair("let café = \"日本語\";", "unsafe", "{"));
        assert!(!has_word_pair("let s = \"café unsafe {\";", "unsafe", "{"));
        assert!(!has_word_pair("let αunsafe = 1; αunsafe { foo() }", "unsafe", "{"));
        assert!(!has_word_pair("unsafeβ { foo() }", "unsafe", "{"));
        assert!(!has_word_pair("unsafe fné() {}", "unsafe", "fn"));

        // Traversal must fail closed instead of silently skipping unreadable/missing trees.
        let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/__nonexistent_safety_dir__");
        let mut files = Vec::new();
        assert!(
            collect_rs_files(&missing, &mut files).is_err(),
            "expected traversal error for missing path {}",
            missing.display()
        );
    }

    #[test]
    fn every_nemochonk_unsafe_block_and_fn_has_safety_documentation() {
        let family_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let loader_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader-nemochonk/src");
        let mut files = Vec::new();
        collect_rs_files(&family_root, &mut files)
            .unwrap_or_else(|err| panic!("failed to traverse {}: {err}", family_root.display()));
        collect_rs_files(&loader_root, &mut files)
            .unwrap_or_else(|err| panic!("failed to traverse {}: {err}", loader_root.display()));
        assert!(!files.is_empty(), "expected NemoChonk Rust source files");

        let mut missing_blocks = Vec::new();
        let mut missing_fns = Vec::new();
        let mut total_blocks = 0usize;
        let mut total_fns = 0usize;

        for file in files {
            let text = std::fs::read_to_string(&file).expect("read source");
            let lines: Vec<&str> = text.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if has_word_pair(code, "unsafe", "fn") {
                    total_fns += 1;
                    let mut has_doc = false;
                    let mut j = idx;
                    while j > 0 {
                        j -= 1;
                        let s = lines[j].trim();
                        if s.starts_with("///") || s.starts_with("#[") || s.is_empty() {
                            if s.contains("# Safety") {
                                has_doc = true;
                            }
                        } else {
                            break;
                        }
                    }
                    if !has_doc {
                        missing_fns.push(format!("{}:{}", file.display(), idx + 1));
                    }
                }
                if has_word_pair(code, "unsafe", "{") {
                    total_blocks += 1;
                    let mut has_safety = line.contains("SAFETY:");
                    // Allow an immediately preceding `// SAFETY:` comment block, plus a
                    // single statement-header line (such as `let x =` or `.run(||`) between
                    // the comment and `unsafe {`.
                    let mut j = idx;
                    let mut skipped_header = false;
                    while j > 0 {
                        j -= 1;
                        let s = lines[j].trim();
                        if s.starts_with("//") {
                            if s.contains("SAFETY:") {
                                has_safety = true;
                            }
                        } else if s.is_empty() {
                            continue;
                        } else if !skipped_header && (s.ends_with('=') || s.ends_with("=>")) {
                            skipped_header = true;
                        } else {
                            break;
                        }
                    }
                    if !has_safety {
                        missing_blocks.push(format!("{}:{}", file.display(), idx + 1));
                    }
                }
            }
        }

        assert!(total_blocks > 0 && total_fns > 0, "expected audited unsafe items");
        assert!(
            missing_blocks.is_empty(),
            "undocumented unsafe blocks in NemoChonk crates: {missing_blocks:#?}"
        );
        assert!(
            missing_fns.is_empty(),
            "unsafe fns missing `# Safety` doc section in NemoChonk crates: {missing_fns:#?}"
        );
    }
}
