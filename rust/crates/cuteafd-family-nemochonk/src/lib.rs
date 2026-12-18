//! Mistral 5 NemoChonk native shared-engine family runtime (#973 / #987).
pub use cuteafd_daemon_shared::shared;

pub mod families {
    pub mod nemochonk;
}

#[cfg(test)]
mod safety_audit_tests {
    use std::path::{Path, PathBuf};

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn has_word_pair(code: &str, first: &str, second: &str) -> bool {
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if code[i..].starts_with(first)
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            {
                let mut j = i + first.len();
                if j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    i += 1;
                    continue;
                }
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if code[j..].starts_with(second) {
                    let end = j + second.len();
                    if second == "{"
                        || end == bytes.len()
                        || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_')
                    {
                        return true;
                    }
                }
            }
            i += 1;
        }
        false
    }

    #[test]
    fn every_nemochonk_unsafe_block_and_fn_has_safety_documentation() {
        let family_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let loader_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader-nemochonk/src");
        let mut files = Vec::new();
        collect_rs_files(&family_root, &mut files);
        collect_rs_files(&loader_root, &mut files);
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
