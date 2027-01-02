//! Pure Rust replay of `python/tools/lib/_export_cache.py::evaluate`.
//!
//! Load the image index once. The caller must separately verify the toolchain
//! identity (including the exporter Python version) and cached object hashes.
//! Binding digests are opaque: only the exporter interpreter can produce them.

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use thiserror::Error;

const ROOTS: [&str; 2] = ["src:python", "src:third_party/sparkinfer"];

// Only these individual files are indexed outside the two complete trees.
// An ancestor can answer stat, never a negative probe or a listing.
const EXTRA_FILES: [&str; 9] = [
    "src:scripts/build/kernel-records.py",
    "src:scripts/lib/cuteafd_paths.py",
    "src:scripts/lib/wip_aot_scopes.py",
    "src:scripts/lib/checkpoint-family.py",
    "src:scripts/launch/preflight-spark-packages.py",
    "src:scripts/build/spark-package-ranges.json",
    "src:scripts/build/mxfp4-layouts.json",
    "src:rust/crates/cuteafd-core/src/dspark_verify.rs",
    "src:rust/crates/cuteafd-core/src/serving_capacity.rs",
];

#[derive(Deserialize)]
struct Directory {
    entries: Vec<String>,
    listing_sha256: String,
    dist_sha256: String,
}

#[derive(Deserialize)]
struct Index {
    files: HashMap<String, String>,
    stat_only: HashMap<String, String>,
    dirs: HashMap<String, Directory>,
    pydefs: HashMap<String, String>,
    user_magic: bool,
}

pub struct SourceHashes(Index);

#[derive(Debug, Error)]
pub enum IndexError {
    #[error("invalid SOURCE_HASHES.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("inconsistent SOURCE_HASHES.json at {0}")]
    Invalid(String),
}

#[derive(Debug, Error, PartialEq)]
pub enum Miss {
    #[error("expected a nonempty object of source checks")]
    InvalidChecks,
    #[error("unsupported or invalid source check {0}")]
    Unsupported(String),
    #[error("source check changed: {0}")]
    Changed(String),
}

fn component(name: &str) -> bool {
    !matches!(name, "" | "." | ".." | "__pycache__")
        && !name.contains(['/', '\0'])
        && !name.ends_with(".pyc")
        && !name.ends_with(".pyo")
}

fn covered(path: &str) -> bool {
    ROOTS.iter().any(|root| {
        path == *root
            || path
                .strip_prefix(*root)
                .and_then(|s| s.strip_prefix('/'))
                .is_some_and(|s| s.split('/').all(component))
    })
}

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

// Python stable() uses compact JSON and ensure_ascii=True, including surrogate
// pairs for non-BMP names. Entries are already sorted and bytecode-filtered.
fn listing<'a>(names: impl Iterator<Item = &'a str>) -> String {
    use std::fmt::Write;
    let mut json = String::from("[");
    for (i, name) in names.enumerate() {
        if i > 0 {
            json.push(',');
        }
        for c in serde_json::to_string(name)
            .expect("string serialization")
            .chars()
        {
            if c < '\u{7f}' {
                json.push(c);
            } else {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(json, "\\u{unit:04x}").unwrap();
                }
            }
        }
    }
    json.push(']');
    format!("{:x}", Sha256::digest(json))
}

impl SourceHashes {
    pub fn parse(bytes: &[u8]) -> Result<Self, IndexError> {
        let index: Index = serde_json::from_slice(bytes)?;
        // The image compiler uses only its default magic database. We never
        // consult the server user's ~/.magic or ~/.magic.mgc.
        if index.user_magic {
            return Err(IndexError::Invalid("user_magic".into()));
        }
        for root in ROOTS {
            if !index.dirs.contains_key(root) || index.files.contains_key(root) {
                return Err(IndexError::Invalid(root.into()));
            }
        }
        let mut probes = HashMap::from([
            ("src:.".to_owned(), "dir".to_owned()),
            (
                "src:third_party/sparkinfer.lock.json".to_owned(),
                "file".to_owned(),
            ),
        ]);
        match index.stat_only.get("src:native").map(String::as_str) {
            Some(kind @ ("dir" | "absent")) => {
                probes.insert("src:native".to_owned(), kind.to_owned());
            }
            _ => return Err(IndexError::Invalid("src:native".into())),
        }
        for file in EXTRA_FILES {
            if !index.files.contains_key(file) {
                return Err(IndexError::Invalid(file.into()));
            }
        }
        for mut path in ROOTS.into_iter().chain(EXTRA_FILES) {
            while let Some((parent, _)) = path.rsplit_once('/') {
                probes.insert(parent.to_owned(), "dir".to_owned());
                path = parent;
            }
        }
        if index.stat_only != probes {
            return Err(IndexError::Invalid("stat_only".into()));
        }
        // Negative probes are meaningful only for a complete tree.
        for (path, dir) in &index.dirs {
            let names = || dir.entries.iter().map(String::as_str);
            if !covered(path)
                || dir.entries.windows(2).any(|pair| pair[0] >= pair[1])
                || names().any(|name| {
                    let child = format!("{path}/{name}");
                    !component(name)
                        || index.files.contains_key(&child) == index.dirs.contains_key(&child)
                })
                || listing(names()) != dir.listing_sha256
                || listing(names().filter(|n| {
                    n.ends_with(".dist-info") || n.ends_with(".egg-info") || n.ends_with(".egg")
                })) != dir.dist_sha256
            {
                return Err(IndexError::Invalid(path.clone()));
            }
        }
        // Each child has one unique parent and every listed edge resolved
        // above. A larger map would contain an unlisted file or directory.
        let children: usize = index.dirs.values().map(|d| d.entries.len()).sum();
        if children + ROOTS.len() + EXTRA_FILES.len() != index.files.len() + index.dirs.len() {
            return Err(IndexError::Invalid("unlisted path".into()));
        }
        for key in index.pydefs.keys() {
            if !key.rsplit_once('|').is_some_and(|(path, symbol)| {
                path.starts_with("src:python/tools/aot/")
                    && path.ends_with(".py")
                    && index.files.contains_key(path)
                    && component(symbol)
            }) {
                return Err(IndexError::Invalid(key.clone()));
            }
        }
        for (path, hash) in index.files.iter().chain(&index.pydefs) {
            if !digest(hash) {
                return Err(IndexError::Invalid(path.clone()));
            }
        }
        Ok(Self(index))
    }

    /// Validate one program's recorded `checks`. Errors identify the first
    /// miss without logging environment values. The compile child must
    /// inherit the same environment used here for all observed variables
    /// (including CUTLASS_DSL_VERSION and TRITON_* paths).
    pub fn validate(&self, checks: &Value) -> Result<(), Miss> {
        let checks = checks
            .as_object()
            .filter(|c| !c.is_empty())
            .ok_or(Miss::InvalidChecks)?;
        for (key, expected) in checks {
            match self.evaluate(key) {
                None => return Err(Miss::Unsupported(key.clone())),
                Some(actual) if actual != *expected => return Err(Miss::Changed(key.clone())),
                _ => {}
            }
        }
        Ok(())
    }

    // None = unverifiable, distinct from a verified Python None (JSON null).
    fn evaluate(&self, key: &str) -> Option<Value> {
        let (kind, rest) = key.split_once('|')?;
        let index = &self.0;
        match kind {
            "file-user-magic" if rest.is_empty() => Some(index.user_magic.into()),
            "env" if !rest.is_empty() && !rest.contains(['=', '\0']) => match env::var(rest) {
                Ok(value) => Some(value.into()),
                Err(env::VarError::NotPresent) => Some(Value::Null),
                Err(env::VarError::NotUnicode(_)) => None,
            },
            "pydef" | "import" => {
                let (path, tail) = rest.rsplit_once('|')?;
                if !covered(path) || !component(tail) {
                    return None;
                }
                if kind == "pydef" {
                    return Some(index.pydefs.get(rest)?.as_str().into());
                }
                Some(
                    index
                        .dirs
                        .get(path)
                        .map(|dir| {
                            listing(dir.entries.iter().map(String::as_str).filter(|name| {
                                *name == tail
                                    || name
                                        .strip_prefix(tail)
                                        .is_some_and(|suffix| suffix.starts_with('.'))
                            }))
                        })
                        .into(),
                )
            }
            "stat" => {
                let kind = if let Some(kind) = index.stat_only.get(rest) {
                    kind.as_str()
                } else if index.files.contains_key(rest) {
                    "file"
                } else if index.dirs.contains_key(rest) {
                    "dir"
                } else if covered(rest) {
                    "absent"
                } else {
                    return None;
                };
                Some(kind.into())
            }
            "file" if covered(rest) || EXTRA_FILES.contains(&rest) => {
                Some(index.files.get(rest).map(String::as_str).into())
            }
            _ if !covered(rest) => None,
            "list" => Some(
                index
                    .dirs
                    .get(rest)
                    .map(|d| d.listing_sha256.as_str())
                    .into(),
            ),
            "dist" => Some(index.dirs.get(rest).map(|d| d.dist_sha256.as_str()).into()),
            _ => None,
        }
    }
}

// Unit tests of receipt consumers need only the observed file and definition.
// tests/all/aot_sources.rs exercises full image index generation and parsing.
#[cfg(test)]
impl SourceHashes {
    pub(crate) fn for_test(file: (&str, &str), definition: (&str, &str)) -> Self {
        Self(Index {
            files: HashMap::from([(file.0.into(), file.1.into())]),
            pydefs: HashMap::from([(definition.0.into(), definition.1.into())]),
            dirs: HashMap::new(),
            stat_only: HashMap::new(),
            user_magic: false,
        })
    }
}
