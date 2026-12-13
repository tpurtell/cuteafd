//! Which source the running program was packaged from. Nothing is compiled in,
//! so a new commit rebuilds nothing: packaging writes the commit, dirty state
//! and remote to one file beside the artifacts. Without that file (a bare
//! `cargo build`) all three are unknown; code that publishes results refuses then.
use std::sync::OnceLock;

/// Written by `scripts/build/write-compiler-provenance.py` for every WIP build.
const FILE: &str = "/opt/cuteafd/share/COMPILER_PROVENANCE.json";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuildIdentity {
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    pub remote: Option<String>,
}

/// The installed build's identity, read once.
pub fn build_identity() -> &'static BuildIdentity {
    static IDENTITY: OnceLock<BuildIdentity> = OnceLock::new();
    IDENTITY.get_or_init(|| BuildIdentity::parse(&std::fs::read(FILE).unwrap_or_default()))
}

impl BuildIdentity {
    fn parse(file: &[u8]) -> Self {
        let file: serde_json::Value = serde_json::from_slice(file).unwrap_or_default();
        let source = &file["source"];
        let text = |name: &str| source[name].as_str()
            .filter(|value| !value.is_empty() && *value != "unknown").map(str::to_string);
        let commit = text("commit");
        // A dirty flag says nothing without the commit it is relative to.
        let dirty = commit.as_ref().and_then(|_| source["dirty"].as_bool());
        Self { commit, dirty, remote: text("remote") }
    }

    /// The commit for a report, or `unknown`.
    pub fn commit(&self) -> &str {
        self.commit.as_deref().unwrap_or("unknown")
    }

    /// The `source_dirty` value of a ready report: `0`, `1` or `unknown`.
    pub fn dirty(&self) -> &'static str {
        match self.dirty { Some(false) => "0", Some(true) => "1", None => "unknown" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> BuildIdentity {
        BuildIdentity::parse(text.as_bytes())
    }

    #[test]
    fn reads_the_packaged_identity() {
        let identity = read(r#"{"schema":1,"source":{"remote":"r","commit":"abc","dirty":true}}"#);
        assert_eq!((identity.commit(), identity.dirty(), identity.remote.as_deref()), ("abc", "1", Some("r")));
        assert_eq!(read(r#"{"source":{"commit":"abc","dirty":false}}"#).dirty(), "0");
    }

    #[test]
    fn a_missing_or_incomplete_file_is_unknown() {
        for text in ["", "{}", r#"{"source":{"commit":"unknown","dirty":false}}"#, r#"{"source":{"commit":"","dirty":false}}"#] {
            let identity = read(text);
            assert_eq!((identity.commit(), identity.dirty()), ("unknown", "unknown"), "{text}");
        }
        assert_eq!(read(r#"{"source":{"commit":"abc","dirty":null}}"#).dirty, None);
    }
}
