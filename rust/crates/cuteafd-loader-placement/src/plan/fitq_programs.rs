//! FITQ launch program selection and INT8 coverage. Count only unlisted
//! programs as missing. Malformed listings and unreadable files stay errors.
use super::{fitq_decode, fitq_prefill};
use anyhow::{anyhow, bail, Context, Result};
use cuteafd_ffi::program_index::ProgramManifest;
use serde_json::Value;

/// Live-row programs read the number of active rows from the device.
pub const LIVE: &str = "_live";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Plan,
    Serve,
}

/// Only planning manifests may omit the entire set of live twins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Twins {
    Listed,
    Planned,
}

pub fn lists(manifest: &Value, select: impl Fn(&str) -> bool) -> bool {
    manifest["programs"]
        .as_array()
        .is_some_and(|all| all.iter().any(|p| p["name"].as_str().is_some_and(&select)))
}

impl Twins {
    pub fn live_twin(self, programs: &dyn ProgramManifest, name: &str) -> Result<String> {
        let live = cuteafd_ffi::live_program_name(name);
        anyhow::ensure!(self == Self::Planned || programs.lists(&live), "no program {live}");
        Ok(live)
    }
}

#[derive(Default)]
pub struct Int8Programs {
    found: bool,
    missing: Vec<String>,
}

impl Int8Programs {
    pub fn found(&mut self) { self.found = true; }

    pub fn missing(&mut self, name: String) { self.missing.push(name); }

    /// A complete set runs INT8. Only an empty set permits an automatic
    /// fallback. Keep partial builds out of the resolver's NoInt8 retry.
    pub fn decode(&self, family: &str) -> Result<()> {
        if self.missing.is_empty() { return Ok(()); }
        Err(self.decode_refusal(family, self.missing.join("; ")))
    }

    /// Families reporting a grouped list of missing tensors can supply that
    /// diagnostic directly. Never retry a malformed entry as a missing one.
    pub fn decode_refusal(&self, family: &str, why: String) -> anyhow::Error {
        if self.found {
            anyhow!("{why}. This build has only some of the INT8 decode programs that this launch needs. A build with \
                {family} in CUTEAFD_FITQ_A8_DECODE has all of them; {}=exact decodes at 16 bits", fitq_decode::KEY)
        } else {
            fitq_decode::NoInt8(format!("{why}. A build with {family} in CUTEAFD_FITQ_A8_DECODE has them")).into()
        }
    }

    pub fn has_any(&self) -> bool { self.found }

    /// Count each dense geometry once, after validating the listed bundle. A
    /// missing row-policy field has no name, so report the exporter's stem.
    pub fn dense_prefill(&mut self, manifest: &dyn ProgramManifest, (k, n, side, bits, book):
        (usize, usize, usize, usize, &str), rows: usize) -> Result<Option<cuteafd_ffi::dense_trellis::A8Bundle>> {
        use cuteafd_ffi::dense_trellis::{validate_package_a8, DenseTrellisPolicy};
        let policy = || DenseTrellisPolicy::from_geometry_metadata(&manifest.document()["families"]["dense_trellis_k6"],
            k, n, side, bits, book);
        match validate_package_a8(manifest, k, n, side, bits, book, rows) {
            Ok(Some(bundle)) => {
                self.found();
                Ok(Some(bundle))
            }
            Ok(None) => {
                self.missing(format!("{}_a8 ({book} K{k} N{n} side {side})", policy()?.native));
                Ok(None)
            }
            Err(error) => Err(error).with_context(|| {
                let name = policy().ok().and_then(|p| p.a8_program).unwrap_or_default();
                format!("invalid FITQ A8 prefill program {name} ({book} K{k} N{n} side {side})")
            }),
        }
    }

    pub fn prefill(&self) -> Result<bool> {
        if self.found && !self.missing.is_empty() {
            bail!("this build has only some of the INT8 prefill programs it needs: {} is missing; {}=exact prefills \
                in 16 bits", self.missing.join(", "), fitq_prefill::KEY);
        }
        Ok(self.found)
    }
}
