//! Coverage of the INT8 programs required by one launch. Count only unlisted
//! programs as missing. Malformed listings and unreadable files stay errors.
use super::{fitq_decode, fitq_prefill};
use anyhow::{anyhow, bail, Result};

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

    pub fn prefill(&self) -> Result<bool> {
        if self.found && !self.missing.is_empty() {
            bail!("this build has only some of the INT8 prefill programs it needs: {} is missing; {}=exact prefills \
                in 16 bits", self.missing.join(", "), fitq_prefill::KEY);
        }
        Ok(self.found)
    }
}
