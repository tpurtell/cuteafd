//! Prefix-cache identity: which bytes a retained snapshot holds, derived from the physical KV
//! layouts ([`super::format`]) so a host snapshot is restored only into storage laid out exactly
//! like the storage that captured it.
//!
//! A [`PrefixIdentity`] names the family's own snapshot schema (recurrent state, convolution
//! lags, index keys, marks), the target's [`KvRecords`] (a versioned physical layout over its
//! per-token geometry), a second target cache with its own layout where one exists (MiMo's
//! sliding window), the drafter records a snapshot retains, and how tensor-parallel ranks split
//! the records ([`KvSplit`]). Two snapshots are compatible only when their identities are equal;
//! the prefix cache compares them before it copies any host bytes.
use super::format::{
    GqaPagePlaneKvLayout, GqaPlaneKvLayout, GqaRowKvLayout, MimoKvLayout, MlaKvLayout, PhysicalKvLayout,
    MLA_LATENT_DIMS, MLA_ROPE_DIMS,
};

/// One cache's records as a snapshot stores them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvRecords {
    /// MLA records of `latent` content dims and `rope` RoPE-key dims (0: NoPE records).
    Mla { layout: MlaKvLayout, latent: usize, rope: usize },
    /// Separate K and V planes of `kv_heads` heads of `head_dim` dims, one padded row per token.
    GqaPlanes { layout: GqaPlaneKvLayout, kv_heads: usize, head_dim: usize },
    /// Separate K and V pages of `kv_heads` heads of `head_dim` dims: every row's codes, then
    /// every row's descales.
    GqaPagePlanes { layout: GqaPagePlaneKvLayout, kv_heads: usize, head_dim: usize },
    /// One K|V row of `kv_heads` heads of `head_dim` dims.
    GqaRows { layout: GqaRowKvLayout, kv_heads: usize, head_dim: usize },
    /// MiMo's records: `kv_heads` heads of `k_dim` key and `v_dim` value dims.
    Mimo { layout: MimoKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize },
    /// Checkpoint-native records outside these layouts (DeepSeek V4/V4.1's fixed caches),
    /// identified by the family schema alone.
    Native,
}

impl KvRecords {
    /// The shared 512-latent + 64-RoPE MLA record.
    pub const fn mla(layout: MlaKvLayout) -> Self {
        Self::Mla { layout, latent: MLA_LATENT_DIMS, rope: MLA_ROPE_DIMS }
    }

    pub const fn gqa_planes(layout: GqaPlaneKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaPlanes { layout, kv_heads, head_dim }
    }

    pub const fn gqa_page_planes(layout: GqaPagePlaneKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaPagePlanes { layout, kv_heads, head_dim }
    }

    pub const fn gqa_rows(layout: GqaRowKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaRows { layout, kv_heads, head_dim }
    }

    pub const fn mimo(layout: MimoKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize) -> Self {
        Self::Mimo { layout, kv_heads, k_dim, v_dim }
    }

    /// Bytes of one token's record; `None` for checkpoint-native records.
    pub const fn record_bytes(self) -> Option<usize> {
        Some(match self {
            Self::Mla { layout, latent, rope } => layout.record_bytes_for(latent, rope),
            Self::GqaPlanes { layout, kv_heads, head_dim } => 2 * layout.plane_record_bytes(kv_heads, head_dim),
            Self::GqaPagePlanes { layout, kv_heads, head_dim } => 2 * layout.row_bytes(kv_heads, head_dim),
            Self::GqaRows { layout, kv_heads, head_dim } => layout.record_bytes(kv_heads, head_dim),
            Self::Mimo { layout, kv_heads, k_dim, v_dim } => layout.record_bytes(kv_heads, k_dim, v_dim),
            Self::Native => return None,
        })
    }
}

impl std::fmt::Display for KvRecords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn layout<L: PhysicalKvLayout>(f: &mut std::fmt::Formatter<'_>, kind: &str, l: L) -> std::fmt::Result {
            write!(f, "{kind}-{}-v{}", l.label(), l.version())
        }
        match *self {
            Self::Mla { layout: l, latent, rope } => { layout(f, "mla", l)?; write!(f, "[{latent}+{rope}]") }
            Self::GqaPlanes { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_planes", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::GqaPagePlanes { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_page_planes", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::GqaRows { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_rows", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::Mimo { layout: l, kv_heads, k_dim, v_dim } => {
                layout(f, "mimo", l)?; write!(f, "[{kv_heads}x{k_dim}+{v_dim}]")
            }
            Self::Native => f.write_str("native"),
        }
    }
}

/// How tensor-parallel ranks split the records a snapshot copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvSplit {
    /// One rank holds every record.
    Whole,
    /// Every rank holds every record; a snapshot copies one rank's.
    Replicated { ranks: usize },
    /// Each rank holds whole layers.
    Layers { ranks: usize },
    /// Each rank holds a slice of every layer's KV heads.
    Heads { ranks: usize },
    /// Each rank holds alternating pages (token-split context attention).
    Tokens { ranks: usize },
}

impl KvSplit {
    /// Ranks owning disjoint layers; one rank is [`Self::Whole`].
    pub const fn layers(ranks: usize) -> Self {
        if ranks <= 1 { Self::Whole } else { Self::Layers { ranks } }
    }
}

impl std::fmt::Display for KvSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Whole => f.write_str("whole"),
            Self::Replicated { ranks } => write!(f, "replicated{ranks}"),
            Self::Layers { ranks } => write!(f, "layers{ranks}"),
            Self::Heads { ranks } => write!(f, "heads{ranks}"),
            Self::Tokens { ranks } => write!(f, "tokens{ranks}"),
        }
    }
}

/// What a retained prefix snapshot's bytes are. Restores require equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixIdentity {
    /// The family's own snapshot schema and its version: every byte beside the KV records
    /// (recurrent and convolution state, index keys, marks).
    pub schema: &'static str,
    /// The target's attention records.
    pub kv: KvRecords,
    /// A second target cache with its own layout (MiMo's sliding window).
    pub swa: Option<KvRecords>,
    /// The drafter records a snapshot retains; `None` when drafters restore cold.
    pub draft: Option<KvRecords>,
    pub split: KvSplit,
}

impl PrefixIdentity {
    /// Checkpoint-native snapshots (DeepSeek V4/V4.1), outside the shared KV layouts.
    pub const NATIVE: Self = Self::new("native_v1", KvRecords::Native);

    /// `kv` records on one rank, no second cache, drafters restoring cold.
    pub const fn new(schema: &'static str, kv: KvRecords) -> Self {
        Self { schema, kv, swa: None, draft: None, split: KvSplit::Whole }
    }

    pub const fn with_swa(mut self, swa: KvRecords) -> Self {
        self.swa = Some(swa);
        self
    }

    pub const fn with_draft(mut self, draft: Option<KvRecords>) -> Self {
        self.draft = draft;
        self
    }

    pub const fn with_split(mut self, split: KvSplit) -> Self {
        self.split = split;
        self
    }
}

impl std::fmt::Display for PrefixIdentity {
    /// `schema/kv=…[/swa=…]/draft=…|cold/tp=…`, e.g.
    /// `glm5_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=layers2`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/kv={}", self.schema, self.kv)?;
        if let Some(swa) = self.swa { write!(f, "/swa={swa}")?; }
        match self.draft {
            Some(draft) => write!(f, "/draft={draft}")?,
            None => f.write_str("/draft=cold")?,
        }
        write!(f, "/tp={}", self.split)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_records() -> Vec<KvRecords> {
        let mut all = vec![KvRecords::Native];
        for &l in MlaKvLayout::ALL {
            all.extend([KvRecords::mla(l), KvRecords::Mla { layout: l, latent: 512, rope: 0 }]);
        }
        for &l in GqaPlaneKvLayout::ALL {
            all.extend([KvRecords::gqa_planes(l, 8, 128), KvRecords::gqa_planes(l, 4, 128), KvRecords::gqa_planes(l, 8, 64)]);
        }
        for &l in GqaRowKvLayout::ALL { all.extend([KvRecords::gqa_rows(l, 8, 64), KvRecords::gqa_rows(l, 8, 128)]); }
        for &l in GqaPagePlaneKvLayout::ALL {
            all.extend([KvRecords::gqa_page_planes(l, 4, 128), KvRecords::gqa_page_planes(l, 2, 128)]);
        }
        for &l in MimoKvLayout::ALL { all.extend([KvRecords::mimo(l, 8, 192, 128), KvRecords::mimo(l, 4, 192, 128)]); }
        all
    }

    #[test]
    fn identities_are_deterministic_and_distinct_for_every_component() {
        let records = every_records();
        let drafts = std::iter::once(None).chain(records.iter().copied().map(Some)).collect::<Vec<_>>();
        let splits = [KvSplit::Whole, KvSplit::Replicated { ranks: 2 }, KvSplit::Layers { ranks: 2 },
            KvSplit::Heads { ranks: 2 }, KvSplit::Tokens { ranks: 2 }, KvSplit::Layers { ranks: 3 }];
        let mut seen = std::collections::HashMap::new();
        for schema in ["a_v1", "b_v1"] {
            for &kv in &records {
                for swa in [None, Some(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))] {
                    for &draft in &drafts {
                        for split in splits {
                            let mut identity = PrefixIdentity::new(schema, kv).with_draft(draft).with_split(split);
                            if let Some(swa) = swa { identity = identity.with_swa(swa); }
                            let text = identity.to_string();
                            // Rebuilt from the same parts: the same identity and the same text.
                            let mut again = PrefixIdentity::new(schema, kv).with_draft(draft).with_split(split);
                            if let Some(swa) = swa { again = again.with_swa(swa); }
                            assert_eq!(identity, again);
                            assert_eq!(text, again.to_string());
                            // Distinct parts never share a rendering either.
                            assert!(seen.insert(text.clone(), identity).is_none(), "{text}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn identity_text_names_layout_version_geometry_draft_and_split() {
        let glm = PrefixIdentity::new("glm5_v1", KvRecords::mla(MlaKvLayout::Fp8)).with_split(KvSplit::layers(2));
        assert_eq!(glm.to_string(), "glm5_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=layers2");
        let mimo = PrefixIdentity::new("mimo_mtp_hidden_bf16_v1", KvRecords::mimo(MimoKvLayout::Int8, 4, 192, 128))
            .with_swa(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))
            .with_draft(Some(KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 8, 128)));
        assert_eq!(mimo.to_string(), "mimo_mtp_hidden_bf16_v1/kv=mimo-int8-v1[4x192+128]\
            /swa=mimo-fp8-v1[8x192+128]/draft=gqa_planes-fp8-v1[8x128]/tp=whole");
        assert_eq!(KvSplit::layers(1), KvSplit::Whole);
        assert_eq!(PrefixIdentity::NATIVE.to_string(), "native_v1/kv=native/draft=cold/tp=whole");
    }

    #[test]
    fn records_derive_their_bytes_from_the_layout() {
        assert_eq!(KvRecords::mla(MlaKvLayout::Fp8).record_bytes(), Some(656));
        assert_eq!(KvRecords::Mla { layout: MlaKvLayout::Fp8, latent: 512, rope: 0 }.record_bytes(), Some(528));
        assert_eq!(KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 4, 192).record_bytes(), Some(2 * 784));
        assert_eq!(KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 2, 256).record_bytes(), Some(1040));
        // MiniMax: 64 rows of a two-head K or V page are the daemon's 17,408 B.
        assert_eq!(KvRecords::gqa_page_planes(GqaPagePlaneKvLayout::Fp8, 2, 128).record_bytes(), Some(2 * 272));
        assert_eq!(64 * GqaPagePlaneKvLayout::Fp8.row_bytes(2, 128), 17408);
        assert_eq!(KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 8, 64).record_bytes(), Some(1088));
        assert_eq!(KvRecords::mimo(MimoKvLayout::Int8, 8, 192, 128).record_bytes(), Some(2880));
        assert_eq!(KvRecords::Native.record_bytes(), None);
        for &l in MlaKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaPlaneKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaRowKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in MimoKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaPagePlaneKvLayout::ALL { assert_eq!(l.version(), 1); }
    }
}
