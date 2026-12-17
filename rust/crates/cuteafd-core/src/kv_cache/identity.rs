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
use super::int_format::{
    BmsPageLayout, GqaBmsKvLayout, GqaPlaneIntKvLayout, GqaRowIntKvLayout, KV_BMS_PAGE_VERSION,
    KV_INT_LAYOUT_VERSION,
};
use super::format::{
    GqaPagePlaneKvLayout, GqaPlaneKvLayout, GqaPlaneServingLayout, GqaRowKvLayout, GqaRowServingLayout, MimoKvLayout, MimoServingKvLayout, MlaKvLayout, PhysicalKvLayout,
    MLA_LATENT_DIMS, MLA_ROPE_DIMS,
};

/// One cache's records as a snapshot stores them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvRecords {
    /// MLA records of `latent` content dims and `rope` RoPE-key dims (0: NoPE records). The
    /// layout names the launch's record (`i8:bf16` for an `i8` launch), so a NoPE layer's
    /// integer records read `mla-i8:bf16-v1[512+0]`: unambiguous by its dims, not K1's bare
    /// NoPE `i8` label.
    Mla { layout: MlaKvLayout, latent: usize, rope: usize },
    /// Separate K and V planes of `kv_heads` heads of `head_dim` dims, one padded row per token.
    GqaPlanes { layout: GqaPlaneKvLayout, kv_heads: usize, head_dim: usize },
    /// K1 asymmetric code/scale/zero-point planes.
    GqaIntPlanes { layout: GqaPlaneIntKvLayout, kv_heads: usize, head_dim: usize },
    /// Separate K and V pages of `kv_heads` heads of `head_dim` dims: every row's codes, then
    /// every row's descales.
    GqaPagePlanes { layout: GqaPagePlaneKvLayout, kv_heads: usize, head_dim: usize },
    /// One K|V row of `kv_heads` heads of `head_dim` dims.
    GqaRows { layout: GqaRowKvLayout, kv_heads: usize, head_dim: usize },
    /// K1 integer K|V row, with asymmetric codes/scales/zero points.
    GqaIntRows { layout: GqaRowIntKvLayout, kv_heads: usize, head_dim: usize },
    /// BMS pages of K1 K|V rows with block-mean headers ([`BmsPageLayout::gqa_rows`]).
    GqaBmsRows { layout: GqaBmsKvLayout, kv_heads: usize, head_dim: usize },
    /// BMS pages of K1 K and V planes with block-mean headers ([`BmsPageLayout::gqa_planes`]).
    GqaBmsPlanes { layout: GqaBmsKvLayout, kv_heads: usize, head_dim: usize },
    /// MiMo's records: `kv_heads` heads of `k_dim` key and `v_dim` value dims.
    Mimo { layout: MimoKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize },
    /// MiMo K3 native asymmetric codes (new layout, not its legacy signed i8).
    MimoInt { layout: GqaRowIntKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize },
    /// BMS pages of MiMo's K1 rows with block-mean headers over unequal key and value dims
    /// ([`BmsPageLayout::gqa_rows`]).
    MimoBms { layout: GqaBmsKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize },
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
        match layout {
            GqaPlaneKvLayout::I8 => Self::gqa_int_planes(GqaPlaneIntKvLayout::I8, kv_heads, head_dim),
            _ => Self::GqaPlanes { layout, kv_heads, head_dim },
        }
    }

    pub const fn gqa_serving_planes(layout: GqaPlaneServingLayout, kv_heads: usize, head_dim: usize) -> Self {
        if let Some(layout) = layout.bms_layout() { return Self::GqaBmsPlanes { layout, kv_heads, head_dim }; }
        match layout.integer() {
            Some(layout) => Self::GqaIntPlanes { layout, kv_heads, head_dim },
            None => match layout.legacy() {
                Some(layout) => Self::gqa_planes(layout, kv_heads, head_dim),
                None => unreachable!(),
            },
        }
    }

    pub const fn gqa_page_planes(layout: GqaPagePlaneKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaPagePlanes { layout, kv_heads, head_dim }
    }

    pub const fn gqa_rows(layout: GqaRowKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaRows { layout, kv_heads, head_dim }
    }

    pub const fn gqa_serving_rows(layout: GqaRowServingLayout, kv_heads: usize, head_dim: usize) -> Self {
        if let Some(layout) = layout.bms_layout() { return Self::GqaBmsRows { layout, kv_heads, head_dim }; }
        match layout.integer() {
            Some(layout) => Self::GqaIntRows { layout, kv_heads, head_dim },
            None => match layout.legacy() {
                Some(layout) => Self::gqa_rows(layout, kv_heads, head_dim),
                None => unreachable!(),
            },
        }
    }

    pub const fn gqa_int_planes(layout: GqaPlaneIntKvLayout, kv_heads: usize, head_dim: usize) -> Self {
        Self::GqaIntPlanes { layout, kv_heads, head_dim }
    }

    pub const fn mimo(layout: MimoKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize) -> Self {
        Self::Mimo { layout, kv_heads, k_dim, v_dim }
    }

    pub const fn mimo_serving(layout: MimoServingKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize) -> Self {
        match layout {
            MimoServingKvLayout::Legacy(layout) => Self::mimo(layout, kv_heads, k_dim, v_dim),
            MimoServingKvLayout::Integer(layout) => Self::MimoInt { layout, kv_heads, k_dim, v_dim },
            MimoServingKvLayout::Bms(layout) => Self::MimoBms { layout, kv_heads, k_dim, v_dim },
        }
    }

    /// Bytes of one token's record; `None` for checkpoint-native records.
    pub const fn record_bytes(self) -> Option<usize> {
        Some(match self {
            Self::Mla { layout, latent, rope } => layout.record_bytes_for(latent, rope),
            Self::GqaPlanes { layout, kv_heads, head_dim } => 2 * layout.plane_record_bytes(kv_heads, head_dim),
            Self::GqaIntPlanes { layout, kv_heads, head_dim } =>
                layout.k_plane(kv_heads, head_dim).record_bytes + layout.v_plane(kv_heads, head_dim).record_bytes,
            Self::GqaPagePlanes { layout, kv_heads, head_dim } => 2 * layout.row_bytes(kv_heads, head_dim),
            Self::GqaRows { layout, kv_heads, head_dim } => layout.record_bytes(kv_heads, head_dim),
            Self::GqaIntRows { layout, kv_heads, head_dim } => layout.record_bytes(kv_heads, head_dim, head_dim),
            Self::GqaBmsRows { layout, kv_heads, head_dim } => layout.token_rows().record_bytes(kv_heads, head_dim, head_dim),
            Self::GqaBmsPlanes { layout, kv_heads, head_dim } => {
                let planes = layout.token_planes();
                planes.k_plane(kv_heads, head_dim).record_bytes + planes.v_plane(kv_heads, head_dim).record_bytes
            }
            Self::Mimo { layout, kv_heads, k_dim, v_dim } => layout.record_bytes(kv_heads, k_dim, v_dim),
            Self::MimoInt { layout, kv_heads, k_dim, v_dim } => layout.record_bytes(kv_heads, k_dim, v_dim),
            Self::MimoBms { layout, kv_heads, k_dim, v_dim } => layout.token_rows().record_bytes(kv_heads, k_dim, v_dim),
            Self::Native => return None,
        })
    }

    /// Bytes of one page of `rows` tokens: `rows` records, plus the block headers of every BMS
    /// page; `None` for checkpoint-native records and for BMS MLA records of another latent
    /// width, which have no BMS layout.
    pub const fn page_bytes(self, rows: usize) -> Option<usize> {
        Some(match self {
            Self::Mla { layout, latent, rope } if layout.is_bms() => {
                if latent != MLA_LATENT_DIMS { return None; }
                layout.page_bytes(rope, rows)
            }
            Self::GqaBmsRows { layout, kv_heads, head_dim } =>
                BmsPageLayout::gqa_rows(layout, kv_heads, head_dim, head_dim, rows).stride(),
            Self::GqaBmsPlanes { layout, kv_heads, head_dim } => {
                let [k, v] = BmsPageLayout::gqa_planes(layout, kv_heads, head_dim, rows);
                k.stride() + v.stride()
            }
            Self::MimoBms { layout, kv_heads, k_dim, v_dim } =>
                BmsPageLayout::gqa_rows(layout, kv_heads, k_dim, v_dim, rows).stride(),
            _ => match self.record_bytes() { Some(bytes) => rows * bytes, None => return None },
        })
    }
}

impl std::fmt::Display for KvRecords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn layout<L: PhysicalKvLayout>(f: &mut std::fmt::Formatter<'_>, kind: &str, l: L) -> std::fmt::Result {
            write!(f, "{kind}-{}-v{}", l.identity_name(), l.version())
        }
        match *self {
            Self::Mla { layout: l, latent, rope } => { layout(f, "mla", l)?; write!(f, "[{latent}+{rope}]") }
            Self::GqaPlanes { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_planes", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::GqaIntPlanes { layout: l, kv_heads, head_dim } => {
                write!(f, "gqa_planes-{}-v{}[{kv_heads}x{head_dim}]", l.label(), KV_INT_LAYOUT_VERSION)
            }
            Self::GqaPagePlanes { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_page_planes", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::GqaRows { layout: l, kv_heads, head_dim } => {
                layout(f, "gqa_rows", l)?; write!(f, "[{kv_heads}x{head_dim}]")
            }
            Self::GqaIntRows { layout: l, kv_heads, head_dim } => {
                write!(f, "gqa_rows-{}-v{}[{kv_heads}x{head_dim}]", l.label(), KV_INT_LAYOUT_VERSION)
            }
            Self::GqaBmsRows { layout: l, kv_heads, head_dim } => {
                write!(f, "gqa_rows-{}-v{}[{kv_heads}x{head_dim}]", l.label(), KV_BMS_PAGE_VERSION)
            }
            Self::GqaBmsPlanes { layout: l, kv_heads, head_dim } => {
                write!(f, "gqa_planes-{}-v{}[{kv_heads}x{head_dim}]", l.label(), KV_BMS_PAGE_VERSION)
            }
            Self::Mimo { layout: l, kv_heads, k_dim, v_dim } => {
                layout(f, "mimo", l)?; write!(f, "[{kv_heads}x{k_dim}+{v_dim}]")
            }
            Self::MimoInt { layout: l, kv_heads, k_dim, v_dim } => {
                write!(f, "mimo-{}-v{}[{kv_heads}x{k_dim}+{v_dim}]", l.label(), KV_INT_LAYOUT_VERSION)
            }
            Self::MimoBms { layout: l, kv_heads, k_dim, v_dim } => {
                write!(f, "mimo-{}-v{}[{kv_heads}x{k_dim}+{v_dim}]", l.label(), KV_BMS_PAGE_VERSION)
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

impl std::str::FromStr for KvSplit {
    type Err = String;

    /// Exactly the names [`Display`](std::fmt::Display) writes; a shared split has at least two ranks.
    fn from_str(name: &str) -> Result<Self, String> {
        let ranks = name.trim_start_matches(|c: char| !c.is_ascii_digit()).parse().unwrap_or(0);
        let shared = [Self::Replicated { ranks }, Self::Layers { ranks }, Self::Heads { ranks }, Self::Tokens { ranks }];
        std::iter::once(Self::Whole).chain(shared.into_iter().filter(|_| ranks >= 2)).find(|split| split.to_string() == name)
            .ok_or_else(|| format!("unknown KV split {name:?}"))
    }
}

/// A drafter's retained snapshot state: its kind (which state rides the snapshot beside its
/// records: rings, pooled pages, recurrent features, hidden history) and its KV records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DraftRecords {
    pub species: DraftSpecies,
    pub kv: KvRecords,
}

/// Which drafter's state a snapshot carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftSpecies {
    /// DFlash / DFlash2 window rings (and MLA pooled pages).
    Dflash,
    /// Block dSpark window rings or pooled pages.
    BlockDspark,
    /// Recurrent-hidden block drafter: window marks, last features and pooled pages.
    Recurrent,
    /// A native MTP layer's pages (and hidden sidecars) beside the target's.
    NativeMtp,
}

impl DraftSpecies {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dflash => "dflash",
            Self::BlockDspark => "block_dspark",
            Self::Recurrent => "recurrent",
            Self::NativeMtp => "native_mtp",
        }
    }
}

impl DraftRecords {
    pub const fn new(species: DraftSpecies, kv: KvRecords) -> Self { Self { species, kv } }
}

impl std::fmt::Display for DraftRecords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.species.label(), self.kv)
    }
}

/// A stable fingerprint of family snapshot geometry no typed field names: which records each
/// layer and rank owns (ML4's RoPE, NoPE and shared-latent layers), native MTP history extents.
/// FNV-1a over the parts, so equal parts give equal fingerprints in every build.
pub const fn geometry_fingerprint(parts: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < parts.len() {
        let mut byte = 0;
        while byte < 8 {
            hash ^= (parts[i] >> (8 * byte)) & 0xff;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            byte += 1;
        }
        i += 1;
    }
    hash
}

/// What a retained prefix snapshot's bytes are. Restores require equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixIdentity {
    /// The family's own snapshot schema and its version: every byte beside the KV records
    /// (recurrent and convolution state, index keys, marks).
    pub schema: &'static str,
    /// The target's attention records.
    pub kv: KvRecords,
    /// A second target cache with its own layout (MiMo's sliding window).
    pub swa: Option<KvRecords>,
    /// The drafter state a snapshot retains; `None` when drafters restore cold.
    pub draft: Option<DraftRecords>,
    pub split: KvSplit,
    /// [`geometry_fingerprint`] of family geometry beyond the typed fields; 0 when none.
    pub geometry: u64,
    /// Deterministic cross-rank RHT-128 sign-table aggregate digest
    /// ([`super::rht128_identity_digest`]); `None` when no layer is RHT-128 rotated.
    pub rht128: Option<[u8; 32]>,
    /// Digest naming a second checkpoint whose weights the snapshots depend on (V4.1's companion
    /// Engram tables); `None` when one checkpoint supplies every weight.
    pub companion: Option<[u8; 32]>,
}

impl std::hash::Hash for PrefixIdentity {
    /// Manual `Hash` skipping `rht128` and `companion` completely when `None` so every identity
    /// without them produces the 100% bit-identical legacy partition hash (Review #1411 N1).
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.schema.hash(state);
        self.kv.hash(state);
        self.swa.hash(state);
        self.draft.hash(state);
        self.split.hash(state);
        self.geometry.hash(state);
        if let Some(digest) = &self.rht128 {
            digest.hash(state);
        }
        if let Some(digest) = &self.companion {
            // Tagged: an equal RHT-128 digest must not share this partition.
            "companion".hash(state);
            digest.hash(state);
        }
    }
}

impl PrefixIdentity {
    /// Checkpoint-native snapshots (DeepSeek V4/V4.1), outside the shared KV layouts.
    pub const NATIVE: Self = Self::new("native_v1", KvRecords::Native);

    /// `kv` records on one rank, no second cache, drafters restoring cold.
    pub const fn new(schema: &'static str, kv: KvRecords) -> Self {
        Self { schema, kv, swa: None, draft: None, split: KvSplit::Whole, geometry: 0, rht128: None, companion: None }
    }

    pub const fn with_swa(mut self, swa: KvRecords) -> Self {
        self.swa = Some(swa);
        self
    }

    pub const fn with_draft(mut self, draft: Option<DraftRecords>) -> Self {
        self.draft = draft;
        self
    }

    pub const fn with_split(mut self, split: KvSplit) -> Self {
        self.split = split;
        self
    }

    /// Name the family geometry `parts` ([`geometry_fingerprint`]).
    pub const fn with_geometry(mut self, parts: &[u64]) -> Self {
        self.geometry = geometry_fingerprint(parts);
        self
    }

    /// Bind an additive RHT-128 sign-table aggregate digest without touching `self.geometry`.
    pub const fn with_rht128_digest(mut self, digest: Option<[u8; 32]>) -> Self {
        self.rht128 = digest;
        self
    }

    /// Bind the digest of the companion checkpoint the snapshots' weights also come from.
    pub const fn with_companion(mut self, digest: Option<[u8; 32]>) -> Self {
        self.companion = digest;
        self
    }
}

impl std::fmt::Display for PrefixIdentity {
    /// `schema/kv=…[/swa=…]/draft=species:…|cold/tp=…[/geometry=…][/rht128=…][/companion=…]`, e.g.
    /// `glm5_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=layers2`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/kv={}", self.schema, self.kv)?;
        if let Some(swa) = self.swa { write!(f, "/swa={swa}")?; }
        match self.draft {
            Some(draft) => write!(f, "/draft={draft}")?,
            None => f.write_str("/draft=cold")?,
        }
        write!(f, "/tp={}", self.split)?;
        if self.geometry != 0 { write!(f, "/geometry={:016x}", self.geometry)?; }
        for (label, digest) in [("rht128", self.rht128), ("companion", self.companion)] {
            let Some(digest) = digest else { continue };
            write!(f, "/{label}=")?;
            for byte in digest {
                write!(f, "{byte:02x}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_records() -> Vec<KvRecords> {
        let mut all = vec![KvRecords::Native];
        for &l in MlaKvLayout::ALL.iter().chain(MlaKvLayout::BMS) {
            all.extend([KvRecords::mla(l), KvRecords::Mla { layout: l, latent: 512, rope: 0 }]);
        }
        for &l in GqaRowServingLayout::BMS {
            all.extend([KvRecords::gqa_serving_rows(l, 8, 64), KvRecords::gqa_serving_rows(l, 8, 128)]);
        }
        for &l in GqaPlaneServingLayout::BMS {
            all.extend([KvRecords::gqa_serving_planes(l, 4, 128), KvRecords::gqa_serving_planes(l, 2, 128)]);
        }
        for l in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8] {
            all.extend([KvRecords::gqa_planes(l, 8, 128), KvRecords::gqa_planes(l, 4, 128), KvRecords::gqa_planes(l, 8, 64)]);
        }
        for &l in GqaRowKvLayout::ALL { all.extend([KvRecords::gqa_rows(l, 8, 64), KvRecords::gqa_rows(l, 8, 128)]); }
        for &l in GqaRowServingLayout::ALL.iter().filter(|layout| layout.integer().is_some()) {
            all.extend([KvRecords::gqa_serving_rows(l, 8, 64), KvRecords::gqa_serving_rows(l, 8, 128)]);
        }
        for &l in GqaPagePlaneKvLayout::ALL {
            all.extend([KvRecords::gqa_page_planes(l, 4, 128), KvRecords::gqa_page_planes(l, 2, 128)]);
        }
        for l in GqaPlaneIntKvLayout::ALL {
            all.extend([KvRecords::gqa_int_planes(l, 4, 128), KvRecords::gqa_int_planes(l, 2, 128)]);
        }
        for &l in MimoKvLayout::ALL { all.extend([KvRecords::mimo(l, 8, 192, 128), KvRecords::mimo(l, 4, 192, 128)]); }
        for layout in GqaPlaneIntKvLayout::ALL {
            all.push(KvRecords::GqaIntPlanes { layout, kv_heads: 8, head_dim: 128 });
        }
        for layout in GqaRowIntKvLayout::ALL {
            all.push(KvRecords::MimoInt { layout, kv_heads: 4, k_dim: 192, v_dim: 128 });
        }
        for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr] {
            all.push(KvRecords::MimoBms { layout, kv_heads: 4, k_dim: 192, v_dim: 128 });
        }
        all
    }

    #[test]
    fn mimo_bms_pages_never_restore_as_k1_rows() {
        use MimoServingKvLayout::{Bms, Integer};
        let bms = KvRecords::mimo_serving(Bms(GqaBmsKvLayout::I4m), 4, 192, 128);
        let k1 = KvRecords::mimo_serving(Integer(GqaRowIntKvLayout::I4), 4, 192, 128);
        assert_eq!(bms.to_string(), "mimo-i4m-v1[4x192+128]");
        assert_eq!(KvRecords::mimo_serving(Bms(GqaBmsKvLayout::I8I4mr), 2, 192, 128).to_string(), "mimo-i8:i4mr-v1[2x192+128]");
        // The same token records; the page adds four 672 B headers (RFC #402: 45,056 -> 47,744).
        assert_eq!((bms.record_bytes(), k1.record_bytes()), (Some(704), Some(704)));
        assert_eq!((k1.page_bytes(64), bms.page_bytes(64)), (Some(45_056), Some(47_744)));
        assert_ne!(bms, k1);
        assert_ne!(PrefixIdentity::new("mimo_swa_rings_v1", bms), PrefixIdentity::new("mimo_swa_rings_v1", k1));
    }

    #[test]
    fn legacy_and_native_mimo_i8_records_have_distinct_names() {
        let legacy = KvRecords::mimo(MimoKvLayout::I8, 4, 192, 128).to_string();
        let native = KvRecords::mimo_serving(MimoServingKvLayout::Integer(GqaRowIntKvLayout::I8), 4, 192, 128).to_string();
        assert_ne!(legacy, native, "signed and asymmetric MiMo I8 records must never share a prefix key");
        assert_eq!(legacy, "mimo-int8-v1[4x192+128]");
        assert_eq!(native, "mimo-i8-v1[4x192+128]");
    }

    #[test]
    fn identities_are_deterministic_and_distinct_for_every_component() {
        let records = every_records();
        let drafts = std::iter::once(None).chain(records.iter().copied().flat_map(|kv|
            [DraftSpecies::Dflash, DraftSpecies::Recurrent].map(|species| Some(DraftRecords::new(species, kv)))))
            .collect::<Vec<_>>();
        let splits = [KvSplit::Whole, KvSplit::Replicated { ranks: 2 }, KvSplit::Layers { ranks: 2 },
            KvSplit::Heads { ranks: 2 }, KvSplit::Tokens { ranks: 2 }, KvSplit::Layers { ranks: 3 }];
        let schemas: [(&'static str, &[u64]); 3] = [("a_v1", &[]), ("b_v1", &[]), ("a_v1", &[528, 656])];
        let swas = [None, Some(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))];
        let mut seen = std::collections::HashMap::new();
        let mut check = |schema: &'static str, geometry: &[u64], kv: KvRecords, swa: Option<KvRecords>,
                         draft: Option<DraftRecords>, split: KvSplit| {
            let mut identity = PrefixIdentity::new(schema, kv).with_draft(draft).with_split(split);
            if !geometry.is_empty() { identity = identity.with_geometry(geometry); }
            if let Some(swa) = swa { identity = identity.with_swa(swa); }
            let text = identity.to_string();
            let mut again = PrefixIdentity::new(schema, kv).with_draft(draft).with_split(split);
            if !geometry.is_empty() { again = again.with_geometry(geometry); }
            if let Some(swa) = swa { again = again.with_swa(swa); }
            assert_eq!(identity, again);
            assert_eq!(text, again.to_string());
            if let Some(prev) = seen.insert(text.clone(), identity) {
                assert_eq!(prev, identity, "distinct identities shared rendering {text}");
            }
        };
        // 1. Every KvRecords variant across schema/geometry, SWA, draft species, and split.
        let sample_drafts = [None, Some(DraftRecords::new(DraftSpecies::Dflash, records[1])),
            Some(DraftRecords::new(DraftSpecies::Recurrent, records[1]))];
        for &kv in &records {
            for (schema, geometry) in schemas {
                check(schema, geometry, kv, None, None, KvSplit::Whole);
            }
            for swa in swas {
                for draft in sample_drafts {
                    check("a_v1", &[], kv, swa, draft, KvSplit::Layers { ranks: 2 });
                }
            }
            for split in splits {
                check("a_v1", &[], kv, None, None, split);
            }
        }
        // 2. Every DraftRecords variant (both species x every KvRecords) across splits and SWA.
        for &draft in &drafts {
            for swa in swas {
                check("a_v1", &[], records[1], swa, draft, KvSplit::Whole);
            }
            for split in splits {
                check("b_v1", &[528, 656], records[0], None, draft, split);
            }
        }
        // 3. Full cross-product of schema/geometry x every KV record x SWA x sample drafts x splits.
        for (schema, geometry) in schemas {
            for &kv in &records {
                for swa in swas {
                    for draft in sample_drafts {
                        for split in splits {
                            check(schema, geometry, kv, swa, draft, split);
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
        let mimo = PrefixIdentity::new("mimo_mtp_hidden_bf16_v1", KvRecords::mimo(MimoKvLayout::I8, 4, 192, 128))
            .with_swa(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))
            .with_draft(Some(DraftRecords::new(DraftSpecies::Dflash, KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 8, 128))));
        assert_eq!(mimo.to_string(), "mimo_mtp_hidden_bf16_v1/kv=mimo-int8-v1[4x192+128]\
            /swa=mimo-fp8-v1[8x192+128]/draft=dflash:gqa_planes-fp8-v1[8x128]/tp=whole");
        // FNV-1a: fixed values in every build; order and every part matter.
        assert_eq!(geometry_fingerprint(&[]), 0xcbf2_9ce4_8422_2325);
        assert_ne!(geometry_fingerprint(&[656, 528]), geometry_fingerprint(&[528, 656]));
        assert_ne!(geometry_fingerprint(&[656, 528]), geometry_fingerprint(&[656, 528, 0]));
        let ml4 = PrefixIdentity::new("glm5_v1", KvRecords::mla(MlaKvLayout::Fp8)).with_geometry(&[656, 528]);
        assert_eq!(ml4.to_string(), format!("glm5_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=whole/geometry={:016x}",
            geometry_fingerprint(&[656, 528])));
        assert_eq!(KvSplit::layers(1), KvSplit::Whole);
        let (two, many) = (2, usize::MAX);
        for split in [KvSplit::Whole, KvSplit::Replicated { ranks: two }, KvSplit::Layers { ranks: two }, KvSplit::Heads { ranks: two },
            KvSplit::Tokens { ranks: two }, KvSplit::Heads { ranks: many }] {
            assert_eq!(split.to_string().parse(), Ok(split));
        }
        for name in ["", "heads", "heads0", "heads1", "heads02", "heads+2", "heads2x", "heads18446744073709551616", "whole2", "other2", "2"] {
            assert!(name.parse::<KvSplit>().is_err(), "{name}");
        }
        assert_eq!(PrefixIdentity::NATIVE.to_string(), "native_v1/kv=native/draft=cold/tp=whole");
    }

    #[test]
    fn records_derive_their_bytes_from_the_layout() {
        assert_eq!(KvRecords::mla(MlaKvLayout::Fp8).record_bytes(), Some(656));
        assert_eq!(KvRecords::Mla { layout: MlaKvLayout::Fp8, latent: 512, rope: 0 }.record_bytes(), Some(528));
        assert_eq!(KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 4, 192).record_bytes(), Some(2 * 784));
        let draft = KvRecords::gqa_planes(GqaPlaneKvLayout::I8, 8, 128);
        assert_eq!(draft, KvRecords::gqa_int_planes(GqaPlaneIntKvLayout::I8, 8, 128));
        assert_eq!(draft.record_bytes(), Some(2144));
        assert_eq!(KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 2, 256).record_bytes(), Some(1040));
        // MiniMax: 64 rows of a two-head K or V page are the daemon's 17,408 B.
        assert_eq!(KvRecords::gqa_page_planes(GqaPagePlaneKvLayout::Fp8, 2, 128).record_bytes(), Some(2 * 272));
        assert_eq!(64 * GqaPagePlaneKvLayout::Fp8.row_bytes(2, 128), 17408);
        assert_eq!(KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 8, 64).record_bytes(), Some(1088));
        assert_eq!(KvRecords::mimo(MimoKvLayout::I8, 8, 192, 128).record_bytes(), Some(2880));
        assert_eq!(KvRecords::Native.record_bytes(), None);
        for &l in MlaKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaPlaneKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaRowKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in MimoKvLayout::ALL { assert_eq!(l.version(), 1); }
        for &l in GqaPagePlaneKvLayout::ALL { assert_eq!(l.version(), 1); }
    }

    #[test]
    fn bms_pages_have_their_own_identity_and_page_bytes() {
        let rows = KvRecords::gqa_serving_rows(GqaRowServingLayout::I4m, 8, 128);
        assert_eq!(rows, KvRecords::GqaBmsRows { layout: GqaBmsKvLayout::I4m, kv_heads: 8, head_dim: 128 });
        assert_eq!(rows.to_string(), "gqa_rows-i4m-v1[8x128]");
        assert_eq!(KvRecords::gqa_serving_rows(GqaRowServingLayout::I4, 8, 128).to_string(), "gqa_rows-i4-v1[8x128]");
        assert_eq!(KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8I4m, 2, 128).to_string(),
            "gqa_planes-i8:i4m-v1[2x128]");
        // RHT-128 rotated pages: the same bytes under their own identity, so they never cross-restore.
        let rotated = KvRecords::gqa_serving_rows(GqaRowServingLayout::I4mr, 8, 128);
        assert_eq!(rotated.to_string(), "gqa_rows-i4mr-v1[8x128]");
        assert_eq!((rotated.record_bytes(), rotated.page_bytes(64)), (rows.record_bytes(), rows.page_bytes(64)));
        assert_ne!(rotated, rows);
        let rotated_planes = KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8I4mr, 2, 128);
        assert_eq!(rotated_planes.to_string(), "gqa_planes-i8:i4mr-v1[2x128]");
        assert_eq!(rotated_planes.page_bytes(64), KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8I4m, 2, 128).page_bytes(64));
        assert_eq!(KvRecords::mla(MlaKvLayout::I4m).to_string(), "mla-i4m:bf16-v1[512+64]");
        assert_eq!(KvRecords::mla(MlaKvLayout::I4mRopeI8).to_string(), "mla-i4m:i8-v1[512+64]");
        // Token records are K1's; a page adds its four headers.
        assert_eq!((rows.record_bytes(), rows.page_bytes(64)), (Some(1_104), Some(74_880)));
        assert_eq!(KvRecords::mla(MlaKvLayout::I4m).page_bytes(64), Some(27_712));
        assert_eq!(KvRecords::Mla { layout: MlaKvLayout::I4m, latent: 512, rope: 0 }.page_bytes(64), Some(19_520));
        assert_eq!(KvRecords::mla(MlaKvLayout::I4mRopeI8).page_bytes(64), Some(23_616));
        // A BMS MLA record of another latent width has no BMS page: it fails closed.
        assert_eq!(KvRecords::Mla { layout: MlaKvLayout::I4m, latent: 256, rope: 64 }.page_bytes(64), None);
        // Every GQA record kind resolving to a BMS format carries its headers.
        for (layout, kv_heads, head_dim) in [(GqaRowServingLayout::I4m, 8, 128), (GqaRowServingLayout::I8I4m, 8, 128),
            (GqaRowServingLayout::I4m, 2, 256), (GqaRowServingLayout::I4m, 1, 64)] {
            let records = KvRecords::gqa_serving_rows(layout, kv_heads, head_dim);
            let token = records.record_bytes().unwrap();
            let page = records.page_bytes(64).unwrap();
            assert_eq!(page, layout.page_bytes(kv_heads, head_dim, 64));
            assert!(page > 64 * token, "{records}: headers on top of the token records");
        }
        for (layout, kv_heads, head_dim) in [(GqaPlaneServingLayout::I4m, 4, 128), (GqaPlaneServingLayout::I8I4m, 2, 128)] {
            let records = KvRecords::gqa_serving_planes(layout, kv_heads, head_dim);
            assert_eq!(records.page_bytes(64), Some(layout.plane_page_bytes(kv_heads, head_dim, 64)
                .into_iter().sum()));
            assert!(records.page_bytes(64).unwrap() > 64 * records.record_bytes().unwrap(), "{records}");
        }
        assert_eq!(KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I4m, 8, 128).page_bytes(64),
            Some(2 * (64 * 560 + 4 * 528)));
        let planes = KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8I4m, 8, 128);
        assert_eq!(planes.page_bytes(64), Some(64 * 1_072 + 64 * 560 + 4 * 528));
        assert_eq!(planes.page_bytes(64), Some(GqaPlaneServingLayout::I8I4m.plane_page_bytes(8, 128, 64)
            .into_iter().sum()));
        // Every other record's page is rows x record, as before.
        for records in every_records() {
            let bms = matches!(records, KvRecords::GqaBmsRows { .. } | KvRecords::GqaBmsPlanes { .. } | KvRecords::MimoBms { .. })
                || matches!(records, KvRecords::Mla { layout, .. } if layout.is_bms());
            if !bms { assert_eq!(records.page_bytes(64), records.record_bytes().map(|bytes| 64 * bytes), "{records}"); }
        }
    }

    #[test]
    fn rht128_none_preserves_bit_identical_legacy_hash_eq_and_display() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        // Mirror of the exact pre-PR0 6-field `#[derive(Hash)]` layout.
        #[derive(Hash)]
        struct LegacyPrefixIdentity {
            schema: &'static str,
            kv: KvRecords,
            swa: Option<KvRecords>,
            draft: Option<DraftRecords>,
            split: KvSplit,
            geometry: u64,
        }

        fn hash_of<T: Hash>(v: &T) -> u64 {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        }

        let samples = [
            PrefixIdentity::NATIVE,
            PrefixIdentity::new("glm5_v1", KvRecords::mla(MlaKvLayout::Fp8)).with_split(KvSplit::layers(2)),
            PrefixIdentity::new("lfm3_v1", KvRecords::gqa_serving_rows(GqaRowServingLayout::I4m, 4, 128))
                .with_geometry(&[64, 3, 2048, 2048, 1, 2, 3]),
            PrefixIdentity::new("mimo_mtp_hidden_bf16_v1", KvRecords::mimo(MimoKvLayout::I8, 4, 192, 128))
                .with_swa(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))
                .with_draft(Some(DraftRecords::new(
                    DraftSpecies::Dflash,
                    KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 8, 128),
                )))
                .with_split(KvSplit::Heads { ranks: 2 })
                .with_geometry(&[656, 528]),
        ];

        for id in samples {
            assert_eq!(id.rht128, None);
            assert_eq!(id.companion, None);
            assert_eq!(id.with_rht128_digest(None).with_companion(None), id);
            let legacy = LegacyPrefixIdentity {
                schema: id.schema,
                kv: id.kv,
                swa: id.swa,
                draft: id.draft,
                split: id.split,
                geometry: id.geometry,
            };
            assert_eq!(
                hash_of(&id),
                hash_of(&legacy),
                "Review #1411 N1: unrotated PrefixIdentity ({id}) MUST preserve 100% bit-identical legacy hash"
            );
            assert!(!id.to_string().contains("/rht128="), "unrotated Display must stay unchanged: {id}");
            assert!(!id.to_string().contains("/companion="), "single-checkpoint Display must stay unchanged: {id}");
        }
    }

    #[test]
    fn companion_digests_separate_equality_partition_and_text() {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let hash_of = |id: &PrefixIdentity| {
            let mut h = DefaultHasher::new();
            id.hash(&mut h);
            h.finish()
        };
        let (a, b) = ([7u8; 32], [8u8; 32]);
        let ids = [
            PrefixIdentity::NATIVE,
            PrefixIdentity::NATIVE.with_companion(Some(a)),
            PrefixIdentity::NATIVE.with_companion(Some(b)),
            PrefixIdentity::NATIVE.with_rht128_digest(Some(a)),
            PrefixIdentity::NATIVE.with_rht128_digest(Some(a)).with_companion(Some(a)),
        ];
        for (i, left) in ids.iter().enumerate() {
            for right in &ids[i + 1..] {
                assert_ne!(left, right);
                assert_ne!(hash_of(left), hash_of(right), "{left} vs {right}");
                assert_ne!(left.to_string(), right.to_string());
            }
        }
        assert_eq!(ids[1].to_string(), format!("{}/companion={}", PrefixIdentity::NATIVE, "07".repeat(32)));
    }

    #[test]
    fn with_rht128_digest_is_non_destructive_to_geometry_and_isolates_rotated_identities() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let hash_of = |id: &PrefixIdentity| -> u64 {
            let mut h = DefaultHasher::new();
            id.hash(&mut h);
            h.finish()
        };

        // LFM3-style geometry fingerprint (page_rows, conv_width, sliding_window, hidden_size, layer_types...).
        let lfm_geom_a = [64u64, 3, 0, 2048, 1, 1, 2, 3];
        let lfm_geom_b = [64u64, 4, 0, 2048, 1, 1, 2, 3];
        let d1 = [0xab_u8; 32];
        let mut d2 = d1;
        d2[31] ^= 0x01;

        let base_i4m = PrefixIdentity::new("lfm3_v1", KvRecords::gqa_serving_rows(GqaRowServingLayout::I4m, 4, 128))
            .with_geometry(&lfm_geom_a);
        let base_i4mr = PrefixIdentity::new("lfm3_v1", KvRecords::gqa_serving_rows(GqaRowServingLayout::I4mr, 4, 128))
            .with_geometry(&lfm_geom_a);
        let rot_d1 = base_i4mr.with_rht128_digest(Some(d1));
        let rot_d1_commuted = PrefixIdentity::new("lfm3_v1", KvRecords::gqa_serving_rows(GqaRowServingLayout::I4mr, 4, 128))
            .with_rht128_digest(Some(d1))
            .with_geometry(&lfm_geom_a);
        let rot_d2 = base_i4mr.with_rht128_digest(Some(d2));
        let rot_d1_other_geom = PrefixIdentity::new("lfm3_v1", KvRecords::gqa_serving_rows(GqaRowServingLayout::I4mr, 4, 128))
            .with_geometry(&lfm_geom_b)
            .with_rht128_digest(Some(d1));

        // Non-destructive geometry preservation & commutativity.
        assert_eq!(rot_d1.geometry, geometry_fingerprint(&lfm_geom_a));
        assert_eq!(rot_d1.rht128, Some(d1));
        assert_eq!(rot_d1, rot_d1_commuted);
        assert_eq!(hash_of(&rot_d1), hash_of(&rot_d1_commuted));

        // Geometry differences remain distinct even under identical RHT-128 digest.
        assert_ne!(rot_d1, rot_d1_other_geom);
        assert_ne!(hash_of(&rot_d1), hash_of(&rot_d1_other_geom));
        assert_ne!(rot_d1.to_string(), rot_d1_other_geom.to_string());

        // None vs Some(d1) vs Some(d2) are mutually distinct in Eq, Hash, and Display.
        assert_ne!(base_i4mr, rot_d1);
        assert_ne!(rot_d1, rot_d2);
        assert_ne!(hash_of(&base_i4mr), hash_of(&rot_d1));
        assert_ne!(hash_of(&rot_d1), hash_of(&rot_d2));
        assert_ne!(base_i4mr.to_string(), rot_d1.to_string());
        assert_ne!(rot_d1.to_string(), rot_d2.to_string());
        assert_eq!(
            rot_d1.to_string(),
            format!(
                "lfm3_v1/kv=gqa_rows-i4mr-v1[4x128]/draft=cold/tp=whole/geometry={:016x}/rht128={}",
                geometry_fingerprint(&lfm_geom_a),
                "ab".repeat(32)
            )
        );

        // Unrotated `I4m` and rotated `I4mr` remain strictly distinct in PrefixIdentity even without digest.
        assert_ne!(base_i4m, base_i4mr);
        assert_ne!(base_i4m, rot_d1);
    }
}
