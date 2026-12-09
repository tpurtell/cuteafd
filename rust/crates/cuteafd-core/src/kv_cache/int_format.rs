//! Integer KV record layouts, version 1: the frozen K1 binary format (sparkinfer
//! `b12x/attention/_shared/kv_int_quant.py` at `b61817af`), specified and signed
//! in `docs/architecture/kv-int-record-layout.md`.
//!
//! Every quantized component is split into groups of [`KV_INT_GROUP`] values,
//! each stored as unsigned codes `q` in `0..=qmax` with an FP16 scale `s`
//! (rounded up) and an unsigned zero point `zp` in the code domain, and read
//! back as `(q - zp) * s`. Records are payload first, metadata last: every
//! head's codes start 16 B aligned, metadata is naturally aligned, and the
//! record is zero-padded to [`KV_INT_RECORD_ALIGN`].
//!
//! | Layout | Records | Choices |
//! |---|---|---|
//! | [`MlaIntKvLayout`] | 512 latent codes, RoPE (BF16, `i8`, or none), then scales, RoPE pair, zero points | `i8`/`i4` content x `bf16`/`i8`/NoPE RoPE |
//! | [`GqaRowIntKvLayout`] | one row: K codes, V codes, K scales, V scales, K zero points, V zero points | `i8`, `i8:i4`, `i4` |
//! | [`GqaPlaneIntKvLayout`] | separate K and V planes, each its codes, scales, zero points | `i8`, `i8:i4`, `i4` |
//! | [`SwaIntKvLayout`] | the main cache's record kind, `i8` only | `i8` |
//! | [`DraftIntKvLayout`] | uniform K and V planes (GQA drafters) or MLA records (MLA drafters) | windowed `i8`; full-context `i8`, `i4` |
//!
//! The MLA records are physical layouts through [`MlaKvLayout`](super::MlaKvLayout)
//! (`I8`, `I8RopeI8`, `I4`, `I4RopeI8`: a RoPE layer's record, the NoPE layer of the same
//! launch stores the latent alone). The launch spelling is U0's (`i8` keeps the BF16
//! RoPE key); [`MlaIntKvLayout::label`] stays the identity and kernel spelling
//! (`i8:bf16`). The GLM families (P3-A), Kimi K3 / K3.1 and Hy4 / Hy4-flash (P3-B) map
//! their `MLA_KV_CACHE` to them and refuse them until the build serves that lane
//! ([`MlaKvLayout::glm`](super::MlaKvLayout::glm),
//! [`MlaKvLayout::k2_int_with`](super::MlaKvLayout::k2_int_with)). ERNIE uses them on its six MLA-DSA layers.
//! The GQA, SWA and drafter-plane records are definitions only, and no family can
//! select them yet: they parse from no launch value and deserialize from nothing, and
//! every GQA [`KvFormatSet`](super::KvFormatSet) resolver returns one of the existing
//! layout types, none of which stores `i4` or a split K:V (MiMo keeps its legacy s8/g32
//! `i8`, [`MimoKvLayout::I8`](super::MimoKvLayout::I8), which is a different record). A
//! family gains one of these when its P3 lane wires the kernels and maps that family's
//! launch value to it.
use super::bms_header::{BmsHeaderPlane, GqaBmsHeader};
use super::format::{KvFormatError, MLA_LATENT_DIMS, MLA_ROPE_DIMS};

/// Version of every layout in this module (K1 `KV_INT_LAYOUT_VERSION`).
pub const KV_INT_LAYOUT_VERSION: u32 = 1;
/// Values sharing one scale and zero point.
pub const KV_INT_GROUP: usize = 64;
/// Every record, and every head's codes within it, starts at a multiple of this.
pub const KV_INT_RECORD_ALIGN: usize = 16;
/// Alignment of the MLA RoPE `i8` FP32 (scale, offset) pair.
pub const KV_INT_ROPE_PAIR_ALIGN: usize = 8;
/// Bytes of one FP16 group scale.
const SCALE_BYTES: usize = 2;

const fn align_up(value: usize, align: usize) -> usize { value.div_ceil(align) * align }

pub(super) const fn check_dims(dims: usize) {
    assert!(dims > 0 && dims % KV_INT_GROUP == 0, "integer KV components are whole 64-value groups");
}

/// Code width of one quantized component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvIntCode {
    /// `u8` codes `0..=255`, one `u8` zero point per group.
    I8,
    /// `u4` codes `0..=15`, two per byte (low nibble is the even element), and
    /// `u4` zero points two per byte (low nibble is the even group).
    I4,
}

impl KvIntCode {
    pub const ALL: [Self; 2] = [Self::I8, Self::I4];

    pub const fn label(self) -> &'static str {
        match self { Self::I8 => "i8", Self::I4 => "i4" }
    }

    /// Largest code; the scale is `span / qmax` rounded up to FP16.
    pub const fn qmax(self) -> u32 {
        match self { Self::I8 => 255, Self::I4 => 15 }
    }

    /// Bytes of `dims` codes (an even count for `i4`).
    pub const fn payload_bytes(self, dims: usize) -> usize {
        match self {
            Self::I8 => dims,
            Self::I4 => {
                assert!(dims % 2 == 0, "i4 codes pack two per byte");
                dims / 2
            }
        }
    }

    /// Bytes of `groups` zero points (an odd `i4` count leaves the last high nibble 0).
    pub const fn zp_bytes(self, groups: usize) -> usize {
        match self { Self::I8 => groups, Self::I4 => groups.div_ceil(2) }
    }

    /// One K or V plane of `kv_heads` heads of `head_dim` dims: every head's
    /// codes, then every head's FP16 scales, then every head's zero points
    /// (each head's own bytes, so per-head writers never share a byte), then
    /// zero padding to 16 B. K1 `gqa_plane_layout`.
    pub const fn plane(self, kv_heads: usize, head_dim: usize) -> GqaIntPlaneRecord {
        assert!(kv_heads > 0, "a plane holds at least one KV head");
        let section = GqaIntSection::new(self, kv_heads, head_dim, 0);
        let unaligned_bytes = section.zps.end();
        GqaIntPlaneRecord { kv_heads, section, unaligned_bytes, record_bytes: align_up(unaligned_bytes, KV_INT_RECORD_ALIGN) }
    }
}

/// A field's bytes within one record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvByteRange {
    pub offset: usize,
    pub bytes: usize,
}

impl KvByteRange {
    pub const fn end(self) -> usize { self.offset + self.bytes }
}

/// RoPE key storage of an integer MLA record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MlaIntRope {
    /// 64 BF16 values.
    Bf16,
    /// 64 `u8` codes plus one FP32 scale and one FP32 offset: `q * scale + offset`.
    I8,
    /// No RoPE key (GLM Flash, ML4 NoPE owners).
    NoPe,
}

impl MlaIntRope {
    pub const fn dims(self) -> usize {
        match self { Self::NoPe => 0, Self::Bf16 | Self::I8 => MLA_ROPE_DIMS }
    }

    const fn payload_bytes(self) -> usize {
        match self { Self::Bf16 => 2 * MLA_ROPE_DIMS, Self::I8 => MLA_ROPE_DIMS, Self::NoPe => 0 }
    }

    /// The FP32 (scale, offset) pair.
    const fn pair_bytes(self) -> usize {
        match self { Self::I8 => 8, Self::Bf16 | Self::NoPe => 0 }
    }
}

/// An integer MLA record: latent codes, RoPE payload, latent FP16 scales,
/// RoPE FP32 pair (8 B aligned), latent zero points, zero padding to 16 B
/// (version 1; K1 `mla_record_layout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaIntKvLayout {
    pub content: KvIntCode,
    pub rope: MlaIntRope,
}

/// Byte map of one [`MlaIntKvLayout`] record. Bytes outside every field are zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaIntRecord {
    pub latent_dims: usize,
    pub rope_dims: usize,
    pub groups: usize,
    pub latent_payload: KvByteRange,
    pub rope_payload: KvByteRange,
    pub latent_scales: KvByteRange,
    /// FP32 scale then FP32 offset; empty unless the RoPE key is `i8`.
    pub rope_pair: KvByteRange,
    pub latent_zps: KvByteRange,
    /// End of the last field, before padding.
    pub unaligned_bytes: usize,
    pub record_bytes: usize,
}

impl MlaIntKvLayout {
    pub const ALL: [Self; 6] = [
        Self::new(KvIntCode::I8, MlaIntRope::Bf16), Self::new(KvIntCode::I8, MlaIntRope::I8),
        Self::new(KvIntCode::I4, MlaIntRope::Bf16), Self::new(KvIntCode::I4, MlaIntRope::I8),
        Self::new(KvIntCode::I8, MlaIntRope::NoPe), Self::new(KvIntCode::I4, MlaIntRope::NoPe),
    ];

    pub const fn new(content: KvIntCode, rope: MlaIntRope) -> Self { Self { content, rope } }

    /// The record over `latent_dims` latent dims (a multiple of 64).
    pub const fn record_for(self, latent_dims: usize) -> MlaIntRecord {
        check_dims(latent_dims);
        let groups = latent_dims / KV_INT_GROUP;
        let latent_payload = KvByteRange { offset: 0, bytes: self.content.payload_bytes(latent_dims) };
        let rope_payload = KvByteRange { offset: latent_payload.end(), bytes: self.rope.payload_bytes() };
        let latent_scales = KvByteRange { offset: align_up(rope_payload.end(), SCALE_BYTES), bytes: SCALE_BYTES * groups };
        let pair = self.rope.pair_bytes();
        let rope_pair = KvByteRange {
            offset: if pair > 0 { align_up(latent_scales.end(), KV_INT_ROPE_PAIR_ALIGN) } else { latent_scales.end() },
            bytes: pair,
        };
        let latent_zps = KvByteRange { offset: rope_pair.end(), bytes: self.content.zp_bytes(groups) };
        let unaligned_bytes = latent_zps.end();
        MlaIntRecord {
            latent_dims, rope_dims: self.rope.dims(), groups, latent_payload, rope_payload, latent_scales,
            rope_pair, latent_zps, unaligned_bytes, record_bytes: align_up(unaligned_bytes, KV_INT_RECORD_ALIGN),
        }
    }

    /// The shipping 512-latent record.
    pub const fn record(self) -> MlaIntRecord { self.record_for(MLA_LATENT_DIMS) }

    /// 512 + 64: `i8:bf16` 672, `i8:i8` 608, `i4:bf16` 416, `i4:i8` 352; NoPE `i8` 544, `i4` 288.
    pub const fn record_bytes(self) -> usize { self.record().record_bytes }

    /// The canonical K2 format string (`canonical_mla_kv_cache`): content, then
    /// `:rope` unless the record has no RoPE key.
    pub const fn label(self) -> &'static str {
        match (self.content, self.rope) {
            (KvIntCode::I8, MlaIntRope::Bf16) => "i8:bf16",
            (KvIntCode::I8, MlaIntRope::I8) => "i8:i8",
            (KvIntCode::I4, MlaIntRope::Bf16) => "i4:bf16",
            (KvIntCode::I4, MlaIntRope::I8) => "i4:i8",
            (KvIntCode::I8, MlaIntRope::NoPe) => "i8",
            (KvIntCode::I4, MlaIntRope::NoPe) => "i4",
        }
    }

    /// The symbol-safe K2 program tag (`mla_kv_cache_tag`): BF16 and absent RoPE
    /// drop out, `i8` RoPE joins with `_`. Hy4 names its programs with it
    /// (`hy4_mla_rank_norm_pack_{tag}`, as `bf16`/`fp8` today).
    pub const fn program_tag(self) -> &'static str {
        match (self.content, self.rope) {
            (KvIntCode::I8, MlaIntRope::Bf16 | MlaIntRope::NoPe) => "i8",
            (KvIntCode::I8, MlaIntRope::I8) => "i8_i8",
            (KvIntCode::I4, MlaIntRope::Bf16 | MlaIntRope::NoPe) => "i4",
            (KvIntCode::I4, MlaIntRope::I8) => "i4_i8",
        }
    }

    /// Program-name suffix in the [`MlaKvLayout::program_suffix`](super::MlaKvLayout::program_suffix)
    /// convention (`""` BF16, `"_fp8"` FP8): `_` + [`Self::program_tag`].
    pub const fn program_suffix(self) -> &'static str {
        match (self.content, self.rope) {
            (KvIntCode::I8, MlaIntRope::Bf16 | MlaIntRope::NoPe) => "_i8",
            (KvIntCode::I8, MlaIntRope::I8) => "_i8_i8",
            (KvIntCode::I4, MlaIntRope::Bf16 | MlaIntRope::NoPe) => "_i4",
            (KvIntCode::I4, MlaIntRope::I8) => "_i4_i8",
        }
    }
}

/// One component (K or V) of a GQA record or plane: every head's codes, every
/// head's FP16 scales (`[heads, groups]`), every head's zero points (`[heads,
/// zp_bytes_per_head]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaIntSection {
    pub code: KvIntCode,
    pub dims: usize,
    pub groups_per_head: usize,
    pub head_payload_bytes: usize,
    pub zp_bytes_per_head: usize,
    pub payload: KvByteRange,
    pub scales: KvByteRange,
    pub zps: KvByteRange,
}

impl GqaIntSection {
    /// A lone section (a plane): codes from `payload_offset`, scales and zero points right after.
    const fn new(code: KvIntCode, kv_heads: usize, dims: usize, payload_offset: usize) -> Self {
        let s = Self::codes(code, kv_heads, dims, payload_offset);
        let scales = KvByteRange { offset: align_up(s.payload.end(), SCALE_BYTES), bytes: s.scales.bytes };
        let zps = KvByteRange { offset: scales.end(), bytes: s.zps.bytes };
        Self { scales, zps, ..s }
    }

    /// Geometry and payload; scale and zero-point offsets are placed by the caller.
    const fn codes(code: KvIntCode, kv_heads: usize, dims: usize, payload_offset: usize) -> Self {
        check_dims(dims);
        let groups_per_head = dims / KV_INT_GROUP;
        let head_payload_bytes = code.payload_bytes(dims);
        let zp_bytes_per_head = code.zp_bytes(groups_per_head);
        Self {
            code, dims, groups_per_head, head_payload_bytes, zp_bytes_per_head,
            payload: KvByteRange { offset: payload_offset, bytes: kv_heads * head_payload_bytes },
            scales: KvByteRange { offset: 0, bytes: kv_heads * groups_per_head * SCALE_BYTES },
            zps: KvByteRange { offset: 0, bytes: kv_heads * zp_bytes_per_head },
        }
    }
}

/// Byte map of one [`GqaRowIntKvLayout`] record. Bytes outside every field are zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaIntRowRecord {
    pub kv_heads: usize,
    pub k: GqaIntSection,
    pub v: GqaIntSection,
    pub unaligned_bytes: usize,
    pub record_bytes: usize,
}

/// Byte map of one K or V plane record. Bytes outside every field are zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaIntPlaneRecord {
    pub kv_heads: usize,
    pub section: GqaIntSection,
    pub unaligned_bytes: usize,
    pub record_bytes: usize,
}

/// The curated GQA K:V integer choices (#2942).
macro_rules! gqa_int_kv {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            I8,
            /// `i8` keys, `i4` values.
            I8I4,
            I4,
        }

        impl $name {
            pub const ALL: [Self; 3] = [Self::I8, Self::I8I4, Self::I4];

            pub const fn k(self) -> KvIntCode {
                match self { Self::I8 | Self::I8I4 => KvIntCode::I8, Self::I4 => KvIntCode::I4 }
            }

            pub const fn v(self) -> KvIntCode {
                match self { Self::I8 => KvIntCode::I8, Self::I8I4 | Self::I4 => KvIntCode::I4 }
            }

            /// The K:V launch spelling: one code when K and V agree.
            pub const fn label(self) -> &'static str {
                match self { Self::I8 => "i8", Self::I8I4 => "i8:i4", Self::I4 => "i4" }
            }

            /// Symbol-safe tag (the K2 rule: `:` becomes `_`).
            pub const fn program_tag(self) -> &'static str {
                match self { Self::I8 => "i8", Self::I8I4 => "i8_i4", Self::I4 => "i4" }
            }

            /// Program-name suffix in the [`GqaRowKvLayout::program_suffix`](super::GqaRowKvLayout::program_suffix)
            /// convention (`"_kv_fp8"`). No GQA integer program is exported yet: K3 names them.
            pub const fn program_suffix(self) -> &'static str {
                match self { Self::I8 => "_kv_i8", Self::I8I4 => "_kv_i8_i4", Self::I4 => "_kv_i4" }
            }
        }
    };
}

gqa_int_kv!(
    /// GQA records as one row per token: K codes of every head, V codes of every
    /// head, K scales, V scales, K zero points, V zero points, zero padding to
    /// 16 B (version 1; K1 `gqa_record_layout`). Rows of Qwen4, dense Qwen,
    /// Muse, Inkling; K and V dims may differ (MiMo K 192, V 128).
    GqaRowIntKvLayout
);

gqa_int_kv!(
    /// GQA records as separate K and V planes, each one row per token laid out
    /// by [`KvIntCode::plane`] (version 1; K1 `gqa_plane_layout`). Step-5's planes.
    GqaPlaneIntKvLayout
);

impl GqaRowIntKvLayout {
    /// One token's row of `kv_heads` heads with `k_dim` key and `v_dim` value dims.
    pub const fn record(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> GqaIntRowRecord {
        assert!(kv_heads > 0, "a record holds at least one KV head");
        let k = GqaIntSection::codes(self.k(), kv_heads, k_dim, 0);
        let v = GqaIntSection::codes(self.v(), kv_heads, v_dim, k.payload.end());
        let k_scales = KvByteRange { offset: align_up(v.payload.end(), SCALE_BYTES), bytes: k.scales.bytes };
        let v_scales = KvByteRange { offset: align_up(k_scales.end(), SCALE_BYTES), bytes: v.scales.bytes };
        let k_zps = KvByteRange { offset: v_scales.end(), bytes: k.zps.bytes };
        let v_zps = KvByteRange { offset: k_zps.end(), bytes: v.zps.bytes };
        let unaligned_bytes = v_zps.end();
        GqaIntRowRecord {
            kv_heads,
            k: GqaIntSection { scales: k_scales, zps: k_zps, ..k },
            v: GqaIntSection { scales: v_scales, zps: v_zps, ..v },
            unaligned_bytes,
            record_bytes: align_up(unaligned_bytes, KV_INT_RECORD_ALIGN),
        }
    }

    /// 8 heads, K and V of `head_dim`: `i8` 1072/2144/3216/4288, `i4` 560/1104/1664/2208 (64..256).
    pub const fn record_bytes(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> usize {
        self.record(kv_heads, k_dim, v_dim).record_bytes
    }
}

impl GqaPlaneIntKvLayout {
    /// The K plane of `kv_heads` heads of `head_dim` dims.
    pub const fn k_plane(self, kv_heads: usize, head_dim: usize) -> GqaIntPlaneRecord { self.k().plane(kv_heads, head_dim) }

    /// The V plane of `kv_heads` heads of `head_dim` dims.
    pub const fn v_plane(self, kv_heads: usize, head_dim: usize) -> GqaIntPlaneRecord { self.v().plane(kv_heads, head_dim) }
}

/// A main-model sliding-window ring's integer layout (#2942: `bf16` or `i8`, no
/// `i4`). Rings follow their attention kind: a GQA ring stores the main
/// cache's `i8` record, Hy4-flash's MLA SWA-512 ring an `i8` latent with the
/// main cache's RoPE storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwaIntKvLayout {
    I8,
}

impl SwaIntKvLayout {
    pub const ALL: [Self; 1] = [Self::I8];

    pub const fn label(self) -> &'static str { match self { Self::I8 => "i8" } }

    /// The ring as one row per token (Muse, Inkling, MiMo).
    pub const fn row(self) -> GqaRowIntKvLayout { match self { Self::I8 => GqaRowIntKvLayout::I8 } }

    /// The ring as K and V planes (Step-5).
    pub const fn planes(self) -> GqaPlaneIntKvLayout { match self { Self::I8 => GqaPlaneIntKvLayout::I8 } }

    /// The ring as MLA records whose RoPE key is stored as `rope` (Hy4-flash).
    pub const fn mla(self, rope: MlaIntRope) -> MlaIntKvLayout {
        match self { Self::I8 => MlaIntKvLayout::new(KvIntCode::I8, rope) }
    }
}

/// Which drafter ring a [`DraftIntKvLayout`] stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftRing {
    /// A sliding-window drafter ring: `bf16`, `fp8`, `i8`.
    Windowed,
    /// A full-context drafter ring: `bf16`, `fp8`, `i8`, `i4`.
    FullContext,
}

/// A drafter ring's integer layout: uniform K and V planes ([`KvIntCode::plane`])
/// for GQA drafters, or MLA records of that code ([`Self::mla`]) for MLA drafters
/// (Kimi K3 MLA DFlash2, Mistral Large 4 mtp_dspark).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftIntKvLayout {
    I8,
    /// Full-context rings only.
    I4,
}

impl DraftIntKvLayout {
    pub const ALL: [Self; 2] = [Self::I8, Self::I4];

    /// The layout of `code` for `ring`; a windowed `i4` ring fails closed.
    pub fn resolve(ring: DraftRing, code: KvIntCode) -> Result<Self, KvFormatError> {
        match (ring, code) {
            (_, KvIntCode::I8) => Ok(Self::I8),
            (DraftRing::FullContext, KvIntCode::I4) => Ok(Self::I4),
            (DraftRing::Windowed, KvIntCode::I4) => Err(KvFormatError::Unsupported {
                cache: "windowed drafter", choice: code.label().into(), supported: "bf16, fp8, i8" }),
        }
    }

    pub const fn code(self) -> KvIntCode { match self { Self::I8 => KvIntCode::I8, Self::I4 => KvIntCode::I4 } }

    pub const fn label(self) -> &'static str { self.code().label() }

    /// The K plane, and equally the V plane.
    pub const fn plane(self, kv_heads: usize, head_dim: usize) -> GqaIntPlaneRecord { self.code().plane(kv_heads, head_dim) }

    /// The drafter's planes as a K:V choice (both components `code`).
    pub const fn planes(self) -> GqaPlaneIntKvLayout {
        match self { Self::I8 => GqaPlaneIntKvLayout::I8, Self::I4 => GqaPlaneIntKvLayout::I4 }
    }

    /// An MLA drafter's records: a `code` latent whose RoPE key is stored as `rope`.
    pub const fn mla(self, rope: MlaIntRope) -> MlaIntKvLayout { MlaIntKvLayout::new(self.code(), rope) }
}

/// Version of the Design B block-mean-subtraction (BMS) page contract (RFC #402 C3). A page's
/// bytes are its token records then its block headers, so any change to either (the header
/// codec included) is a new version, and a retained page of another version never restores.
/// Version 1 is K1 `i4` token records with [`SealKvI4`](super::SealKvI4) headers (R3; no page
/// was ever stored with R2's K1-record headers).
pub const KV_BMS_PAGE_VERSION: u32 = 1;
/// Tokens sharing one per-channel mean (one header record).
pub const KV_BMS_BLOCK_ROWS: usize = 16;
/// Tokens of one sealed page: the means are written once, when a page holds this many
/// committed tokens, and a page's rows must be a multiple of it.
pub const KV_BMS_SEAL_ROWS: usize = 64;

/// A BMS page: `rows` K1 token records of `record` bytes, then `rows / 16`
/// [`SealKvI4`](super::SealKvI4) block headers of `header` bytes (version
/// [`KV_BMS_PAGE_VERSION`]). Every term is a multiple of
/// [`KV_INT_RECORD_ALIGN`], so the stride is aligned with no new padding. Token addressing is
/// unchanged (`in_page * record`); header `b` sits after the page's records. All page
/// addressing is `i64`: the page id is widened before it is multiplied by the stride.
/// `header` 0 is a component without means (the `i8` K plane of `i8:i4m`), a plain page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BmsPageLayout {
    pub rows: usize,
    pub record: usize,
    pub header: usize,
}

impl BmsPageLayout {
    pub const fn new(rows: usize, record: usize, header: usize) -> Self {
        assert!(rows > 0 && rows % KV_BMS_SEAL_ROWS == 0, "BMS pages hold whole 64-token seal blocks");
        assert!(record > 0 && record % KV_INT_RECORD_ALIGN == 0, "token records are 16 B aligned");
        assert!(header % KV_INT_RECORD_ALIGN == 0, "header records are 16 B aligned");
        Self { rows, record, header }
    }

    /// GQA row records of `layout` over `kv_heads` heads, `rows` per page ([`GqaBmsHeader`]).
    pub const fn gqa_rows(layout: GqaBmsKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize, rows: usize) -> Self {
        let record = layout.token_rows().record_bytes(kv_heads, k_dim, v_dim);
        Self::new(rows, record, layout.header(kv_heads, k_dim, v_dim).record_bytes)
    }

    /// GQA K and V plane pages of `layout`: each plane page carries its own header plane; the
    /// `i8` K plane of `i8:i4m` has none.
    pub const fn gqa_planes(layout: GqaBmsKvLayout, kv_heads: usize, head_dim: usize, rows: usize) -> [Self; 2] {
        let token = layout.token_planes();
        let header = BmsHeaderPlane::at(0, kv_heads, head_dim).span.bytes;
        let k_header = if layout.key_means() { header } else { 0 };
        [Self::new(rows, token.k_plane(kv_heads, head_dim).record_bytes, k_header),
            Self::new(rows, token.v_plane(kv_heads, head_dim).record_bytes, header)]
    }

    /// MLA `i4` latent records whose RoPE key is stored as `rope`, with the latent-mean header
    /// ([`BmsHeaderPlane::mla`]).
    pub const fn mla(rope: MlaIntRope, rows: usize) -> Self {
        Self::new(rows, MlaIntKvLayout::new(KvIntCode::I4, rope).record_bytes(), BmsHeaderPlane::mla().span.bytes)
    }

    /// Header records of one page.
    pub const fn headers(self) -> usize { self.rows / KV_BMS_BLOCK_ROWS }

    /// Bytes from one page to the next: `rows * record + rows / 16 * header`.
    pub const fn stride(self) -> usize { self.rows * self.record + self.headers() * self.header }

    /// Pool bytes per token (`stride / rows`, exact because headers are 16 B aligned).
    pub const fn bytes_per_token(self) -> usize { self.record + self.header / KV_BMS_BLOCK_ROWS }

    /// Offset of header `block` in its page.
    pub const fn header_offset(self, block: usize) -> usize {
        assert!(block < self.headers(), "a page has rows / 16 headers");
        self.rows * self.record + block * self.header
    }

    /// Offset of the header covering in-page row `row`.
    pub const fn row_header_offset(self, row: usize) -> usize { self.header_offset(row / KV_BMS_BLOCK_ROWS) }

    /// Byte address of page `page` in its pool: `i64(page) * i64(stride)`, checked.
    pub fn page_address(self, page: u64) -> Option<i64> {
        i64::try_from(page).ok()?.checked_mul(i64::try_from(self.stride()).ok()?)
    }

    /// Byte address of in-page row `row`'s token record of page `page`.
    pub fn record_address(self, page: u64, row: usize) -> Option<i64> {
        if row >= self.rows { return None; }
        self.page_address(page)?.checked_add(i64::try_from(row * self.record).ok()?)
    }

    /// Byte address of header `block` of page `page`.
    pub fn header_address(self, page: u64, block: usize) -> Option<i64> {
        if block >= self.headers() { return None; }
        self.page_address(page)?.checked_add(i64::try_from(self.header_offset(block)).ok()?)
    }

    /// Bytes of a pool of `pages` pages.
    pub fn pool_bytes(self, pages: u64) -> Option<u64> { pages.checked_mul(self.stride() as u64) }
}

/// The GQA BMS choices (RFC C2/C7): means on every `i4` component. `i4m` keeps K and V as K1
/// `i4` token records with means on both; `i8:i4m` keeps K1 `i8` keys and `i4` values with
/// means on the values only. Token records are the unchanged K1 records. The `r` variants
/// (`i4mr`, `i8:i4mr`, TJ ask #151) store the same bytes in the same pages for components
/// rotated by the 128-point RHT first (means taken in the rotated domain, RFC Q2): only their
/// names, prefix identities and programs differ, so rotated and plain pages never mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GqaBmsKvLayout {
    I8I4m,
    I4m,
    I8I4mr,
    I4mr,
}

impl GqaBmsKvLayout {
    pub const ALL: [Self; 4] = [Self::I8I4m, Self::I4m, Self::I8I4mr, Self::I4mr];

    /// Whether the BMS components are RHT-128 rotated (`i4mr`, `i8:i4mr`).
    pub const fn rotated(self) -> bool { matches!(self, Self::I8I4mr | Self::I4mr) }

    /// Unrotated twin strictly for BMS sealer cubin lookup (`gqa_bms_seal.py` / `SealOwner`):
    /// `I4mr -> I4m`, `I8I4mr -> I8I4m`, leaving `I4m` and `I8I4m` unchanged.
    ///
    /// Sealing operates on already-rotated BF16 staging/launch rows and writes the identical
    /// physical BMS page layout (`key_means`, `channels`, `token_rows`, `token_planes`, `header`,
    /// `BmsPageLayout`).
    ///
    /// **STRICT ISOLATION BOUNDARY**: Restrict strictly to exact `(geometry + label + suffix)`
    /// lookup inside the sealer (`SealOwner` / `bms_seal_names`). NEVER use this to erase
    /// rotation from `PrefixIdentity`, `KvRecords`, `Rht128TablePlan`, `Rht128SignArena`,
    /// writers (`attn_post`/`qkvg_post`), attention readers, or admission / refusal gates.
    pub const fn unrotated_sealer_base(self) -> Self {
        match self {
            Self::I8I4m | Self::I8I4mr => Self::I8I4m,
            Self::I4m | Self::I4mr => Self::I4m,
        }
    }

    /// Whether the keys carry means too (`i4m`, `i4mr`); the values always do.
    pub const fn key_means(self) -> bool { matches!(self, Self::I4m | Self::I4mr) }

    /// The K1 row records the tokens are stored as.
    pub const fn token_rows(self) -> GqaRowIntKvLayout {
        if self.key_means() { GqaRowIntKvLayout::I4 } else { GqaRowIntKvLayout::I8I4 }
    }

    /// The K1 plane records the tokens are stored as.
    pub const fn token_planes(self) -> GqaPlaneIntKvLayout {
        if self.key_means() { GqaPlaneIntKvLayout::I4 } else { GqaPlaneIntKvLayout::I8I4 }
    }

    /// One row page's header record: K then V planes for `i4m`/`i4mr`, the V plane for `i8:i4m`/`i8:i4mr`.
    pub const fn header(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> GqaBmsHeader {
        GqaBmsHeader::new(self, kv_heads, k_dim, v_dim)
    }

    /// BF16 channels one token of one layer stages while its page is open (`C`).
    pub const fn channels(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> usize {
        if self.key_means() { kv_heads * (k_dim + v_dim) } else { kv_heads * v_dim }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::I8I4m => "i8:i4m", Self::I4m => "i4m", Self::I8I4mr => "i8:i4mr", Self::I4mr => "i4mr" }
    }

    /// Symbol-safe tag (the K2 rule: `:` becomes `_`).
    pub const fn program_tag(self) -> &'static str {
        match self { Self::I8I4m => "i8_i4m", Self::I4m => "i4m", Self::I8I4mr => "i8_i4mr", Self::I4mr => "i4mr" }
    }

    /// Program-name suffix in the GQA integer convention (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`).
    pub const fn program_suffix(self) -> &'static str {
        match self {
            Self::I8I4m => "_kv_i8_i4m", Self::I4m => "_kv_i4m", Self::I8I4mr => "_kv_i8_i4mr", Self::I4mr => "_kv_i4mr",
        }
    }
}

#[cfg(test)]
#[path = "int_format_tests.rs"]
mod tests;
