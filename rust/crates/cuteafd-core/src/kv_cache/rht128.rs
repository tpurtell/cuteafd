//! Shared deterministic `RHT_128` sign-table generator and packed arena plan for opt-in rotated
//! BMS GQA KV caches (`i4mr`, `i8:i4mr`; Operator Decision #151, SparkInfer #424/#481).
//!
//! Matches `b12x/attention/_shared/rht128.py` bit-for-bit:
//! - Seed per `(layer, role)`: `40100 + 17 * layer + role` (`k = 0`, `v = 1`).
//! - Random signs drawn with PyTorch ATen's CPU `MT19937` generator (`torch.Generator("cpu")`)
//!   using `torch.randint(0, 2, (dim,), generator=g, dtype=torch.int64)`, where draw `0` maps to
//!   sign `-1` (packed bit `1`) and draw `1` maps to sign `+1` (packed bit `0`).
//! - Packed into `dim / 32` little-endian `u32` words (`dim > 0 && dim % 128 == 0`), where bit
//!   `i % 32` of word `i / 32` is `1` iff `signs[i] == -1.0`.
//!
//! Layout contract for the single static device arena:
//! - Upstream SparkInfer `#481` AOT operands (`lfm3_rht128.py`, `qwen4_rht128.py`,
//!   `gqa_bms_rht128_post.py`) bind `k_signs` / `v_signs` / `signs` as contiguous `int32[dim/32]`
//!   with `align=4`, and standalone `rht128.py` assumes `assumed_align=4`.
//! - Every slice in [`Rht128TablePlan`] is aligned to [`RHT128_SLICE_ALIGN`] (256 B), which
//!   strictly satisfies `>= max(16, RHT128_UPSTREAM_OPERAND_ALIGN)` and matches CuteAFD's
//!   `Allocation::view` / CUDA global memory 256-byte alignment contract, while keeping total
//!   footprint negligible (at most 64 KiB for 128 layers x K+V).
//! - Unrotated plans (`i4m`, `i8:i4m`, or no rotated layers) plan to exactly `0` bytes.
use std::collections::BTreeMap;
use std::fmt;

use sha2::{Digest, Sha256};

use super::int_format::GqaBmsKvLayout;
use crate::memory_policy::ReserveComponent;

/// Block width of the 128-point randomized Walsh-Hadamard transform (`b12x` `RHT_BLOCK`).
pub const RHT_BLOCK: usize = 128;

/// Binary sign-table layout version (`b12x` `RHT_LAYOUT_VERSION`).
pub const RHT_LAYOUT_VERSION: u32 = 1;

/// IEEE-754 FP32 bit pattern of `1 / sqrt(128)` (`0x3DB504F3`; `b12x` `RHT_SCALE_BITS`).
pub const RHT_SCALE_BITS: u32 = 0x3DB5_04F3;

/// Base B0 seed (`b12x` `RHT_SEED_BASE`).
pub const RHT_SEED_BASE: u64 = 40_100;

/// Per-layer seed stride (`b12x` `RHT_SEED_LAYER_STRIDE`).
pub const RHT_SEED_LAYER_STRIDE: u64 = 17;

/// Minimum pointer alignment required by upstream SparkInfer `#481` `k_signs`/`v_signs` operands
/// (`Operand(..., torch.int32, "[dim//32]", align=4)`).
pub const RHT128_UPSTREAM_OPERAND_ALIGN: usize = 4;

/// Per-slice byte alignment inside the single packed static sign-table arena.
///
/// Chosen as 256 B to strictly exceed `max(16, RHT128_UPSTREAM_OPERAND_ALIGN)` and match
/// CuteAFD's 256-byte device-arena view / CUDA global-memory alignment contract.
pub const RHT128_SLICE_ALIGN: usize = 256;

/// Canonical named memory owner for the single per-device RHT_128 sign-table arena.
pub const RHT128_SIGN_TABLES_OWNER: &str = "rht128-sign-tables";

/// Domain separator for canonical cross-rank [`rht128_identity_digest`] transcripts.
pub const RHT128_IDENTITY_DOMAIN: &[u8] = b"cuteafd.prefix.rht128.v1\0";

/// SHA-256 of an empty byte slice (`""`), rejected as a non-empty rotated sign-table digest.
const EMPTY_BYTES_SHA256: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14,
    0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c,
    0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

const _: () = assert!(RHT_BLOCK % 32 == 0);
const _: () = assert!(RHT128_SLICE_ALIGN.is_power_of_two());
const _: () = assert!(RHT128_SLICE_ALIGN >= 16 && RHT128_SLICE_ALIGN >= RHT128_UPSTREAM_OPERAND_ALIGN);

/// Which attention component a sign table rotates (`b12x` `RHT_ROLES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u64)]
pub enum Rht128Role {
    /// Key (and matching query) forward rotation (`role = 0`).
    K = 0,
    /// Value forward rotation and attention-output inverse rotation (`role = 1`).
    V = 1,
}

impl Rht128Role {
    pub const ALL: [Self; 2] = [Self::K, Self::V];

    /// Seed offset added to `RHT_SEED_BASE + RHT_SEED_LAYER_STRIDE * layer`.
    pub const fn seed_offset(self) -> u64 {
        self as u64
    }

    /// Upstream `b12x` role label (`"k"` or `"v"`).
    pub const fn label(self) -> &'static str {
        match self {
            Self::K => "k",
            Self::V => "v",
        }
    }
}

impl fmt::Display for Rht128Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Typed errors for RHT_128 sign generation and static table planning.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Rht128Error {
    #[error("{}", format_invalid_head_dim(*.layer, *.role, *.dim))]
    InvalidHeadDim {
        layer: Option<usize>,
        role: Option<Rht128Role>,
        dim: usize,
    },
    #[error("RHT_128 seed arithmetic overflow for layer {layer} role {role}")]
    SeedOverflow { layer: usize, role: Rht128Role },
    #[error("duplicate layer index {layer_index} in RHT_128 sign-table plan")]
    DuplicateLayer { layer_index: usize },
    #[error("layer index {layer_index} is not present in RHT_128 sign-table plan")]
    UnknownLayer { layer_index: usize },
    #[error("layer {layer_index} has no RHT_128 sign table for role {role}")]
    UnrotatedRole { layer_index: usize, role: Rht128Role },
    #[error("RHT_128 sign-table arena byte size or offset overflowed")]
    TableSizeOverflow,
    #[error("RHT_128 identity requires at least one rank arena")]
    EmptyWorld,
    #[error("RHT_128 identity has invalid world size {world_size} (provided {provided} arenas)")]
    InvalidWorldSize { world_size: usize, provided: usize },
    #[error("RHT_128 identity world metadata mismatch across ranks: {detail}")]
    InconsistentWorldMetadata { detail: String },
    #[error("RHT_128 identity rank {rank} is out of range for world size {world_size}")]
    RankOutOfRange { rank: usize, world_size: usize },
    #[error("duplicate rank {rank} in RHT_128 identity")]
    DuplicateRank { rank: usize },
    #[error("RHT_128 identity requires at least one global layer")]
    EmptyLayerSet,
    #[error(
        "RHT_128 identity rank {rank} layer index {layer_index} is out of range for {num_hidden_layers} layers"
    )]
    LayerOutOfRange {
        rank: usize,
        layer_index: usize,
        num_hidden_layers: usize,
    },
    #[error("RHT_128 identity rank {rank} is missing global layer {layer_index} of {num_hidden_layers}")]
    MissingLayer {
        rank: usize,
        layer_index: usize,
        num_hidden_layers: usize,
    },
    #[error("RHT_128 identity rank {rank} layer {layer_index} has invalid ownership: {detail}")]
    InvalidLayerOwnership {
        rank: usize,
        layer_index: usize,
        detail: String,
    },
    #[error("RHT_128 identity cross-rank ownership mismatch for global layer {layer_index}: {detail}")]
    InconsistentLayerOwnership { layer_index: usize, detail: String },
    #[error("RHT_128 identity rank {rank} sign-table digest mismatch: {detail}")]
    InvalidSignTableDigest { rank: usize, detail: String },
    #[error("RHT_128 identity layout version {version} is invalid")]
    InvalidLayoutVersion { version: u32 },
}

fn format_invalid_head_dim(layer: Option<usize>, role: Option<Rht128Role>, dim: usize) -> String {
    match (layer, role) {
        (Some(layer), Some(role)) => format!(
            "RHT_128 layer {layer} role {role} requires a positive head dim divisible by {RHT_BLOCK}, got {dim}"
        ),
        _ => format!(
            "RHT_128 requires a positive head dim divisible by {RHT_BLOCK}, got {dim}"
        ),
    }
}

/// Whether `layout` rotates keys/queries under CuteAFD's canonical BMS semantics (`i4mr` only;
/// `i8:i4mr` keeps unrotated `i8` keys so asymmetric families like MiMo D=192/128 stay valid).
pub const fn bms_rotates_k(layout: GqaBmsKvLayout) -> bool {
    matches!(layout, GqaBmsKvLayout::I4mr)
}

/// Whether `layout` rotates values/outputs under CuteAFD's canonical BMS semantics
/// (`i4mr` and `i8:i4mr`).
pub const fn bms_rotates_v(layout: GqaBmsKvLayout) -> bool {
    layout.rotated()
}

/// Pure-Rust MT19937 matching PyTorch ATen's `at::mt19937_engine`
/// (`ATen/core/MT19937RNGEngine.h`), used by `torch.Generator("cpu").manual_seed(seed)` and
/// `torch.randint(0, 2, (dim,), generator=g, dtype=torch.int64)`.
struct AtenMt19937 {
    state: [u32; Self::N],
    left: usize,
    next_idx: usize,
}

impl AtenMt19937 {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_B0DF;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7FFF_FFFF;
    const INIT_MULT: u32 = 1_812_433_253;

    fn new(seed: u64) -> Self {
        let mut state = [0u32; Self::N];
        // ATen's `mt19937_engine::init_with_uint32` seeds state[0] from the low 32 bits.
        state[0] = (seed & 0xFFFF_FFFF) as u32;
        for j in 1..Self::N {
            let prev = state[j - 1];
            state[j] = Self::INIT_MULT
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(j as u32);
        }
        // ATen sets `left = 1` so the first draw triggers `next_state()` (twist).
        Self {
            state,
            left: 1,
            next_idx: 0,
        }
    }

    fn next_state(&mut self) {
        for j in 0..(Self::N - Self::M) {
            let y = (self.state[j] & Self::UPPER_MASK) | (self.state[j + 1] & Self::LOWER_MASK);
            let mag = if (y & 1) != 0 { Self::MATRIX_A } else { 0 };
            self.state[j] = self.state[j + Self::M] ^ (y >> 1) ^ mag;
        }
        for j in (Self::N - Self::M)..(Self::N - 1) {
            let y = (self.state[j] & Self::UPPER_MASK) | (self.state[j + 1] & Self::LOWER_MASK);
            let mag = if (y & 1) != 0 { Self::MATRIX_A } else { 0 };
            self.state[j] = self.state[j + Self::M - Self::N] ^ (y >> 1) ^ mag;
        }
        let y = (self.state[Self::N - 1] & Self::UPPER_MASK) | (self.state[0] & Self::LOWER_MASK);
        let mag = if (y & 1) != 0 { Self::MATRIX_A } else { 0 };
        self.state[Self::N - 1] = self.state[Self::M - 1] ^ (y >> 1) ^ mag;
        self.left = Self::N;
        self.next_idx = 0;
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next_idx];
        self.next_idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }
}

fn validate_head_dim(
    dim: usize,
    layer: Option<usize>,
    role: Option<Rht128Role>,
) -> Result<(), Rht128Error> {
    if dim == 0 || dim % RHT_BLOCK != 0 {
        return Err(Rht128Error::InvalidHeadDim { layer, role, dim });
    }
    Ok(())
}

/// Deterministic B0 seed for `layer`'s `role` signs: `40100 + 17 * layer + role`.
///
/// Uses checked `u64` arithmetic so invalid huge layer indices fail closed instead of wrapping.
pub fn rht128_seed(layer: usize, role: Rht128Role) -> Result<u64, Rht128Error> {
    let overflow = || Rht128Error::SeedOverflow { layer, role };
    let layer_u64 = u64::try_from(layer).map_err(|_| overflow())?;
    layer_u64
        .checked_mul(RHT_SEED_LAYER_STRIDE)
        .and_then(|scaled| RHT_SEED_BASE.checked_add(scaled))
        .and_then(|base| base.checked_add(role.seed_offset()))
        .ok_or_else(overflow)
}

/// Exact packed sign-table byte length for a rotated head of dimension `dim`: `(dim / 32) * 4`.
pub fn rht128_sign_table_bytes(dim: usize) -> Result<usize, Rht128Error> {
    validate_head_dim(dim, None, None)?;
    Ok(dim / 8)
}

/// Generate the `dim / 32` packed `u32` sign words for an explicit `seed`, matching
/// `b12x.attention._shared.rht128.rht128_sign_words(rht128_signs(dim, seed))` bit-for-bit.
///
/// Bit `i % 32` of word `i / 32` is `1` iff element `i` has sign `-1` (`randint(0, 2) == 0`).
pub fn rht128_sign_words_for_seed(seed: u64, dim: usize) -> Result<Vec<u32>, Rht128Error> {
    validate_head_dim(dim, None, None)?;
    let mut rng = AtenMt19937::new(seed);
    let word_count = dim / 32;
    let mut words = Vec::with_capacity(word_count);
    for _ in 0..word_count {
        let mut word = 0u32;
        for bit in 0..32u32 {
            // `torch.randint(0, 2, (dim,), dtype=int64)` uses ATen's 32-bit `random() % 2`:
            // draw `0` -> sign `-1.0` -> packed sign bit `1`.
            if (rng.next_u32() & 1) == 0 {
                word |= 1u32 << bit;
            }
        }
        words.push(word);
    }
    Ok(words)
}

/// Generate the `dim / 32` packed `u32` sign words for `(layer, role, dim)`, matching
/// `rht128_sign_words(rht128_signs(dim, rht128_seed(layer, role)))` bit-for-bit.
pub fn rht128_sign_words(
    layer: usize,
    role: Rht128Role,
    dim: usize,
) -> Result<Vec<u32>, Rht128Error> {
    validate_head_dim(dim, Some(layer), Some(role))?;
    let seed = rht128_seed(layer, role)?;
    rht128_sign_words_for_seed(seed, dim)
}

/// One layer's RHT_128 sign-table requirements.
///
/// Use [`Self::from_bms_layout`] for CuteAFD's canonical BMS mapping (`i4mr` -> K+V rotated,
/// `i8:i4mr` -> V only rotated, `i4m`/`i8:i4m`/`None` -> unrotated), or [`Self::new`] /
/// [`Self::rotated_kv`] / [`Self::rotated_v_only`] when a kernel contract explicitly specifies
/// which roles need sign tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rht128LayerSpec {
    pub layer_index: usize,
    /// Rotated key/query head dimension (`None` when K is unrotated on this layer).
    pub k_dim: Option<usize>,
    /// Rotated value/output head dimension (`None` when V is unrotated on this layer).
    pub v_dim: Option<usize>,
}

impl Rht128LayerSpec {
    pub const fn new(layer_index: usize, k_dim: Option<usize>, v_dim: Option<usize>) -> Self {
        Self {
            layer_index,
            k_dim,
            v_dim,
        }
    }

    pub const fn unrotated(layer_index: usize) -> Self {
        Self {
            layer_index,
            k_dim: None,
            v_dim: None,
        }
    }

    pub const fn rotated_kv(layer_index: usize, k_dim: usize, v_dim: usize) -> Self {
        Self {
            layer_index,
            k_dim: Some(k_dim),
            v_dim: Some(v_dim),
        }
    }

    pub const fn rotated_v_only(layer_index: usize, v_dim: usize) -> Self {
        Self {
            layer_index,
            k_dim: None,
            v_dim: Some(v_dim),
        }
    }

    /// Derive rotated roles from a layer's [`GqaBmsKvLayout`]:
    /// - `Some(I4mr)` -> K (`k_dim`) and V (`v_dim`) rotated
    /// - `Some(I8I4mr)` -> V (`v_dim`) only rotated (`k_dim` stays `None`)
    /// - `Some(I4m | I8I4m) | None` -> unrotated (`k_dim = None, v_dim = None`)
    pub const fn from_bms_layout(
        layer_index: usize,
        layout: Option<GqaBmsKvLayout>,
        k_dim: usize,
        v_dim: usize,
    ) -> Self {
        match layout {
            Some(layout) => Self {
                layer_index,
                k_dim: if bms_rotates_k(layout) { Some(k_dim) } else { None },
                v_dim: if bms_rotates_v(layout) { Some(v_dim) } else { None },
            },
            None => Self::unrotated(layer_index),
        }
    }

    pub const fn is_rotated(&self) -> bool {
        self.k_dim.is_some() || self.v_dim.is_some()
    }
}

/// Planned byte offsets and exact table lengths for one layer inside [`Rht128TablePlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rht128LayerOffsets {
    pub layer_index: usize,
    /// Byte offset of this layer's K sign table (`None` when K is not rotated).
    pub k_offset: Option<usize>,
    /// Byte offset of this layer's V sign table (`None` when V is not rotated).
    pub v_offset: Option<usize>,
    /// Byte length of this layer's K sign table (`0` when K is not rotated).
    pub k_bytes: usize,
    /// Byte length of this layer's V sign table (`0` when V is not rotated).
    pub v_bytes: usize,
}

impl Rht128LayerOffsets {
    pub const fn is_rotated(&self) -> bool {
        self.k_offset.is_some() || self.v_offset.is_some()
    }

    pub const fn offset_for(&self, role: Rht128Role) -> Option<usize> {
        match role {
            Rht128Role::K => self.k_offset,
            Rht128Role::V => self.v_offset,
        }
    }

    pub const fn bytes_for(&self, role: Rht128Role) -> usize {
        match role {
            Rht128Role::K => self.k_bytes,
            Rht128Role::V => self.v_bytes,
        }
    }

    pub fn require_offset(&self, role: Rht128Role) -> Result<usize, Rht128Error> {
        self.offset_for(role).ok_or(Rht128Error::UnrotatedRole {
            layer_index: self.layer_index,
            role,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlannedLayer {
    offsets: Rht128LayerOffsets,
    k_dim: Option<usize>,
    v_dim: Option<usize>,
}

fn align_up_checked(value: usize, align: usize) -> Result<usize, Rht128Error> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or(Rht128Error::TableSizeOverflow)
    }
}

/// Deterministic, single-arena layout of every active layer's RHT_128 sign tables on one device.
///
/// Entries are canonically ordered by ascending `layer_index` regardless of input slice order, so
/// offsets, [`Self::materialize_host_bytes`], and [`Self::host_bytes_sha256`] are invariant to
/// caller ordering. Every active slice begins at a multiple of [`RHT128_SLICE_ALIGN`] (256 B) with
/// zero-filled inter-slice and tail padding; an unrotated plan has `total_bytes() == 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rht128TablePlan {
    layers: BTreeMap<usize, PlannedLayer>,
    total_bytes: usize,
    rotated_layers: usize,
}

impl Rht128TablePlan {
    /// Plan one contiguous packed sign-table image from explicit per-layer specs.
    ///
    /// Rejects duplicate layer indices, non-positive or non-128-multiple rotated head dimensions,
    /// seed overflow, and byte-size overflow.
    pub fn new(specs: &[Rht128LayerSpec]) -> Result<Self, Rht128Error> {
        let mut by_layer: BTreeMap<usize, Rht128LayerSpec> = BTreeMap::new();
        for &spec in specs {
            if by_layer.insert(spec.layer_index, spec).is_some() {
                return Err(Rht128Error::DuplicateLayer {
                    layer_index: spec.layer_index,
                });
            }
        }

        let mut layers = BTreeMap::new();
        let mut cursor = 0usize;
        let mut rotated_layers = 0usize;

        for (layer_index, spec) in by_layer {
            let (k_offset, k_bytes) = match spec.k_dim {
                Some(dim) => {
                    validate_head_dim(dim, Some(layer_index), Some(Rht128Role::K))?;
                    let _ = rht128_seed(layer_index, Rht128Role::K)?;
                    let bytes = dim / 8;
                    let offset = cursor;
                    let end = offset
                        .checked_add(bytes)
                        .ok_or(Rht128Error::TableSizeOverflow)?;
                    cursor = align_up_checked(end, RHT128_SLICE_ALIGN)?;
                    (Some(offset), bytes)
                }
                None => (None, 0),
            };
            let (v_offset, v_bytes) = match spec.v_dim {
                Some(dim) => {
                    validate_head_dim(dim, Some(layer_index), Some(Rht128Role::V))?;
                    let _ = rht128_seed(layer_index, Rht128Role::V)?;
                    let bytes = dim / 8;
                    let offset = cursor;
                    let end = offset
                        .checked_add(bytes)
                        .ok_or(Rht128Error::TableSizeOverflow)?;
                    cursor = align_up_checked(end, RHT128_SLICE_ALIGN)?;
                    (Some(offset), bytes)
                }
                None => (None, 0),
            };

            let offsets = Rht128LayerOffsets {
                layer_index,
                k_offset,
                v_offset,
                k_bytes,
                v_bytes,
            };
            if offsets.is_rotated() {
                rotated_layers += 1;
            }
            layers.insert(
                layer_index,
                PlannedLayer {
                    offsets,
                    k_dim: spec.k_dim,
                    v_dim: spec.v_dim,
                },
            );
        }

        // Verify total byte count also fits in u64 for memory admission accounting.
        let _ = u64::try_from(cursor).map_err(|_| Rht128Error::TableSizeOverflow)?;

        Ok(Self {
            layers,
            total_bytes: cursor,
            rotated_layers,
        })
    }

    /// Convenience planner from `(layer_index, Option<GqaBmsKvLayout>, k_dim, v_dim)` tuples using
    /// [`Rht128LayerSpec::from_bms_layout`].
    pub fn from_bms_layers(
        layers: &[(usize, Option<GqaBmsKvLayout>, usize, usize)],
    ) -> Result<Self, Rht128Error> {
        let specs: Vec<Rht128LayerSpec> = layers
            .iter()
            .map(|&(layer_index, layout, k_dim, v_dim)| {
                Rht128LayerSpec::from_bms_layout(layer_index, layout, k_dim, v_dim)
            })
            .collect();
        Self::new(&specs)
    }

    /// Byte alignment guaranteed for every planned slice offset.
    pub const fn slice_align() -> usize {
        RHT128_SLICE_ALIGN
    }

    /// Exact static arena byte count (`0` when no layers are rotated).
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Whether this plan needs zero device bytes (no rotated layers).
    pub const fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }

    /// Named admission component for this arena (`rht128-sign-tables`, exact bytes, zero margin).
    pub fn owner(&self) -> ReserveComponent {
        ReserveComponent {
            name: RHT128_SIGN_TABLES_OWNER.into(),
            bytes: self.total_bytes as u64,
        }
    }

    /// Total layers tracked by this plan (rotated and unrotated).
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Number of layers that carry at least one rotated sign table (K and/or V).
    pub const fn rotated_layer_count(&self) -> usize {
        self.rotated_layers
    }

    /// Planned offsets for `layer_index`, or [`Rht128Error::UnknownLayer`] if absent.
    pub fn layer_offsets(&self, layer_index: usize) -> Result<Rht128LayerOffsets, Rht128Error> {
        self.layers
            .get(&layer_index)
            .map(|entry| entry.offsets)
            .ok_or(Rht128Error::UnknownLayer { layer_index })
    }

    /// Iterate over every tracked layer's planned offsets in ascending `layer_index` order.
    pub fn layers(&self) -> impl Iterator<Item = Rht128LayerOffsets> + '_ {
        self.layers.values().map(|entry| entry.offsets)
    }

    /// Materialize the complete contiguous arena image in host memory.
    ///
    /// Inter-slice and tail alignment padding bytes are strictly zero-filled so the image and its
    /// [`Self::host_bytes_sha256`] digest are 100% deterministic.
    pub fn materialize_host_bytes(&self) -> Vec<u8> {
        if self.total_bytes == 0 {
            return Vec::new();
        }
        let mut bytes = vec![0u8; self.total_bytes];
        for (&layer_index, entry) in &self.layers {
            if let (Some(offset), Some(dim)) = (entry.offsets.k_offset, entry.k_dim) {
                let words = rht128_sign_words(layer_index, Rht128Role::K, dim)
                    .expect("Rht128TablePlan validated layer K seed and dim at construction");
                write_words_le(&mut bytes[offset..offset + entry.offsets.k_bytes], &words);
            }
            if let (Some(offset), Some(dim)) = (entry.offsets.v_offset, entry.v_dim) {
                let words = rht128_sign_words(layer_index, Rht128Role::V, dim)
                    .expect("Rht128TablePlan validated layer V seed and dim at construction");
                write_words_le(&mut bytes[offset..offset + entry.offsets.v_bytes], &words);
            }
        }
        bytes
    }

    /// Deterministic SHA-256 digest of [`Self::materialize_host_bytes`].
    pub fn host_bytes_sha256(&self) -> [u8; 32] {
        let host = self.materialize_host_bytes();
        let digest = Sha256::digest(&host);
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    /// Lowercase hexadecimal SHA-256 digest of [`Self::materialize_host_bytes`].
    pub fn host_bytes_sha256_hex(&self) -> String {
        let digest = self.host_bytes_sha256();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }
}

fn write_words_le(dst: &mut [u8], words: &[u32]) {
    debug_assert_eq!(dst.len(), words.len() * 4);
    for (chunk, &word) in dst.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

/// Ownership and rotation metadata for one global HF decoder layer on a single rank.
///
/// Explicitly distinguishes owned rotated layers, owned unrotated layers, and foreign layers owned
/// by another rank so ownership-split mutations never collide in [`rht128_identity_digest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rht128LayerOwnership {
    /// This rank owns this global layer and rotates at least one role (`k_dim` and/or `v_dim` is
    /// `Some`).
    OwnedRotated {
        /// Rotated key/query head dimension (`None` when K is unrotated, e.g. `i8:i4mr`).
        k_dim: Option<usize>,
        /// Rotated value/output head dimension (`None` when V is unrotated).
        v_dim: Option<usize>,
        /// Number of KV heads owned by this rank on this layer (positive).
        num_kv_heads: usize,
    },
    /// This rank owns this global layer and rotates neither K nor V (e.g., GDN, Conv, SWA, or
    /// unrotated full-GQA).
    OwnedUnrotated,
    /// Another rank owns this global layer (e.g., multi-GPU layer-split).
    Foreign {
        /// Global rank index (`0..world_size`, `!= arena.rank`) of the owning rank.
        owner_rank: usize,
    },
}

impl Rht128LayerOwnership {
    pub const fn is_rotated(self) -> bool {
        matches!(self, Self::OwnedRotated { .. })
    }

    pub const fn is_owned(self) -> bool {
        matches!(self, Self::OwnedRotated { .. } | Self::OwnedUnrotated)
    }
}

/// One global HF layer's ownership descriptor inside [`Rht128ArenaIdentity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rht128LayerIdentity {
    /// Global original HuggingFace model layer index (`0..num_hidden_layers`).
    pub layer_index: usize,
    pub ownership: Rht128LayerOwnership,
}

impl Rht128LayerIdentity {
    pub const fn owned_rotated(
        layer_index: usize,
        k_dim: Option<usize>,
        v_dim: Option<usize>,
        num_kv_heads: usize,
    ) -> Self {
        Self {
            layer_index,
            ownership: Rht128LayerOwnership::OwnedRotated {
                k_dim,
                v_dim,
                num_kv_heads,
            },
        }
    }

    pub const fn owned_unrotated(layer_index: usize) -> Self {
        Self {
            layer_index,
            ownership: Rht128LayerOwnership::OwnedUnrotated,
        }
    }

    pub const fn foreign(layer_index: usize, owner_rank: usize) -> Self {
        Self {
            layer_index,
            ownership: Rht128LayerOwnership::Foreign { owner_rank },
        }
    }

    /// Build an owned layer identity from a layer's [`GqaBmsKvLayout`], matching
    /// [`Rht128LayerSpec::from_bms_layout`].
    pub const fn owned_from_bms_layout(
        layer_index: usize,
        layout: Option<GqaBmsKvLayout>,
        k_dim: usize,
        v_dim: usize,
        num_kv_heads: usize,
    ) -> Self {
        match layout {
            Some(layout) if bms_rotates_k(layout) || bms_rotates_v(layout) => Self {
                layer_index,
                ownership: Rht128LayerOwnership::OwnedRotated {
                    k_dim: if bms_rotates_k(layout) { Some(k_dim) } else { None },
                    v_dim: if bms_rotates_v(layout) { Some(v_dim) } else { None },
                    num_kv_heads,
                },
            },
            _ => Self::owned_unrotated(layer_index),
        }
    }
}

/// Per-rank RHT-128 arena identity metadata used to compute a canonical cross-rank
/// [`rht128_identity_digest`] for [`super::PrefixIdentity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rht128ArenaIdentity {
    pub rank: usize,
    pub world_size: usize,
    pub num_hidden_layers: usize,
    pub rht_layout_version: u32,
    pub layers: Vec<Rht128LayerIdentity>,
    /// Deterministic SHA-256 of this rank's non-empty
    /// [`Rht128TablePlan::materialize_host_bytes`] (`None` when this rank owns zero rotated
    /// layers).
    pub sign_table_sha256: Option<[u8; 32]>,
}

impl Rht128ArenaIdentity {
    /// Construct a validated [`Rht128ArenaIdentity`] bound directly to a planned
    /// [`Rht128TablePlan`].
    ///
    /// Fails closed if `layers` does not cover exact global indices `0..num_hidden_layers`, if
    /// any layer's ownership/role dimensions disagree with `plan`, or if `plan` tracks any layer
    /// outside `0..num_hidden_layers`.
    pub fn from_plan(
        rank: usize,
        world_size: usize,
        num_hidden_layers: usize,
        layers: Vec<Rht128LayerIdentity>,
        plan: &Rht128TablePlan,
    ) -> Result<Self, Rht128Error> {
        if world_size == 0 {
            return Err(Rht128Error::InvalidWorldSize {
                world_size,
                provided: 1,
            });
        }
        if rank >= world_size {
            return Err(Rht128Error::RankOutOfRange { rank, world_size });
        }
        if num_hidden_layers == 0 {
            return Err(Rht128Error::EmptyLayerSet);
        }

        let (ordered_ownership, _) =
            validate_rank_layers(rank, world_size, num_hidden_layers, &layers)?;

        if plan.layer_count() != num_hidden_layers {
            return Err(Rht128Error::InvalidSignTableDigest {
                rank,
                detail: format!(
                    "plan tracks {} layers, expected {num_hidden_layers}",
                    plan.layer_count()
                ),
            });
        }

        let mut canonical_layers = Vec::with_capacity(ordered_ownership.len());
        for (layer_index, ownership) in ordered_ownership.into_iter().enumerate() {
            let entry = plan
                .layers
                .get(&layer_index)
                .ok_or(Rht128Error::UnknownLayer { layer_index })?;
            match ownership {
                Rht128LayerOwnership::OwnedRotated { k_dim, v_dim, .. } => {
                    if entry.k_dim != k_dim || entry.v_dim != v_dim {
                        return Err(Rht128Error::InvalidLayerOwnership {
                            rank,
                            layer_index,
                            detail: format!(
                                "plan dims ({:?}, {:?}) differ from ownership dims ({:?}, {:?})",
                                entry.k_dim, entry.v_dim, k_dim, v_dim
                            ),
                        });
                    }
                }
                Rht128LayerOwnership::OwnedUnrotated | Rht128LayerOwnership::Foreign { .. } => {
                    if entry.k_dim.is_some() || entry.v_dim.is_some() {
                        return Err(Rht128Error::InvalidLayerOwnership {
                            rank,
                            layer_index,
                            detail: format!(
                                "unrotated/foreign layer has rotated plan dims ({:?}, {:?})",
                                entry.k_dim, entry.v_dim
                            ),
                        });
                    }
                }
            }
            canonical_layers.push(Rht128LayerIdentity {
                layer_index,
                ownership,
            });
        }

        let sign_table_sha256 = (!plan.is_empty()).then(|| plan.host_bytes_sha256());
        Ok(Self {
            rank,
            world_size,
            num_hidden_layers,
            rht_layout_version: RHT_LAYOUT_VERSION,
            layers: canonical_layers,
            sign_table_sha256,
        })
    }
}

fn validate_rank_layers(
    rank: usize,
    world_size: usize,
    num_hidden_layers: usize,
    layers: &[Rht128LayerIdentity],
) -> Result<(Vec<Rht128LayerOwnership>, bool), Rht128Error> {
    if num_hidden_layers == 0 {
        return Err(Rht128Error::EmptyLayerSet);
    }

    // Bound allocations strictly by `layers.len()` instead of `num_hidden_layers` so an oversized
    // declared `num_hidden_layers` (e.g. `usize::MAX`) returns `Err` instead of panicking.
    let mut by_layer: BTreeMap<usize, Rht128LayerOwnership> = BTreeMap::new();
    let mut rank_has_rotated = false;

    for &Rht128LayerIdentity {
        layer_index,
        ownership,
    } in layers
    {
        if layer_index >= num_hidden_layers {
            return Err(Rht128Error::LayerOutOfRange {
                rank,
                layer_index,
                num_hidden_layers,
            });
        }
        if by_layer.contains_key(&layer_index) {
            return Err(Rht128Error::DuplicateLayer { layer_index });
        }
        match ownership {
            Rht128LayerOwnership::OwnedRotated {
                k_dim,
                v_dim,
                num_kv_heads,
            } => {
                if k_dim.is_none() && v_dim.is_none() {
                    return Err(Rht128Error::InvalidLayerOwnership {
                        rank,
                        layer_index,
                        detail: "OwnedRotated requires at least one rotated role (k_dim or v_dim)"
                            .into(),
                    });
                }
                if num_kv_heads == 0 {
                    return Err(Rht128Error::InvalidLayerOwnership {
                        rank,
                        layer_index,
                        detail: "OwnedRotated requires num_kv_heads > 0".into(),
                    });
                }
                if let Some(dim) = k_dim {
                    validate_head_dim(dim, Some(layer_index), Some(Rht128Role::K))?;
                    let _ = rht128_seed(layer_index, Rht128Role::K)?;
                }
                if let Some(dim) = v_dim {
                    validate_head_dim(dim, Some(layer_index), Some(Rht128Role::V))?;
                    let _ = rht128_seed(layer_index, Rht128Role::V)?;
                }
                rank_has_rotated = true;
            }
            Rht128LayerOwnership::OwnedUnrotated => {}
            Rht128LayerOwnership::Foreign { owner_rank } => {
                if owner_rank >= world_size {
                    return Err(Rht128Error::InvalidLayerOwnership {
                        rank,
                        layer_index,
                        detail: format!(
                            "Foreign owner_rank {owner_rank} is out of range for world size {world_size}"
                        ),
                    });
                }
                if owner_rank == rank {
                    return Err(Rht128Error::InvalidLayerOwnership {
                        rank,
                        layer_index,
                        detail: format!("rank {rank} cannot claim itself as Foreign"),
                    });
                }
            }
        }
        by_layer.insert(layer_index, ownership);
    }

    if by_layer.len() != num_hidden_layers {
        // Every inserted key is unique and `< num_hidden_layers`, so
        // `by_layer.len() < num_hidden_layers` and the first gap in sorted keys (or
        // `by_layer.len()` when keys are contiguous `0..by_layer.len()`) is the smallest missing
        // global layer index.
        let layer_index = by_layer
            .keys()
            .enumerate()
            .find_map(|(expected, &actual)| (actual != expected).then_some(expected))
            .unwrap_or(by_layer.len());
        return Err(Rht128Error::MissingLayer {
            rank,
            layer_index,
            num_hidden_layers,
        });
    }

    let mut ordered = Vec::with_capacity(by_layer.len());
    for (expected_index, (layer_index, ownership)) in by_layer.into_iter().enumerate() {
        debug_assert_eq!(layer_index, expected_index);
        ordered.push(ownership);
    }

    Ok((ordered, rank_has_rotated))
}

/// Compute the canonical cross-rank SHA-256 identity digest over all loaded RHT-128 sign arenas.
///
/// Validation is fail-closed and runs unconditionally (including for unrotated worlds):
/// - `arenas` must be non-empty and form the exact contiguous rank set `0..world_size` with
///   uniform `world_size`, `num_hidden_layers` (`> 0`), and `rht_layout_version` (`> 0`).
/// - Every rank must cover the exact contiguous global layer set `0..num_hidden_layers` with no
///   duplicates, valid rotated head dimensions / `num_kv_heads > 0`, and valid `Foreign` owner
///   ranks (`< world_size`, `!= rank`).
/// - Cross-rank ownership must be consistent for every global layer `l`: at least one rank owns
///   `l`, co-owning ranks agree on rotated roles & head dimensions, and any `Foreign { owner_rank }`
///   claim must name the unique owning rank of `l`.
/// - Each rank's `sign_table_sha256` must be `Some(non_empty_sha)` iff that rank owns at least one
///   rotated layer, and `None` otherwise.
///
/// Returns `Ok(None)` **only** when the complete validated world/layer set has zero rotated layers
/// across all ranks (and every rank has `sign_table_sha256 == None`). Otherwise returns
/// `Ok(Some(sha256))` over an injective canonical transcript ordered by ascending `rank` and
/// ascending global `layer_index`.
pub fn rht128_identity_digest(
    arenas: &[Rht128ArenaIdentity],
) -> Result<Option<[u8; 32]>, Rht128Error> {
    let Some(first) = arenas.first() else {
        return Err(Rht128Error::EmptyWorld);
    };
    let world_size = first.world_size;
    let num_hidden_layers = first.num_hidden_layers;
    let rht_layout_version = first.rht_layout_version;

    if world_size == 0 || arenas.len() != world_size {
        return Err(Rht128Error::InvalidWorldSize {
            world_size,
            provided: arenas.len(),
        });
    }
    if num_hidden_layers == 0 {
        return Err(Rht128Error::EmptyLayerSet);
    }
    if rht_layout_version == 0 {
        return Err(Rht128Error::InvalidLayoutVersion {
            version: rht_layout_version,
        });
    }

    let mut ordered_arenas: Vec<Option<&Rht128ArenaIdentity>> = vec![None; arenas.len()];
    for arena in arenas {
        if arena.world_size != world_size {
            return Err(Rht128Error::InconsistentWorldMetadata {
                detail: format!(
                    "rank {} reports world_size {}, expected {world_size}",
                    arena.rank, arena.world_size
                ),
            });
        }
        if arena.num_hidden_layers != num_hidden_layers {
            return Err(Rht128Error::InconsistentWorldMetadata {
                detail: format!(
                    "rank {} reports num_hidden_layers {}, expected {num_hidden_layers}",
                    arena.rank, arena.num_hidden_layers
                ),
            });
        }
        if arena.rht_layout_version != rht_layout_version {
            return Err(Rht128Error::InconsistentWorldMetadata {
                detail: format!(
                    "rank {} reports rht_layout_version {}, expected {rht_layout_version}",
                    arena.rank, arena.rht_layout_version
                ),
            });
        }
        if arena.rank >= world_size {
            return Err(Rht128Error::RankOutOfRange {
                rank: arena.rank,
                world_size,
            });
        }
        if ordered_arenas[arena.rank].is_some() {
            return Err(Rht128Error::DuplicateRank { rank: arena.rank });
        }
        ordered_arenas[arena.rank] = Some(arena);
    }
    let ordered_arenas: Vec<&Rht128ArenaIdentity> = ordered_arenas
        .into_iter()
        .map(|slot| slot.expect("contiguous ranks 0..world_size verified above"))
        .collect();

    let mut rank_layers: Vec<Vec<Rht128LayerOwnership>> = Vec::with_capacity(ordered_arenas.len());
    let mut any_rotated = false;

    for (rank, &arena) in ordered_arenas.iter().enumerate() {
        let (ordered, rank_has_rotated) =
            validate_rank_layers(rank, world_size, num_hidden_layers, &arena.layers)?;
        if rank_has_rotated {
            match arena.sign_table_sha256 {
                None => {
                    return Err(Rht128Error::InvalidSignTableDigest {
                        rank,
                        detail: "rotated rank is missing sign_table_sha256".into(),
                    });
                }
                Some(digest) if digest == EMPTY_BYTES_SHA256 => {
                    return Err(Rht128Error::InvalidSignTableDigest {
                        rank,
                        detail: "rotated rank cannot carry the empty-input SHA-256 digest".into(),
                    });
                }
                Some(_) => {}
            }
            any_rotated = true;
        } else if arena.sign_table_sha256.is_some() {
            return Err(Rht128Error::InvalidSignTableDigest {
                rank,
                detail: "unrotated rank must not carry a sign_table_sha256 digest".into(),
            });
        }
        rank_layers.push(ordered);
    }

    // Cross-rank ownership consistency check for every global layer 0..num_hidden_layers.
    for layer_index in 0..num_hidden_layers {
        let mut owners: Vec<(usize, Option<(Option<usize>, Option<usize>)>)> = Vec::new();
        let mut foreign_claims: Vec<(usize, usize)> = Vec::new();

        for (rank, layers) in rank_layers.iter().enumerate() {
            match layers[layer_index] {
                Rht128LayerOwnership::OwnedRotated { k_dim, v_dim, .. } => {
                    owners.push((rank, Some((k_dim, v_dim))));
                }
                Rht128LayerOwnership::OwnedUnrotated => {
                    owners.push((rank, None));
                }
                Rht128LayerOwnership::Foreign { owner_rank } => {
                    foreign_claims.push((rank, owner_rank));
                }
            }
        }

        if owners.is_empty() {
            return Err(Rht128Error::InconsistentLayerOwnership {
                layer_index,
                detail: "no rank owns this global layer".into(),
            });
        }

        let first_rotation = owners[0].1;
        for &(rank, rotation) in &owners[1..] {
            if rotation != first_rotation {
                return Err(Rht128Error::InconsistentLayerOwnership {
                    layer_index,
                    detail: format!(
                        "co-owning ranks {} and {rank} disagree on rotation spec ({first_rotation:?} vs {rotation:?})",
                        owners[0].0
                    ),
                });
            }
        }

        for &(claiming_rank, claimed_owner_rank) in &foreign_claims {
            if owners.len() != 1 || owners[0].0 != claimed_owner_rank {
                return Err(Rht128Error::InconsistentLayerOwnership {
                    layer_index,
                    detail: format!(
                        "rank {claiming_rank} claims Foreign owner_rank {claimed_owner_rank}, but actual owning rank(s) are {:?}",
                        owners.iter().map(|&(r, _)| r).collect::<Vec<_>>()
                    ),
                });
            }
        }
    }

    if !any_rotated {
        return Ok(None);
    }

    let mut hasher = Sha256::new();
    hasher.update(RHT128_IDENTITY_DOMAIN);
    hasher.update(rht_layout_version.to_le_bytes());
    hasher.update((world_size as u64).to_le_bytes());
    hasher.update((num_hidden_layers as u64).to_le_bytes());

    for (rank, (&arena, layers)) in ordered_arenas.iter().zip(rank_layers.iter()).enumerate() {
        hasher.update((rank as u64).to_le_bytes());
        match arena.sign_table_sha256 {
            None => hasher.update([0u8]),
            Some(digest) => {
                hasher.update([1u8]);
                hasher.update(digest);
            }
        }
        for (layer_index, &ownership) in layers.iter().enumerate() {
            hasher.update((layer_index as u64).to_le_bytes());
            match ownership {
                Rht128LayerOwnership::OwnedRotated {
                    k_dim,
                    v_dim,
                    num_kv_heads,
                } => {
                    hasher.update([1u8]);
                    hasher.update((num_kv_heads as u64).to_le_bytes());
                    hasher.update([Rht128Role::K as u8]);
                    match k_dim {
                        None => hasher.update([0u8]),
                        Some(dim) => {
                            hasher.update([1u8]);
                            hasher.update((dim as u64).to_le_bytes());
                        }
                    }
                    hasher.update([Rht128Role::V as u8]);
                    match v_dim {
                        None => hasher.update([0u8]),
                        Some(dim) => {
                            hasher.update([1u8]);
                            hasher.update((dim as u64).to_le_bytes());
                        }
                    }
                }
                Rht128LayerOwnership::OwnedUnrotated => {
                    hasher.update([2u8]);
                }
                Rht128LayerOwnership::Foreign { owner_rank } => {
                    hasher.update([3u8]);
                    hasher.update((owner_rank as u64).to_le_bytes());
                }
            }
        }
    }

    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(Some(out))
}

#[cfg(test)]
#[path = "rht128_tests.rs"]
mod tests;
