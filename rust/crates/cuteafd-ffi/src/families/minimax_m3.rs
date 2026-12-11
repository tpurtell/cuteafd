//! Checked pointer contracts for the vendor MiniMax MSA index and paged GQA.
use crate::shared::projected_buffers::validate_buffers;
use crate::{
    programs::{Program, ProgramSpec, Programs, Scalar},
    CuteafdDeviceBuffer as Buffer,
};
use std::ffi::c_void;
use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, GqaPlaneIntKvLayout, KV_BMS_PAGE_VERSION};
pub mod producers;
pub mod forward;
pub mod wire;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryValidator { Producer, Forward, Wire, Seal }

/// Producer stems are family-owned; unrecognized MiniMax entries retain the
/// strict MSA validator rather than being accepted by a prefix alone.
pub(crate) fn entry_validator(name: &str) -> Option<EntryValidator> {
    if producers::Kind::ALL.into_iter().chain(producers::Kind::HEADS)
        .any(|kind| kind.name() == name) {
        Some(EntryValidator::Producer)
    } else if forward::Kind::from_export_name(name).is_some() {
        Some(EntryValidator::Forward)
    } else if name == wire::NAME {
        Some(EntryValidator::Wire)
    } else if bms_seal_layout(name).is_some() {
        Some(EntryValidator::Seal)
    } else { None }
}

/// The BMS layout of a seal export name (`minimax[_h2]_bms_seal[_from]{suffix}`) and whether
/// it seals from launch rows. Rotated BMS (`i4mr`, `i8:i4mr`) reuses unrotated sealers, so
/// rotated sealer stems are never valid exports.
fn bms_seal_layout(name: &str) -> Option<(GqaBmsKvLayout, bool)> {
    let (base, layout) = KvLayout::split_export_name(name);
    let rows = match base {
        "minimax_bms_seal" | "minimax_h2_bms_seal" => false,
        "minimax_bms_seal_from" | "minimax_h2_bms_seal_from" => true,
        _ => return None,
    };
    layout.bms().filter(|bms| !bms.rotated()).map(|layout| (layout, rows))
}

/// A seal export's ABI: the shared GQA seal ABI ([`cuteafd_core::bms_seal_entry_matches`]:
/// operands, scalars and mode by name and type) over a one-plane 128-dim page of its own
/// format (`v_dim` 0), read inside the `[K | V]` (`[V]`) staging rows. Its page and staging
/// geometry is checked against the family's storage when bound.
fn validate_seal_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let (_layout, rows) = bms_seal_layout(&spec.name).ok_or_else(|| invalid("unknown BMS seal program"))?;
    let (pointers, _, mode) = cuteafd_core::bms_seal_abi(rows);
    let plane = GqaBmsKvLayout::I4m;
    let g = &spec.geometry;
    let one_plane = g["kv_format"] == plane.label() && g["k_dim"] == KV_HEAD_DIM && g["v_dim"] == 0 && g["mode"] == mode;
    if !one_plane || spec.scalar_kinds != cuteafd_core::bms_seal_scalar_kinds(rows) || !spec.scratch.is_empty()
        || spec.pointers.iter().map(String::as_str).ne(pointers.iter().copied())
        || !cuteafd_core::bms_seal_entry_matches(rows, entry) {
        return Err(invalid("BMS seal geometry, pointer or scalar contract"));
    }
    Ok(())
}

impl EntryValidator {
    pub(crate) fn validate(self, spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
        match self {
            Self::Producer => producers::validate_producer_entry(spec, entry).map(|_| ()),
            Self::Forward => forward::validate_entry(spec, entry).map(|_| ()),
            Self::Wire => wire::validate_entry(spec, entry).map(|_| ()),
            Self::Seal => validate_seal_entry(spec, entry),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("invalid MiniMax MSA program: {0}")]
pub struct MsaError(String);
type Result<T> = std::result::Result<T, MsaError>;
fn invalid(message: impl Into<String>) -> MsaError {
    MsaError(message.into())
}

/// The frozen native MiniMax record ABIs: page-scoped FP8 codes/descales,
/// contiguous BF16/integer rows in independent K/V planes, or Design B BMS pages
/// (RFC #402: K1 plane records followed by each plane's `sealkv_i4` block headers;
/// the `i8` K plane of `i8:i4m` has none). Program selection and the memory ledger
/// both use this layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvLayout { Fp8, Bf16, Integer(GqaPlaneIntKvLayout), Bms(GqaBmsKvLayout) }

/// Components a 128-point RHT (`i4mr`, `i8:i4mr`) rotates must split into whole blocks.
pub const RHT_BLOCK: usize = 128;

/// The seal program's family prefix: whole layers (4 KV heads) or a TP2 heads rank (2).
pub const fn bms_seal_prefix(heads: bool) -> &'static str { if heads { "minimax_h2" } else { "minimax" } }

/// The two seal exports of one rank geometry, from staging and from launch rows
/// (`{prefix}_bms_seal{suffix}`, `{prefix}_bms_seal_from{suffix}`: the daemon's `seal_names`).
/// Rotated layouts reuse their unrotated base sealer cubins (`i4mr -> i4m`; RFC #493 §2.3).
pub fn bms_seal_exports(heads: bool, layout: GqaBmsKvLayout) -> [String; 2] {
    let (prefix, suffix) = (bms_seal_prefix(heads), layout.unrotated_sealer_base().program_suffix());
    [format!("{prefix}_bms_seal{suffix}"), format!("{prefix}_bms_seal_from{suffix}")]
}

impl KvLayout {
    pub const fn format(self) -> cuteafd_core::GqaKvFormat {
        use cuteafd_core::{GqaKvFormat, KvPrecision::{Bf16, Fp8, I4, I4m, I4mr, I8}};
        match self {
            Self::Fp8 => GqaKvFormat::uniform(Fp8),
            Self::Bf16 => GqaKvFormat::uniform(Bf16),
            Self::Integer(GqaPlaneIntKvLayout::I8) => GqaKvFormat::uniform(I8),
            Self::Integer(GqaPlaneIntKvLayout::I8I4) => GqaKvFormat { k: I8, v: I4 },
            Self::Integer(GqaPlaneIntKvLayout::I4) => GqaKvFormat::uniform(I4),
            Self::Bms(GqaBmsKvLayout::I8I4m) => GqaKvFormat { k: I8, v: I4m },
            Self::Bms(GqaBmsKvLayout::I4m) => GqaKvFormat::uniform(I4m),
            Self::Bms(GqaBmsKvLayout::I8I4mr) => GqaKvFormat { k: I8, v: I4mr },
            Self::Bms(GqaBmsKvLayout::I4mr) => GqaKvFormat::uniform(I4mr),
        }
    }

    /// The build serves this record publicly. Unrotated BMS pages (`i4m`, `i8:i4m`) and Wave 2
    /// rotated `i4mr` are gated where the daemon reads its program manifest; rotated `i8:i4mr`
    /// stays refused fail-closed (`NeedsBmsRollout`).
    pub fn require_serving(self) -> anyhow::Result<()> {
        if let Some(bms) = self.bms() {
            if !bms.rotated() || bms == GqaBmsKvLayout::I4mr { return Ok(()); }
            return Err(cuteafd_core::KvFormatError::NeedsBmsRollout {
                cache: "MiniMax GQA",
                choice: bms.label().into(),
            }.into());
        }
        cuteafd_core::require_p3d_kv_serving("minimax_m3", &cuteafd_core::KvFormatSet {
            gqa: Some(self.format()), ..Default::default()
        }, None)?;
        Ok(())
    }

    pub fn resolve(format: cuteafd_core::GqaKvFormat) -> std::result::Result<Self, cuteafd_core::KvFormatError> {
        use cuteafd_core::KvPrecision::{Bf16, Fp8, I4, I4m, I4mr, I8};
        match (format.k, format.v) {
            (Fp8, Fp8) => Ok(Self::Fp8),
            (Bf16, Bf16) => Ok(Self::Bf16),
            (I8, I8) => Ok(Self::Integer(GqaPlaneIntKvLayout::I8)),
            (I8, I4) => Ok(Self::Integer(GqaPlaneIntKvLayout::I8I4)),
            (I4, I4) => Ok(Self::Integer(GqaPlaneIntKvLayout::I4)),
            (I8, I4m) => Self::bms_for_dims(GqaBmsKvLayout::I8I4m, KV_HEAD_DIM),
            (I4m, I4m) => Self::bms_for_dims(GqaBmsKvLayout::I4m, KV_HEAD_DIM),
            (I8, I4mr) => Self::bms_for_dims(GqaBmsKvLayout::I8I4mr, KV_HEAD_DIM),
            (I4mr, I4mr) => Self::bms_for_dims(GqaBmsKvLayout::I4mr, KV_HEAD_DIM),
            _ => Err(cuteafd_core::KvFormatError::Unsupported { cache: "MiniMax GQA", choice: format.to_string(),
                supported: "fp8, bf16, i8, i8:i4, i4, i8:i4m, i4m, i8:i4mr, i4mr" }),
        }
    }

    /// A BMS layout over heads of `head_dim` K and V dims: the RHT-128 values (`i4mr`,
    /// `i8:i4mr`) need every rotated component to split into whole 128-point blocks.
    pub fn bms_for_dims(layout: GqaBmsKvLayout, head_dim: usize)
        -> std::result::Result<Self, cuteafd_core::KvFormatError> {
        if layout.rotated() && (head_dim == 0 || head_dim % RHT_BLOCK != 0) {
            return Err(cuteafd_core::KvFormatError::Unsupported { cache: "MiniMax GQA (RHT-128 needs head dims divisible by 128)",
                choice: layout.label().into(), supported: "fp8, bf16, i8, i8:i4, i4, i8:i4m, i4m" });
        }
        Ok(Self::Bms(layout))
    }

    /// The BMS choice of a BMS page layout.
    pub const fn bms(self) -> Option<GqaBmsKvLayout> {
        match self { Self::Bms(layout) => Some(layout), _ => None }
    }

    /// K and V BMS pages of `heads` heads ([`BmsPageLayout::gqa_planes`]); `None` for K1 records.
    pub const fn bms_pages(self, heads: usize) -> Option<[BmsPageLayout; 2]> {
        match self { Self::Bms(layout) => Some(BmsPageLayout::gqa_planes(layout, heads, KV_HEAD_DIM, KV_PAGE_ROWS)),
            _ => None }
    }

    pub(crate) fn split_export_name(name: &str) -> (&str, Self) {
        if let Some(base) = name.strip_suffix("_kv_bf16") {
            return (base, Self::Bf16);
        }
        for layout in GqaPlaneIntKvLayout::ALL {
            if let Some(base) = name.strip_suffix(layout.program_suffix()) {
                return (base, Self::Integer(layout));
            }
        }
        for layout in GqaBmsKvLayout::ALL {
            if let Some(base) = name.strip_suffix(layout.program_suffix()) {
                return (base, Self::Bms(layout));
            }
        }
        (name, Self::Fp8)
    }

    /// Exact candidate target programs. The FP8 serving inventory must not
    /// include these merely because it shares a manifest with K3 worklists.
    pub fn integer_export(name: &str) -> bool {
        matches!(Self::record_export(name), Some(Self::Integer(_)))
    }

    /// Identify only actual record-dependent writer/reader stems (and the BMS page
    /// seals); the independent index and all other operators have no target record ABI.
    pub fn record_export(name: &str) -> Option<Self> {
        let (stem, wide) = name.strip_suffix("_m128").map_or((name, false), |stem| (stem, true));
        let (base, record) = Self::split_export_name(stem);
        if wide && record.bms().is_some_and(GqaBmsKvLayout::rotated) {
            return None;
        }
        let seal = !wide && bms_seal_layout(stem).is_some();
        (seal || matches!((base, wide),
            ("minimax_kv_pack" | "minimax_kv_pack_h2" |
             "minimax_attention_extend" | "minimax_attention_extend_h32", false)
            | ("minimax_attention_decode" | "minimax_attention_decode_h32", _))).then_some(record)
    }

    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Fp8 => "", Self::Bf16 => "_kv_bf16", Self::Integer(layout) => layout.program_suffix(),
            Self::Bms(layout) => layout.program_suffix(),
        }
    }

    /// One token's K and V plane records (a BMS page's K1 token records, headers excluded).
    pub fn plane_bytes(self, heads: usize) -> [usize; 2] {
        match self {
            Self::Fp8 => [kv_plane_record_bytes(heads); 2],
            Self::Bf16 => [heads * KV_HEAD_DIM * 2; 2],
            Self::Integer(layout) => [layout.k_plane(heads, KV_HEAD_DIM).record_bytes,
                layout.v_plane(heads, KV_HEAD_DIM).record_bytes],
            Self::Bms(layout) => {
                let planes = layout.token_planes();
                [planes.k_plane(heads, KV_HEAD_DIM).record_bytes, planes.v_plane(heads, KV_HEAD_DIM).record_bytes]
            }
        }
    }

    /// Bytes of one 64-row K and V page: the rows' records, plus a BMS plane's block headers.
    pub fn page_bytes(self, heads: usize) -> [usize; 2] {
        match self.bms_pages(heads) {
            Some(pages) => pages.map(BmsPageLayout::stride),
            None => self.plane_bytes(heads).map(|bytes| KV_PAGE_ROWS * bytes),
        }
    }

    pub const fn records(self, heads: usize) -> cuteafd_core::KvRecords {
        match self {
            Self::Fp8 => cuteafd_core::KvRecords::gqa_page_planes(KV_LAYOUT, heads, KV_HEAD_DIM),
            Self::Bf16 => cuteafd_core::KvRecords::gqa_planes(cuteafd_core::GqaPlaneKvLayout::Bf16, heads, KV_HEAD_DIM),
            Self::Integer(layout) => cuteafd_core::KvRecords::gqa_int_planes(layout, heads, KV_HEAD_DIM),
            Self::Bms(layout) => cuteafd_core::KvRecords::GqaBmsPlanes { layout, kv_heads: heads, head_dim: KV_HEAD_DIM },
        }
    }

    fn cache_dtype(self) -> &'static str {
        if self == Self::Bf16 { "bfloat16" } else { "uint8" }
    }

    fn plane_shapes(self, pages: &str, heads: usize) -> [String; 2] {
        if self == Self::Bf16 {
            let shape = format!("[{pages},64,{heads},{KV_HEAD_DIM}]");
            return [shape.clone(), shape];
        }
        if self.bms().is_some() {
            return self.page_bytes(heads).map(|stride| format!("[{pages},{stride}] BMS pages"));
        }
        self.plane_bytes(heads).map(|bytes| format!("[{pages},64,{bytes}]{}",
            if self == Self::Fp8 { " scaled E4M3 records" } else { "" }))
    }

    fn matches_geometry(self, g: &serde_json::Value, heads: usize) -> bool {
        let [k, v] = self.plane_bytes(heads);
        g["record_bytes"] == k && match self {
            Self::Fp8 => (g["kv_format"].is_null() || g["kv_format"] == "fp8")
                && (g["value_record_bytes"].is_null() || g["value_record_bytes"] == v)
                && g["scale_offset"] == kv_scale_offset(heads) && g["scale_stride"] == kv_scale_stride(heads),
            Self::Bf16 => g["kv_format"] == "bf16" && g["value_record_bytes"] == v
                && g["scale_offset"].is_null() && g["scale_stride"].is_null(),
            Self::Integer(layout) => g["kv_format"] == layout.label() && g["value_record_bytes"] == v
                && g["scale_offset"].is_null() && g["scale_stride"].is_null(),
            Self::Bms(layout) => {
                if layout == GqaBmsKvLayout::I8I4mr {
                    return false;
                }
                let [key, value] = BmsPageLayout::gqa_planes(layout, heads, KV_HEAD_DIM, KV_PAGE_ROWS);
                let base_ok = g["kv_format"] == layout.label() && g["value_record_bytes"] == v
                    && g["bms_version"] == KV_BMS_PAGE_VERSION
                    && g["key_header_bytes"] == key.header && g["value_header_bytes"] == value.header
                    && g["scale_offset"].is_null() && g["scale_stride"].is_null();
                if layout == GqaBmsKvLayout::I4mr {
                    base_ok
                        && g["base_layout"] == layout.unrotated_sealer_base().label()
                        && g["rht_layout_version"] == cuteafd_core::RHT_LAYOUT_VERSION
                        && g["rht_block"] == RHT_BLOCK
                        && g.get("live_rows").is_none_or(|live| live == false)
                } else {
                    base_ok
                        && g.get("rht_layout_version").is_none()
                        && g.get("base_layout").is_none()
                        && g.get("rht_block").is_none()
                }
            }
        }
    }

    /// BF16 channels one token of one layer stages while its page is open (BMS only).
    pub fn bms_channels(self, heads: usize) -> Option<usize> {
        self.bms().map(|layout| layout.channels(heads, KV_HEAD_DIM, KV_HEAD_DIM))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    IndexDecode,
    IndexPrefill,
    AttentionDecode,
    AttentionExtend,
}
impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::IndexDecode => "minimax_index_decode",
            Self::IndexPrefill => "minimax_index_prefill",
            Self::AttentionDecode => "minimax_attention_decode",
            Self::AttentionExtend => "minimax_attention_extend",
        }
    }
    pub fn heads_name(self) -> &'static str {
        match self {
            Self::IndexDecode => "minimax_index_decode_h2",
            Self::IndexPrefill => "minimax_index_prefill_h2",
            Self::AttentionDecode => "minimax_attention_decode_h32",
            Self::AttentionExtend => "minimax_attention_extend_h32",
        }
    }
    pub fn name_for_rows(self, decode_rows: u32) -> &'static str {
        if decode_rows > 64 {
            match self {
                Self::IndexDecode => "minimax_index_decode_m128",
                Self::AttentionDecode => "minimax_attention_decode_m128",
                _ => self.name(),
            }
        } else {
            self.name()
        }
    }
    pub fn heads_name_for_rows(self, decode_rows: u32) -> &'static str {
        if decode_rows > 64 {
            match self {
                Self::IndexDecode => "minimax_index_decode_h2_m128",
                Self::AttentionDecode => "minimax_attention_decode_h32_m128",
                _ => self.heads_name(),
            }
        } else {
            self.heads_name()
        }
    }
    pub fn export_name(self, heads: bool, decode_rows: u32, layout: KvLayout) -> String {
        let base = if heads { self.heads_name() } else { self.name() };
        let wide = decode_rows > 64 && matches!(self, Self::IndexDecode | Self::AttentionDecode);
        format!("{base}{}{}", if self.index() { "" } else { layout.suffix() },
            if wide { "_m128" } else { "" })
    }

    fn mode(self) -> &'static str {
        match self {
            Self::IndexDecode | Self::AttentionDecode => "decode",
            Self::IndexPrefill => "prefill",
            Self::AttentionExtend => "extend",
        }
    }
    fn index(self) -> bool {
        matches!(self, Self::IndexDecode | Self::IndexPrefill)
    }
    fn scalars(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::IndexDecode => &[
                ("rows", "int32"),
                ("table_width", "int32"),
                ("table_stride", "int32"),
                ("pool_pages", "int64"),
            ],
            Self::IndexPrefill => &[("rows", "int32"), ("k_rows", "int32")],
            _ => &[
                ("rows", "int32"),
                ("batch", "int32"),
                ("table_stride", "int32"),
                ("pool_pages", "int64"),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Operand {
    name: &'static str,
    dtype: &'static str,
    shape: String,
    role: &'static str,
    align: usize,
}
fn operand(
    name: &'static str,
    dtype: &'static str,
    shape: impl Into<String>,
    role: &'static str,
) -> Operand {
    Operand {
        name,
        dtype,
        shape: shape.into(),
        role,
        align: if dtype == "int32" { 4 } else { 16 },
    }
}

/// Capacities and scratch are checked against the pinned fork's exact layout,
/// not trusted just because the manifest and native table agree with each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub mode: Mode,
    pub rows: u32,
    pub extent: u32,
    pub scratch: u64,
    kv_heads: u32,
    pub kv_layout: KvLayout,
}
impl Layout {
    pub fn new(mode: Mode, rows: u32, extent: u32) -> Result<Self> {
        Self::with_heads(mode, rows, extent, 4)
    }
    /// A rank-local 32Q/2KV ABI, never a strided slice of a whole-owner operand.
    pub fn for_heads(mode: Mode, rows: u32, extent: u32) -> Result<Self> {
        Self::with_heads(mode, rows, extent, 2)
    }
    pub fn kv_heads(self) -> u32 { self.kv_heads }
    pub fn query_heads(self) -> u32 { 16 * self.kv_heads }
    pub fn name(self) -> String {
        self.mode.export_name(self.kv_heads == 2, self.rows, self.kv_layout)
    }
    fn with_heads(mode: Mode, rows: u32, extent: u32, kv_heads: u32) -> Result<Self> {
        if rows == 0 || extent == 0 || rows > i32::MAX as u32 || extent > i32::MAX as u32 {
            return Err(invalid("positive signed-int32 capacities required"));
        }
        let (r, e, h) = (u64::from(rows), u64::from(extent), u64::from(kv_heads));
        let sizes = if mode.index() {
            let blocks = e.div_ceil(2);
            if h * r * blocks >= 1 << 31 {
                return Err(invalid("index score signed indexing extent"));
            }
            vec![
                h * r * 4,
                h * r * blocks * 4,
                if mode == Mode::IndexDecode {
                    h * r * e * 4
                } else {
                    0
                },
                h * r * 4,
                h * r * 4,
                h * r * 16 * 4,
                h * r * 16 * 4,
                (r + 1) * 2 * 4,
                256,
            ]
        } else {
            let work = if mode == Mode::AttentionDecode {
                r
            } else {
                r.div_ceil(8) + e
            };
            let union = if mode == Mode::AttentionExtend {
                work * h * 128 * 4
            } else {
                0
            };
            vec![
                work * 4,
                work * 4,
                work.max(e + 1) * 4,
                work * 4,
                union,
                union,
                if mode == Mode::AttentionExtend {
                    work * h * 4
                } else {
                    0
                },
            ]
        };
        let scratch = sizes
            .into_iter()
            .try_fold(0u64, |sum, n| {
                n.checked_add(255)
                    .map(|n| n / 256 * 256)
                    .and_then(|n| sum.checked_add(n))
            })
            .ok_or_else(|| invalid("scratch overflow"))?;
        if scratch > isize::MAX as u64 {
            return Err(invalid("scratch exceeds addressable bytes"));
        }
        Ok(Self {
            mode,
            rows,
            extent,
            scratch,
            kv_heads,
            kv_layout: KvLayout::Fp8,
        })
    }
    fn operands(self) -> Vec<Operand> {
        let h = self.kv_heads;
        let q = self.query_heads();
        let mut out = if self.mode.index() {
            let mut out = vec![
                operand("q_fp8", "float8_e4m3fn", format!("[rows,{h},128]"), "in"),
                operand("q_scale", "float32", format!("[rows,{h}]"), "in"),
            ];
            if self.mode == Mode::IndexDecode {
                out.extend([
                    operand("index_k_cache", "uint8", "[pool_pages,8448]", "in"),
                    operand("page_table", "int32", "[rows,table_stride]", "in"),
                    operand("cache_lengths", "int32", "[rows]", "in"),
                ]);
            } else {
                out.extend([
                    operand("k_fp8", "float8_e4m3fn", "[ceil(k_rows/256)*256,128]", "in"),
                    operand("k_scale", "float32", "[ceil(k_rows/256)*256]", "in"),
                    operand(
                        "k_start",
                        "int32",
                        "[rows] request base, multiple of 128",
                        "in",
                    ),
                    operand("k_end", "int32", "[rows] exclusive causal end", "in"),
                ]);
            }
            out.push(operand(
                "q2k_indices",
                "int32",
                format!("[{h},{},16]", self.rows),
                "out",
            ));
            out
        } else {
            let [k, v] = self.kv_layout.plane_shapes("pool_pages", h as usize);
            vec![
                operand("query", "bfloat16", format!("[rows,{q},128]"), "in"),
                operand(
                    "key_cache",
                    self.kv_layout.cache_dtype(),
                    k,
                    "in",
                ),
                operand(
                    "value_cache",
                    self.kv_layout.cache_dtype(),
                    v,
                    "in",
                ),
                operand("page_table", "int32", "[batch,table_stride]", "in"),
                operand(
                    "cache_lengths",
                    "int32",
                    "[batch] including appended queries",
                    "in",
                ),
                operand(
                    "cu_seqlens_q",
                    "int32",
                    "[batch+1] packed query offsets; decode arange",
                    "in",
                ),
                operand(
                    "q2k_indices",
                    "int32",
                    format!("[{h},{},16]", self.rows),
                    "in",
                ),
                operand("output", "bfloat16", format!("[rows,{q},128]"), "out"),
                operand("lse", "float32", format!("[rows,{q}] base-2"), "out"),
            ]
        };
        out.push(operand(
            "scratch",
            "uint8",
            format!("[{}]", self.scratch),
            "scratch",
        ));
        if !self.mode.index() && self.kv_layout == KvLayout::Bms(GqaBmsKvLayout::I4mr) {
            out.push(operand("k_signs", "int32", "[4]", "in"));
            out.push(operand("v_signs", "int32", "[4]", "in"));
        }
        out
    }
    pub fn from_spec(spec: &ProgramSpec) -> Result<Self> {
        let (base_name, wide_decode) = match spec.name.strip_suffix("_m128") {
            Some(base) => (base, true),
            None => (spec.name.as_str(), false),
        };
        let (base_name, kv_layout) = KvLayout::split_export_name(base_name);
        let mode = [
            Mode::IndexDecode,
            Mode::IndexPrefill,
            Mode::AttentionDecode,
            Mode::AttentionExtend,
        ]
        .into_iter()
        .find(|mode| {
            (!wide_decode || matches!(mode, Mode::IndexDecode | Mode::AttentionDecode))
                && (base_name == mode.name() || base_name == mode.heads_name())
        })
        .ok_or_else(|| invalid("unknown program name"))?;
        if mode.index() && kv_layout != KvLayout::Fp8 {
            return Err(invalid("index cache format is fixed independently of target KV"));
        }
        if wide_decode && kv_layout.bms().is_some_and(GqaBmsKvLayout::rotated) {
            return Err(invalid("rotated BMS attention does not support wide _m128 decode"));
        }
        let g = &spec.geometry;
        let field = |name: &str| {
            g[name]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| invalid(format!("geometry.{name}")))
        };
        let kv_heads = if base_name == mode.heads_name() { 2 } else { 4 };
        let max_rows = field("max_rows")?;
        if wide_decode && max_rows != 128 {
            return Err(invalid("wide _m128 decode program must have max_rows=128"));
        }
        let mut layout = Self::with_heads(
            mode,
            max_rows,
            field(if mode.index() {
                "max_pages"
            } else {
                "max_batch"
            })?,
            kv_heads,
        )?;
        layout.kv_layout = kv_layout;
        let fixed: &[(&str, u32)] = if mode.index() {
            &[
                ("heads", kv_heads),
                ("head_dim", 128),
                ("block_tokens", 128),
                ("topk", 16),
            ]
        } else {
            &[
                ("page_rows", 64),
                ("query_heads", 16 * kv_heads),
                ("kv_heads", kv_heads),
                ("head_dim", 128),
                ("block_tokens", 128),
                ("topk", 16),
            ]
        };
        let rht_attention_ok = if !mode.index() && kv_layout == KvLayout::Bms(GqaBmsKvLayout::I4mr) {
            g["q_rotation_fused"] == true && g["inverse_fused"] == true
        } else {
            g.get("q_rotation_fused").is_none() && g.get("inverse_fused").is_none()
        };
        if fixed.iter().any(|&(key, n)| field(key).ok() != Some(n))
            || g["mode"] != mode.mode()
            || !rht_attention_ok
            || (!mode.index() && (g["softmax_scale"].as_f64() != Some(0.08838834764831845)
                || !kv_layout.matches_geometry(g, kv_heads as usize)))
            || spec.capacity_rows != layout.rows
            || spec.scratch.len() != 1
            || spec.scratch.get("scratch") != Some(&layout.scratch)
            || spec
                .pointers
                .iter()
                .map(String::as_str)
                .ne(layout.operands().iter().map(|o| o.name))
            || spec.scalar_kinds
                != if mode == Mode::IndexPrefill {
                    b"ii".as_slice()
                } else {
                    b"iiil".as_slice()
                }
        {
            return Err(invalid(
                "geometry, pointer, scalar, capacity or scratch contract",
            ));
        }
        Ok(layout)
    }
    fn validate<const N: usize>(self, buffers: [Buffer; N], sizes: [usize; N]) -> Result<()> {
        let operands = self.operands();
        if N != operands.len() {
            return Err(invalid("pointer count"));
        }
        let alignments: [usize; N] = std::array::from_fn(|i| operands[i].align);
        let writable = operands
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (o.role != "in").then_some(i))
            .collect::<Vec<_>>();
        validate_buffers(
            &std::array::from_fn(|i| (buffers[i], sizes[i])),
            &alignments,
            &writable,
        )
        .map_err(invalid)
    }
    fn check_rows(self, rows: usize) -> Result<()> {
        if rows == 0 || rows > self.rows as usize {
            return Err(invalid("live row capacity"));
        }
        Ok(())
    }
}

pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<Layout> {
    let layout = Layout::from_spec(spec)?;
    let expected = layout.operands();
    let pointers = entry["pointers"]
        .as_array()
        .ok_or_else(|| invalid("pointer metadata"))?;
    let scalars = entry["scalars"]
        .as_array()
        .ok_or_else(|| invalid("scalar metadata"))?;
    if entry["op"]
        != if layout.mode.index() {
            "minimax_index"
        } else {
            "minimax_attention"
        }
        || pointers.len() != expected.len()
        || pointers.iter().zip(expected).any(|(actual, expected)| {
            actual["name"] != expected.name
                || actual["dtype"] != expected.dtype
                || actual["shape"] != expected.shape
                || actual["role"] != expected.role
        })
        || scalars.len() != layout.mode.scalars().len()
        || scalars
            .iter()
            .zip(layout.mode.scalars())
            .any(|(s, (name, kind))| s["name"] != *name || s["type"] != *kind)
    {
        return Err(invalid("exported operand or operation contract"));
    }
    Ok(layout)
}

#[derive(Clone, Copy)]
pub struct IndexDecodeBatch {
    pub rows: usize,
    pub table_width: usize,
    pub table_stride: usize,
    pub pool_pages: usize,
    pub query: Buffer,
    pub scales: Buffer,
    pub cache: Buffer,
    pub pages: Buffer,
    pub lengths: Buffer,
    pub selections: Buffer,
    pub scratch: Buffer,
}
#[derive(Clone, Copy)]
pub struct IndexPrefillBatch {
    pub rows: usize,
    pub k_rows: usize,
    pub query: Buffer,
    pub scales: Buffer,
    pub keys: Buffer,
    pub key_scales: Buffer,
    pub starts: Buffer,
    pub ends: Buffer,
    pub selections: Buffer,
    pub scratch: Buffer,
}
/// Device sign-table views (`int32[4]`, 16 B, 4 B aligned, read-only) for rotated
/// MiniMax BMS (`i4mr`, RHT-128 over 128-dim K and V).
#[derive(Clone, Copy)]
pub struct RhtSigns {
    pub k_signs: Buffer,
    pub v_signs: Buffer,
}

#[derive(Clone, Copy)]
pub struct AttentionBatch {
    pub rows: usize,
    pub batch: usize,
    pub table_stride: usize,
    pub pool_pages: usize,
    pub query: Buffer,
    pub keys: Buffer,
    pub values: Buffer,
    pub pages: Buffer,
    pub lengths: Buffer,
    pub query_offsets: Buffer,
    pub selections: Buffer,
    pub output: Buffer,
    pub lse: Buffer,
    pub scratch: Buffer,
    /// Per-layer RHT-128 K and V sign tables (required iff `kv_layout == i4mr`).
    pub rht_signs: Option<RhtSigns>,
}
/// MSA K and V pages sized for the selected physical record.
pub const KV_LAYOUT: cuteafd_core::GqaPagePlaneKvLayout = cuteafd_core::GqaPagePlaneKvLayout::Fp8;
/// Key and value dims of every MSA head.
pub const KV_HEAD_DIM: usize = 128;
/// Rows of one K or V page.
pub const KV_PAGE_ROWS: usize = 64;

/// One row's share of a K or V page of `heads` heads in [`KV_LAYOUT`]: its E4M3 codes plus its
/// 16 B-aligned FP32 head descale stride.
pub const fn kv_plane_record_bytes(heads: usize) -> usize { KV_LAYOUT.row_bytes(heads, KV_HEAD_DIM) }
/// Offset of a K or V page's descales (after every row's codes).
pub const fn kv_scale_offset(heads: usize) -> usize { KV_LAYOUT.scale_offset(heads, KV_HEAD_DIM, KV_PAGE_ROWS) }
/// Bytes between consecutive rows' descales.
pub const fn kv_scale_stride(heads: usize) -> usize { KV_LAYOUT.scale_stride(heads) }

fn bytes(count: usize, width: usize) -> Result<usize> {
    count
        .checked_mul(width)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid("operand byte overflow"))
}
fn pages(pool: usize, stride: usize) -> Result<()> {
    if pool == 0 || pool > i32::MAX as usize || stride == 0 || stride > i32::MAX as usize {
        return Err(invalid("page pool or table stride"));
    }
    Ok(())
}
impl Layout {
    fn decode(self, b: IndexDecodeBatch) -> Result<[Buffer; 7]> {
        self.check_rows(b.rows)?;
        pages(b.pool_pages, b.table_stride)?;
        if self.mode != Mode::IndexDecode
            || b.table_width == 0
            || b.table_width > self.extent as usize
            || b.table_width > b.table_stride
        {
            return Err(invalid("decode index mode or table width"));
        }
        let buffers = [
            b.query,
            b.scales,
            b.cache,
            b.pages,
            b.lengths,
            b.selections,
            b.scratch,
        ];
        self.validate(
            buffers,
            [
                bytes(b.rows, self.kv_heads as usize * 128)?,
                bytes(b.rows, self.kv_heads as usize * 4)?,
                bytes(b.pool_pages, 8448)?,
                bytes(bytes(b.rows, b.table_stride)?, 4)?,
                bytes(b.rows, 4)?,
                bytes(self.rows as usize, self.kv_heads as usize * 64)?,
                self.scratch as usize,
            ],
        )?;
        Ok(buffers)
    }
    fn prefill(self, b: IndexPrefillBatch) -> Result<[Buffer; 8]> {
        self.check_rows(b.rows)?;
        if self.mode != Mode::IndexPrefill
            || b.k_rows == 0
            || b.k_rows > i32::MAX as usize
            || b.k_rows.div_ceil(64) > self.extent as usize
        {
            return Err(invalid("prefill index mode or key capacity"));
        }
        let padded = b.k_rows.div_ceil(256) * 256;
        let buffers = [
            b.query,
            b.scales,
            b.keys,
            b.key_scales,
            b.starts,
            b.ends,
            b.selections,
            b.scratch,
        ];
        self.validate(
            buffers,
            [
                bytes(b.rows, self.kv_heads as usize * 128)?,
                bytes(b.rows, self.kv_heads as usize * 4)?,
                bytes(padded, 128)?,
                bytes(padded, 4)?,
                bytes(b.rows, 4)?,
                bytes(b.rows, 4)?,
                bytes(self.rows as usize, self.kv_heads as usize * 64)?,
                self.scratch as usize,
            ],
        )?;
        Ok(buffers)
    }
    fn attention(self, b: AttentionBatch) -> Result<Vec<Buffer>> {
        self.check_rows(b.rows)?;
        pages(b.pool_pages, b.table_stride)?;
        if self.mode.index()
            || self.kv_layout == KvLayout::Bms(GqaBmsKvLayout::I8I4mr)
            || b.batch == 0
            || b.batch > self.extent as usize
            || b.batch > b.rows
            || (self.mode == Mode::AttentionDecode && b.batch != b.rows)
        {
            return Err(invalid("attention mode or batch capacity"));
        }
        let rotated = self.kv_layout == KvLayout::Bms(GqaBmsKvLayout::I4mr);
        if b.rht_signs.is_some() != rotated {
            return Err(invalid("attention RHT sign tables must match i4mr layout"));
        }
        let [k, v] = self.kv_layout.page_bytes(self.kv_heads as usize);
        let q_bytes = bytes(b.rows, self.query_heads() as usize * 256)?;
        let k_bytes = bytes(b.pool_pages, k)?;
        let v_bytes = bytes(b.pool_pages, v)?;
        let page_bytes = bytes(bytes(b.batch, b.table_stride)?, 4)?;
        let len_bytes = bytes(b.batch, 4)?;
        let off_bytes = bytes(b.batch + 1, 4)?;
        let sel_bytes = bytes(self.rows as usize, self.kv_heads as usize * 64)?;
        let lse_bytes = bytes(b.rows, self.query_heads() as usize * 4)?;
        let scratch_bytes = self.scratch as usize;
        if let Some(signs) = b.rht_signs {
            let buffers = [
                b.query,
                b.keys,
                b.values,
                b.pages,
                b.lengths,
                b.query_offsets,
                b.selections,
                b.output,
                b.lse,
                b.scratch,
                signs.k_signs,
                signs.v_signs,
            ];
            self.validate(
                buffers,
                [
                    q_bytes, k_bytes, v_bytes, page_bytes, len_bytes, off_bytes,
                    sel_bytes, q_bytes, lse_bytes, scratch_bytes, 16, 16,
                ],
            )?;
            Ok(buffers.to_vec())
        } else {
            let buffers = [
                b.query,
                b.keys,
                b.values,
                b.pages,
                b.lengths,
                b.query_offsets,
                b.selections,
                b.output,
                b.lse,
                b.scratch,
            ];
            self.validate(
                buffers,
                [
                    q_bytes, k_bytes, v_bytes, page_bytes, len_bytes, off_bytes,
                    sel_bytes, q_bytes, lse_bytes, scratch_bytes,
                ],
            )?;
            Ok(buffers.to_vec())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn msa_plane_records_keep_their_bytes() {
        // Head split (2 of 4 KV heads per rank) and whole layers (4 heads).
        assert_eq!(kv_plane_record_bytes(2), 272);
        assert_eq!(kv_plane_record_bytes(4), 528);
        for heads in 1..=16 {
            assert_eq!(kv_plane_record_bytes(heads), (heads * 132 + 15) / 16 * 16);
            // sparkinfer `minimax_attention`: scale_offset 64 x heads x 128, stride record - heads x 128.
            assert_eq!(kv_scale_offset(heads), 64 * heads * 128);
            assert_eq!(kv_scale_stride(heads), kv_plane_record_bytes(heads) - heads * 128);
        }
    }

    #[test]
    #[ignore = "requires installed placement PROGRAMS.json; run explicitly by name"]
    fn installed_manifest_validates_every_stem_and_minimax_dispatch_partition() -> anyhow::Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .ok_or_else(|| anyhow::anyhow!("CuteAFD builds root unavailable"))?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let entries = manifest["programs"].as_array().expect("installed programs array");
        let total = entries.len();
        assert!(total > 0, "installed programs array must not be empty");
        // Pin every MiniMax-owned stem (base + 4 m128 additions + 32 KV variants = 80 total:
        // 20 EXLR8 dense/quant + 60 minimax_* stems) without coupling this test
        // to unrelated families' program counts.
        let expected_dense = [
            ("exlr8_dense_mxfp8_k12288_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k1536_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k3072_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k4096_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n12288_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n128_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n1536_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n256_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n3072_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n4096_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n512_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k6144_n8192_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_mxfp8_k8192_n6144_s1_a8", "dense_mxfp8"),
            ("exlr8_dense_quant_k12288_bf16_a8", "dense_mxfp8_quant"),
            ("exlr8_dense_quant_k1536_bf16_a8", "dense_mxfp8_quant"),
            ("exlr8_dense_quant_k3072_bf16_a8", "dense_mxfp8_quant"),
            ("exlr8_dense_quant_k4096_bf16_a8", "dense_mxfp8_quant"),
            ("exlr8_dense_quant_k6144_bf16_a8", "dense_mxfp8_quant"),
            ("exlr8_dense_quant_k8192_bf16_a8", "dense_mxfp8_quant"),
        ];
        let expected_minimax = [
            ("minimax_attention_decode", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_bf16", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_bf16_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i4", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i4_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i8", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i8_i4", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i8_i4_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_kv_i8_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_h32_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_bf16", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_bf16_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i4", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i4_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i8", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i8_i4", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i8_i4_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_kv_i8_m128", "minimax_attention", "msa"),
            ("minimax_attention_decode_m128", "minimax_attention", "msa"),
            ("minimax_attention_extend", "minimax_attention", "msa"),
            ("minimax_attention_extend_h32", "minimax_attention", "msa"),
            ("minimax_attention_extend_h32_kv_bf16", "minimax_attention", "msa"),
            ("minimax_attention_extend_h32_kv_i4", "minimax_attention", "msa"),
            ("minimax_attention_extend_h32_kv_i8", "minimax_attention", "msa"),
            ("minimax_attention_extend_h32_kv_i8_i4", "minimax_attention", "msa"),
            ("minimax_attention_extend_kv_bf16", "minimax_attention", "msa"),
            ("minimax_attention_extend_kv_i4", "minimax_attention", "msa"),
            ("minimax_attention_extend_kv_i8", "minimax_attention", "msa"),
            ("minimax_attention_extend_kv_i8_i4", "minimax_attention", "msa"),
            ("minimax_index_cache_gather", "index_cache_gather", "gather"),
            ("minimax_index_decode", "minimax_index", "msa"),
            ("minimax_index_decode_h2", "minimax_index", "msa"),
            ("minimax_index_decode_h2_m128", "minimax_index", "msa"),
            ("minimax_index_decode_m128", "minimax_index", "msa"),
            ("minimax_index_prefill", "minimax_index", "msa"),
            ("minimax_index_prefill_h2", "minimax_index", "msa"),
            ("minimax_index_producer", "minimax_index_producer", "producer"),
            ("minimax_index_producer_h2", "minimax_index_producer", "producer"),
            ("minimax_kv_pack", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_h2", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_h2_kv_bf16", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_h2_kv_i4", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_h2_kv_i8", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_h2_kv_i8_i4", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_kv_bf16", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_kv_i4", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_kv_i8", "minimax_kv_pack", "forward"),
            ("minimax_kv_pack_kv_i8_i4", "minimax_kv_pack", "forward"),
            ("minimax_norm_rope_h2", "minimax_norm_rope", "producer"),
            ("minimax_norm_rope_h32", "minimax_norm_rope", "producer"),
            ("minimax_norm_rope_h4", "minimax_norm_rope", "producer"),
            ("minimax_norm_rope_h64", "minimax_norm_rope", "producer"),
            ("minimax_nvfp4_wire_rows", "nvfp4_wire_rows", "wire"),
            ("minimax_oai_split_i12288", "minimax_oai_split", "producer"),
            ("minimax_oai_split_i1536", "minimax_oai_split", "producer"),
            ("minimax_oai_split_i3072", "minimax_oai_split", "producer"),
            ("minimax_oai_split_i6144", "minimax_oai_split", "producer"),
            ("minimax_residual_norm", "minimax_residual_norm", "forward"),
            ("minimax_router_scores", "minimax_router_scores", "forward"),
        ];
        let mut actual_family_stems = Vec::new();
        let mut partition = Vec::new();
        for entry in entries {
            let name = entry["name"].as_str().expect("installed program name");
            let family = entry["family"].as_str().unwrap_or("");
            let op = entry["op"].as_str().unwrap_or("");
            if family == "minimax" || name.starts_with("minimax_") {
                assert_eq!(family, "minimax", "unexpected family for MiniMax stem {name}");
                actual_family_stems.push((name, op));
            }
            if !name.starts_with("minimax_") { continue; }
            let route = if op == "index_cache_gather" {
                assert_eq!(entry_validator(name), None);
                "gather"
            } else {
                match entry_validator(name) {
                    Some(EntryValidator::Producer) => "producer",
                    Some(EntryValidator::Forward) => "forward",
                    Some(EntryValidator::Wire) => "wire",
                    Some(EntryValidator::Seal) => "seal",
                    None => "msa",
                }
            };
            partition.push((name, op, route));
        }
        actual_family_stems.sort_unstable();
        let mut expected_family_stems: Vec<(&str, &str)> = expected_dense.iter().copied()
            .chain(expected_minimax.iter().map(|&(name, op, _)| (name, op)))
            .collect();
        expected_family_stems.sort_unstable();
        assert_eq!(actual_family_stems, expected_family_stems,
            "installed MiniMax family stems/ops must match the exact pinned base + 4 m128 + 32 KV variant inventory");
        partition.sort_unstable();
        assert_eq!(partition, expected_minimax);
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, entries)?;
        let programs = library.programs()?.with_manifest(&path)?;
        assert_eq!(programs.names().count(), total);
        for entry in entries {
            assert!(programs.contains(entry["name"].as_str().unwrap()));
        }
        println!("validated {total} installed stems; MiniMax: 20 EXLR8 dense/quant, 36 MSA, 10 Producer, 12 Forward, 1 Wire, 1 gather");
        Ok(())
    }

    #[test]
    fn integer_candidate_inventory_has_exact_native_names_only() {
        for record in GqaPlaneIntKvLayout::ALL {
            for base in ["minimax_kv_pack", "minimax_kv_pack_h2",
                "minimax_attention_decode", "minimax_attention_decode_h32",
                "minimax_attention_extend", "minimax_attention_extend_h32"] {
                let name = format!("{base}{}", record.program_suffix());
                assert!(KvLayout::integer_export(&name));
                assert_eq!(KvLayout::integer_export(&format!("{name}_m128")), base.contains("_decode"));
                assert!(!KvLayout::integer_export(base));
                assert!(!KvLayout::integer_export(&format!("{name}_extra")));
            }
        }
        assert!(!KvLayout::integer_export("minimax_index_decode_kv_i8"));
    }

    #[test]
    fn native_bf16_readers_match_pin_2b_geometry_and_reject_legacy_metadata() {
        for heads in [2, 4] {
            for (mode, rows, extent) in [(Mode::AttentionDecode, 64, 64),
                (Mode::AttentionDecode, 128, 128), (Mode::AttentionExtend, 4096, 64)] {
                let mut layout = Layout::with_heads(mode, rows, extent, heads).unwrap();
                layout.kv_layout = KvLayout::Bf16;
                let (mut spec, _) = fixture(mode);
                spec.name = layout.name();
                spec.capacity_rows = rows;
                for (key, value) in [("max_rows", rows), ("max_batch", extent),
                    ("query_heads", heads * 16), ("kv_heads", heads),
                    ("record_bytes", heads * 256), ("value_record_bytes", heads * 256)] {
                    spec.geometry[key] = value.into();
                }
                spec.geometry["kv_format"] = "bf16".into();
                for field in ["scale_offset", "scale_stride"] {
                    spec.geometry.as_object_mut().unwrap().remove(field);
                }
                spec.scratch.insert("scratch".into(), layout.scratch);
                let got = Layout::from_spec(&spec).unwrap();
                assert_eq!(got, layout);
                assert_eq!(KvLayout::record_export(&spec.name), Some(KvLayout::Bf16));
                assert_eq!(got.kv_layout.plane_bytes(heads as usize), [heads as usize * 256; 2]);
                for operand in &got.operands()[1..=2] {
                    assert_eq!(operand.shape, format!("[pool_pages,64,{heads},128]"));
                    assert_eq!(operand.dtype, "bfloat16");
                }
                let mut wrong = spec.clone();
                wrong.geometry["scale_offset"] = 0.into();
                assert!(Layout::from_spec(&wrong).is_err());
                wrong = spec.clone();
                wrong.geometry["record_bytes"] = (heads * 132).into();
                assert!(Layout::from_spec(&wrong).is_err());
            }
        }
        let (mut index, _) = fixture(Mode::IndexDecode);
        index.name.push_str("_kv_bf16");
        assert!(Layout::from_spec(&index).is_err());
    }

    #[test]
    fn k3_integer_readers_bind_exact_layout_names_and_plane_sizes() {
        use cuteafd_core::GqaPlaneIntKvLayout::*;
        for (heads, i8_bytes, i4_bytes) in [(4, 544, 288), (2, 272, 144)] {
            for (record, k, v) in [(I8, i8_bytes, i8_bytes), (I8I4, i8_bytes, i4_bytes), (I4, i4_bytes, i4_bytes)] {
                for (mode, rows, extent) in [(Mode::AttentionDecode, 64, 64),
                    (Mode::AttentionDecode, 128, 128), (Mode::AttentionExtend, 4096, 64)] {
                    let mut layout = Layout::with_heads(mode, rows, extent, heads).unwrap();
                    layout.kv_layout = KvLayout::Integer(record);
                    let (mut spec, _) = fixture(mode);
                    spec.name = layout.name();
                    spec.capacity_rows = rows;
                    spec.geometry["max_rows"] = rows.into();
                    spec.geometry["max_batch"] = extent.into();
                    spec.geometry["query_heads"] = (heads * 16).into();
                    spec.geometry["kv_heads"] = heads.into();
                    spec.geometry["record_bytes"] = k.into();
                    spec.geometry["value_record_bytes"] = v.into();
                    spec.geometry["kv_format"] = record.label().into();
                    for field in ["scale_offset", "scale_stride"] {
                        spec.geometry.as_object_mut().unwrap().remove(field);
                    }
                    spec.scratch.insert("scratch".into(), layout.scratch);
                    let got = Layout::from_spec(&spec).unwrap();
                    assert_eq!(got, layout);
                    assert_eq!(got.kv_layout.plane_bytes(heads as usize), [k as usize, v as usize]);
                    let operands = got.operands();
                    assert_eq!(operands[1].shape, format!("[pool_pages,64,{k}]"));
                    assert_eq!(operands[2].shape, format!("[pool_pages,64,{v}]"));
                    let mut wrong = spec.clone();
                    wrong.geometry["value_record_bytes"] = (v+16).into();
                    assert!(Layout::from_spec(&wrong).is_err());
                    wrong = spec.clone();
                    wrong.name.push_str("_extra");
                    assert!(Layout::from_spec(&wrong).is_err());
                }
            }
        }
        let (mut index, _) = fixture(Mode::IndexDecode);
        index.name.push_str("_kv_i8");
        assert!(Layout::from_spec(&index).is_err());
    }

    #[test]
    fn bms_values_resolve_to_header_plane_pages_with_their_own_names_and_identity() {
        use cuteafd_core::{GqaBmsKvLayout::*, GqaKvFormat, PhysicalKvLayout};
        for (value, layout) in [("i4m", I4m), ("i8:i4m", I8I4m), ("i4mr", I4mr), ("i8:i4mr", I8I4mr)] {
            let parsed = KvLayout::resolve(value.parse::<GqaKvFormat>().unwrap()).unwrap();
            assert_eq!(parsed, KvLayout::Bms(layout), "{value}");
            assert_eq!(KvLayout::resolve(parsed.format()), Ok(parsed));
            if layout == I8I4mr {
                let err = parsed.require_serving().unwrap_err();
                assert!(matches!(err.downcast_ref::<cuteafd_core::KvFormatError>(),
                    Some(cuteafd_core::KvFormatError::NeedsBmsRollout { cache: "MiniMax GQA", choice }) if choice == value),
                    "{value}: {err}");
            } else {
                assert!(parsed.require_serving().is_ok(),
                    "the manifest gate, not the K3 switch, refuses MiniMax i4m/i8:i4m/i4mr ({value})");
            }
            for heads in [4, 2] {
                let [k, v] = BmsPageLayout::gqa_planes(layout, heads, 128, 64);
                assert_eq!(parsed.page_bytes(heads), [k.stride(), v.stride()]);
                assert_eq!(parsed.plane_bytes(heads), [k.record, v.record]);
                assert_eq!(parsed.bms_channels(heads), Some(layout.channels(heads, 128, 128)));
                assert_eq!(parsed.records(heads), cuteafd_core::KvRecords::gqa_serving_planes(
                    cuteafd_core::GqaPlaneServingLayout::resolve_with_bms(parsed.format()).unwrap(), heads, 128));
            }
            // RFC C9: a 4-head i4 plane page is 64 x 288 records + 4 x 272 headers; the i8 K plane has none.
            assert_eq!(parsed.page_bytes(4), if layout.key_means() { [19_520, 19_520] } else { [64 * 544, 19_520] });
            assert_eq!(parsed.suffix(), layout.program_suffix());
            for base in ["minimax_kv_pack", "minimax_kv_pack_h2", "minimax_attention_extend_h32", "minimax_attention_decode"] {
                assert_eq!(KvLayout::record_export(&format!("{base}{}", layout.program_suffix())), Some(parsed));
            }
            assert_eq!(
                KvLayout::record_export(&format!("minimax_attention_decode_h32{}_m128", layout.program_suffix())),
                (!layout.rotated()).then_some(parsed),
            );
            let sealer_layout = KvLayout::Bms(layout.unrotated_sealer_base());
            for heads in [false, true] {
                for seal in bms_seal_exports(heads, layout) {
                    assert_eq!(KvLayout::record_export(&seal), Some(sealer_layout), "{seal}");
                    assert_eq!(entry_validator(&seal), Some(EntryValidator::Seal));
                    assert!(!KvLayout::integer_export(&seal));
                }
            }
            assert_eq!(KvLayout::record_export(&format!("minimax_bms_seal{}_m128", layout.program_suffix())), None);
            // Rotated and plain pages share bytes, never identity or programs.
            let plain = KvLayout::Bms(if layout.key_means() { I4m } else { I8I4m });
            assert_eq!(parsed.page_bytes(4), plain.page_bytes(4));
            assert_eq!(parsed.records(4) == plain.records(4), parsed == plain);
        }
        assert_eq!(bms_seal_exports(false, I4m), ["minimax_bms_seal_kv_i4m", "minimax_bms_seal_from_kv_i4m"]);
        assert_eq!(bms_seal_exports(false, I4mr), ["minimax_bms_seal_kv_i4m", "minimax_bms_seal_from_kv_i4m"]);
        assert_eq!(bms_seal_exports(true, I4mr), ["minimax_h2_bms_seal_kv_i4m", "minimax_h2_bms_seal_from_kv_i4m"]);
        assert_eq!(bms_seal_exports(true, I8I4mr), ["minimax_h2_bms_seal_kv_i8_i4m", "minimax_h2_bms_seal_from_kv_i8_i4m"]);
        // Duplicate rotated sealer stems are never valid exports.
        for bad_seal in [
            "minimax_bms_seal_kv_i4mr",
            "minimax_bms_seal_from_kv_i4mr",
            "minimax_h2_bms_seal_kv_i4mr",
            "minimax_h2_bms_seal_from_kv_i4mr",
            "minimax_bms_seal_kv_i8_i4mr",
            "minimax_h2_bms_seal_from_kv_i8_i4mr",
        ] {
            assert_eq!(entry_validator(bad_seal), None, "{bad_seal}");
            assert_eq!(KvLayout::record_export(bad_seal), None, "{bad_seal}");
        }
        // RHT-128 needs whole 128-point blocks; plain means take any dims.
        for layout in [I4mr, I8I4mr] {
            assert!(matches!(KvLayout::bms_for_dims(layout, 64),
                Err(cuteafd_core::KvFormatError::Unsupported { choice, .. }) if choice == layout.label()));
            assert_eq!(KvLayout::bms_for_dims(layout, 256), Ok(KvLayout::Bms(layout)));
        }
        assert_eq!(KvLayout::bms_for_dims(I4m, 64), Ok(KvLayout::Bms(I4m)));
        assert!(KvLayout::resolve("i4m:i4mr".parse::<GqaKvFormat>().unwrap()).is_err());
    }

    #[test]
    fn existing_records_keep_their_page_bytes_names_and_identity() {
        use cuteafd_core::GqaPlaneIntKvLayout::*;
        for (layout, suffix, k, v) in [(KvLayout::Fp8, "", 528, 528), (KvLayout::Bf16, "_kv_bf16", 1024, 1024),
            (KvLayout::Integer(I8), "_kv_i8", 544, 544), (KvLayout::Integer(I8I4), "_kv_i8_i4", 544, 288),
            (KvLayout::Integer(I4), "_kv_i4", 288, 288)] {
            assert_eq!((layout.suffix(), layout.plane_bytes(4), layout.page_bytes(4)), (suffix, [k, v], [64 * k, 64 * v]));
            assert_eq!((layout.bms(), layout.bms_pages(4), layout.bms_channels(4)), (None, None, None));
            assert_eq!(KvLayout::resolve(layout.format()), Ok(layout));
            assert_eq!(forward::Kind::KvPack.pointer_names(layout), ["k", "v", "slots", "key_cache", "value_cache"]);
        }
        assert_eq!(entry_validator("minimax_bms_seal"), None);
        assert_eq!(entry_validator("minimax_bms_seal_kv_i4"), None);
        assert_eq!(entry_validator("minimax_bms_seal_from_kv_i4"), None);
    }

    #[test]
    fn bms_readers_bind_header_pages_and_seal_exports_their_operand_contract() {
        use cuteafd_core::GqaBmsKvLayout::*;
        for heads in [4u32, 2] {
            for record in [I4m, I8I4m, I4mr] {
                let kv_layout = KvLayout::Bms(record);
                let [kp, vp] = BmsPageLayout::gqa_planes(record, heads as usize, 128, 64);
                for (mode, rows, extent) in [(Mode::AttentionDecode, 64, 64), (Mode::AttentionExtend, 4096, 64)] {
                    let mut layout = Layout::with_heads(mode, rows, extent, heads).unwrap();
                    layout.kv_layout = kv_layout;
                    let (mut spec, _) = fixture(mode);
                    spec.name = layout.name();
                    spec.capacity_rows = rows;
                    spec.pointers = layout.operands().iter().map(|o| o.name.into()).collect();
                    for (key, value) in [("max_rows", rows as usize), ("max_batch", extent as usize),
                        ("query_heads", heads as usize * 16), ("kv_heads", heads as usize),
                        ("record_bytes", kp.record), ("value_record_bytes", vp.record),
                        ("key_header_bytes", kp.header), ("value_header_bytes", vp.header),
                        ("bms_version", KV_BMS_PAGE_VERSION as usize)] {
                        spec.geometry[key] = value.into();
                    }
                    spec.geometry["kv_format"] = record.label().into();
                    if record == I4mr {
                        spec.geometry["base_layout"] = "i4m".into();
                        spec.geometry["rht_layout_version"] = (cuteafd_core::RHT_LAYOUT_VERSION as usize).into();
                        spec.geometry["rht_block"] = RHT_BLOCK.into();
                        spec.geometry["q_rotation_fused"] = true.into();
                        spec.geometry["inverse_fused"] = true.into();
                    }
                    for field in ["scale_offset", "scale_stride"] { spec.geometry.as_object_mut().unwrap().remove(field); }
                    spec.scratch.insert("scratch".into(), layout.scratch);
                    assert_eq!(Layout::from_spec(&spec).unwrap(), layout);
                    let operands = layout.operands();
                    assert_eq!(operands[1].shape, format!("[pool_pages,{}] BMS pages", kp.stride()));
                    assert_eq!(operands[2].shape, format!("[pool_pages,{}] BMS pages", vp.stride()));
                    if record == I4mr {
                        assert_eq!(operands.len(), 12);
                        assert_eq!((operands[10].name, operands[10].dtype, operands[10].shape.as_str(), operands[10].role, operands[10].align),
                            ("k_signs", "int32", "[4]", "in", 4));
                        assert_eq!((operands[11].name, operands[11].dtype, operands[11].shape.as_str(), operands[11].role, operands[11].align),
                            ("v_signs", "int32", "[4]", "in", 4));
                        // Missing fused flags, wrong base_layout/rht_layout_version, live_rows=true, or _m128 fail closed.
                        for broken_key in ["base_layout", "rht_layout_version", "rht_block", "q_rotation_fused", "inverse_fused"] {
                            let mut wrong = spec.clone();
                            wrong.geometry.as_object_mut().unwrap().remove(broken_key);
                            assert!(Layout::from_spec(&wrong).is_err(), "missing {broken_key}");
                        }
                        let mut live = spec.clone();
                        live.geometry["live_rows"] = true.into();
                        assert!(Layout::from_spec(&live).is_err(), "i4mr refuses live_rows=true");
                        if mode == Mode::AttentionDecode {
                            let mut wide = spec.clone();
                            wide.name.push_str("_m128");
                            wide.capacity_rows = 128;
                            wide.geometry["max_rows"] = 128.into();
                            assert!(Layout::from_spec(&wide).is_err(), "i4mr refuses _m128");
                        }
                        // Launch validation: 12 buffers with 16 B, 4-byte-aligned read-only sign tables;
                        // query stays read-only (aliasing query with k_signs/v_signs is allowed, aliasing output is refused).
                        let [query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch, k_signs, v_signs] = buffers();
                        let b = AttentionBatch {
                            rows: 2, batch: 2, table_stride: 33, pool_pages: 2,
                            query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch,
                            rht_signs: Some(RhtSigns { k_signs: Buffer { bytes: 16, ..k_signs }, v_signs: Buffer { bytes: 16, ..v_signs } }),
                        };
                        assert_eq!(layout.attention(b).unwrap().len(), 12);
                        assert!(layout.attention(AttentionBatch { rht_signs: None, ..b }).is_err());
                        assert!(layout.attention(AttentionBatch {
                            rht_signs: Some(RhtSigns { k_signs: Buffer { bytes: 15, ..k_signs }, v_signs: Buffer { bytes: 16, ..v_signs } }),
                            ..b
                        }).is_err());
                        assert!(layout.attention(AttentionBatch {
                            rht_signs: Some(RhtSigns { k_signs: Buffer { ptr: 18usize as *mut c_void, bytes: 16, ..k_signs }, v_signs: Buffer { bytes: 16, ..v_signs } }),
                            ..b
                        }).is_err());
                    } else {
                        assert_eq!(operands.len(), 10);
                        let mut polluted = spec.clone();
                        polluted.geometry["rht_layout_version"] = 1.into();
                        assert!(Layout::from_spec(&polluted).is_err(), "unrotated BMS refuses rht_layout_version");
                        let [query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch, k_signs, v_signs] = buffers();
                        let b = AttentionBatch {
                            rows: 2, batch: 2, table_stride: 33, pool_pages: 2,
                            query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch,
                            rht_signs: Some(RhtSigns { k_signs, v_signs }),
                        };
                        assert!(layout.attention(b).is_err(), "unrotated BMS refuses extra RHT signs");
                    }
                    for key in ["key_header_bytes", "bms_version"] {
                        let mut wrong = spec.clone();
                        wrong.geometry[key] = 2.into();
                        assert!(Layout::from_spec(&wrong).is_err(), "{key}");
                    }
                }
            }
            // MiniMax i8:i4mr attention is never supported and fails closed.
            let [kp, vp] = BmsPageLayout::gqa_planes(I8I4mr, heads as usize, 128, 64);
            let mut bad_layout = Layout::with_heads(Mode::AttentionDecode, 64, 64, heads).unwrap();
            bad_layout.kv_layout = KvLayout::Bms(I8I4mr);
            let (mut bad_spec, _) = fixture(Mode::AttentionDecode);
            bad_spec.name = bad_layout.name();
            bad_spec.geometry["query_heads"] = (heads * 16).into();
            bad_spec.geometry["kv_heads"] = heads.into();
            bad_spec.geometry["kv_format"] = "i8:i4mr".into();
            bad_spec.geometry["record_bytes"] = kp.record.into();
            bad_spec.geometry["value_record_bytes"] = vp.record.into();
            bad_spec.geometry["key_header_bytes"] = kp.header.into();
            bad_spec.geometry["value_header_bytes"] = vp.header.into();
            bad_spec.geometry["bms_version"] = (KV_BMS_PAGE_VERSION as usize).into();
            for field in ["scale_offset", "scale_stride"] { bad_spec.geometry.as_object_mut().unwrap().remove(field); }
            bad_spec.scratch.insert("scratch".into(), bad_layout.scratch);
            assert!(Layout::from_spec(&bad_spec).is_err(), "MiniMax refuses i8:i4mr attention");
        }
        // An i8:i4m geometry seals its V plane as a one-plane i4m page.
        let [staging, rows] = bms_seal_exports(true, I8I4m);
        // Manifest entries as `gqa_bms_seal.py` exports them (sparkinfer-glmrt dd15198a4f).
        let entry = |from: bool| {
            let (pointers, scalars, mode) = cuteafd_core::bms_seal_abi(from);
            json!({"pointers": pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
                "scalars": scalars.iter().map(|(name, kind)| json!({"name": name, "type": kind})).collect::<Vec<_>>(),
                "geometry": {"kv_format": "i4m", "k_dim": 128, "v_dim": 0, "mode": mode}})
        };
        let (staging_entry, rows_entry) = (entry(false), entry(true));
        for (name, kinds, entry, other) in [(staging, &b"lli"[..], &staging_entry, &rows_entry),
            (rows, &b"li"[..], &rows_entry, &staging_entry)] {
            let spec = ProgramSpec { name: name.clone(),
                pointers: entry["pointers"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap().into()).collect(),
                scalar_kinds: kinds.to_vec(), scratch: Default::default(), capacity_rows: 4096,
                geometry: entry["geometry"].clone() };
            assert!(EntryValidator::Seal.validate(&spec, entry).is_ok(), "{name}");
            for (key, value) in [("kv_format", json!("i8:i4m")), ("v_dim", json!(128)), ("k_dim", json!(256)),
                ("mode", json!("from_kv"))] {
                let mut wrong = spec.clone(); wrong.geometry[key] = value;
                assert!(EntryValidator::Seal.validate(&wrong, entry).is_err(), "{key}");
            }
            let mut wrong = spec.clone(); wrong.pointers.swap(0, 1);
            assert!(EntryValidator::Seal.validate(&wrong, entry).is_err());
            assert!(EntryValidator::Seal.validate(&spec, other).is_err(), "{name}: the other seal's scalars");
            assert!(EntryValidator::Seal.validate(&spec, &json!({"scalars": []})).is_err());
        }
    }

    #[test]
    fn whole_and_narrow_producer_stems_never_dispatch_to_msa_validation() {
        for kind in producers::Kind::ALL.into_iter().chain(producers::Kind::HEADS) {
            assert_eq!(entry_validator(kind.name()), Some(EntryValidator::Producer), "{}", kind.name());
        }
        for kind in forward::Kind::ALL.into_iter().chain(forward::Kind::HEADS) {
            assert_eq!(entry_validator(kind.name()), Some(EntryValidator::Forward), "{}", kind.name());
        }
        for mode in [Mode::IndexDecode, Mode::IndexPrefill, Mode::AttentionDecode, Mode::AttentionExtend] {
            assert_eq!(entry_validator(mode.name()), None);
            assert_eq!(entry_validator(mode.heads_name()), None);
        }
        for unknown in ["minimax_norm_rope_h3", "minimax_index_producer_h3",
            "minimax_oai_split_i1", "minimax_kv_pack_h3"] {
            assert_eq!(entry_validator(unknown), None);
        }
    }

    fn fixture(mode: Mode) -> (ProgramSpec, serde_json::Value) {
        let layout = Layout::new(mode, 64, if mode.index() { 33 } else { 16 }).unwrap();
        let mut geometry = json!({"max_rows":layout.rows,"mode":mode.mode(),
            "head_dim":128,"block_tokens":128,"topk":16});
        if mode.index() {
            geometry["max_pages"] = json!(layout.extent);
            geometry["heads"] = json!(4);
        } else {
            for (key, n) in [
                ("max_batch", 16),
                ("page_rows", 64),
                ("query_heads", 64),
                ("kv_heads", 4),
            ] {
                geometry[key] = json!(n);
            }
            geometry["softmax_scale"] = json!(0.08838834764831845);
            geometry["record_bytes"] = json!(528);
            geometry["scale_offset"] = json!(32768);
            geometry["scale_stride"] = json!(16);
        }
        let operands = layout.operands();
        let spec = ProgramSpec {
            name: mode.name().into(),
            pointers: operands.iter().map(|o| o.name.into()).collect(),
            scalar_kinds: mode
                .scalars()
                .iter()
                .map(|(_, kind)| if *kind == "int64" { b'l' } else { b'i' })
                .collect(),
            scratch: [("scratch".into(), layout.scratch)].into_iter().collect(),
            capacity_rows: layout.rows,
            geometry,
        };
        let entry = json!({"op":if mode.index() { "minimax_index" } else { "minimax_attention" },
            "pointers":operands.iter().map(|o| json!({"name":o.name,"dtype":o.dtype,"shape":o.shape,"role":o.role})).collect::<Vec<_>>(),
            "scalars":mode.scalars().iter().map(|(name,kind)| json!({"name":name,"type":kind})).collect::<Vec<_>>()});
        (spec, entry)
    }

    #[test]
    fn whole_contract_is_identical_to_pinned_compiler_manifest() {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/minimax_msa_programs.json")).unwrap();
        for entry in manifest["programs"].as_array().unwrap() {
            let spec = ProgramSpec {
                name: entry["name"].as_str().unwrap().into(),
                pointers: entry["pointers"].as_array().unwrap().iter()
                    .map(|p| p["name"].as_str().unwrap().into()).collect(),
                scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                    .map(|s| if s["type"] == "int64" { b'l' } else { b'i' }).collect(),
                capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32,
                geometry: entry["geometry"].clone(),
                scratch: entry["scratch_bytes_at_capacity"].as_object().unwrap().iter()
                    .map(|(k,v)| (k.clone(), v.as_u64().unwrap())).collect(),
            };
            let layout = validate_entry(&spec, entry).unwrap();
            assert_eq!(layout, Layout::new(layout.mode, layout.rows, layout.extent).unwrap());
            assert_eq!(layout.name(), spec.name);
            assert_eq!(layout.kv_heads(), 4);
            assert_eq!(layout.query_heads(), 64);
        }
    }

    #[test]
    fn narrow_scratch_uses_each_compiled_region_not_half_the_whole_workspace() {
        // Independent values from the pinned fork's _layout(..., heads=2).
        for (mode, rows, extent, scratch) in [
            (Mode::IndexDecode, 1, 1, 2304),
            (Mode::IndexPrefill, 1, 1, 2048),
            (Mode::AttentionDecode, 1, 1, 1024),
            (Mode::AttentionExtend, 1, 1, 5376),
            (Mode::IndexDecode, 64, 16384, 12601856),
            (Mode::IndexPrefill, 4096, 16384, 269615616),
            (Mode::AttentionDecode, 64, 64, 1280),
            (Mode::AttentionExtend, 4096, 64, 1193472),
        ] {
            let narrow = Layout::for_heads(mode, rows, extent).unwrap();
            assert_eq!(narrow.scratch, scratch, "{mode:?}");
            assert_ne!(narrow.scratch, Layout::new(mode, rows, extent).unwrap().scratch / 2);
        }
        assert!(Layout::for_heads(Mode::IndexPrefill, 4096, 1048576).is_err());
        assert!(Layout::for_heads(Mode::AttentionDecode, 0, 1).is_err());
    }

    #[test]
    fn narrow_names_and_geometry_must_agree_and_match_the_full_operand_contract() {
        for mode in [Mode::IndexDecode, Mode::IndexPrefill, Mode::AttentionDecode, Mode::AttentionExtend] {
            let (whole, _) = fixture(mode);
            let layout = Layout::for_heads(mode, 64, if mode.index() { 33 } else { 16 }).unwrap();
            let mut spec = whole.clone();
            spec.name = layout.name().into();
            if mode.index() { spec.geometry["heads"] = json!(2); }
            else {
                spec.geometry["query_heads"] = json!(32);
                spec.geometry["kv_heads"] = json!(2);
                spec.geometry["record_bytes"] = json!(272);
                spec.geometry["scale_offset"] = json!(16384);
                spec.geometry["scale_stride"] = json!(16);
            }
            spec.scratch.insert("scratch".into(), layout.scratch);
            let entry = json!({"op":if mode.index() { "minimax_index" } else { "minimax_attention" },
                "pointers":layout.operands().iter().map(|o| json!({"name":o.name,"dtype":o.dtype,
                    "shape":o.shape,"role":o.role})).collect::<Vec<_>>(),
                "scalars":mode.scalars().iter().map(|(name,kind)| json!({"name":name,"type":kind})).collect::<Vec<_>>()});
            assert_eq!(validate_entry(&spec, &entry).unwrap(), layout);
            let mut bad = spec.clone(); bad.name = mode.name().into();
            assert!(validate_entry(&bad, &entry).is_err());
            let mut bad = whole; bad.name = mode.heads_name().into();
            assert!(validate_entry(&bad, &entry).is_err());
            let mut bad = spec.clone(); bad.scratch.insert("scratch".into(), layout.scratch / 2);
            assert!(validate_entry(&bad, &entry).is_err());
            for field in ["name", "dtype", "shape", "role"] {
                let mut bad = entry.clone(); bad["pointers"][0][field] = json!("wrong");
                assert!(validate_entry(&spec, &bad).is_err());
            }
        }
    }

    #[test]
    fn narrow_attention_requires_scaled_rank_local_records_and_exact_extents() {
        for mode in [Mode::AttentionDecode, Mode::AttentionExtend] {
            for rows in [1, 2, 63, 64] {
                let layout = Layout::for_heads(mode, 64, 64).unwrap();
                let [query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch] = buffers();
                let exact = |b: Buffer, bytes| Buffer { bytes, ..b };
                let batch = rows;
                let b = AttentionBatch { rows, batch, table_stride: 33, pool_pages: 2,
                    query: exact(query, rows * 8192), keys: exact(keys, 2 * 17408),
                    values: exact(values, 2 * 17408), pages: exact(pages, batch * 33 * 4),
                    lengths: exact(lengths, batch * 4), query_offsets: exact(query_offsets, (batch + 1) * 4),
                    selections: exact(selections, 2 * 64 * 16 * 4), output: exact(output, rows * 8192),
                    lse: exact(lse, rows * 128), scratch: exact(scratch, layout.scratch as usize),
                    rht_signs: None };
                assert!(layout.attention(b).is_ok());
                assert!(Layout::new(mode, 64, 64).unwrap().attention(b).is_err());
                for i in 0..10 {
                    let mut short = b;
                    let target = match i { 0 => &mut short.query, 1 => &mut short.keys,
                        2 => &mut short.values, 3 => &mut short.pages, 4 => &mut short.lengths, 5 => &mut short.query_offsets,
                        6 => &mut short.selections, 7 => &mut short.output, 8 => &mut short.lse,
                        _ => &mut short.scratch };
                    target.bytes -= 1;
                    assert!(layout.attention(short).is_err(), "{mode:?} operand {i}");
                }
                assert!(layout.attention(AttentionBatch { output: b.query, ..b }).is_err());
                assert!(layout.attention(AttentionBatch { keys: Buffer { device_id: 1, ..b.keys }, ..b }).is_err());
            }
        }
    }

    #[test]
    fn exact_modes_reject_mutated_geometry_and_abi() {
        for mode in [
            Mode::IndexDecode,
            Mode::IndexPrefill,
            Mode::AttentionDecode,
            Mode::AttentionExtend,
        ] {
            let (spec, entry) = fixture(mode);
            assert_eq!(validate_entry(&spec, &entry).unwrap().mode, mode);
            for field in ["max_rows", "head_dim", "block_tokens", "topk"] {
                let mut broken = spec.clone();
                broken.geometry[field] = json!(129);
                assert!(validate_entry(&broken, &entry).is_err(), "{mode:?} {field}");
            }
            for field in ["name", "dtype", "shape", "role"] {
                let mut broken = entry.clone();
                broken["pointers"][0][field] = json!("wrong");
                assert!(validate_entry(&spec, &broken).is_err(), "{mode:?} {field}");
            }
            let mut broken = spec.clone();
            broken
                .scratch
                .insert("scratch".into(), spec.scratch["scratch"] + 256);
            assert!(validate_entry(&broken, &entry).is_err());
            broken = spec.clone();
            broken.scalar_kinds[0] = b'l';
            assert!(validate_entry(&broken, &entry).is_err());
            let mut broken = entry.clone();
            broken["scalars"][0]["name"] = json!("wrong");
            assert!(validate_entry(&spec, &broken).is_err());
        }
    }

    #[test]
    fn pinned_fork_scratch_vectors() {
        // Independently checked against the pinned fork's _layout in the script suite.
        let cases = [
            (Mode::IndexDecode, 1, 1, 2304),
            (Mode::IndexPrefill, 1, 1, 2048),
            (Mode::AttentionDecode, 1, 1, 1024),
            (Mode::AttentionExtend, 1, 1, 9472),
            (Mode::IndexDecode, 64, 16384, 25202688),
            (Mode::IndexPrefill, 4096, 16384, 539197952),
            (Mode::AttentionDecode, 64, 64, 1280),
            (Mode::AttentionExtend, 4096, 64, 2377728),
        ];
        for (mode, rows, extent, expected) in cases {
            assert_eq!(
                Layout::new(mode, rows, extent).unwrap().scratch,
                expected,
                "{mode:?}"
            );
        }
        assert!(Layout::new(Mode::IndexPrefill, 4096, 1048576).is_err());
        assert!(Layout::new(Mode::AttentionDecode, 0, 1).is_err());
    }

    fn buffers<const N: usize>() -> [Buffer; N] {
        std::array::from_fn(|i| Buffer {
            ptr: ((i + 1) * 0x100000000usize) as *mut c_void,
            bytes: 1 << 30,
            device_id: 0,
            flags: 0,
        })
    }
    #[test]
    fn extent_device_alias_and_capacity_checks_precede_launch() {
        let layout = Layout::new(Mode::IndexDecode, 64, 33).unwrap();
        let [query, scales, cache, pages, lengths, selections, scratch] = buffers();
        let b = IndexDecodeBatch {
            rows: 1,
            table_width: 33,
            table_stride: 33,
            pool_pages: 2,
            query,
            scales,
            cache,
            pages,
            lengths,
            selections,
            scratch,
        };
        assert!(layout.decode(b).is_ok());
        assert!(layout
            .decode(IndexDecodeBatch {
                table_width: 34,
                ..b
            })
            .is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                table_stride: 32,
                ..b
            })
            .is_err());
        assert!(layout.decode(IndexDecodeBatch { rows: 65, ..b }).is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                selections: Buffer {
                    bytes: 256,
                    ..selections
                },
                ..b
            })
            .is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                cache: Buffer {
                    device_id: 1,
                    ..cache
                },
                ..b
            })
            .is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                selections: query,
                ..b
            })
            .is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                pool_pages: i32::MAX as usize + 1,
                ..b
            })
            .is_err());
        assert!(layout
            .decode(IndexDecodeBatch {
                query: Buffer {
                    ptr: 17usize as *mut c_void,
                    ..query
                },
                ..b
            })
            .is_err());

        let layout = Layout::new(Mode::IndexPrefill, 64, 33).unwrap();
        let [query, scales, keys, key_scales, starts, ends, selections, scratch] = buffers();
        let b = IndexPrefillBatch {
            rows: 1,
            k_rows: 2049,
            query,
            scales,
            keys,
            key_scales,
            starts,
            ends,
            selections,
            scratch,
        };
        assert!(layout.prefill(b).is_ok());
        assert!(layout
            .prefill(IndexPrefillBatch {
                keys: Buffer {
                    bytes: 2049 * 128,
                    ..keys
                },
                ..b
            })
            .is_err());
        assert!(layout
            .prefill(IndexPrefillBatch { k_rows: 2113, ..b })
            .is_err());
        for mode in [Mode::AttentionDecode, Mode::AttentionExtend] {
            let layout = Layout::new(mode, 64, 16).unwrap();
            let [query, keys, values, pages, lengths, query_offsets, selections, output, lse, scratch] =
                buffers();
            let b = AttentionBatch {
                rows: 2,
                batch: 2,
                table_stride: 33,
                pool_pages: 2,
                query,
                keys,
                values,
                pages,
                lengths,
                query_offsets,
                selections,
                output,
                lse,
                scratch,
                rht_signs: None,
            };
            assert!(layout.attention(b).is_ok());
            assert!(layout.attention(AttentionBatch { batch: 17, ..b }).is_err());
            assert!(layout
                .attention(AttentionBatch { output: query, ..b })
                .is_err());
            assert!(layout
                .attention(AttentionBatch {
                    query_offsets: Buffer {
                        bytes: 8,
                        ..query_offsets
                    },
                    ..b
                })
                .is_err());
            assert_eq!(
                layout.attention(AttentionBatch { batch: 1, ..b }).is_ok(),
                mode == Mode::AttentionExtend
            );
        }
    }
}

pub struct Msa<'a> {
    program: Program<'a>,
    pub layout: Layout,
}
impl<'a> Msa<'a> {
    pub fn bind(programs: &'a Programs<'a>, mode: Mode) -> Result<Self> {
        Self::bind_name(programs, mode.name())
    }
    pub fn bind_heads(programs: &'a Programs<'a>, mode: Mode) -> Result<Self> {
        Self::bind_name(programs, mode.heads_name())
    }
    pub fn bind_for_rows(programs: &'a Programs<'a>, mode: Mode, decode_rows: u32) -> Result<Self> {
        Self::bind_name(programs, mode.name_for_rows(decode_rows))
    }
    pub fn bind_heads_for_rows(programs: &'a Programs<'a>, mode: Mode, decode_rows: u32) -> Result<Self> {
        Self::bind_name(programs, mode.heads_name_for_rows(decode_rows))
    }
    /// Bind the exact compiled record; index mode retains its fixed ABI.
    pub fn bind_for_layout(programs: &'a Programs<'a>, mode: Mode, heads: bool,
        decode_rows: u32, layout: KvLayout) -> Result<Self> {
        Self::bind_name(programs, &mode.export_name(heads, decode_rows, layout))
    }

    fn bind_name(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let spec = programs
            .spec(name)
            .map_err(|e| invalid(e.to_string()))?;
        let layout = Layout::from_spec(spec)?;
        let operands = layout.operands();
        let names = operands.iter().map(|o| o.name).collect::<Vec<_>>();
        let program = programs
            .program(name, &names)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self { program, layout })
    }
    /// # Safety
    /// Page IDs and lengths must be in range, initialized and causal. All buffers
    /// and the stream must outlive queued work and every graph using their pointers.
    pub unsafe fn index_decode(&self, b: IndexDecodeBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.decode(b)?;
        // SAFETY: checked extents, devices, alignments and writable aliases;
        // device metadata and stream/graph lifetimes are the caller's contract.
        unsafe {
            self.program.launch(
                &buffers.map(|b| b.ptr),
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(b.table_width as i32),
                    Scalar::I32(b.table_stride as i32),
                    Scalar::I64(b.pool_pages as i64),
                ],
                stream,
            )
        }
        .map_err(|e| invalid(e.to_string()))
    }
    /// # Safety
    /// Starts must be 128-aligned request bases, ends causal, 0 <= start < end <=
    /// k_rows. Key padding must be initialized. Retain storage through graph use.
    pub unsafe fn index_prefill(&self, b: IndexPrefillBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.prefill(b)?;
        // SAFETY: host extents and aliases checked; device indices/lifetimes are caller-owned.
        unsafe {
            self.program.launch(
                &buffers.map(|b| b.ptr),
                &[Scalar::I32(b.rows as i32), Scalar::I32(b.k_rows as i32)],
                stream,
            )
        }
        .map_err(|e| invalid(e.to_string()))
    }
    /// # Safety
    /// Page IDs, selections, lengths and packed query offsets must address valid
    /// causal initialized rows. Decode offsets are arange; extend requests are
    /// nonempty. Retain buffers and stream through queued work and graph use.
    pub unsafe fn attention(&self, b: AttentionBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.attention(b)?;
        let pointers = buffers.iter().map(|b| b.ptr).collect::<Vec<_>>();
        // SAFETY: host capacities and writable aliases checked; metadata/lifetimes are caller-owned.
        unsafe {
            self.program.launch(
                &pointers,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(b.batch as i32),
                    Scalar::I32(b.table_stride as i32),
                    Scalar::I64(b.pool_pages as i64),
                ],
                stream,
            )
        }
        .map_err(|e| invalid(e.to_string()))
    }
}
