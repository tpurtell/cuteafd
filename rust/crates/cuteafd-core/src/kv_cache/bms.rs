//! Design B block-mean subtraction (BMS) runtime rules shared by every family (RFC #402 C4-C8):
//! when pages seal, how far a verify round may reach, the open-page staging owner and the
//! open-page segment of a positional prefix mark. Byte layouts are [`super::BmsPageLayout`].
//!
//! A page is *open* until it holds [`KV_BMS_SEAL_ROWS`] committed tokens, then *sealed* once.
//! A query at position `p` sees pages `< p / 64` sealed and page `p / 64` open, on every
//! decode and verify route:
//! - prefill seals per layer, by the end of the whole prefill call ([`prefill_seals`]);
//! - decode and verify seal after the host commit that completes a page ([`committed_seals`]);
//! - a verify round never crosses a page end ([`max_verify_drafts`]).
use std::ops::Range;

use super::format::MLA_LATENT_DIMS;
use super::int_format::{KV_BMS_SEAL_ROWS, KV_INT_RECORD_ALIGN};
use crate::memory_policy::ReserveComponent;

/// BF16 bytes of one staged channel.
const STAGED_BYTES: usize = 2;

/// BF16 channels one MLA token stages per BMS layer: the 512-dim latent.
pub const KV_BMS_MLA_CHANNELS: usize = MLA_LATENT_DIMS;

/// The one admission owner of every open-page staging buffer.
pub const KV_BMS_STAGING_OWNER: &str = "kv bms open pages";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BmsError {
    #[error("prefill unit {start}..{end} is not inside its call ending at {call_end}")]
    UnitOutsideCall { start: usize, end: usize, call_end: usize },
    #[error("prefill unit {start}..{end} ends inside a 64-token page before its call ends at {call_end}")]
    UnalignedUnit { start: usize, end: usize, call_end: usize },
    #[error("prefill unit {start}..{end} starts inside a 64-token page and runs past its end; it must end there")]
    StraddlingUnit { start: usize, end: usize },
    #[error("BMS KV pages need DECODE_ROWS of at most {KV_BMS_SEAL_ROWS} (got {0})")]
    DecodeRows(usize),
    #[error("BMS open-page staging of {slots} slots x {layers} layers x {channels} channels overflows")]
    Overflow { slots: usize, layers: usize, channels: usize },
}

/// Index of the 64-token page holding position `position`.
pub const fn seal_page(position: usize) -> usize { position / KV_BMS_SEAL_ROWS }

/// The end of the page holding `position` (saturating at `usize::MAX`, so a range ending there
/// keeps its own end).
const fn page_end(position: usize) -> usize {
    position.saturating_add(KV_BMS_SEAL_ROWS - position % KV_BMS_SEAL_ROWS)
}

/// The pages one prefill unit seals in each BMS layer (RFC C4, R2): `before` its attention,
/// every page below `(end - 1) / 64` that completes in this unit; `after` its attention, the
/// final page when the call ends on a page boundary. `end` is the end of the request's whole
/// prefill call (every unit and wave), never one unit's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillSeals {
    pub before: Range<usize>,
    pub after: Option<usize>,
}

impl PrefillSeals {
    pub fn is_empty(&self) -> bool { self.before.is_empty() && self.after.is_none() }
}

/// [`PrefillSeals`] of the unit `unit` of a prefill call ending at `end`. A unit that is not
/// the call's last must end on a page boundary, and a unit starting inside a page (a call
/// resuming mid-page) ends by that page's end ([`prefill_unit_end`]): its writer stages the
/// page's new rows next to the rows staged before the call, and no row of a later page may
/// overwrite those in the one open-page staging slot before the page seals.
pub fn prefill_seals(unit: Range<usize>, end: usize) -> Result<PrefillSeals, BmsError> {
    let error = |call_end| BmsError::UnitOutsideCall { start: unit.start, end: unit.end, call_end };
    if unit.is_empty() || unit.end > end { return Err(error(end)); }
    if unit.end != end && unit.end % KV_BMS_SEAL_ROWS != 0 {
        return Err(BmsError::UnalignedUnit { start: unit.start, end: unit.end, call_end: end });
    }
    if unit.start % KV_BMS_SEAL_ROWS != 0 && unit.end > page_end(unit.start) {
        return Err(BmsError::StraddlingUnit { start: unit.start, end: unit.end });
    }
    // Pages completing in this unit: their last row is in it.
    let completing = seal_page(unit.start)..unit.end / KV_BMS_SEAL_ROWS;
    let last = seal_page(end - 1);
    let before = completing.start.min(last)..completing.end.min(last);
    let after = (unit.end == end && end % KV_BMS_SEAL_ROWS == 0).then_some(last);
    Ok(PrefillSeals { before, after })
}

/// The end of the prefill unit starting at `start` in a call ending at `end`, at most `rows`
/// rows (a family's unit width, at least one page): the call's end when it fits, else the
/// last page boundary within `rows`; a unit starting inside a page ends by that page's end
/// ([`prefill_seals`]).
pub fn prefill_unit_end(start: usize, end: usize, rows: usize) -> Result<usize, BmsError> {
    let error = BmsError::UnitOutsideCall { start, end: start.saturating_add(rows), call_end: end };
    if start >= end || rows < KV_BMS_SEAL_ROWS { return Err(error); }
    let limit = if start % KV_BMS_SEAL_ROWS != 0 {
        page_end(start).min(start.saturating_add(rows))
    } else {
        start.saturating_add(rows)
    };
    Ok(if limit >= end { end } else { limit - limit % KV_BMS_SEAL_ROWS })
}

/// Whether a prefill writer stages the row at `position` of `unit` (a call ending at `end`)
/// into its request's open-page staging (RFC C4): the rows of the pages sealed from staging,
/// the call's last page and the page a mid-page unit resumes. Rows of pages a unit seals
/// before its attention from the launch's own rows ([`prefill_seal_rows`]) are not staged.
/// Decode and verify writers stage every row.
pub fn prefill_stages(position: usize, unit: &Range<usize>, end: usize) -> bool {
    seal_page(position) == seal_page(end - 1) || unit.start % KV_BMS_SEAL_ROWS != 0
}

/// Where a prefill seal of `page` (one of `unit`'s [`PrefillSeals`]) reads the page's 64 BF16
/// rows: `Some(offset)`, the page's first row in the unit's own launch rows, for a page the
/// unit holds whole and does not stage; `None` for a page read from open-page staging (the
/// call's last page, and the page a mid-page unit resumes).
pub fn prefill_seal_rows(page: usize, unit: &Range<usize>, end: usize) -> Option<usize> {
    let first = page * KV_BMS_SEAL_ROWS;
    (!prefill_stages(first, unit, end) && first >= unit.start).then(|| first - unit.start)
}

/// The one admission owner of every launch's BF16 BMS rows.
pub const KV_BMS_LAUNCH_ROWS_OWNER: &str = "kv bms launch rows";

/// One device's launch rows (RFC C4): the BF16 BMS channels of every row of one launch, which
/// a BMS writer leaves for the prefill seals that read a page from the launch itself
/// ([`prefill_seal_rows`]; the `bms_seal_from` export), packed `[rows, C]` like a staged row
/// (`[K | V]`, or `[V]` for `i8:i4m`), `C` BF16 elements apart.
/// Every BMS layer of a launch reuses it (a layer's seals run before the next layer writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsLaunchRows {
    /// The widest launch's rows.
    pub rows: usize,
    /// BF16 channels per row on this device (per rank when heads split).
    pub channels: usize,
}

impl BmsLaunchRows {
    pub fn bytes(self) -> Result<u64, BmsError> {
        self.rows.checked_mul(self.channels).and_then(|n| n.checked_mul(STAGED_BYTES))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(BmsError::Overflow { slots: self.rows, layers: 1, channels: self.channels })
    }


    /// The admission owner of these rows.
    pub fn owner(self) -> Result<ReserveComponent, BmsError> {
        Ok(ReserveComponent { name: KV_BMS_LAUNCH_ROWS_OWNER.into(), bytes: self.bytes()? })
    }
}

/// The one admission owner of every device seal list.
pub const KV_BMS_SEAL_LIST_OWNER: &str = "kv bms seal list";

/// Bytes one seal-list entry reserves: four `i32` arrays of `entries` each, the staging seals'
/// `source_slots` and `page_ids` and the launch-row seals' `token_starts` and `page_ids`.
pub const KV_BMS_SEAL_ENTRY_BYTES: usize = 16;

/// One device's seal list (RFC C4): the stream-ordered `i32` arrays the seal launches read,
/// uploaded before each launch. One launch seals at most one page per request slot
/// after a commit (the verify clamp) and, in prefill, at most `launch_rows / 64` whole pages
/// plus one page per request, so `slots + launch_rows / 64` entries cover both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsSealList {
    pub entries: usize,
}

impl BmsSealList {
    pub fn new(slots: usize, launch_rows: usize) -> Result<Self, BmsError> {
        let entries = slots.checked_add(launch_rows / KV_BMS_SEAL_ROWS)
            .ok_or(BmsError::Overflow { slots, layers: 1, channels: launch_rows })?;
        Ok(Self { entries })
    }

    pub fn bytes(self) -> Result<u64, BmsError> {
        self.entries.checked_mul(KV_BMS_SEAL_ENTRY_BYTES).and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(BmsError::Overflow { slots: self.entries, layers: 1, channels: 4 })
    }

    /// The admission owner of this list.
    pub fn owner(self) -> Result<ReserveComponent, BmsError> {
        Ok(ReserveComponent { name: KV_BMS_SEAL_LIST_OWNER.into(), bytes: self.bytes()? })
    }
}

/// Pages a host commit (or rewind) completes when a request's committed length moves from
/// `before` to `after`: each is sealed once, right after that commit. Verify rounds within
/// [`max_verify_drafts`] complete at most one.
pub fn committed_seals(before: usize, after: usize) -> Range<usize> {
    let first = before / KV_BMS_SEAL_ROWS;
    first..(after / KV_BMS_SEAL_ROWS).max(first)
}

/// Drafts a verify round whose first row is at `position` may verify (RFC C5): the window
/// ends in the anchor's page, so every row sees the view plain decode sees at its position.
pub const fn max_verify_drafts(position: usize) -> usize {
    KV_BMS_SEAL_ROWS - 1 - position % KV_BMS_SEAL_ROWS
}

/// Stem of a GQA family's staging seal program (`{prefix}_bms_seal{suffix}`, [`seal_name`]).
/// Names, operands and geometry follow sparkinfer `8326bdd8`
/// (`b12x/integration/cuteafd/gqa_bms_seal.py`, RFC #402 Appendix C).
pub const KV_BMS_SEAL_STEM: &str = "bms_seal";

/// The staging seal's operands (`compile_gqa_bms_seal_aot`'s): this layer's open-page staging
/// at the plane's first channel of slot 0 (`[slots, 64, C]`, BF16), the plane's page pool, and
/// the `i32` request slots and pool pages of the pages to seal. Scalars: `staging_slot_stride`
/// (BF16 elements between request slots, `i64`), `num_pages` (the pool's pages, `i64`) and
/// `count` (`i32`).
pub const KV_BMS_SEAL_POINTERS: &[&str] = &["staging", "kv_cache", "source_slots", "page_ids"];

/// Stem of the launch-row seal program (`{prefix}_bms_seal_from{suffix}`, [`seal_from_name`]).
pub const KV_BMS_SEAL_FROM_STEM: &str = "bms_seal_from";

/// The launch-row seal's operands (`compile_gqa_bms_seal_from_launch_rows_aot`'s): the packed
/// launch rows at the plane's first channel (`[rows, C]` BF16), the plane's page pool, each
/// page's first launch row and its pool page (`i32`). Scalars: `num_pages` (`i64`) and `count`
/// (`i32`).
pub const KV_BMS_SEAL_FROM_POINTERS: &[&str] = &["launch_rows", "kv_cache", "token_starts", "page_ids"];

/// Operands a BMS record writer takes after its K1 program's: this layer's open-page staging,
/// each row's staging slot (`-1`: not staged; [`prefill_stages`]) and the packed launch rows
/// ([`BmsLaunchRows`]) it leaves for launch-row seals.
pub const KV_BMS_WRITER_POINTERS: &[&str] = &["staging", "staging_slots", "launch_rows"];

/// The staging seal program of a family prefix and BMS program suffix.
pub fn seal_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{KV_BMS_SEAL_STEM}{suffix}") }

/// The launch-row seal program of a family prefix and BMS program suffix.
pub fn seal_from_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{KV_BMS_SEAL_FROM_STEM}{suffix}") }

/// Both seal programs of a family prefix and BMS program suffix: staging, then launch rows.
pub fn seal_names(prefix: &str, suffix: &str) -> [String; 2] { [seal_name(prefix, suffix), seal_from_name(prefix, suffix)] }

/// The staging seal's scalars, `(name, type)` in launch order.
pub const KV_BMS_SEAL_SCALARS: &[(&str, &str)] = &[("staging_slot_stride", "int64"), ("num_pages", "int64"), ("count", "int32")];

/// The launch-row seal's scalars, `(name, type)` in launch order.
pub const KV_BMS_SEAL_FROM_SCALARS: &[(&str, &str)] = &[("num_pages", "int64"), ("count", "int32")];

/// The exported `geometry.mode` of the staging and the launch-row seal.
pub const KV_BMS_SEAL_MODE: &str = "staging";
pub const KV_BMS_SEAL_FROM_MODE: &str = "launch_rows";

/// One seal export's ABI: its operands, scalars and `geometry.mode` (`from_rows`: the
/// launch-row seal).
pub const fn seal_abi(from_rows: bool) -> (&'static [&'static str], &'static [(&'static str, &'static str)], &'static str) {
    if from_rows { (KV_BMS_SEAL_FROM_POINTERS, KV_BMS_SEAL_FROM_SCALARS, KV_BMS_SEAL_FROM_MODE) }
    else { (KV_BMS_SEAL_POINTERS, KV_BMS_SEAL_SCALARS, KV_BMS_SEAL_MODE) }
}

/// The native scalar kinds (`i32` `i`, `i64` `l`) of one seal export.
pub fn seal_scalar_kinds(from_rows: bool) -> Vec<u8> {
    seal_abi(from_rows).1.iter().map(|&(_, kind)| if kind == "int64" { b'l' } else { b'i' }).collect()
}

/// Whether a `PROGRAMS.json` entry is a seal export of this ABI: its pointers and scalars by
/// name and type, in order, and its `geometry.mode` (the page and staging geometry is the
/// binding family's to check).
pub fn seal_entry_matches(from_rows: bool, entry: &serde_json::Value) -> bool {
    let (pointers, scalars, mode) = seal_abi(from_rows);
    let names = |list: &serde_json::Value| list.as_array().map(|items| items.iter()
        .map(|item| item["name"].as_str().unwrap_or_default().to_owned()).collect::<Vec<_>>());
    names(&entry["pointers"]).is_some_and(|names| names.iter().map(String::as_str).eq(pointers.iter().copied()))
        && entry["scalars"].as_array().is_some_and(|items| items.len() == scalars.len()
            && items.iter().zip(scalars).all(|(item, &(name, kind))| item["name"] == name && item["type"] == kind))
        && entry["geometry"]["mode"] == mode
}

/// A BMS layout this build cannot serve: the family's manifest lacks its kernels. `key` is the
/// launch key that chose it (`GQA_KV_CACHE`, `MLA_KV_CACHE`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{family} {key}={choice} needs BMS kernels this build does not export (absent from PROGRAMS.json: {missing}); \
    pick another {key} value or a build whose kernels include the {choice} programs")]
pub struct BmsKernelsNotExported {
    pub family: &'static str,
    pub key: &'static str,
    pub choice: &'static str,
    pub missing: String,
}

/// Fail closed unless the manifest exports every program in `names`.
pub fn require_exported(family: &'static str, key: &'static str, choice: &'static str, names: &[String],
    exported: impl Fn(&str) -> bool) -> Result<(), BmsKernelsNotExported> {
    let missing: Vec<&str> = names.iter().map(String::as_str).filter(|name| !exported(name)).collect();
    if missing.is_empty() { return Ok(()); }
    Err(BmsKernelsNotExported { family, key, choice, missing: missing.join(", ") })
}

/// A BMS layout whose programs this build exports but whose family engine cannot serve its
/// pages yet: `gap` names what the engine lacks. A launch is refused with it after
/// [`require_exported`] passes, so absent programs are always named first.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{family} {key}={choice}: this build exports the BMS programs, but {gap}; pick another {key} value")]
pub struct BmsEngineNotWired {
    pub family: &'static str,
    pub key: &'static str,
    pub choice: &'static str,
    pub gap: &'static str,
}

/// MLA BMS pages (sparkinfer `MlaBmsOpenWrite`, `MlaBmsSeal`): an MLA family writes BMS
/// records with its own `{prefix}_mla_bms_open_write_{tag}` and seals with
/// `{prefix}_mla_bms_seal_{tag}` ([`mla_program_name`]), not with the GQA operands above.
/// Every row a writer writes is staged ([`mla_staging_slot`]): a page sealed inside a prefill
/// launch is staged in one of the launch's scratch slots ([`mla_scratch_slots`]) after the
/// request slots, so a seal reads staging only.
pub const KV_BMS_MLA_OPEN_WRITE_STEM: &str = "mla_bms_open_write";

/// Stem of an MLA family's seal program.
pub const KV_BMS_MLA_SEAL_STEM: &str = "mla_bms_seal";

/// The open-page writer's operands: the launch's normalized BF16 latent `[rows, 512]` and RoPE
/// key `[rows, 64]`, the layer's bank, its staging (`[slots, 64, 512]`, slot 0), each row's
/// physical record slot (`i64`, 64-row page x 64 + row) and staging slot (`i32`).
pub const KV_BMS_MLA_OPEN_WRITE_POINTERS: &[&str] = &["latent", "rope", "cache", "staging", "physical_slots", "staging_slots"];

/// The seal's operands: the layer's staging, its bank and `count` pairs of a staging slot
/// (`source_slots`) and the 64-row page it seals (`page_ids`).
pub const KV_BMS_MLA_SEAL_POINTERS: &[&str] = &["staging", "cache", "source_slots", "page_ids"];

/// Scalars of both MLA programs: BF16 elements between staging slots (`int64`), then the rows
/// or seals of the launch (`int32`).
pub const KV_BMS_MLA_SCALARS: &[u8] = b"li";

/// Bytes of one MLA seal entry: its `i32` source slot and page id.
pub const KV_BMS_MLA_SEAL_ENTRY_BYTES: usize = 8;

/// An MLA family's BMS program `{prefix}_{stem}_{tag}` for `layout`.
pub fn mla_program_name(prefix: &str, stem: &str, layout: super::MlaKvLayout) -> String {
    format!("{prefix}_{stem}_{}", layout.program_tag())
}

/// The RoPE key an MLA BMS export stores (`rope_fmt`); `None` for a layout without BMS pages.
pub const fn mla_rope_fmt(layout: super::MlaKvLayout) -> Option<&'static str> {
    match layout {
        super::MlaKvLayout::I4m => Some("bf16"),
        super::MlaKvLayout::I4mRopeI8 => Some("i8"),
        _ => None,
    }
}

/// The geometry an MLA BMS writer or seal export records for `layout`: 64-row pages, their
/// stride, the RoPE key's format.
pub fn mla_program_geometry(layout: super::MlaKvLayout) -> Option<serde_json::Value> {
    let page = layout.bms_page(super::MLA_ROPE_DIMS, KV_BMS_SEAL_ROWS)?;
    Some(serde_json::json!({"page_rows": KV_BMS_SEAL_ROWS, "page_stride_bytes": page.stride(),
        "rope_fmt": mla_rope_fmt(layout)?}))
}

/// Scratch staging slots an MLA launch of at most `launch_rows` rows adds after the request
/// slots: one per page it may seal from its own rows.
pub const fn mla_scratch_slots(launch_rows: usize) -> usize { launch_rows / KV_BMS_SEAL_ROWS }

/// The staging slot an MLA writer stages the row at `position` in: the request's `slot` for a
/// decode or verify row and for the prefill rows [`prefill_stages`] keeps, else the scratch slot
/// (after `request_slots`) of the page's first launch row `page_row` (`unit`'s member starting
/// at launch row `first_row`).
pub fn mla_staging_slot(slot: usize, request_slots: usize, position: usize, prefill: Option<(&Range<usize>, usize, usize)>)
    -> usize {
    match prefill {
        Some((unit, end, first_row)) if !prefill_stages(position, unit, end) => {
            request_slots + (first_row + seal_page(position) * KV_BMS_SEAL_ROWS - unit.start) / KV_BMS_SEAL_ROWS
        }
        _ => slot,
    }
}

/// The staging slot an MLA seal reads: the request's `slot` for a page read from staging
/// (`start < 0`), else the scratch slot of the page's first launch row `start`.
pub fn mla_seal_source(slot: usize, request_slots: usize, start: i32) -> Option<usize> {
    if start < 0 { return Some(slot); }
    Some(request_slots + usize::try_from(start).ok()? / KV_BMS_SEAL_ROWS)
}

impl BmsSealList {
    /// Bytes of this list for an MLA seal ([`KV_BMS_MLA_SEAL_ENTRY_BYTES`] per entry).
    pub fn mla_bytes(self) -> Result<u64, BmsError> {
        self.entries.checked_mul(KV_BMS_MLA_SEAL_ENTRY_BYTES).and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(BmsError::Overflow { slots: self.entries, layers: 1, channels: 2 })
    }

    /// The admission owner of an MLA seal list.
    pub fn mla_owner(self) -> Result<ReserveComponent, BmsError> {
        Ok(ReserveComponent { name: KV_BMS_SEAL_LIST_OWNER.into(), bytes: self.mla_bytes()? })
    }
}

/// The earliest retained row a continuing writer changes (RFC C6): the open page is rewritten
/// when it seals, so capture and fork copy it privately.
pub const fn write_frontier(len: usize) -> usize { len - len % KV_BMS_SEAL_ROWS }

/// One device's open-page staging (RFC C4): a preplanned BF16 buffer
/// `[request slot][BMS layer][64][channels]` holding each open page's rows. The address is fixed
/// at admission, so captured graphs read and write it in place; one named owner
/// ([`KV_BMS_STAGING_OWNER`]) charges it, never `other_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsStaging {
    pub slots: usize,
    pub layers: usize,
    /// BF16 channels per token per layer on this device (per rank when heads split).
    pub channels: usize,
}

impl BmsStaging {
    /// A staging buffer for `slots` request slots that verify at most `decode_rows` rows a step.
    pub fn new(slots: usize, layers: usize, channels: usize, decode_rows: usize) -> Result<Self, BmsError> {
        if decode_rows > KV_BMS_SEAL_ROWS { return Err(BmsError::DecodeRows(decode_rows)); }
        let staging = Self { slots, layers, channels };
        staging.bytes()?;
        Ok(staging)
    }

    /// Bytes of one layer of one slot: 64 rows of `channels` BF16 values.
    pub fn layer_bytes(self) -> Result<usize, BmsError> {
        KV_BMS_SEAL_ROWS.checked_mul(self.channels).and_then(|n| n.checked_mul(STAGED_BYTES)).ok_or(self.overflow())
    }

    /// Bytes of one slot: every BMS layer's open page.
    pub fn slot_bytes(self) -> Result<usize, BmsError> {
        self.layer_bytes()?.checked_mul(self.layers).ok_or(self.overflow())
    }

    /// The whole buffer: `slots x layers x 64 x channels x 2` B.
    pub fn bytes(self) -> Result<u64, BmsError> {
        let bytes = self.slot_bytes()?.checked_mul(self.slots).ok_or(self.overflow())?;
        u64::try_from(bytes).map_err(|_| self.overflow())
    }

    /// Offset of `slot`'s `layer` (`None` outside the buffer).
    pub fn offset(self, slot: usize, layer: usize) -> Option<usize> {
        if slot >= self.slots || layer >= self.layers { return None; }
        slot.checked_mul(self.slot_bytes().ok()?)?.checked_add(layer.checked_mul(self.layer_bytes().ok()?)?)
    }

    /// The admission owner of this buffer.
    pub fn owner(self) -> Result<ReserveComponent, BmsError> {
        Ok(ReserveComponent { name: KV_BMS_STAGING_OWNER.into(), bytes: self.bytes()? })
    }

    /// The open-page segment a positional mark of one of its slots carries.
    pub const fn mark_segment(self) -> BmsMarkSegment { BmsMarkSegment { layers: self.layers, channels: self.channels } }

    const fn overflow(self) -> BmsError {
        BmsError::Overflow { slots: self.slots, layers: self.layers, channels: self.channels }
    }
}

/// The open-page segment of an exact family's positional mark (RFC C6, N1): one slot's staging
/// rows, fixed width so mark slabs stay one size. A mark at `len` copies its slot's
/// `[layer][64][channels]` rows whole and zero-fills rows `len % 64..64` of every layer, so the
/// same prefix always yields the same bytes; a restore copies the segment back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsMarkSegment {
    pub layers: usize,
    pub channels: usize,
}

impl BmsMarkSegment {
    /// Bytes of one row of one layer.
    const fn row_bytes(self) -> usize { self.channels * STAGED_BYTES }

    /// `64 x channels x 2 x layers` B.
    pub const fn bytes(self) -> usize { KV_BMS_SEAL_ROWS * self.row_bytes() * self.layers }

    /// [`Self::bytes`], `None` on overflow (a segment built without [`BmsStaging::new`]).
    pub fn checked_bytes(self) -> Option<usize> {
        KV_BMS_SEAL_ROWS.checked_mul(self.channels)?.checked_mul(STAGED_BYTES)?.checked_mul(self.layers)
    }

    /// A mark of `base` family bytes with this segment after it (16 B aligned): the segment's
    /// offset and the mark's bytes.
    pub fn extend(self, base: usize) -> Option<(usize, usize)> {
        let offset = base.div_ceil(KV_INT_RECORD_ALIGN).checked_mul(KV_INT_RECORD_ALIGN)?;
        Some((offset, offset.checked_add(self.checked_bytes()?)?))
    }

    /// Byte ranges of the segment a mark at `len` zero-fills: rows past the open page's
    /// committed rows, in every layer.
    pub fn stale(self, len: usize) -> impl Iterator<Item = Range<usize>> {
        let layer = KV_BMS_SEAL_ROWS * self.row_bytes();
        let live = (len % KV_BMS_SEAL_ROWS) * self.row_bytes();
        (0..self.layers).map(move |l| l * layer + live..(l + 1) * layer).filter(|range| !range.is_empty())
    }
}

#[cfg(test)]
#[path = "bms_tests.rs"]
mod tests;
