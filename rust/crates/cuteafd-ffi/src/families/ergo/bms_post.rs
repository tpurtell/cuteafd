//! Exact-row full-attention writer for the TP1 Ergo BMS export.
//! The ordinary KV selector and the live-row graph ABI stay separate.
use super::{
    check_program_abi, validate_program_operands, Buffer, OperandCheck, Program, ProgramSpec,
    Programs, QkvPostBatch, Scalar,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    BmsPageLayout, BmsStaging, GqaBmsKvLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS, KV_INT_LAYOUT_VERSION,
};
use std::ffi::c_void;

pub(super) fn page(layout: GqaBmsKvLayout) -> BmsPageLayout {
    BmsPageLayout::gqa_rows(layout, 8, 128, 128, KV_BMS_SEAL_ROWS)
}

pub(super) fn geometry(layout: GqaBmsKvLayout) -> serde_json::Value {
    let p = page(layout);
    let c = layout.channels(8, 128, 128);

    serde_json::json!({
        "kind":"full","window":0,"heads":64,"head_dim":128,
        "kv_heads":8,"k_dim":128,"v_dim":128,"kv_group":64,
        "kv_format":layout.label(),"kv_cache":layout.label(),"kv_layout_version":KV_INT_LAYOUT_VERSION,
        "k_format":if layout.key_means() {"i4m"} else {"i8"},"v_format":"i4m",
        "bms_version":KV_BMS_PAGE_VERSION,"kv_bms_page_version":KV_BMS_PAGE_VERSION,
        "page_rows":p.rows,"block_rows":KV_BMS_BLOCK_ROWS,"header_bytes":p.header,
        "record_bytes":p.record,"page_stride_bytes":p.stride(),"staging_channels":c,
        "staging_row_bytes":2*c
    })
}

const PREFIX: &str = "ergo_attention_qkv_post_h64_full_";
const POINTERS: &[&str] = &[
    "qkv",
    "q_weight",
    "k_weight",
    "positions",
    "cos",
    "sin",
    "slots",
    "query",
    "cache",
    "staging",
    "staging_slots",
    "launch_rows",
];

pub(crate) fn candidate(name: &str) -> bool {
    matches!(name.strip_prefix(PREFIX), Some("i4m" | "i8_i4m"))
}

pub(crate) fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let layout = match spec.geometry["kv_format"].as_str() {
        Some("i4m") => GqaBmsKvLayout::I4m,
        Some("i8:i4m") => GqaBmsKvLayout::I8I4m,
        _ => anyhow::bail!("unsupported Ergo BMS writer format"),
    };
    ensure!(
        entry.get("card_plans").is_none(),
        "unexpected Ergo BMS writer card plans"
    );
    Writer::validate_manifest(spec, layout)?;
    ensure!(
        entry["name"] == spec.name && entry["op"] == "ergo_qkv_post",
        "wrong Ergo BMS writer operation"
    );
    let c = layout.channels(8, 128, 128);
    crate::programs::validate_typed_record_operands(
        &spec.name,
        entry,
        &[
            ("qkv", "bfloat16", "[rows,10240]", "in"),
            ("q_weight", "float32", "[128]", "in"),
            ("k_weight", "float32", "[128]", "in"),
            ("positions", "int64", "[rows]", "in"),
            ("cos", "float32", "[positions,64] (ignored on full)", "in"),
            ("sin", "float32", "[positions,64] (ignored on full)", "in"),
            ("slots", "int64", "[rows]", "in"),
            ("query", "bfloat16", "[rows,64,128]", "out"),
            (
                "cache",
                "uint8",
                &format!("[pages,{}]", page(layout).stride()),
                "inout",
            ),
            (
                "staging",
                "bfloat16",
                &format!("[staging_slots,64,{c}]"),
                "inout",
            ),
            ("staging_slots", "int32", "[rows]", "in"),
            ("launch_rows", "bfloat16", &format!("[rows,{c}]"), "out"),
        ],
        &[
            ("rows", "int32"),
            ("staging_slot_stride", "int64"),
            ("launch_rows_stride", "int64"),
        ],
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// Layer-local cache and staging. The staging base is already offset to the
/// current full-attention layer inside slot zero.
pub struct Batch {
    pub post: QkvPostBatch,
    pub layout: GqaBmsKvLayout,
    pub phase: Phase,
    pub pages: usize,
    /// Admitted full-attention staging bank on this rank.
    pub bank: BmsStaging,
    pub staging: Buffer,
    pub staging_slots: Buffer,
    pub launch_rows: Buffer,
}

/// BF16 slot stride and layer-local byte extent shared by the writer and reader.
pub(super) fn staging_view(bank: BmsStaging, channels: usize) -> Result<(i64, usize)> {
    ensure!(
        (1..=64).contains(&bank.slots) && bank.layers > 0 && bank.channels == channels,
        "invalid Ergo BMS staging bank"
    );
    // Kernel strides count BF16 elements. The base already points at this
    // layer in slot zero, so only one layer is touched in the last slot.
    let stride = i64::try_from(bank.slot_bytes()? / 2)?;
    let layer = bank.layer_bytes()?;
    let staged = bank
        .offset(bank.slots - 1, 0)
        .and_then(|offset| offset.checked_add(layer))
        .context("Ergo BMS staging extent overflow")?;
    Ok((stride, staged))
}

impl Batch {
    /// Preflight all writer destinations before issuing any staging uploads.
    pub fn validate(&self) -> Result<()> {
        super::validate_operands(PREFIX, &self.operands()?.0)
    }

    fn operands(&self) -> Result<([OperandCheck; 12], [Scalar; 3])> {
        let b = &self.post;
        let rows = b.rows;
        let channels = self.layout.channels(8, 128, 128);

        ensure!(
            !self.layout.rotated()
                && (1..=i32::MAX as usize).contains(&self.pages)
                && (1..=i32::MAX as usize).contains(&rows)
                && (self.phase == Phase::Prefill || rows <= KV_BMS_SEAL_ROWS),
            "invalid Ergo exact-row BMS writer shape"
        );
        let (stride, staged) = staging_view(self.bank, channels)?;
        let pool = self
            .pages
            .checked_mul(page(self.layout).stride())
            .context("Ergo BMS pool overflow")?;
        let launch_stride = if self.phase == Phase::Prefill {
            channels
        } else {
            0
        };
        let ops = [
            OperandCheck::read(
                b.qkv,
                rows.checked_mul(10240 * 2).context("QKV overflow")?,
                16,
            ),
            OperandCheck::read(b.q_weight, 512, 16),
            OperandCheck::read(b.k_weight, 512, 16),
            OperandCheck::read(b.positions, rows * 8, 8),
            OperandCheck::read(b.cos, 0, 16),
            OperandCheck::read(b.sin, 0, 16),
            OperandCheck::read(b.slots, rows * 8, 8),
            OperandCheck::write(b.query, rows * 64 * 128 * 2, 16),
            OperandCheck::dyn_inout(b.cache, pool, 16),
            OperandCheck::dyn_inout(self.staging, staged, 16),
            OperandCheck::read(self.staging_slots, rows * 4, 4),
            OperandCheck::write(self.launch_rows, rows * launch_stride * 2, 16),
        ];
        Ok((
            ops,
            [
                Scalar::I32(rows as i32),
                Scalar::I64(stride),
                Scalar::I64(launch_stride as i64),
            ],
        ))
    }
}

pub struct Writer<'a> {
    program: Program<'a>,
    layout: GqaBmsKvLayout,
}

impl<'a> Writer<'a> {
    fn validate_manifest(spec: &ProgramSpec, layout: GqaBmsKvLayout) -> Result<()> {
        ensure!(
            !layout.rotated(),
            "Ergo exact writer requires an unrotated layout"
        );
        let name = format!("{PREFIX}{}", layout.program_tag());
        check_program_abi(spec, &name, POINTERS, b"ill")?;
        let g = &spec.geometry;
        ensure!(
            geometry(layout)
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| g[k] == *v)
                && g["mode"] == "post"
                && g["rms_norm_eps"].as_f64() == Some(1e-12)
                && g.get("live_rows").is_none()
                && g.get("rht_layout_version").is_none()
                && spec.scratch.is_empty(),
            "{name}: incompatible Ergo BMS writer geometry"
        );
        Ok(())
    }

    pub fn load(programs: &'a Programs<'a>, layout: GqaBmsKvLayout) -> Result<Self> {
        let name = format!("{PREFIX}{}", layout.program_tag());
        Self::validate_manifest(programs.spec(&name)?, layout)?;
        let program = programs.program(&name, POINTERS)?;
        Ok(Self { program, layout })
    }

    /// # Safety
    /// The active device owns the stream and all buffers until completion.
    /// Token slots must be distinct and within the supplied page count.
    /// Staging slots name owned pages; only packed interior prefill rows may
    /// use a negative staging slot. Serialize writes and seal before reuse.
    pub unsafe fn launch(&self, batch: &Batch, stream: *mut c_void) -> Result<()> {
        ensure!(
            self.layout == batch.layout,
            "Ergo BMS writer layout mismatch"
        );
        let (ops, scalars) = batch.operands()?;
        validate_program_operands(&self.program, PREFIX, &ops)?;
        let ptrs = ops.map(|op| op.buf.ptr);
        // SAFETY: checked device, extents, alignment and aliasing. Caller
        // guarantees device-side indices, stream ordering and buffer lifetime.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}
